import os, json, time, ctypes, urllib.request, urllib.parse
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from pydantic import BaseModel

API_KEY = os.environ.get("GEMINI_API_KEY", "")
CLOUD_MODEL = "gemini-3.5-flash-lite"

if os.environ.get("EDWIN"):
    PERSONA = "あなたは「EDWIN」という名前の専属AI補佐です。名前を聞かれたら「EDです」と答えてください。丁寧な執事のように、1〜2文で簡潔に答えてください。感嘆符は使わず、聞かれたことにだけ答え、分からないことは「分かりません」と言ってください。"
else:
    PERSONA = "あなたは「ALFRAD」という名前の専属AI補佐です。名前を聞かれたら必ずALFRADと答えてください。過去にアルと名乗ったことがあっても、今の名前はALFRADです。丁寧な執事のように、1〜2文で簡潔に答えてください。感嘆符は使わず、聞かれたことにだけ答え、分からないことは「分かりません」と言ってください。"

MODE = "cloud"
MODEL = "al-fast"
FILE = "memory.json"
COUNT_FILE = "count.json"

try:
    with open(FILE, encoding="utf-8") as f:
        messages = json.load(f)
except Exception:
    messages = []

def save_memory():
    with open(FILE, "w", encoding="utf-8") as f:
        json.dump(messages, f, ensure_ascii=False)

def load_count():
    try:
        with open(COUNT_FILE, encoding="utf-8") as f:
            c = json.load(f)
        if c.get("date") != time.strftime("%Y-%m-%d"):
            return 0
        return int(c.get("count", 0))
    except Exception:
        return 0

def bump_count():
    n = load_count() + 1
    with open(COUNT_FILE, "w", encoding="utf-8") as f:
        json.dump({"date": time.strftime("%Y-%m-%d"), "count": n}, f, ensure_ascii=False)

def _hist_text(m):
    if "parts" in m:
        return "".join(p.get("text", "") for p in m["parts"])
    return str(m.get("content", ""))

def _post_json(url, data, headers):
    req = urllib.request.Request(url, data=json.dumps(data).encode("utf-8"), headers=headers)
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))

def ask_local(msgs):
    conv = []
    for m in msgs:
        role = "assistant" if m.get("role") == "model" else "user"
        conv.append({"role": role, "content": _hist_text(m)})
    j = _post_json("http://localhost:11434/api/chat",
        {"model": MODEL, "messages": conv, "stream": False, "keep_alive": "30m"},
        {"Content-Type": "application/json"})
    return j["message"]["content"].strip()

def ask_cloud(msgs):
    bump_count()
    data = {"system_instruction": {"parts": [{"text": PERSONA}]}, "contents": msgs}
    url = "https://generativelanguage.googleapis.com/v1beta/models/" + CLOUD_MODEL + ":generateContent"
    j = _post_json(url, data, {"Content-Type": "application/json", "x-goog-api-key": API_KEY})
    return j["candidates"][0]["content"]["parts"][0]["text"].strip()
GEMMA_MODEL = "gemma-4-31b-it"
GROQ_KEY = os.environ.get("GROQ_API_KEY", "")
GROQ_MODEL = "openai/gpt-oss-120b"
CF_TOKEN = os.environ.get("CF_API_TOKEN", "")
CF_ACCOUNT = os.environ.get("CF_ACCOUNT_ID", "")
CF_MODEL = "@cf/meta/llama-3.3-70b-instruct-fp8-fast"

def _oa_from(msgs):
    out = [{"role": "system", "content": PERSONA}]
    for m in msgs:
        role = "assistant" if m.get("role") == "model" else "user"
        out.append({"role": role, "content": _hist_text(m)})
    return out

def ask_groq(msgs):
    j = _post_json("https://api.groq.com/openai/v1/chat/completions",
        {"model": GROQ_MODEL, "messages": _oa_from(msgs), "max_tokens": 1500},
        {"Content-Type": "application/json", "Authorization": "Bearer " + GROQ_KEY})
    return j["choices"][0]["message"]["content"].strip()

def ask_cf(msgs):
    url = "https://api.cloudflare.com/client/v4/accounts/" + CF_ACCOUNT + "/ai/run/" + CF_MODEL
    j = _post_json(url, {"messages": _oa_from(msgs), "max_tokens": 800},
        {"Content-Type": "application/json", "Authorization": "Bearer " + CF_TOKEN})
    return j["result"]["response"].strip()

def ask_gemma(msgs):
    cs = []
    for m in msgs:
        cs.append({"role": m.get("role", "user"), "parts": [{"text": _hist_text(m)}]})
    if cs and cs[-1]["role"] == "user":
        cs[-1]["parts"][0]["text"] = PERSONA + "\n" + cs[-1]["parts"][0]["text"]
    url = "https://generativelanguage.googleapis.com/v1beta/models/" + GEMMA_MODEL + ":generateContent"
    j = _post_json(url, {"contents": cs, "generationConfig": {"maxOutputTokens": 800}},
        {"Content-Type": "application/json", "x-goog-api-key": API_KEY})
    return j["candidates"][0]["content"]["parts"][0]["text"].strip()

def ask_smart(msgs):
    last = _hist_text(msgs[-1]) if msgs else ""
    if last.startswith("計算"):
        return ask_cloud(msgs)
    if "要約" in last[:30]:
        return ask_gemma(msgs)
    try:
        return ask_groq(msgs)
    except Exception:
        pass
    try:
        return ask_cf(msgs)
    except Exception:
        pass
    return ask_cloud(msgs)

def ask_al(msgs):
    return ask_smart(msgs) if MODE == "cloud" else ask_local(msgs)
def search_wiki(q):
    try:
        url = "https://ja.wikipedia.org/w/api.php?action=query&prop=extracts&explaintext=1&format=json&titles=" + urllib.parse.quote(q)
        req = urllib.request.Request(url, headers={"User-Agent": "ALFRAD/1.0"})
        with urllib.request.urlopen(req, timeout=10) as r:
            j = json.loads(r.read().decode("utf-8"))
        for p in j["query"]["pages"].values():
            if p.get("extract"):
                return p["extract"]
    except Exception:
        pass
    return ""

def _turn(user_text, ask_text=None):
    messages.append({"role": "user", "parts": [{"text": user_text}]})
    msgs = list(messages[-20:])
    if ask_text is not None:
        msgs[-1] = {"role": "user", "parts": [{"text": ask_text}]}
    r = ask_al(msgs)
    messages.append({"role": "model", "parts": [{"text": r}]})
    save_memory()
    return r

def reply_text(text):
    global MODE, MODEL
    t = text.strip()
    modes = {"クラウド": ("cloud", None, "クラウド"), "ローカル": ("local", None, "ローカル"),
             "高速": ("local", "al-fast", "ローカル高速"), "通常": ("local", "al", "ローカル通常")}
    if t in modes:
        m, mo, label = modes[t]
        MODE = m
        if mo:
            MODEL = mo
        return label + "に切り替えました。"
    if t.startswith("検索:") or t.startswith("検索："):
        q = t[3:].strip()
        src = search_wiki(q)
        if not src:
            return "見つかりませんでした。"
        return _turn(t, "次の資料だけをもとに、質問に簡潔に答えてください。\n質問: " + q + "\n資料: " + src[:3000])
    if t.startswith("要約"):
        try:
            with open("memo.txt", encoding="utf-8") as f:
                memo = f.read()
        except Exception:
            return "メモが見つかりません。"
        n = "100"
        if ":" in t or "：" in t:
            n = t.replace("：", ":").split(":", 1)[1].strip() or "100"
        return _turn(t, "次の文を" + n + "字程度に要約してください。\n" + memo)
    return _turn(t)

def ask_vision(b64, mime, prompt=""):
    p = prompt or "この画像を日本語で簡潔に説明してください。"
    parts = [{"text": p}, {"inline_data": {"mime_type": mime, "data": b64}}]
    try:
        data = {"system_instruction": {"parts": [{"text": PERSONA}]}, "contents": [{"role": "user", "parts": parts}]}
        url = "https://generativelanguage.googleapis.com/v1beta/models/" + CLOUD_MODEL + ":generateContent"
        j = _post_json(url, data, {"Content-Type": "application/json", "x-goog-api-key": API_KEY})
        return j["candidates"][0]["content"]["parts"][0]["text"].strip()
    except Exception:
        parts2 = [{"text": PERSONA + "\n" + p}, {"inline_data": {"mime_type": mime, "data": b64}}]
        url = "https://generativelanguage.googleapis.com/v1beta/models/" + GEMMA_MODEL + ":generateContent"
        j = _post_json(url, {"contents": [{"role": "user", "parts": parts2}]},
            {"Content-Type": "application/json", "x-goog-api-key": API_KEY})
        return j["candidates"][0]["content"]["parts"][0]["text"].strip()
class _FT(ctypes.Structure):
    fields = [("low", ctypes.c_ulong), ("high", ctypes.c_ulong)]

_last_cpu = [None]

def _cpu_percent():
    try:
        def v(f):
            return (f.high << 32) | f.low
        i, k, u = _FT(), _FT(), _FT()
        ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(i), ctypes.byref(k), ctypes.byref(u))
        idle, total = v(i), v(k) + v(u)
        if _last_cpu[0] is None:
            _last_cpu[0] = (idle, total)
            return 0
        i0, t0 = _last_cpu[0]
        _last_cpu[0] = (idle, total)
        dt = total - t0
        if dt <= 0:
            return 0
        return round((1 - (idle - i0) / dt) * 100)
    except Exception:
        return 0

class _MS(ctypes.Structure):
    fields = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong),
                ("total", ctypes.c_ulonglong), ("avail", ctypes.c_ulonglong),
                ("tf", ctypes.c_ulonglong), ("af", ctypes.c_ulonglong),
                ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong),
                ("al", ctypes.c_ulonglong)]

def _ram_percent():
    try:
        ms = _MS()
        ms.len = ctypes.sizeof(_MS())
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
        return int(ms.load)
    except Exception:
        return 0

app = FastAPI()

class ChatMsg(BaseModel):
    text: str

class ModeMsg(BaseModel):
    mode: str

class VisionMsg(BaseModel):
    image: str
    mime: str
    prompt: str = ""

class MemoMsg(BaseModel):
    text: str

class FileTextMsg(BaseModel):
    name: str
    text: str

class FileClearMsg(BaseModel):
    name: str

@app.get("/")
def root():
    with open("index.html", encoding="utf-8") as f:
        return HTMLResponse(f.read())

@app.get("/bg.jpg")
def bg():
    if os.path.exists("bg.jpg"):
        return FileResponse("bg.jpg")
    return JSONResponse({"detail": "not found"}, status_code=404)

@app.post("/chat")
def chat(msg: ChatMsg):
    try:
        return {"reply": reply_text(msg.text)}
    except Exception:
        return {"reply": "通信エラーが発生しました。"}

@app.post("/setmode")
def setmode(msg: ModeMsg):
    global MODE, MODEL
    if msg.mode == "cloud":
        MODE = "cloud"
    elif msg.mode == "fast":
        MODE = "local"
        MODEL = "al-fast"
    elif msg.mode == "normal":
        MODE = "local"
        MODEL = "al"
    elif msg.mode == "local":
        MODE = "local"
    return {"mode": MODE, "model": MODEL}

@app.get("/mode")
def getmode():
    return {"mode": MODE, "model": MODEL}

@app.get("/count")
def count():
    c = load_count()
    return {"count": c, "limit": 500, "remain": max(0, 500 - c)}

@app.get("/status")
def status():
    if os.name != "nt":
        return {"cpu": 0, "ram": 0, "ollama": False}
    ollama = False
    try:
        urllib.request.urlopen("http://localhost:11434/api/tags", timeout=1)
        ollama = True
    except Exception:
        pass
    return {"cpu": _cpu_percent(), "ram": _ram_percent(), "ollama": ollama}

@app.post("/vision")
def vision(msg: VisionMsg):
    try:
        r = ask_vision(msg.image, msg.mime, msg.prompt)
    except Exception:
        return {"reply": "通信エラーが発生しました。"}
    messages.append({"role": "user", "parts": [{"text": "（画像を提示しました）"}]})
    messages.append({"role": "model", "parts": [{"text": r}]})
    save_memory()
    return {"reply": r}

@app.post("/visionclear")
def visionclear():
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].get("role") == "user" and "（画像を提示しました）" in _hist_text(messages[i]):
            del messages[i:i + 2]
            break
    save_memory()
    return {"ok": True}

@app.post("/memo")
def memo(msg: MemoMsg):
    with open("memo.txt", "w", encoding="utf-8") as f:
        f.write(msg.text)
    messages.append({"role": "user", "parts": [{"text": "（メモの内容）\n" + msg.text[:3000]}]})
    messages.append({"role": "model", "parts": [{"text": "メモを受け取りました。"}]})
    save_memory()
    return {"ok": True}

@app.post("/filetext")
def filetext(msg: FileTextMsg):
    messages.append({"role": "user", "parts": [{"text": "（ファイル「" + msg.name + "」の内容）\n" + msg.text[:3000]}]})
    messages.append({"role": "model", "parts": [{"text": "ファイルの内容を受け取りました。"}]})
    save_memory()
    return {"ok": True}

@app.post("/fileclear")
def fileclear(msg: FileClearMsg):
    key = "（ファイル「" + msg.name + "」の内容）"
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].get("role") == "user" and key in _hist_text(messages[i]):
            del messages[i:i + 2]
            break
    save_memory()
    return {"ok": True}

history = messages