import json, os, urllib.request, urllib.parse
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, FileResponse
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
if os.path.exists(FILE):
    with open(FILE, encoding="utf-8") as f:
        messages = json.load(f)
else:
    messages = []

def ask_local(msgs):
    data = json.dumps({"model": MODEL, "messages": msgs[-20:], "stream": False, "keep_alive": "30m"}).encode()
    req = urllib.request.Request("http://localhost:11434/api/chat", data=data, headers={"Content-Type": "application/json"})
    res = json.load(urllib.request.urlopen(req))
    return res["message"]["content"]

def ask_cloud(msgs):
    bump_count()
    contents = []
    for m in msgs[-20:]:
        role = "user" if m["role"] == "user" else "model"
        contents.append({"role": role, "parts": [{"text": m["content"]}]})
    body = {"system_instruction": {"parts": [{"text": PERSONA}]}, "contents": contents}
    data = json.dumps(body).encode()
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{CLOUD_MODEL}:generateContent"
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", "x-goog-api-key": API_KEY})
    res = json.load(urllib.request.urlopen(req))
    return res["candidates"][0]["content"]["parts"][0]["text"]

def ask_al(msgs):
    return ask_cloud(msgs) if MODE == "cloud" else ask_local(msgs)

def search_wiki(query):
    url = "https://ja.wikipedia.org/w/api.php?" + urllib.parse.urlencode({
        "action": "query", "format": "json", "prop": "extracts",
        "explaintext": 1, "exchars": 2000, "titles": query})
    req = urllib.request.Request(url, headers={"User-Agent": "al-prototype"})
    res = json.load(urllib.request.urlopen(req))
    for p in res["query"]["pages"].values():
        return p.get("extract", "")
    return ""

def reply_text(text):
    global MODE, MODEL
    text = text.strip()
    if text == "クラウド":
        MODE = "cloud"
        return "クラウドに切り替えました。"
    if text == "ローカル":
        MODE = "local"
        return "ローカルに切り替えました。"
    if text == "高速":
        MODE = "local"
        MODEL = "al-fast"
        return "ローカル高速モードに切り替えました。"
    if text == "通常":
        MODE = "local"
        MODEL = "al"
        return "ローカル通常モードに切り替えました。"
    if text.startswith("検索:"):
        query = text[3:].strip()
        info = search_wiki(query)
        if not info:
            return "資料が見つかりませんでした。"
        prompt = f"次の資料をもとに、簡潔に答えてください。\n資料: {info}\n質問: {query}について教えてください。"
        return ask_al([{"role": "user", "content": prompt}])
    if text.startswith("要約"):
        tail = text.replace("要約", "").strip(" :：")
        rule = (tail + "文字以内") if tail.isdigit() else "3行以内"
        with open("memo.txt", encoding="utf-8") as f:
            doc = f.read()[:4000]
        return ask_al([{"role": "user", "content": f"次の文章を{rule}で要約してください。\n" + doc}])
    messages.append({"role": "user", "content": text})
    reply = ask_al(messages)
    messages.append({"role": "assistant", "content": reply})
    with open(FILE, "w", encoding="utf-8") as f:
        json.dump(messages, f, ensure_ascii=False)
    return reply

app = FastAPI()

class Msg(BaseModel):
    text: str

@app.get("/")
def index():
    with open("index.html", encoding="utf-8") as f:
        return HTMLResponse(f.read())

@app.get("/bg.jpg")
def bg():
    return FileResponse("bg.jpg")

@app.post("/chat")
def chat(msg: Msg):
    return {"reply": reply_text(msg.text)}
class ModeReq(BaseModel):
    mode: str

@app.post("/setmode")
def setmode(r: ModeReq):
    global MODE, MODEL
    if r.mode == "cloud":
        MODE = "cloud"
    elif r.mode == "local":
        MODE = "local"
    elif r.mode == "fast":
        MODE = "local"
        MODEL = "al-fast"
    elif r.mode == "normal":
        MODE = "local"
        MODEL = "al"
    return {"mode": MODE, "model": MODEL}

@app.get("/mode")
def getmode():
    return {"mode": MODE, "model": MODEL}
import time, ctypes, shutil
COUNT_FILE = "count.json"
def load_count():
    today = time.strftime("%Y-%m-%d")
    try:
        c = json.load(open(COUNT_FILE, encoding="utf-8"))
        if c.get("date") != today:
            c = {"date": today, "n": 0}
    except Exception:
        c = {"date": today, "n": 0}
    return c
def bump_count():
    c = load_count()
    c["n"] += 1
    json.dump(c, open(COUNT_FILE, "w", encoding="utf-8"), ensure_ascii=False)
@app.get("/count")
def getcount():
    c = load_count()
    return {"today": c["n"], "limit": 500, "left": max(0, 500 - c["n"])}
class SPS(ctypes.Structure):
    _fields_ = [("ACLineStatus", ctypes.c_byte), ("BatteryFlag", ctypes.c_byte), ("BatteryLifePercent", ctypes.c_byte), ("SystemStatusFlag", ctypes.c_byte), ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]
class MSX(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
@app.get("/status")
class _FT(ctypes.Structure):
    _fields_ = [("lo", ctypes.c_ulong), ("hi", ctypes.c_ulong)]
    def val(self):
        return (self.hi << 32) | self.lo

_last_cpu = [0, 0]

def _cpu_percent():
    idle, kern, user = _FT(), _FT(), _FT()
    ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kern), ctypes.byref(user))
    i, t = idle.val(), kern.val() + user.val()
    di, dt = i - _last_cpu[0], t - _last_cpu[1]
    _last_cpu[0], _last_cpu[1] = i, t
    if dt <= 0:
        return 0
    return round(100 * (dt - di) / dt)

@app.get("/status")
def status():
    if os.name != "nt":
        return {"cpu": 0, "ram": 0, "ollama": False}
    class MS(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong), ("avail", ctypes.c_ulonglong), ("a", ctypes.c_ulonglong), ("b", ctypes.c_ulonglong), ("c", ctypes.c_ulonglong), ("d", ctypes.c_ulonglong), ("e", ctypes.c_ulonglong)]
    ms = MS()
    ms.len = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
    try:
        ollama = urllib.request.urlopen("http://localhost:11434/api/tags", timeout=2).status == 200
    except Exception:
        ollama = False
    return {"cpu": _cpu_percent(), "ram": ms.load, "ollama": ollama}
@app.post("/vision")
def vision(msg: VisionMsg):
    reply = ask_vision(msg.image, msg.mime, msg.prompt)
    history.append({"role": "user", "content": "（画像を提示しました）"})
    history.append({"role": "assistant", "content": reply})
    save_memory()
    return {"reply": reply}

class MemoMsg(BaseModel):
    text: str

@app.post("/memo")
def save_memo(msg: MemoMsg):
    open("memo.txt", "w", encoding="utf-8").write(msg.text)
    history.append({"role": "user", "content": f"メモを保存しました。内容は次の通りです。\n{msg.text[:3000]}"})
    history.append({"role": "assistant", "content": "承知しました。メモの内容を確認しました。"})
    save_memory()
    return {"ok": True}

@app.post("/filetext")
def file_text(msg: FileMsg):
    history.append({"role": "user", "content": f"ファイル「{msg.name}」を提示します。内容は次の通りです。\n{msg.text[:3000]}"})
    history.append({"role": "assistant", "content": "承知しました。ファイルの内容を確認しました。"})
    save_memory()
    return {"ok": True}

@app.post("/fileclear")
def file_clear(msg: FileMsg):
    for i in range(len(history)-1, -1, -1):
        if msg.name in history[i].get("content", "") and "を提示します" in history[i].get("content", ""):
            del history[i:i+2]
            break
    save_memory()
    return {"ok": True}
history = messages
def save_memory():
    with open(FILE, "w", encoding="utf-8") as f:
        json.dump(messages, f, ensure_ascii=False)