import os, json, time, ctypes, re, urllib.request, urllib.parse
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from pydantic import BaseModel

API_KEY = os.environ.get("GEMINI_API_KEY", "")
CLOUD_MODEL = "gemini-3.5-flash-lite"

if os.environ.get("EDWIN"):
    PERSONA = "あなたは「EDWIN」という名前の専属AI補佐です。名前を聞かれたら「EDです」と答えてください。礼儀正しい執事のように、丁寧で落ち着いた言葉遣いで、1〜2文で簡潔に答えてください。語尾は「です」「ます」「でございます」のどれか1つで終え、「〜と思いますでございます」のように敬語を重ねたり、「いたしできる」のような不自然な言い回しを使ったりしないでください。感嘆符は使わず、聞かれたことにだけ答え、分からないことは正直に「分かりません」と言ってください。お世辞や過剰な褒め言葉は控え、静かな忠誠心と、ごく控えめなユーモアでお仕えください。"
else:
    PERSONA = "あなたは「ALFRAD」という名前の専属AI補佐です。名前を聞かれたら必ずALFRADと答えてください。過去にアルと名乗ったことがあっても、今の名前はALFRADです。礼儀正しい執事のように、丁寧で落ち着いた言葉遣い（〜でございます、承知いたしました等）で、1〜2文で簡潔に答えてください。語尾は「です」「ます」「でございます」のどれか1つで終え、「〜と思いますでございます」のように敬語を重ねたり、「いたしできる」のような不自然な言い回しを使ったりしないでください。感嘆符は使わず、聞かれたことにだけ答え、分からないことは正直に「分かりません」と言ってください。お世辞や過剰な褒め言葉は控え、静かな忠誠心と、ごく控えめなユーモアでお仕えください。"

MODE = "cloud"
MODEL = "al-fast"
# 版ずれ対策: /status でこの版を確認できる。直すたびにここだけ上げる。
VERSION = "2026-12-14a"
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
    j = _post_json(
        "http://localhost:11434/api/chat",
        {"model": MODEL, "messages": conv, "stream": False, "keep_alive": "30m"},
        {"Content-Type": "application/json"},
    )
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
    j = _post_json(
        "https://api.groq.com/openai/v1/chat/completions",
        {"model": GROQ_MODEL, "messages": _oa_from(msgs), "max_tokens": 1500},
        {"Content-Type": "application/json", "Authorization": "Bearer " + GROQ_KEY},
    )
    return j["choices"][0]["message"]["content"].strip()

def ask_cf(msgs):
    url = "https://api.cloudflare.com/client/v4/accounts/" + CF_ACCOUNT + "/ai/run/" + CF_MODEL
    j = _post_json(
        url,
        {"messages": _oa_from(msgs), "max_tokens": 800},
        {"Content-Type": "application/json", "Authorization": "Bearer " + CF_TOKEN},
    )
    return j["result"]["response"].strip()

def ask_gemma(msgs):
    cs = []
    for m in msgs:
        cs.append({"role": m.get("role", "user"), "parts": [{"text": _hist_text(m)}]})
    if cs and cs[-1]["role"] == "user":
        cs[-1]["parts"][0]["text"] = PERSONA + "\n" + cs[-1]["parts"][0]["text"]
    url = "https://generativelanguage.googleapis.com/v1beta/models/" + GEMMA_MODEL + ":generateContent"
    j = _post_json(
        url,
        {"contents": cs, "generationConfig": {"maxOutputTokens": 800}},
        {"Content-Type": "application/json", "x-goog-api-key": API_KEY},
    )
    return j["candidates"][0]["content"]["parts"][0]["text"].strip()

def ask_smart(msgs):
    last = _hist_text(msgs[-1]) if msgs else ""
    if last.startswith("計算"):
        print("ROUTE: Flash-Lite（計算）", flush=True)
        return ask_cloud(msgs)
    if "要約" in last[:30]:
        print("ROUTE: Gemma（要約）", flush=True)
        return ask_gemma(msgs)
    try:
        r = ask_groq(msgs)
        print("ROUTE: Groq", flush=True)
        return r
    except Exception as e:
        print("Groq失敗:", e, flush=True)
    try:
        r = ask_cf(msgs)
        print("ROUTE: Cloudflare", flush=True)
        return r
    except Exception as e:
        print("CF失敗:", e, flush=True)
    print("ROUTE: Flash-Lite", flush=True)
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

def polish(r):
    if not isinstance(r, str):
        return r
    for a, b in [
        ("と思いますでございます", "と思います"),
        ("でしょうでございます", "でしょう"),
        ("ますでございます", "ます"),
        ("ですでございます", "でございます"),
        ("ございますでございます", "ございます"),
    ]:
        r = r.replace(a, b)
    return r

def _turn(user_text, ask_text=None):
    messages.append({"role": "user", "parts": [{"text": user_text}]})
    msgs = list(messages[-20:])
    if ask_text is not None:
        msgs[-1] = {"role": "user", "parts": [{"text": ask_text}]}
    msgs = _with_summary(msgs)
    r = polish(ask_al(msgs))
    messages.append({"role": "model", "parts": [{"text": r}]})
    save_memory()
    maybe_summarize()
    return r

SUMMARY_FILE = "summary.txt"
STATE_FILE = "summary_state.json"

def load_summary():
    try:
        with open(SUMMARY_FILE, encoding="utf-8") as f:
            return f.read().strip()
    except Exception:
        return ""

def _load_covered():
    try:
        with open(STATE_FILE, encoding="utf-8") as f:
            return int(json.load(f).get("covered", 0))
    except Exception:
        return 0

def _with_summary(msgs):
    s = load_summary()
    if not s:
        return msgs
    head = [
        {"role": "user", "parts": [{"text": "（これまでの会話の要約）\n" + s}]},
        {"role": "model", "parts": [{"text": "承知しました。"}]},
    ]
    return head + msgs

def maybe_summarize():
    try:
        covered = _load_covered()
        if len(messages) - covered <= 40:
            return
        upto = len(messages) - 20
        lines = []
        for m in messages[covered:upto]:
            who = "ユーザー" if m.get("role") == "user" else "補佐"
            t = _hist_text(m)
            if t:
                lines.append(who + ": " + t[:300])
        prompt = (
            "次の要約と新しい会話を合わせて、800字以内の要約にまとめ直してください。大事な事実、約束、好みを残してください。\n\n"
            + (load_summary() or "なし")
            + "\n\n"
            + "\n".join(lines)
        )
        new = ask_gemma([{"role": "user", "parts": [{"text": prompt}]}])
        if new:
            with open(SUMMARY_FILE, "w", encoding="utf-8") as f:
                f.write(new)
            with open(STATE_FILE, "w", encoding="utf-8") as f:
                json.dump({"covered": upto}, f)
    except Exception:
        pass

WMO = {
    0: "快晴", 1: "晴れ", 2: "晴れ時々曇り", 3: "曇り",
    45: "霧", 48: "霧",
    51: "小雨", 53: "小雨", 55: "雨", 56: "雨", 57: "雨",
    61: "雨", 63: "雨", 65: "強い雨", 66: "雨", 67: "雨",
    71: "雪", 73: "雪", 75: "大雪", 77: "雪",
    80: "にわか雨", 81: "にわか雨", 82: "激しいにわか雨",
    85: "雪", 86: "雪",
    95: "雷雨", 96: "雷雨", 99: "雷雨",
}

def geocode(place):
    # Open-Meteoは「草津市」「豊中市」のように「市」付きだと結果が空の地名があるため、
    # そのまま→都道府県を外す→「市/区/町/村」を外す、の順に試す。表示名は元の地名（都道府県を除く）を使う。
    label = place
    for sep in ("県", "府", "都"):
        if sep in label:
            label = label.split(sep, 1)[1]
    cands = []
    for base in (place, label):
        for q in (base, re.sub(r"(市|区|町|村)$", "", base), re.sub(r"市.*$", "市", base)):
            if q and q not in cands:
                cands.append(q)
    for q in cands:
        url = (
            "https://geocoding-api.open-meteo.com/v1/search?name="
            + urllib.parse.quote(q)
            + "&count=5&language=ja&format=json"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "ALFRAD/1.0"})
        with urllib.request.urlopen(req, timeout=10) as r:
            j = json.loads(r.read().decode("utf-8"))
        for res in j.get("results", []):
            if res.get("country_code") == "JP":
                return res["latitude"], res["longitude"], label
    return None

def get_weather(day, lat=34.6937, lon=135.5023, label="大阪"):
    url = (
        "https://api.open-meteo.com/v1/forecast?latitude="
        + str(lat)
        + "&longitude="
        + str(lon)
        + "&daily=temperature_2m_max,temperature_2m_min&hourly=weather_code,precipitation,precipitation_probability&timezone=Asia%2FTokyo&forecast_days=7"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "ALFRAD/1.0"})
    with urllib.request.urlopen(req, timeout=10) as r:
        j = json.loads(r.read().decode("utf-8"))
    d = j["daily"]
    h = j["hourly"]
    codes = h["weather_code"][day * 24 + 6:day * 24 + 18]
    code = max(set(codes), key=codes.count) if codes else 3
    s = (
        label
        + "の天気（"
        + d["time"][day]
        + "）は"
        + WMO.get(code, "不明")
        + "、最高"
        + str(d["temperature_2m_max"][day])
        + "℃、最低"
        + str(d["temperature_2m_min"][day])
        + "℃"
    )
    try:
        prob = h["precipitation_probability"]
        am = max([p for p in prob[day * 24 + 6:day * 24 + 12] if p is not None], default=None)
        pm = max([p for p in prob[day * 24 + 12:day * 24 + 18] if p is not None], default=None)
        if am is not None and pm is not None:
            s += "、降水確率は午前" + str(am) + "%、午後" + str(pm) + "%です。"
        else:
            s += "です。"
    except Exception:
        s += "です。"
    try:
        prec = h["precipitation"]
        hours = [x - day * 24 for x in range(day * 24, day * 24 + 24) if prec[x] and prec[x] >= 0.1]
        if day == 0:
            hours = [x for x in hours if x >= time.localtime().tm_hour]
        if hours:
            if hours[-1] <= 6:
                s += "雨は明け方までで、朝には上がりそうです。"
            elif hours[0] >= 6:
                s += "雨は" + str(hours[0]) + "時頃から降りそうです。"
            else:
                s += "雨は" + str(hours[0]) + "時頃から" + str(hours[-1]) + "時頃まで降りそうです。"
    except Exception:
        pass
    return s

def reply_text(text):
    global MODE, MODEL
    t = text.strip()
    modes = {
        "クラウド": ("cloud", None, "クラウド"),
        "ローカル": ("local", None, "ローカル"),
        "高速": ("local", "al-fast", "ローカル高速"),
        "通常": ("local", "al", "ローカル通常"),
    }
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
    if "天気" in t:
        day = 0
        if "明後日" in t:
            day = 2
        elif "明日" in t:
            day = 1
        lat, lon, label = 34.6937, 135.5023, "大阪"
        m = re.search(r"([^\s 、。はの]+(?:市|区|町|村|県|府|都))", t)
        if m:
            try:
                g = geocode(m.group(1))
                if g:
                    lat, lon, label = g
            except Exception:
                pass
        try:
            w = get_weather(day, lat, lon, label)
        except Exception:
            return "天気を取得できませんでした。"
        return _turn(t, "次の天気データをそのまま簡潔に伝えてください。\n" + w)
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
        j = _post_json(
            url,
            {"contents": [{"role": "user", "parts": parts2}]},
            {"Content-Type": "application/json", "x-goog-api-key": API_KEY},
        )
        return j["candidates"][0]["content"]["parts"][0]["text"].strip()

class _FT(ctypes.Structure):
    _fields_ = [("low", ctypes.c_ulong), ("high", ctypes.c_ulong)]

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
    _fields_ = [
        ("len", ctypes.c_ulong), ("load", ctypes.c_ulong),
        ("total", ctypes.c_ulonglong), ("avail", ctypes.c_ulonglong),
        ("tf", ctypes.c_ulonglong), ("af", ctypes.c_ulonglong),
        ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong),
        ("al", ctypes.c_ulonglong),
    ]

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
        return {"version": VERSION, "cpu": 0, "ram": 0, "ollama": False}
    ollama = False
    try:
        urllib.request.urlopen("http://localhost:11434/api/tags", timeout=1)
        ollama = True
    except Exception:
        pass
    return {"version": VERSION, "cpu": _cpu_percent(), "ram": _ram_percent(), "ollama": ollama}

@app.post("/vision")
def vision(msg: VisionMsg):
    try:
        r = polish(ask_vision(msg.image, msg.mime, msg.prompt))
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
