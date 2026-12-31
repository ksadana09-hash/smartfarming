import json, random, sqlite3, io, csv, hashlib, secrets
from datetime import datetime
import requests
import numpy as np
import torch
from PIL import Image
from pydantic import BaseModel
from transformers import AutoModelForImageClassification
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from advisory import advise

app = FastAPI()
LABELS = json.load(open("labels.json", encoding="utf-8"))


# ---------- database ----------
def db():
    c = sqlite3.connect("farm.db")
    c.row_factory = sqlite3.Row
    return c

c0 = db()
c0.execute("CREATE TABLE IF NOT EXISTS scans(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, disease TEXT, confidence REAL, severity TEXT, advice TEXT, feedback TEXT)")
c0.execute("CREATE TABLE IF NOT EXISTS users(phone TEXT PRIMARY KEY, name TEXT, salt TEXT, pwhash TEXT)")
c0.execute("CREATE TABLE IF NOT EXISTS sessions(token TEXT PRIMARY KEY, phone TEXT)")
c0.commit()
c0.close()


# ---------- AI model ----------
MODEL_ID = "linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification"
model = AutoModelForImageClassification.from_pretrained(MODEL_ID)
model.eval()

def predict(image_bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    w, h = img.size
    s = 256 / min(w, h)
    img = img.resize((max(224, round(w * s)), max(224, round(h * s))))
    w, h = img.size
    l, t = (w - 224) // 2, (h - 224) // 2
    img = img.crop((l, t, l + 224, t + 224))
    x = (np.asarray(img, dtype=np.float32) / 255.0 - 0.5) / 0.5
    x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(pixel_values=x).logits, dim=-1)[0]
    i = int(probs.argmax())
    return model.config.id2label[i], round(float(probs[i]), 2)

def treatment_for(d):
    if d in LABELS:
        return LABELS[d]["treatment"]
    if d.lower().endswith("healthy"):
        return "No treatment needed. Keep monitoring."
    return "Remove affected leaves, avoid overhead watering, and ask your agri-officer for the right fungicide or pesticide."


# ---------- sensors and weather ----------
def fake_sensors():
    return {"moisture": random.randint(20, 80),
            "temp": random.randint(24, 38),
            "humidity": random.randint(40, 90),
            "ph": round(random.uniform(5.8, 7.8), 1),
            "nitrogen": random.randint(40, 140)}

def get_weather():
    try:
        r = requests.get("https://api.open-meteo.com/v1/forecast", params={
            "latitude": 13.08, "longitude": 80.27,
            "current": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m",
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
            "timezone": "auto", "forecast_days": 4}, timeout=4).json()
        cur, dly = r["current"], r["daily"]
        days = [{"date": dly["time"][i], "max": dly["temperature_2m_max"][i],
                 "min": dly["temperature_2m_min"][i],
                 "rain": dly["precipitation_sum"][i] or 0} for i in range(len(dly["time"]))]
        return {"temp": cur["temperature_2m"], "humidity": cur["relative_humidity_2m"],
                "rain": cur["precipitation"], "wind": cur["wind_speed_10m"],
                "days": days, "live": True}
    except Exception:
        return {"temp": 31, "humidity": 70, "rain": 0, "wind": 10, "live": False,
                "days": [{"date": "Today", "max": 33, "min": 25, "rain": 0},
                         {"date": "Day 2", "max": 34, "min": 26, "rain": 2},
                         {"date": "Day 3", "max": 32, "min": 25, "rain": 8},
                         {"date": "Day 4", "max": 31, "min": 24, "rain": 1}]}


# ---------- pages ----------
@app.get("/")
def index():
    return FileResponse("static/index.html")

@app.get("/login")
def login_page():
    return FileResponse("static/login.html")

@app.get("/dashboard")
def dashboard():
    return FileResponse("static/dashboard.html")


# ---------- farmer app APIs ----------
@app.get("/sensors")
def sensors():
    return fake_sensors()

@app.get("/home")
def home_data():
    w, s = get_weather(), fake_sensors()
    c = db()
    last = c.execute("SELECT * FROM scans ORDER BY id DESC LIMIT 1").fetchone()
    total = c.execute("SELECT COUNT(*) n FROM scans").fetchone()["n"]
    healthy = c.execute("SELECT COUNT(*) n FROM scans WHERE disease LIKE '%healthy'").fetchone()["n"]
    c.close()

    score = 85
    if last:
        if last["disease"].lower().endswith("healthy"):
            score = 92
        else:
            score = {"Low": 75, "Medium": 60, "High": 45}.get(last["severity"], 60)
    if s["moisture"] < 30:
        score -= 10

    rain_soon = any((d["rain"] or 0) > 5 for d in w["days"][:3])
    risk = 0
    if w["humidity"] > 80:
        risk += 40
    elif w["humidity"] > 65:
        risk += 20
    if w["rain"] > 0 or rain_soon:
        risk += 25
    if 24 <= w["temp"] <= 32:
        risk += 15
    if last and not last["disease"].lower().endswith("healthy"):
        risk += 20
    risk = min(100, risk)
    risk_label = "High" if risk >= 60 else "Medium" if risk >= 35 else "Low"

    if w["humidity"] > 80 or w["rain"] > 0:
        alert = "High humidity or rain: fungal disease risk is high. Check leaves today."
    elif s["moisture"] < 30:
        alert = "Soil is dry. Irrigate soon."
    else:
        alert = "No major risk today."

    if rain_soon:
        irrigation = "Skip, rain is expected"
    elif s["moisture"] < 35:
        irrigation = "Today evening"
    elif s["moisture"] < 55:
        irrigation = "Tomorrow morning"
    else:
        irrigation = "In 2 to 3 days"

    tips = []
    if w["humidity"] > 75:
        tips.append("High humidity: inspect leaves for spots and avoid overhead watering.")
    if rain_soon:
        tips.append("Rain expected soon: delay spraying pesticide or fertilizer.")
    if s["moisture"] < 35:
        tips.append("Soil is dry: water in the early morning or evening.")
    if s["nitrogen"] < 60:
        tips.append("Nitrogen looks low: consider a balanced fertilizer.")
    if w["temp"] > 35:
        tips.append("Very hot: mulch around plants to hold moisture.")
    if not tips:
        tips.append("Conditions look good. Keep scanning leaves every few days.")

    return {"score": score, "alert": alert, "weather": w, "risk": risk,
            "risk_label": risk_label, "irrigation": irrigation, "tips": tips,
            "stats": {"total": total, "healthy": healthy}}

@app.post("/scan")
async def scan(file: UploadFile = File(...)):
    disease, conf = predict(await file.read())
    s = fake_sensors()
    adv = advise(disease, s["moisture"])
    sev = "None" if disease.lower().endswith("healthy") else random.choice(["Low", "Medium", "High"])
    c = db()
    cur = c.execute("INSERT INTO scans(ts,disease,confidence,severity,advice) VALUES(?,?,?,?,?)",
                    (datetime.now().strftime("%d-%m-%Y %H:%M"), disease, conf, sev, adv["advice"]))
    c.commit()
    sid = cur.lastrowid
    c.close()
    return {"id": sid, "disease": disease, "confidence": conf, "severity": sev,
            "treatment": treatment_for(disease), "sensors": s, **adv}

@app.get("/history")
def history():
    c = db()
    rows = c.execute("SELECT * FROM scans ORDER BY id DESC LIMIT 20").fetchall()
    c.close()
    return [dict(r) for r in rows]

@app.post("/feedback/{sid}/{val}")
def feedback(sid: int, val: str):
    c = db()
    c.execute("UPDATE scans SET feedback=? WHERE id=?", (val, sid))
    c.commit()
    c.close()
    return {"ok": True}


# ---------- officer dashboard APIs ----------
@app.get("/dashboard/data")
def dash_data():
    farms = [("Farm A - Thiruvallur", "High"), ("Farm B - Kanchipuram", "Medium"),
             ("Farm C - Vellore", "Low"), ("Farm D - Villupuram", "High"),
             ("Farm E - Cuddalore", "Low")]
    c = db()
    rows = c.execute("SELECT disease, COUNT(*) n FROM scans GROUP BY disease").fetchall()
    c.close()
    return {"farms": [{"name": n, "risk": r} for n, r in farms],
            "counts": {r["disease"].replace("_", " "): r["n"] for r in rows}}

@app.get("/export.csv")
def export():
    c = db()
    rows = c.execute("SELECT * FROM scans ORDER BY id DESC").fetchall()
    c.close()
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["id", "time", "disease", "confidence", "severity", "advice", "feedback"])
    for r in rows:
        w.writerow(list(r))
    return Response(out.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": "attachment; filename=scans.csv"})


# ---------- farmer login ----------
class Auth(BaseModel):
    phone: str
    pin: str
    name: str = ""

def hp(pin, salt):
    return hashlib.sha256((salt + pin).encode()).hexdigest()

def make_session(phone, name):
    token = secrets.token_hex(16)
    c = db()
    c.execute("INSERT INTO sessions VALUES(?,?)", (token, phone))
    c.commit()
    c.close()
    return {"ok": True, "token": token, "name": name or phone}

@app.post("/api/register")
def register(a: Auth):
    if not (a.phone.isdigit() and len(a.phone) == 10) or not (a.pin.isdigit() and len(a.pin) == 4):
        return {"ok": False, "msg": "Enter a 10-digit phone number and a 4-digit PIN"}
    c = db()
    if c.execute("SELECT 1 FROM users WHERE phone=?", (a.phone,)).fetchone():
        c.close()
        return {"ok": False, "msg": "This number is already registered. Please log in."}
    salt = secrets.token_hex(8)
    c.execute("INSERT INTO users VALUES(?,?,?,?)", (a.phone, a.name, salt, hp(a.pin, salt)))
    c.commit()
    c.close()
    return make_session(a.phone, a.name)

@app.post("/api/login")
def login(a: Auth):
    c = db()
    u = c.execute("SELECT * FROM users WHERE phone=?", (a.phone,)).fetchone()
    c.close()
    if not u or hp(a.pin, u["salt"]) != u["pwhash"]:
        return {"ok": False, "msg": "Wrong phone number or PIN"}
    return make_session(a.phone, u["name"])


# ---------- static files (keep this last) ----------
app.mount("/static", StaticFiles(directory="static"), name="static")