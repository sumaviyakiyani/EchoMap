import asyncio, os, random, math, contextlib, json, logging, re, time, threading, urllib.error, urllib.request, urllib.parse, joblib, numpy as np
from datetime import datetime, timedelta
from typing import Literal, Optional
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sklearn.cluster import DBSCAN
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import make_pipeline
from sqlalchemy import text as sql, inspect, create_engine, Column, Integer, String, Float, DateTime, Boolean
from sqlalchemy.orm import declarative_base, sessionmaker

load_dotenv()
GEOAPIFY_API_KEY = os.getenv("GEOAPIFY_API_KEY")
CITY, COUNTRY = os.getenv("CITY_NAME", "Rawalpindi"), os.getenv("CITY_COUNTRY", "Pakistan")
LAT, LON = float(os.getenv("CITY_LAT", 33.60)), float(os.getenv("CITY_LON", 73.05))
VERCEL = os.getenv("VERCEL") == "1"
DATABASE_URL = os.getenv("DATABASE_URL") or ("sqlite:////tmp/echomap.db" if VERCEL else "sqlite:///echomap.db")
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
DB, Base = sessionmaker(engine), declarative_base()

class Report(Base):
    __tablename__ = "reports"
    id = Column(Integer, primary_key=True); text = Column(String); category = Column(String, index=True)
    severity = Column(String); reason = Column(String); lat = Column(Float); lon = Column(Float)
    status = Column(String, default="new"); source = Column(String); demo = Column(Boolean, default=False)
    city = Column(String); country = Column(String); confidence = Column(Float)
    duplicate_of = Column(Integer); created = Column(DateTime, default=datetime.utcnow, index=True)

class Reading(Base):
    __tablename__ = "readings"
    id = Column(Integer, primary_key=True); sensor = Column(String, index=True); value = Column(Float)
    ts = Column(DateTime, index=True); score = Column(Float); anomaly = Column(Boolean)

SEED = {
 "Road damage": ["pothole in the road", "broken road surface", "large crack in the street pavement", "road is damaged"],
 "Streetlight": ["streetlight is broken", "street lamp not working", "dark street lights off", "light pole bulb fused"],
 "Waste": ["garbage pile on corner", "trash not collected", "overflowing waste bin", "rubbish dumped and smells"],
 "Water leakage": ["water pipe leaking", "burst pipe wasting water", "clean water leak from main line", "leaking water supply"],
 "Drainage": ["blocked drain", "sewage overflowing", "gutter clogged and flooding", "manhole sewer water on street"],
 "Noise": ["loud noise at night", "construction noise too loud", "loud music disturbing", "noisy generator"],
 "Air quality": ["smoke in the air", "bad smell of burning", "dust pollution", "air is hazy and hard to breathe"],
 "Traffic": ["traffic jam", "signal not working causing congestion", "illegal parking blocks traffic", "vehicles stuck at junction"],
 "Other": ["stray dogs in park", "broken bench", "tree fallen", "graffiti on wall"]}
model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(C=10))
model.fit([t for v in SEED.values() for t in v], [k for k, v in SEED.items() for _ in v])

def classify(text):
    p = model.predict_proba([text])[0]
    return (model.classes_[p.argmax()] if p.max() > .2 else "Other"), float(p.max())

def meters(a, b, c, d):
    return 111320 * math.hypot(a - c, (b - d) * math.cos(math.radians(a)))

def assess(db, text, cat, lat, lon, demo=False):
    near = [r for r in db.query(Report).filter(Report.category == cat, Report.demo == demo, Report.status != "resolved",
            Report.created > datetime.utcnow() - timedelta(days=30)) if meters(lat, lon, r.lat, r.lon) < 300]
    dup = None
    if near:
        m = TfidfVectorizer().fit_transform([text] + [r.text for r in near])
        s = cosine_similarity(m[0], m[1:])[0]
        if s.max() > .3: dup = near[int(s.argmax())].id
    urgent = any(w in text.lower() for w in ["danger", "accident", "injur", "burst", "flood", "fire"])
    base = 2 if cat in ("Water leakage", "Drainage", "Road damage") else 1
    score = base + 2 * urgent + (len(near) >= 2)
    level = ["low", "low", "medium", "high", "critical", "critical"][min(score, 5)]
    why = f"category weight {base}, urgent words {'+2' if urgent else 'none'}, {len(near)} open similar-category reports within 300 m"
    return level, why, dup

# Simulated sensors: id -> (kind, unit, normal mean, spread, dlat, dlon)
SENSORS = {"AQ-01": ("Air quality", "AQI", 80, 10, .008, .006), "NS-01": ("Noise", "dB", 58, 5, -.006, .009),
           "WL-01": ("Water leakage", "L/min", 2, .5, .004, -.008), "WB-01": ("Waste bin", "% full", 50, 12, -.009, -.005),
           "TP-01": ("Temperature", "°C", 18, 2, .001, .002), "WT-01": ("Water level", "cm", 120, 8, .006, -.002)}
MODELS = os.getenv("MODEL_PATH") or os.path.join(os.path.dirname(__file__), "iforest.joblib")

def train():
    rng = np.random.default_rng(42)
    return {k: IsolationForest(contamination=.01, random_state=42).fit(rng.normal(v[2], v[3], (1000, 1))) for k, v in SENSORS.items()}

forests = train()

def reading(sensor, value, ts=None):
    x = [[value]]
    return Reading(sensor=sensor, value=round(value, 2), ts=ts or datetime.utcnow(),
                   score=float(forests[sensor].decision_function(x)[0]), anomaly=bool(forests[sensor].predict(x)[0] == -1))

def sensor_explanation(sensor, kind, unit, history, mode, target=None, historical=False):
    latest = target or history[-1]
    if latest.anomaly is None:
        return "Isolation Forest has not evaluated this reading because fewer than 50 prior device readings are available."
    state = "flagged" if latest.anomaly else "classified"
    timing = "A prior" if historical else "The latest"
    if mode == "demo":
        _, _, mean, spread, *_ = SENSORS[sensor]
        outcome = "outside" if latest.anomaly else "within"
        return (f"Isolation Forest {state} {timing.lower()} {kind.lower()} value {latest.value} {unit} as "
                f"{'unusual' if latest.anomaly else 'normal'} because it is {outcome} the learned normal range "
                f"(mean {mean:g}, spread {spread:g}); decision score {latest.score:.3f}.")
    return (f"Isolation Forest {state} {timing.lower()} {kind.lower()} value {latest.value} {unit} as "
            f"{'unusual' if latest.anomaly else 'normal'} after comparing it with prior device readings; "
            f"decision score {latest.score:.3f}.")

def tick(db, ts=None, spike=None):
    for k, (_, _, mu, sd, *_) in SENSORS.items():
        db.add(reading(k, random.gauss(mu, sd) + (6 * sd if k == spike else 0), ts))
    db.commit()

class NewReport(BaseModel):
    text: str = Field(min_length=5, max_length=1000)
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    source: Literal["text", "voice"] = "text"
    category: Optional[Literal[
        "Road damage", "Streetlight", "Waste", "Water leakage", "Drainage",
        "Noise", "Air quality", "Traffic", "Other"
    ]] = None
    website: str = ""  # honeypot: people never see it

logger = logging.getLogger("echomap")
logger.setLevel(logging.INFO)
if not logger.handlers:
    logger.addHandler(logging.StreamHandler())
logger.propagate = False
_lock, _cache, _cache_timestamps, _last, hits = threading.Lock(), {}, {}, [0.0], {}
def nominatim(path, **params):
    """Cached, max 1 request/s, identified: per the public Nominatim usage policy."""
    url = f"https://nominatim.openstreetmap.org/{path}?" + urllib.parse.urlencode(params | {"format": "jsonv2", "accept-language": "en"})
    with _lock:
        now = time.time()
        cached = url in _cache
        ttl = 60 if cached and _cache[url] == [] else 86400
        if cached and now - _cache_timestamps[url] <= ttl:
            logger.info("Nominatim %s cache hit response=%s", path, _cache[url])
            return _cache[url]

        if cached:
            del _cache[url]
            del _cache_timestamps[url]
        if url not in _cache:
            time.sleep(max(0, 1.1 - (time.time() - _last[0]))); _last[0] = time.time()
            logger.info("Nominatim request URL=%s", url)
            req = urllib.request.Request(url, headers={"User-Agent": "EchoMapAI/1.0 " + os.getenv("CONTACT", "(hackathon demo)")})
            try:
                with urllib.request.urlopen(req, timeout=8) as r:
                    data = json.load(r)
                    logger.info("Nominatim %s HTTP %s response=%s", path, getattr(r, "status", None), data)
            except urllib.error.HTTPError as exc:
                logger.error("Nominatim %s HTTP %s response=%s", path, exc.code, exc.read().decode("utf-8", "replace"))
                raise
            if path == "search" and not isinstance(data, list): raise ValueError("Nominatim search response must be a list")
            if path == "reverse" and not isinstance(data, dict): raise ValueError("Nominatim reverse response must be an object")
            if len(_cache) > 500:
                _cache.clear()
                _cache_timestamps.clear()
            _cache[url] = data
            _cache_timestamps[url] = time.time()
        return _cache[url]

def geoapify(text):
    """Call the Geoapify forward-geocoding API without exposing the API key."""
    key = GEOAPIFY_API_KEY
    if not key:
        raise ValueError("GEOAPIFY_API_KEY is not configured")
    params = {"text": text, "limit": 5, "format": "json", "apiKey": key}
    if text.casefold().endswith("pakistan"):
        params["filter"] = "countrycode:pk"
    url = "https://api.geoapify.com/v1/geocode/search?" + urllib.parse.urlencode(params)
    redacted = url.replace(key, "REDACTED").replace(urllib.parse.quote_plus(key), "REDACTED")
    logger.info("Geoapify request URL=%s", redacted)
    req = urllib.request.Request(url)
    try:
        with urllib.request.urlopen(req, timeout=8) as r:
            data = json.load(r)
            logger.info("Geoapify HTTP %s", getattr(r, "status", None))
    except urllib.error.HTTPError as exc:
        logger.error("Geoapify HTTP %s", exc.code)
        raise
    if not isinstance(data, dict) or not isinstance(data.get("results"), list):
        raise ValueError("Geoapify response must contain a results list")
    return data["results"]

def geoapify_reverse(lat, lon):
    """Reverse-geocode coordinates with Geoapify without exposing the API key."""
    key = GEOAPIFY_API_KEY
    if not key:
        raise ValueError("GEOAPIFY_API_KEY is not configured")
    params = {"lat": lat, "lon": lon, "format": "json", "apiKey": key}
    url = "https://api.geoapify.com/v1/geocode/reverse?" + urllib.parse.urlencode(params)
    redacted = url.replace(key, "REDACTED").replace(urllib.parse.quote_plus(key), "REDACTED")
    logger.info("Geoapify reverse request URL=%s", redacted)
    req = urllib.request.Request(url)
    try:
        with urllib.request.urlopen(req, timeout=8) as r:
            data = json.load(r)
            logger.info("Geoapify reverse HTTP %s", getattr(r, "status", None))
    except urllib.error.HTTPError as exc:
        logger.error("Geoapify reverse HTTP %s", exc.code)
        raise
    if not isinstance(data, dict) or not isinstance(data.get("results"), list):
        raise ValueError("Geoapify reverse response must contain a results list")
    return data["results"]

def locate(lat, lon):
    try:
        a = nominatim("reverse", lat=round(lat, 4), lon=round(lon, 4), zoom=10).get("address", {})
        return next((a[k] for k in ("city", "town", "village", "municipality", "county", "state") if k in a), "Unknown"), a.get("country", "Unknown")
    except Exception:
        return "Unknown", "Unknown"

def limit(request, kind, n):
    key, now = (request.client.host, kind), time.time()
    recent = [t for t in hits.get(key, []) if now - t < 60]
    if len(recent) >= n: raise HTTPException(429, "Too many requests. Wait a minute and try again.")
    hits[key] = recent + [now]

def migrate():
    Base.metadata.create_all(engine)
    have = {c["name"] for c in inspect(engine).get_columns("reports")}
    with engine.begin() as con:
        for name, kind in (("city", "VARCHAR"), ("country", "VARCHAR"), ("confidence", "FLOAT")):
            if name not in have: con.execute(sql(f"ALTER TABLE reports ADD COLUMN {name} {kind}"))
        con.execute(sql("UPDATE reports SET city=:c, country=:n WHERE demo=1 AND city IS NULL"), {"c": CITY, "n": COUNTRY})

def add(db, n, created=None, demo=False, status="new", place=None):
    guess, conf = classify(n.text)
    cat = n.category or guess
    city, country = place or ((CITY, COUNTRY) if demo else locate(n.lat, n.lon))
    level, why, dup = assess(db, n.text, cat, n.lat, n.lon, demo)
    r = Report(city=city, country=country, confidence=None if n.category else round(conf, 2), text=n.text, category=cat, severity=level, reason=why, duplicate_of=dup, lat=n.lat, lon=n.lon,
               source=n.source, demo=demo, status=status, created=created or datetime.utcnow())
    db.add(r); db.commit(); db.refresh(r)
    return r

UPLOADS = os.getenv("UPLOAD_DIR") or ("/tmp/uploads" if VERCEL else "uploads")
EXT = {b"\xff\xd8\xff": "jpg", b"\x89PNG": "png"}
def image_path(rid):
    return next((f for e in EXT.values() if os.path.exists(f := f"{UPLOADS}/{rid}.{e}")), None)

def seed():
    random.seed(7); now = datetime.utcnow()
    spots = [(.005, .004), (-.007, .006), (.002, -.010)]
    with DB() as db:
        if db.query(Report).filter(Report.demo == True).first(): return
        for i in range(30):
            cat = list(SEED)[[3, 2, 0][i % 3] if i < 18 else i % 9]
            a, b = spots[i % 3] if i < 18 else (random.uniform(-.02, .02), random.uniform(-.02, .02))
            add(db, NewReport(text=random.choice(SEED[cat]), category=cat, lat=LAT + a + random.gauss(0, .0007),
                lon=LON + b + random.gauss(0, .0007)), now - timedelta(days=random.uniform(0, 28)), True,
                random.choice(["new", "new", "review", "resolved"]))
        for h in range(48, 0, -1):
            tick(db, now - timedelta(hours=h), "WL-01" if h in (20, 3) else None)

async def loop():
    while True:
        await asyncio.sleep(15)
        with DB() as db:
            if db.query(Report).filter(Report.demo == True).first(): tick(db)

@contextlib.asynccontextmanager
async def life(app):
    migrate()
    task = asyncio.create_task(loop()); yield; task.cancel()

app = FastAPI(title="EchoMap AI", lifespan=life)
row = lambda r: {c.name: (v.isoformat() + "Z" if isinstance(v := getattr(r, c.name), datetime) else v) for c in r.__table__.columns}

@app.get("/")
def home(): return FileResponse(os.path.join(os.path.dirname(__file__), "index.html"))
@app.get("/api/health")
def health(): return {"ok": True, "center": [LAT, LON]}

@app.get("/api/dashboard")
def dashboard(days: int = 30, category: str = "", severity: str = "", status: str = "", q: str = "", start: str = "", end: str = "",
              lat: Optional[float] = None, lon: Optional[float] = None, km: float = 25, mode: Literal["live", "demo"] = "live"):
    with DB() as db:
        query = db.query(Report).filter(Report.demo == (mode == "demo"))
        total_in_mode = query.count()
        try:
            if start: query = query.filter(Report.created >= datetime.fromisoformat(start))
            if end: query = query.filter(Report.created < datetime.fromisoformat(end) + timedelta(days=1))
        except ValueError: raise HTTPException(422, "Dates must be YYYY-MM-DD")
        if days and not (start or end): query = query.filter(Report.created > datetime.utcnow() - timedelta(days=days))
        for col, val in ((Report.category, category), (Report.severity, severity), (Report.status, status)):
            if val: query = query.filter(col == val)
        if q: query = query.filter(Report.text.contains(q, autoescape=True))
        reports = [row(r) | {"image": bool(image_path(r.id))} for r in query.order_by(Report.created.desc())
                   if lat is None or lon is None or meters(lat, lon, r.lat, r.lon) <= km * 1000]
        sensors = []
        near = lat is None or lon is None or meters(lat, lon, LAT, LON) <= km * 1000
        for k, (kind, unit, _, _, a, b) in (SENSORS.items() if near and mode == "demo" else []):
            rq = db.query(Reading).filter(Reading.sensor == k)
            if start: rq = rq.filter(Reading.ts >= datetime.fromisoformat(start))
            if end: rq = rq.filter(Reading.ts < datetime.fromisoformat(end) + timedelta(days=1))
            if days and not (start or end): rq = rq.filter(Reading.ts > datetime.utcnow() - timedelta(days=days))
            h = rq.order_by(Reading.ts.desc()).limit(60).all()
            latest_anomaly = next((x for x in h if x.anomaly), None)
            if h: sensors.append({"id": k, "kind": kind, "unit": unit, "lat": LAT + a, "lon": LON + b,
                            "history": [row(x) for x in h[::-1]], "model": "Isolation Forest",
                            "source": "simulated", "model_prediction": h[0].anomaly,
                            "explanation": sensor_explanation(k, kind, unit, h[::-1], "demo"),
                            "anomaly_explanation": sensor_explanation(k, kind, unit, h[::-1], "demo",
                                                                      latest_anomaly, historical=True)
                            if latest_anomaly else None})
        if mode == "live": sensors = live_sensors(db, days, start, end, lat, lon, km)
    hot = []
    if reports:
        labels = DBSCAN(eps=300 / 6371000, min_samples=3, metric="haversine").fit(
            np.radians([[r["lat"], r["lon"]] for r in reports])).labels_
        for l in set(labels) - {-1}:
            g = [r for r, x in zip(reports, labels) if x == l]
            cats = [r["category"] for r in g]
            priority = max((r["severity"] for r in g), key=["low", "medium", "high", "critical"].index)
            hot.append({"lat": float(np.mean([r["lat"] for r in g])), "lon": float(np.mean([r["lon"] for r in g])),
                        "count": len(g), "dominant": max(set(cats), key=cats.count), "ids": [r["id"] for r in g],
                        "priority": priority, "model": "DBSCAN",
                        "insight": f"DBSCAN found {len(g)} nearby reports within a 300 m cluster, mostly "
                                   f"{max(set(cats), key=cats.count)}; cluster priority is {priority}."})
    priority = sorted((r for r in reports if r["status"] != "resolved" and r["severity"] in ("high", "critical")),
                      key=lambda r: ["low", "medium", "high", "critical"].index(r["severity"]), reverse=True)[:5]
    insights = {
        "sensor_anomalies": [{"sensor": s["kind"], "model": s["model"], "source": s["source"],
                              "explanation": s["anomaly_explanation"]} for s in sensors
                             if s["anomaly_explanation"]],
        "hotspots": [{"model": h["model"], "insight": h["insight"], "report_ids": h["ids"]} for h in hot],
        "priority": [{"model": "Priority rules", "report_id": r["id"], "severity": r["severity"],
                      "reason": r["reason"]} for r in priority]
    }
    return {"reports": reports, "hotspots": hot, "sensors": sensors, "categories": list(SEED),
            "total_in_mode": total_in_mode, "insights": insights}

@app.post("/api/reports", status_code=201)
def create(n: NewReport, request: Request):
    if n.website: raise HTTPException(400, "Report rejected")
    limit(request, "report", 5)
    with DB() as db: return row(add(db, n))

@app.patch("/api/reports/{rid}")
def update(rid: int, status: Literal["new", "review", "resolved"], request: Request):
    token = os.getenv("ADMIN_TOKEN")
    if token and request.headers.get("x-admin-token") != token: raise HTTPException(403, "Moderator token required")
    with DB() as db:
        r = db.get(Report, rid)
        if not r: raise HTTPException(404, "Report not found")
        r.status = status; db.commit(); return row(r)

@app.put("/api/reports/{rid}/image")
async def upload(rid: int, request: Request):
    with DB() as db:
        if not db.get(Report, rid): raise HTTPException(404, "Report not found")
    limit(request, "image", 5)
    if image_path(rid): raise HTTPException(409, "This report already has a photo")
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > 5_000_000: raise HTTPException(413, "Image must be under 5 MB")
    ext = next((e for m, e in EXT.items() if data.startswith(m)), None)
    if not ext: raise HTTPException(415, "Only JPEG or PNG images")
    os.makedirs(UPLOADS, exist_ok=True)
    with open(f"{UPLOADS}/{rid}.{ext}", "wb") as f: f.write(data)
    return {"ok": True}

@app.get("/api/reports/{rid}/image")
def image(rid: int):
    if not (f := image_path(rid)): raise HTTPException(404, "No image")
    return FileResponse(f)

@app.get("/api/geocode")
def geocode(request: Request, q: str):
    if not 2 <= len(q.strip()) <= 100: raise HTTPException(422, "Enter a city name")
    limit(request, "geocode", 20)
    try: found = nominatim("search", q=q.strip(), limit=5, featureType="settlement")
    except Exception: raise HTTPException(502, "City search is unavailable. Try again shortly.")
    return [{"name": f["display_name"], "lat": float(f["lat"]), "lon": float(f["lon"])} for f in found]

class LiveReading(Base):
    """Readings sent by real devices; never mixed with the simulator."""
    __tablename__ = "live_readings"
    id = Column(Integer, primary_key=True); sensor = Column(String, index=True); kind = Column(String); unit = Column(String)
    lat = Column(Float); lon = Column(Float); value = Column(Float); ts = Column(DateTime, index=True)
    score = Column(Float); anomaly = Column(Boolean)

class Ingest(BaseModel):
    sensor: str = Field(min_length=1, max_length=40)
    kind: str = Field(min_length=1, max_length=40)
    unit: str = Field(max_length=15)
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    value: float = Field(allow_inf_nan=False)

@app.post("/api/sensors/readings", status_code=201)
def ingest(n: Ingest, request: Request):
    """HTTP entry point for hardware; an MQTT bridge can post here."""
    token = os.getenv("SENSOR_TOKEN")
    if not token or request.headers.get("x-sensor-token") != token: raise HTTPException(403, "Sensor token required")
    with DB() as db:
        past = [v for (v,) in db.query(LiveReading.value).filter(LiveReading.sensor == n.sensor).order_by(LiveReading.ts.desc()).limit(500)]
        r = LiveReading(**n.model_dump(), ts=datetime.utcnow())
        if len(past) >= 50:
            f = IsolationForest(contamination=.01, random_state=42).fit(np.array(past).reshape(-1, 1))
            r.score, r.anomaly = float(f.decision_function([[n.value]])[0]), bool(f.predict([[n.value]])[0] == -1)
        db.add(r); db.commit()
        return {"anomaly": r.anomaly, "history_used": len(past)}

def live_sensors(db, days, start, end, lat, lon, km):
    q = db.query(LiveReading)
    if start: q = q.filter(LiveReading.ts >= datetime.fromisoformat(start))
    if end: q = q.filter(LiveReading.ts < datetime.fromisoformat(end) + timedelta(days=1))
    if days and not (start or end): q = q.filter(LiveReading.ts > datetime.utcnow() - timedelta(days=days))
    out = []
    for (k,) in q.with_entities(LiveReading.sensor).distinct():
        h = q.filter(LiveReading.sensor == k).order_by(LiveReading.ts.desc()).limit(60).all()[::-1]
        x = h[-1]
        if lat is None or lon is None or meters(lat, lon, x.lat, x.lon) <= km * 1000:
            history = [row(r) for r in h]
            latest_anomaly = next((r for r in h if r.anomaly), None)
            out.append({"id": k, "kind": x.kind, "unit": x.unit, "lat": x.lat, "lon": x.lon, "history": history,
                        "model": "Isolation Forest", "source": "device", "model_prediction": x.anomaly,
                        "explanation": sensor_explanation(k, x.kind, x.unit, h, "live"),
                        "anomaly_explanation": sensor_explanation(k, x.kind, x.unit, h, "live",
                                                                  latest_anomaly, historical=True)
                        if latest_anomaly else None})
    return out

@app.post("/api/demo/load")
def load_demo(request: Request):
    limit(request, "demo", 5)
    seed()
    return {"center": [LAT, LON]}

@app.get("/api/geocode/address")
def geocode_address(request: Request, q: str):
    q = " ".join(q.split())
    if not 3 <= len(q) <= 200: raise HTTPException(422, "Enter a street, area or city")
    limit(request, "geocode", 20)
    parts = [p.strip() for p in q.split(",") if p.strip()]
    normalize = lambda s: " ".join(re.sub(r"[^\w]+", " ", s.casefold()).split())
    query_name = normalize(parts[0]) if parts else ""
    location_parts = [normalize(p) for p in parts[1:] if normalize(p) and normalize(p) != "pakistan"]
    def rank(found, provider):
        output = []
        for f in found:
            address = f.get("address", {}) if provider == "nominatim" else {k: v for k, v in f.items()
                        if k in ("name", "street", "housenumber", "suburb", "district", "city", "county",
                                 "state", "postcode", "country", "country_code", "formatted", "address_line1", "address_line2")}
            result_name = normalize(f.get("name", ""))
            display = f.get("display_name", f.get("formatted", ""))
            result_text = normalize(" ".join([display, *[str(v) for v in address.values()]]))
            country_ok = normalize(address.get("country", "")) == "pakistan" or normalize(address.get("country_code", "")) == "pk"
            location_ok = all(p in result_text for p in location_parts)
            exact = result_name == query_name
            relevant = query_name in result_name or result_name in query_name or query_name in result_text
            match = "exact" if exact and country_ok and location_ok else "relevant" if relevant and country_ok and location_ok else "none"
            rank_data = f.get("rank", {}) if provider == "geoapify" else {}
            confidence = rank_data.get("confidence", 0) if isinstance(rank_data, dict) else 0
            output.append({"name": display, "matched_name": f.get("name", display),
                           "lat": float(f["lat"]), "lon": float(f["lon"]), "type": f.get("result_type", f.get("addresstype", "place")),
                           "importance": rank_data.get("importance", f.get("importance")), "address": address,
                           "match": match, "confidence": confidence, "provider": provider})
        match_order = {"exact": 0, "relevant": 1, "none": 2}
        return sorted(output, key=lambda x: (match_order[x["match"]], -x["confidence"], -(x["importance"] or 0)))
    found, geoapify_succeeded = [], False
    if GEOAPIFY_API_KEY:
        try:
            found = rank(geoapify(q), "geoapify")
            geoapify_succeeded = True
        except (OSError, ValueError, urllib.error.HTTPError) as exc:
            logger.warning("Geoapify unavailable; using Nominatim fallback: %s", type(exc).__name__)
    if geoapify_succeeded and found:
        return found

    if not geoapify_succeeded or not found:
        params = {"q": q, "limit": 5, "addressdetails": 1}
        if parts and parts[-1].casefold() == "pakistan":
            params["countrycodes"] = "pk"
        try:
            found = rank(nominatim("search", **params), "nominatim")
        except (OSError, ValueError, urllib.error.HTTPError) as exc:
            if geoapify_succeeded:
                return []
            logger.error("Address geocoding failed for %r: %s", q, type(exc).__name__)
            raise HTTPException(502, "Address search is unavailable. Try again, or click the map instead.")
    return found

@app.get("/api/geocode/reverse")
def geocode_reverse(request: Request, lat: float, lon: float):
    if not -90 <= lat <= 90 or not -180 <= lon <= 180:
        raise HTTPException(422, "Invalid coordinates")
    limit(request, "reverse-geocode", 20)
    if GEOAPIFY_API_KEY:
        try:
            results = geoapify_reverse(lat, lon)
            if results:
                r = results[0]
                return {"name": r.get("formatted", r.get("address_line1", "Current location")),
                        "lat": float(r["lat"]), "lon": float(r["lon"]),
                        "address": {k: v for k, v in r.items()
                                    if k in ("name", "street", "housenumber", "suburb", "district", "city",
                                             "county", "state", "postcode", "country", "country_code",
                                             "formatted", "address_line1", "address_line2")},
                        "provider": "geoapify"}
        except (OSError, ValueError, urllib.error.HTTPError) as exc:
            logger.warning("Geoapify reverse unavailable; using Nominatim fallback: %s", type(exc).__name__)
    try:
        r = nominatim("reverse", lat=round(lat, 4), lon=round(lon, 4), zoom=10)
        return {"name": r.get("display_name", "Current location"), "lat": float(r["lat"]), "lon": float(r["lon"]),
                "address": r.get("address", {}), "provider": "nominatim"}
    except (OSError, ValueError, urllib.error.HTTPError) as exc:
        logger.error("Reverse geocoding failed for %s,%s: %s", lat, lon, type(exc).__name__)
        raise HTTPException(502, "Address lookup is unavailable. Your coordinates are still selected.")
