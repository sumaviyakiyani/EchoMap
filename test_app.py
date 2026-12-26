import os, tempfile
d = tempfile.mkdtemp(); os.environ.update(DATABASE_URL=f"sqlite:///{d}/t.db", MODEL_PATH=f"{d}/m.joblib", UPLOAD_DIR=f"{d}/up")
import pytest, app
from fastapi.testclient import TestClient

@pytest.fixture
def c(monkeypatch):
    monkeypatch.setattr(app, "GEOAPIFY_API_KEY", None)
    monkeypatch.setattr(app, "nominatim", lambda path, **k: [{"display_name": "Nairobi, Kenya", "lat": "-1.29", "lon": "36.82"}] if path == "search" else {"address": {"city": "Nairobi", "country": "Kenya"}})
    app.Base.metadata.drop_all(app.engine); app.Base.metadata.create_all(app.engine); app.hits.clear(); app.seed()
    with TestClient(app.app) as c: yield c

body = {"text": "burst water pipe leaking badly", "lat": 33.7, "lon": 73.1}

def test_submit_classify_store_analytics(c):
    r = c.post("/api/reports", json=body).json()
    assert r["category"] == "Water leakage" and r["severity"] == "critical"
    assert r["id"] in [x["id"] for x in c.get("/api/dashboard").json()["reports"]]
def test_duplicate(c):
    a = c.post("/api/reports", json=body).json(); b = c.post("/api/reports", json=body).json()
    assert b["duplicate_of"] == a["id"]
def test_validation_and_404(c):
    assert c.post("/api/reports", json={**body, "lat": 200}).status_code == 422
    assert c.patch("/api/reports/9999?status=resolved").status_code == 404
def test_filters_and_status(c):
    i = c.post("/api/reports", json=body).json()["id"]; c.patch(f"/api/reports/{i}?status=resolved")
    r = c.get("/api/dashboard?status=resolved&q=burst").json()["reports"]
    assert [x["id"] for x in r] == [i]
def test_hotspots(c):
    assert c.get("/api/dashboard?mode=demo").json()["hotspots"]
def test_anomaly_and_history(c):
    assert app.reading("WL-01", 12).anomaly and not app.reading("WL-01", 2).anomaly
    assert all(len(s["history"]) >= 48 for s in c.get("/api/dashboard?mode=demo").json()["sensors"])
def test_dashboard_model_insights(c):
    d = c.get("/api/dashboard?mode=demo").json()
    assert d["insights"]["hotspots"][0]["model"] == "DBSCAN"
    assert d["insights"]["priority"][0]["model"] == "Priority rules"
    assert d["insights"]["sensor_anomalies"]
    sensor = next(s for s in d["sensors"] if s["kind"] == "Air quality")
    assert sensor["model"] == "Isolation Forest" and sensor["source"] == "simulated"
    assert "decision score" in sensor["explanation"]
def test_image_and_date_range(c):
    u = "/api/reports/1/image"
    assert c.put(u, content=b"nope").status_code == 415
    assert c.put(u, content=b"\x89PNG123").status_code == 200 and c.get(u).status_code == 200
    assert not c.get("/api/dashboard?start=2000-01-01&end=2000-01-02").json()["reports"]
    assert c.get("/api/dashboard?start=bad").status_code == 422
def test_city_search_persistence_and_filter(c):
    assert c.get("/api/geocode?q=Nairobi").json()[0]["lat"] == -1.29
    i = c.post("/api/reports", json={**body, "lat": -1.29, "lon": 36.82}).json()["id"]
    with app.DB() as db: assert (db.get(app.Report, i).city, db.get(app.Report, i).country) == ("Nairobi", "Kenya")
    d = c.get("/api/dashboard?lat=-1.29&lon=36.82").json()
    assert [r["id"] for r in d["reports"]] == [i] and d["sensors"] == []
def test_spam_and_moderator(c, monkeypatch):
    assert c.post("/api/reports", json={**body, "website": "x"}).status_code == 400
    assert [c.post("/api/reports", json=body).status_code for _ in range(6)][-1] == 429
    monkeypatch.setenv("ADMIN_TOKEN", "s")
    assert c.patch("/api/reports/1?status=resolved").status_code == 403
    assert c.patch("/api/reports/1?status=resolved", headers={"x-admin-token": "s"}).status_code == 200
def test_water_level_anomaly(c):
    assert app.reading("WT-01", 200).anomaly and not app.reading("WT-01", 120).anomaly
def test_empty_and_demo_separation(c):
    app.Base.metadata.drop_all(app.engine); app.Base.metadata.create_all(app.engine)
    d = c.get("/api/dashboard").json()
    assert d["reports"] == d["sensors"] == d["hotspots"] == []
    real = c.post("/api/reports", json=body).json()["id"]
    c.post("/api/demo/load"); c.post("/api/demo/load")
    assert [r["id"] for r in c.get("/api/dashboard").json()["reports"]] == [real]
    demo = c.get("/api/dashboard?mode=demo").json()
    assert len(demo["reports"]) == 30 and all(r["demo"] for r in demo["reports"])
def test_hardware_ingest(c, monkeypatch):
    s = {"sensor": "dev1", "kind": "Noise", "unit": "dB", "lat": 1, "lon": 2, "value": 50}
    assert c.post("/api/sensors/readings", json=s).status_code == 403
    monkeypatch.setenv("SENSOR_TOKEN", "k")
    r = c.post("/api/sensors/readings", json=s, headers={"x-sensor-token": "k"})
    assert r.json() == {"anomaly": None, "history_used": 0}
    sensor = c.get("/api/dashboard").json()["sensors"][0]
    assert sensor["id"] == "dev1" and sensor["source"] == "device"
    assert sensor["model"] == "Isolation Forest" and "fewer than 50" in sensor["explanation"]
def test_address_search_and_invalid(c, monkeypatch):
    seen = []
    def fake(path, **k):
        seen.append(k["q"]); return [] if "nowhere" in k["q"] else [{"display_name": "Street 6", "lat": "33.64", "lon": "73.07", "addresstype": "road"}]
    monkeypatch.setattr(app, "nominatim", fake)
    r = c.get("/api/geocode/address", params={"q": "Street 6,  Satellite Town, Rawalpindi, Pakistan"}).json()
    assert r[0]["lat"] == 33.64 and seen[-1] == "Street 6, Satellite Town, Rawalpindi, Pakistan"
    assert c.get("/api/geocode/address?q=nowhere").json() == []
    assert c.get("/api/geocode/address?q=a").status_code == 422
    def down(*a, **k): raise OSError
    monkeypatch.setattr(app, "nominatim", down)
    assert c.get("/api/geocode/address?q=Lahore").status_code == 502
def test_address_search_does_not_fall_back(c, monkeypatch):
    seen = []
    def fake(path, **k):
        seen.append(k["q"])
        return [] if k["q"] == "Satellite Town, Rawalpindi, Pakistan" else [{"display_name": "Rawalpindi, Pakistan", "lat": "33.59", "lon": "73.05", "addresstype": "city"}]
    monkeypatch.setattr(app, "nominatim", fake)
    r = c.get("/api/geocode/address", params={"q": "Satellite Town, Rawalpindi, Pakistan"})
    assert r.status_code == 200 and r.json() == []
    assert seen == ["Satellite Town, Rawalpindi, Pakistan"]
def test_address_search_restricts_pakistan(c, monkeypatch):
    seen = []
    def fake(path, **k):
        seen.append(k)
        return [{"display_name": "Rawalpindi, Pakistan", "name": "Rawalpindi", "lat": "33.59", "lon": "73.05",
                 "addresstype": "city", "address": {"city": "Rawalpindi", "country": "Pakistan", "country_code": "pk"}}]
    monkeypatch.setattr(app, "nominatim", fake)
    r = c.get("/api/geocode/address", params={"q": "Rawalpindi, Pakistan"})
    assert r.status_code == 200 and r.json()[0]["match"] == "exact"
    assert seen[0]["countrycodes"] == "pk"
    assert seen[0]["addressdetails"] == 1
def test_address_search_normalizes_and_matches_relevant_result(c, monkeypatch):
    def fake(path, **k):
        return [{"display_name": "Cheezious Commercial Market, Satellite Town, Rawalpindi, Pakistan",
                 "name": "Cheezious Commercial Market", "lat": "33.638", "lon": "73.067",
                 "addresstype": "amenity", "importance": .1,
                 "address": {"amenity": "Cheezious Commercial Market", "suburb": "Satellite Town",
                             "city": "Rawalpindi", "country": "Pakistan", "country_code": "pk"}}]
    monkeypatch.setattr(app, "nominatim", fake)
    r = c.get("/api/geocode/address", params={"q": "Commercial Market, Satellite Town, Rawalpindi, Pakistan"})
    assert r.status_code == 200 and r.json()[0]["match"] == "relevant"
def test_geoapify_success_and_rank(c, monkeypatch):
    monkeypatch.setattr(app, "GEOAPIFY_API_KEY", "test-key")
    monkeypatch.setattr(app, "geoapify", lambda q: [
        {"name": "Rawalpindi", "formatted": "Rawalpindi, Pakistan", "lat": 33.59, "lon": 73.05,
         "result_type": "city", "country": "Pakistan", "country_code": "pk", "city": "Rawalpindi",
         "rank": {"confidence": .8, "importance": .1}},
        {"name": "Satellite Town", "formatted": "Satellite Town, Rawalpindi, Pakistan", "lat": 33.638, "lon": 73.069,
         "result_type": "suburb", "country": "Pakistan", "country_code": "pk", "city": "Rawalpindi",
         "suburb": "Satellite Town", "rank": {"confidence": .9, "importance": .2}}])
    r = c.get("/api/geocode/address", params={"q": "Satellite Town, Rawalpindi, Pakistan"})
    assert r.status_code == 200 and r.json()[0]["matched_name"] == "Satellite Town"
    assert r.json()[0]["provider"] == "geoapify" and r.json()[0]["lat"] == 33.638
def test_geoapify_no_results_falls_back(c, monkeypatch):
    monkeypatch.setattr(app, "GEOAPIFY_API_KEY", "test-key")
    monkeypatch.setattr(app, "geoapify", lambda q: [])
    monkeypatch.setattr(app, "nominatim", lambda path, **k: [])
    assert c.get("/api/geocode/address?q=nowhere").json() == []
def test_geoapify_no_results_with_fallback_error(c, monkeypatch):
    monkeypatch.setattr(app, "GEOAPIFY_API_KEY", "test-key")
    monkeypatch.setattr(app, "geoapify", lambda q: [])
    monkeypatch.setattr(app, "nominatim", lambda path, **k: (_ for _ in ()).throw(OSError("down")))
    assert c.get("/api/geocode/address?q=nowhere").json() == []
def test_geoapify_invalid_key_falls_back(c, monkeypatch):
    monkeypatch.setattr(app, "GEOAPIFY_API_KEY", "test-key")
    def invalid(*a, **k): raise app.urllib.error.HTTPError("url", 401, "Unauthorized", {}, None)
    monkeypatch.setattr(app, "geoapify", invalid)
    monkeypatch.setattr(app, "nominatim", lambda path, **k: [{"display_name": "Rawalpindi, Pakistan", "name": "Rawalpindi",
        "lat": "33.59", "lon": "73.05", "address": {"country": "Pakistan", "country_code": "pk"}}])
    r = c.get("/api/geocode/address?q=Rawalpindi%2C%20Pakistan")
    assert r.status_code == 200 and r.json()[0]["provider"] == "nominatim"
def test_geoapify_provider_error_falls_back(c, monkeypatch):
    monkeypatch.setattr(app, "GEOAPIFY_API_KEY", "test-key")
    monkeypatch.setattr(app, "geoapify", lambda q: (_ for _ in ()).throw(OSError("down")))
    monkeypatch.setattr(app, "nominatim", lambda path, **k: (_ for _ in ()).throw(OSError("down")))
    assert c.get("/api/geocode/address?q=Lahore").status_code == 502
def test_geoapify_request_redacts_key(monkeypatch):
    import io
    monkeypatch.setattr(app, "GEOAPIFY_API_KEY", "secret-key")
    messages = []
    monkeypatch.setattr(app.logger, "info", lambda message, *args: messages.append(message % args))
    monkeypatch.setattr(app.urllib.request, "urlopen", lambda req, timeout: io.BytesIO(b'{"results":[]}'))
    assert app.geoapify("Rawalpindi") == []
    assert "secret-key" not in "".join(messages)
def test_reverse_geocode_geoapify(c, monkeypatch):
    monkeypatch.setattr(app, "GEOAPIFY_API_KEY", "test-key")
    monkeypatch.setattr(app, "geoapify_reverse", lambda lat, lon: [{"formatted": "Satellite Town, Rawalpindi, Pakistan",
        "lat": lat, "lon": lon, "name": "Satellite Town", "country": "Pakistan", "country_code": "pk"}])
    r = c.get("/api/geocode/reverse", params={"lat": 33.6384, "lon": 73.0697})
    assert r.status_code == 200 and r.json()["provider"] == "geoapify"
    assert r.json()["name"] == "Satellite Town, Rawalpindi, Pakistan"
def test_reverse_geocode_nominatim_fallback(c, monkeypatch):
    monkeypatch.setattr(app, "GEOAPIFY_API_KEY", "test-key")
    monkeypatch.setattr(app, "geoapify_reverse", lambda lat, lon: (_ for _ in ()).throw(OSError("down")))
    monkeypatch.setattr(app, "nominatim", lambda path, **k: {"display_name": "Rawalpindi, Pakistan", "lat": "33.59",
        "lon": "73.05", "address": {"country": "Pakistan"}})
    r = c.get("/api/geocode/reverse", params={"lat": 33.59, "lon": 73.05})
    assert r.status_code == 200 and r.json()["provider"] == "nominatim"
def test_reverse_geocode_provider_error(c, monkeypatch):
    monkeypatch.setattr(app, "GEOAPIFY_API_KEY", "test-key")
    monkeypatch.setattr(app, "geoapify_reverse", lambda lat, lon: (_ for _ in ()).throw(OSError("down")))
    monkeypatch.setattr(app, "nominatim", lambda path, **k: (_ for _ in ()).throw(OSError("down")))
    assert c.get("/api/geocode/reverse?lat=33.59&lon=73.05").status_code == 502
def test_adjusted_coordinates_are_stored(c):
    i = c.post("/api/reports", json={**body, "lat": 33.641234, "lon": 73.071234}).json()["id"]
    with app.DB() as db: assert (db.get(app.Report, i).lat, db.get(app.Report, i).lon) == (33.641234, 73.071234)
def test_nominatim_cache_and_user_agent(monkeypatch):
    import io
    calls = []
    def fake(req, timeout):
        calls.append(req.get_header("User-agent")); return io.BytesIO(b"[]")
    monkeypatch.setattr(app.urllib.request, "urlopen", fake); app._cache.clear()
    app.nominatim("search", q="x"); app.nominatim("search", q="x")
    assert len(calls) == 1 and calls[0].startswith("EchoMapAI")
