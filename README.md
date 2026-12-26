# EchoMap AI (core build)
    pip install -r requirements.txt
    uvicorn app:app --port 8000      # open http://localhost:8000, API docs at /docs
    pytest -q
Reset demo data: stop the server and delete echomap.db. Settings in .env.example are read from the shell environment.
Schema: reports, readings (see app.py). ML: TF-IDF + logistic regression (36 example sentences, English only);
duplicates: TF-IDF cosine within 300 m; hotspots: DBSCAN; anomalies: Isolation Forest trained on synthetic normal data.
IoT: sensors are simulated every 15 s; real hardware or MQTT would call reading() and save the result.
Limits: models are demo-grade; no authentication (run locally only); map and libraries need internet.
Demo (2 min): filter reports, open a card, submit a water leak twice, show the duplicate flag, hotspots and sensor anomalies.

## Global cities
City search and city/country lookup use the public Nominatim service through the server (cached, 1 request/s, no autocomplete):
https://operations.osmfoundation.org/policies/nominatim/ . Set CONTACT to your email. A city filter is a 25 km radius.
Simulated sensors exist only around the demo city. Spam limits are in memory: run one server process.
## Deploy (Render)
1. Push this folder to a GitHub repository. 2. Render: New > Blueprint, pick the repository (uses render.yaml). 3. Enter CONTACT.
4. Copy the generated ADMIN_TOKEN (needed to review or resolve). 5. Check /api/health, then search a city and submit a report.
The page and API share one address, so no CORS setup is needed. Free plan: sleeps after 15 minutes idle, and reports and photos are lost on restart.

## Live and demo data
The app starts empty. "Demo mode" adds labelled sample reports and simulated sensors, kept out of live views; nothing is deleted.
Real devices: set SENSOR_TOKEN and POST JSON to /api/sensors/readings with header x-sensor-token (fields: sensor, kind, unit, lat, lon, value).
MQTT is not built in; a small bridge would forward messages to that endpoint.
