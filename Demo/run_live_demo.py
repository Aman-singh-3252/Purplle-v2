import json
import time
import requests

try:
    # Clear db for clean start
    requests.get("http://localhost:8000/health") # Just to make sure it's up
except:
    print("API not running yet, waiting 3s...")
    time.sleep(3)

with open("sample_event.json", "r") as f:
    events = [json.loads(line) for line in f if line.strip()]

print("Starting live event feed to http://localhost:8000/events/ingest ...")
for ev in events:
    print(f"Emitting {ev['event_type']} for {ev.get('visitor_id', '')}")
    try:
        resp = requests.post("http://localhost:8000/events/ingest", json=[ev])
        print(resp.status_code)
    except Exception as e:
        print(f"Failed to ingest: {e}")
    time.sleep(2) # 2 second delay to watch the dashboard update live

print("Done.")
