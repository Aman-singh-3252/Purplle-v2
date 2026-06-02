import json
import sqlite3
import requests
import time

DB_PATH = "store_events.db"
API_URL = "http://localhost:8000/events/ingest"

print("Resetting database...")
try:
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("DELETE FROM events")
    conn.commit()
    conn.close()
    print("Database cleared.")
except Exception as e:
    print(f"Could not clear DB: {e}")

print("Loading events...")
events = []
with open("events.jsonl", "r") as f:
    for line in f:
        events.append(json.loads(line))

# Sort by timestamp to simulate realistic chronological flow
events.sort(key=lambda x: x["timestamp"])

chunk_size = 20
delay_sec = 0.5
chunks = [events[i:i + chunk_size] for i in range(0, len(events), chunk_size)]

print(f"Starting simulation stream ({len(events)} events across {len(chunks)} chunks)...")

for i, chunk in enumerate(chunks):
    try:
        resp = requests.post(API_URL, json=chunk)
        print(f"[{i+1}/{len(chunks)}] Streaming {len(chunk)} events... API response: {resp.status_code}")
    except Exception as e:
        print(f"API Connection error: {e}. Is the server running?")
    time.sleep(delay_sec)

print("Simulation complete.")
