# PROMPT: "Write a test for the /stores/{id}/anomalies endpoint. Verify that it returns a DEAD_ZONE anomaly if a zone is unvisited for 30 mins."
# CHANGES MADE: Modified the timestamp format to match the app's ISO format requirements, and cleared the db table using fixture.

import pytest
from fastapi.testclient import TestClient
from app.main import app, store
import sqlite3

client = TestClient(app)

@pytest.fixture(autouse=True)
def setup_db():
    c = store.conn.cursor()
    c.execute("DELETE FROM events")
    store.conn.commit()

def test_dead_zone_anomaly():
    events = [
        {
            "event_id": "anom1",
            "store_id": "STORE_ANOM",
            "camera_id": "CAM1",
            "visitor_id": "VIS1",
            "event_type": "ZONE_DWELL",
            "zone_id": "SKINCARE",
            "timestamp": "2026-03-03T10:00:00Z",
            "confidence": 0.99
        },
        {
            "event_id": "anom2",
            "store_id": "STORE_ANOM",
            "camera_id": "CAM2",
            "visitor_id": "VIS2",
            "event_type": "ZONE_DWELL",
            "zone_id": "FRAGRANCE",
            "timestamp": "2026-03-03T11:00:00Z", # 1 hour later
            "confidence": 0.99
        }
    ]
    client.post("/events/ingest", json=events)
    
    resp = client.get("/stores/STORE_ANOM/anomalies")
    assert resp.status_code == 200
    anomalies = resp.json()
    assert len(anomalies) >= 1
    
    dead_zones = [a for a in anomalies if a["name"] == "DEAD_ZONE"]
    assert len(dead_zones) > 0
    assert "SKINCARE" in dead_zones[0]["message"]
