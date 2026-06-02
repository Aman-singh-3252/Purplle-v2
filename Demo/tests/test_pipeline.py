# PROMPT: "Write a Pytest to verify idempotency on the /events/ingest endpoint. Send the same event twice and ensure duplicates counter increases."
# CHANGES MADE: Used FastAPI test client and asserted that accepted counts are correct in subsequent requests.

import pytest
from fastapi.testclient import TestClient
from app.main import app, store

client = TestClient(app)

@pytest.fixture(autouse=True)
def setup_db():
    c = store.conn.cursor()
    c.execute("DELETE FROM events")
    store.conn.commit()

def test_ingest_idempotency():
    events = [
        {
            "event_id": "idem1",
            "store_id": "STORE_IDEM",
            "camera_id": "CAM1",
            "visitor_id": "VIS1",
            "event_type": "ENTRY",
            "timestamp": "2026-03-03T14:22:10Z",
            "confidence": 0.95
        }
    ]
    
    # First ingest
    resp1 = client.post("/events/ingest", json=events)
    assert resp1.status_code == 200
    assert resp1.json()["accepted"] == 1
    assert resp1.json()["duplicates"] == 0
    
    # Second ingest (duplicate)
    resp2 = client.post("/events/ingest", json=events)
    assert resp2.status_code == 200
    assert resp2.json()["accepted"] == 0
    assert resp2.json()["duplicates"] == 1
