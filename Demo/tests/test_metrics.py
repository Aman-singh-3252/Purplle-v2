# PROMPT: "Write Pytest tests using FastAPI TestClient to test the /stores/{id}/metrics and /stores/{id}/funnel endpoints. Handle the SQLite EventStore idempotency."
# CHANGES MADE: Added explicit JSON payload formatting, created dummy events, and handled the EventStore reset between tests.

import pytest
from fastapi.testclient import TestClient
from app.main import app, store
import os
import sqlite3

client = TestClient(app)

@pytest.fixture(autouse=True)
def setup_db():
    store._init_db()
    c = store.conn.cursor()
    c.execute("DELETE FROM events")
    store.conn.commit()
    yield
    c.execute("DELETE FROM events")
    store.conn.commit()

def test_metrics_empty_store():
    response = client.get("/stores/EMPTY_STORE/metrics")
    assert response.status_code == 200
    data = response.json()
    assert data["unique_visitors"] == 0
    assert data["conversion_rate"] == 0.0

def test_ingest_and_funnel():
    events = [
        {
            "event_id": "test1",
            "store_id": "TEST_STORE",
            "camera_id": "CAM1",
            "visitor_id": "VIS1",
            "event_type": "ENTRY",
            "timestamp": "2026-03-03T14:22:10Z",
            "confidence": 0.99
        },
        {
            "event_id": "test2",
            "store_id": "TEST_STORE",
            "camera_id": "CAM1",
            "visitor_id": "VIS1",
            "event_type": "ZONE_ENTER",
            "timestamp": "2026-03-03T14:25:10Z",
            "confidence": 0.99
        }
    ]
    resp = client.post("/events/ingest", json=events)
    assert resp.status_code == 200
    assert resp.json()["accepted"] == 2
    
    funnel_resp = client.get("/stores/TEST_STORE/funnel")
    assert funnel_resp.status_code == 200
    funnel = funnel_resp.json()
    assert funnel["entered"] == 1
    assert funnel["zone_visited"] == 1
    assert funnel["billing_queue"] == 0
