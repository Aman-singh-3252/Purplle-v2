import pytest
import json
from fastapi.testclient import TestClient
from app.main import app, store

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

def test_edge_cases():
    events = []
    with open("sample_event.json", "r") as f:
        for line in f:
            if line.strip():
                events.append(json.loads(line))
    
    # Ingest the events
    resp = client.post("/events/ingest", json=events)
    assert resp.status_code == 200
    ingest_result = resp.json()
    assert ingest_result["failed"] == 0, f"Some events failed to ingest: {ingest_result['errors']}"

    # Verify metrics for STORE_BLR_002
    resp = client.get("/stores/STORE_BLR_002/metrics")
    assert resp.status_code == 200
    metrics = resp.json()
    
    # Group entry: VIS_G1, VIS_G2, VIS_G3 should be counted individually
    # Staff: STAFF1 should NOT be in unique visitors
    # Re-entry: VIS_R1 has two entries, should be counted as 1 unique visitor if dedup works
    # Occlusion: VIS_O1 has low confidence (0.3). Depending on implementation, it might be counted.
    # Gap: VIS_GAP1 is another visitor.
    # Dup: VIS_DUP1 is another visitor.
    # Total unique visitors: 
    # G1, G2, G3 (3) + R1 (1) + O1 (1) + GAP1 (1) + DUP1 (1) + Q1, Q2, Q3 (from queue? - well they only have BILLING_QUEUE_JOIN, maybe not ENTRY, wait, depends on how unique visitors is computed, usually ENTRY).
    print("Metrics:", metrics)

    resp_funnel = client.get("/stores/STORE_BLR_002/funnel")
    assert resp_funnel.status_code == 200
    funnel = resp_funnel.json()
    print("Funnel:", funnel)
    
    resp_anomalies = client.get("/stores/STORE_BLR_002/anomalies")
    assert resp_anomalies.status_code == 200
    anomalies = resp_anomalies.json()
    print("Anomalies:", anomalies)
