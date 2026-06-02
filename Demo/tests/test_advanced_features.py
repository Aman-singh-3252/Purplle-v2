import pytest
from datetime import datetime, timedelta
import numpy as np
import os
import pandas as pd
import cv2
from app.main import app, store
from app.metrics import compute_metrics
from pipeline.tracker import GlobalReIDManager

@pytest.fixture(autouse=True)
def setup_db_and_pos(monkeypatch):
    # Initialize and clear DB
    store._init_db()
    c = store.conn.cursor()
    c.execute("DELETE FROM events")
    store.conn.commit()
    
    # Mock load_pos_transactions to return a controlled DataFrame
    def mock_load_pos():
        return pd.DataFrame([
            {
                'store_id': 'TEST_STORE_ADV',
                'transaction_id': 'TXN_001',
                'timestamp': pd.to_datetime("2026-06-02T12:03:00Z"),
                'basket_value_inr': 1500
            }
        ])
    monkeypatch.setattr("app.metrics.load_pos_transactions", mock_load_pos)
    yield
    c.execute("DELETE FROM events")
    store.conn.commit()

def test_pos_correlation_3min_window():
    c = store.conn.cursor()
    # 1. Visitor enters and visits billing zone at 12:00:10 (within 3 minutes before the 12:03:00 transaction)
    # This visitor should be counted as CONVERTED!
    c.execute("""
        INSERT INTO events (event_id, store_id, camera_id, visitor_id, event_type, timestamp, zone_id, is_staff, confidence, dwell_ms)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, ("ev1", "TEST_STORE_ADV", "CAM1", "VIS_CONV", "ENTRY", "2026-06-02T12:00:00Z", None, 0, 0.95, 0))
    c.execute("""
        INSERT INTO events (event_id, store_id, camera_id, visitor_id, event_type, timestamp, zone_id, is_staff, confidence, dwell_ms)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, ("ev2", "TEST_STORE_ADV", "CAM1", "VIS_CONV", "ZONE_DWELL", "2026-06-02T12:00:10Z", "BILLING", 0, 0.95, 12000))

    # 2. Another visitor enters and visits billing at 11:59:00 (exactly 4 minutes before transaction, i.e., outside 3-minute window)
    # This visitor should NOT be counted as converted!
    c.execute("""
        INSERT INTO events (event_id, store_id, camera_id, visitor_id, event_type, timestamp, zone_id, is_staff, confidence, dwell_ms)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, ("ev3", "TEST_STORE_ADV", "CAM1", "VIS_NOT_CONV", "ENTRY", "2026-06-02T11:58:30Z", None, 0, 0.95, 0))
    c.execute("""
        INSERT INTO events (event_id, store_id, camera_id, visitor_id, event_type, timestamp, zone_id, is_staff, confidence, dwell_ms)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, ("ev4", "TEST_STORE_ADV", "CAM1", "VIS_NOT_CONV", "ZONE_DWELL", "2026-06-02T11:59:00Z", "BILLING", 0, 0.95, 8000))
    
    store.conn.commit()
    
    metrics = compute_metrics(store, "TEST_STORE_ADV")
    assert metrics.unique_visitors == 2
    # Only VIS_CONV converted (1 / 2 = 0.50)
    assert metrics.conversion_rate == 0.50

def test_reid_tracker_multishot_and_cosine():
    gallery_path = "test_reid_gallery.json"
    if os.path.exists(gallery_path):
        os.remove(gallery_path)
        
    try:
        tracker = GlobalReIDManager(threshold=0.80, gallery_path=gallery_path)
        
        # Create structurally rich crops using opencv to ensure clear feature separation
        # crop1: Red circle with text pattern
        crop1 = np.zeros((100, 100, 3), dtype=np.uint8)
        cv2.circle(crop1, (50, 50), 30, (0, 0, 255), -1) # Solid Red Circle
        cv2.putText(crop1, "RED", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # crop2: extremely close crop (slightly offset Red circle and text)
        crop2 = np.zeros((100, 100, 3), dtype=np.uint8)
        cv2.circle(crop2, (51, 50), 30, (0, 0, 245), -1) # Slightly off Red Circle
        cv2.putText(crop2, "RED", (11, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # crop3: Green rectangle with completely different text and shape features
        crop3 = np.zeros((100, 100, 3), dtype=np.uint8)
        cv2.rectangle(crop3, (20, 20), (80, 80), (0, 255, 0), -1) # Solid Green Square
        cv2.putText(crop3, "GRN", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        
        # Enrol crop1
        vid1, is_reentry1 = tracker.get_visitor_id("CAM_ENTRY_01", 1, crop1, "2026-06-02T12:00:00Z")
        assert not is_reentry1
        
        # Test Multi-shot enrollment: matching same track should add crops to shots
        for i in range(4):
            vid, is_reentry = tracker.get_visitor_id("CAM_ENTRY_01", 1, crop1, "2026-06-02T12:00:05Z")
            assert vid == vid1
            assert not is_reentry
            
        assert len(tracker.visitor_shots[vid1]) == 5
        
        # Test Re-entry check within 20 mins
        tracker.register_exit(vid1, "2026-06-02T12:05:00Z")
        
        # Similar crop enters within 20 minutes (at 12:15:00)
        vid2, is_reentry2 = tracker.get_visitor_id("CAM_ENTRY_01", 2, crop2, "2026-06-02T12:15:00Z")
        assert vid2 == vid1
        assert is_reentry2
        
        # Different crop enters (at 12:20:00)
        vid3, is_reentry3 = tracker.get_visitor_id("CAM_ENTRY_01", 3, crop3, "2026-06-02T12:20:00Z")
        assert vid3 != vid1
        assert not is_reentry3
    finally:
        if os.path.exists(gallery_path):
            os.remove(gallery_path)
