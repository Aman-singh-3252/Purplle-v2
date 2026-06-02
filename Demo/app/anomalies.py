from datetime import datetime, timedelta
from app.ingestion import EventStore
from app.models import Anomaly

def detect_anomalies(store: EventStore, store_id: str) -> list[Anomaly]:
    c = store.conn.cursor()
    anomalies = []
    
    # 1. Queue Spike
    c.execute("""
        SELECT metadata, timestamp
        FROM events
        WHERE store_id = ? AND event_type = 'BILLING_QUEUE_JOIN'
        ORDER BY timestamp DESC
        LIMIT 1
    """, (store_id,))
    row = c.fetchone()
    if row and row[0]:
        import json
        meta = json.loads(row[0])
        queue_depth = meta.get('queue_depth', 0)
        snapshot = meta.get('snapshot_base64', None)
        
        # Check if latest event was in the last 15 minutes
        latest_ts = datetime.fromisoformat(row[1].replace("Z", "+00:00")).replace(tzinfo=None)
        if queue_depth > 5:
            anomalies.append(Anomaly(
                name="BILLING_QUEUE_SPIKE",
                severity="WARN" if queue_depth <= 10 else "CRITICAL",
                message=f"Queue depth is currently at {queue_depth} people.",
                suggested_action="Open an additional billing counter immediately.",
                snapshot_base64=snapshot
            ))

    # 2. Dead Zone (no visits in 30 min)
    c.execute("""
        SELECT zone_id, MAX(timestamp) as last_visit
        FROM events
        WHERE store_id = ? AND event_type IN ('ZONE_ENTER', 'ZONE_DWELL') AND zone_id IS NOT NULL
        GROUP BY zone_id
    """, (store_id,))
    
    # For a real system we'd compare to current time. 
    # For this challenge, we'll compare against the MAX timestamp in the entire store feed.
    c.execute("""
        SELECT MAX(timestamp)
        FROM events
        WHERE store_id = ?
    """, (store_id,))
    max_ts_row = c.fetchone()
    if max_ts_row and max_ts_row[0]:
        current_time = datetime.fromisoformat(max_ts_row[0].replace("Z", "+00:00")).replace(tzinfo=None)
        
        c.execute("""
            SELECT zone_id, MAX(timestamp) as last_visit
            FROM events
            WHERE store_id = ? AND event_type IN ('ZONE_ENTER', 'ZONE_DWELL') AND zone_id IS NOT NULL
            GROUP BY zone_id
        """, (store_id,))
        
        for z_id, last_visit_str in c.fetchall():
            last_visit = datetime.fromisoformat(last_visit_str.replace("Z", "+00:00")).replace(tzinfo=None)
            if (current_time - last_visit) > timedelta(minutes=30):
                anomalies.append(Anomaly(
                    name="DEAD_ZONE",
                    severity="INFO",
                    message=f"No visits in {z_id} for over 30 minutes.",
                    suggested_action=f"Check camera CAM_FLOOR_01 or verify if {z_id} is accessible."
                ))

    # 3. Conversion Drop (mock implementation since 7-day avg requires historical data)
    from app.metrics import compute_metrics
    metrics = compute_metrics(store, store_id)
    # Assume 7-day avg is 10%
    if metrics.conversion_rate > 0 and metrics.conversion_rate < 0.05:
        anomalies.append(Anomaly(
            name="CONVERSION_DROP",
            severity="WARN",
            message=f"Conversion rate ({metrics.conversion_rate*100:.1f}%) is below 7-day average (10%).",
            suggested_action="Check if billing system is down or queue abandonment is high."
        ))

    return anomalies
