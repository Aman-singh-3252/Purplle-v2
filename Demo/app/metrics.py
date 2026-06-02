import pandas as pd
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Any

from app.ingestion import EventStore
from app.models import MetricSnapshot, HeatmapData, HeatmapResponse

def load_pos_transactions() -> pd.DataFrame:
    try:
        df = pd.read_csv("pos_transactions.csv")
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        return df
    except FileNotFoundError:
        return pd.DataFrame(columns=['store_id', 'transaction_id', 'timestamp', 'basket_value_inr'])

def get_converted_visitors(store: EventStore, store_id: str) -> set[str]:
    c = store.conn.cursor()
    # Find all users who were in billing zone
    c.execute("""
        SELECT visitor_id, timestamp
        FROM events
        WHERE store_id = ? AND is_staff = 0 AND zone_id = 'BILLING'
    """, (store_id,))
    
    billing_events = c.fetchall()
    
    pos_df = load_pos_transactions()
    pos_df = pos_df[pos_df['store_id'] == store_id]
    
    converted_visitors = set()
    
    for visitor_id, ts_str in billing_events:
        ts = pd.to_datetime(ts_str)
        # Check if there's a pos transaction within 3 minutes after this timestamp
        # Actually logic: "visitor who was in the billing zone in the 3-minute window before a transaction timestamp"
        # So txn_timestamp - 3 mins <= ts <= txn_timestamp
        # which means ts <= txn_timestamp <= ts + 3 mins
        
        mask = (pos_df['timestamp'] >= ts) & (pos_df['timestamp'] <= ts + timedelta(minutes=3))
        if mask.any():
            converted_visitors.add(visitor_id)
            
    return converted_visitors

def compute_metrics(store: EventStore, store_id: str) -> MetricSnapshot:
    c = store.conn.cursor()
    
    # Unique visitors
    c.execute("""
        SELECT COUNT(DISTINCT visitor_id)
        FROM events
        WHERE store_id = ? AND is_staff = 0 AND event_type = 'ENTRY'
    """, (store_id,))
    row = c.fetchone()
    unique_visitors = row[0] if row else 0

    # Conversion Rate
    converted_visitors = get_converted_visitors(store, store_id)
    conversion_rate = (len(converted_visitors) / unique_visitors) if unique_visitors > 0 else 0.0
    
    # Avg dwell per zone
    c.execute("""
        SELECT zone_id, SUM(dwell_ms), COUNT(DISTINCT visitor_id)
        FROM events
        WHERE store_id = ? AND is_staff = 0 AND event_type = 'ZONE_DWELL' AND zone_id IS NOT NULL
        GROUP BY zone_id
    """, (store_id,))
    avg_dwell_per_zone = {}
    for z_id, total_dwell, visitors in c.fetchall():
        avg_dwell_per_zone[z_id] = total_dwell / visitors if visitors > 0 else 0.0

    # Queue depth (latest)
    c.execute("""
        SELECT metadata
        FROM events
        WHERE store_id = ? AND event_type = 'BILLING_QUEUE_JOIN'
        ORDER BY timestamp DESC
        LIMIT 1
    """, (store_id,))
    row = c.fetchone()
    queue_depth = 0
    if row and row[0]:
        import json
        meta = json.loads(row[0])
        queue_depth = meta.get('queue_depth') or 0

    # Abandonment rate
    c.execute("""
        SELECT COUNT(DISTINCT visitor_id)
        FROM events
        WHERE store_id = ? AND is_staff = 0 AND event_type = 'BILLING_QUEUE_ABANDON'
    """, (store_id,))
    row = c.fetchone()
    abandoned = row[0] if row else 0
    
    c.execute("""
        SELECT COUNT(DISTINCT visitor_id)
        FROM events
        WHERE store_id = ? AND is_staff = 0 AND event_type = 'BILLING_QUEUE_JOIN'
    """, (store_id,))
    row = c.fetchone()
    joined_queue = row[0] if row else 0
    abandonment_rate = (abandoned / joined_queue) if joined_queue > 0 else 0.0

    return MetricSnapshot(
        unique_visitors=unique_visitors,
        conversion_rate=conversion_rate,
        avg_dwell_per_zone=avg_dwell_per_zone,
        queue_depth=queue_depth,
        abandonment_rate=abandonment_rate
    )

def compute_heatmap(store: EventStore, store_id: str) -> HeatmapResponse:
    c = store.conn.cursor()
    c.execute("""
        SELECT zone_id, COUNT(*), AVG(dwell_ms)
        FROM events
        WHERE store_id = ? AND is_staff = 0 AND event_type = 'ZONE_DWELL' AND zone_id IS NOT NULL
        GROUP BY zone_id
    """, (store_id,))
    
    rows = c.fetchall()
    
    heatmap = []
    max_dwell = max([r[2] for r in rows]) if rows else 1.0
    if max_dwell == 0: max_dwell = 1.0
    
    for z_id, count, avg_dwell in rows:
        normalized = (avg_dwell / max_dwell) * 100
        heatmap.append(HeatmapData(
            zone_id=z_id,
            visit_frequency=count,
            avg_dwell=avg_dwell,
            normalized_score=normalized
        ))
        
    c.execute("""
        SELECT COUNT(DISTINCT visitor_id)
        FROM events
        WHERE store_id = ? AND is_staff = 0
    """, (store_id,))
    row = c.fetchone()
    total_sessions = row[0] if row else 0
    
    return HeatmapResponse(
        data_confidence=(total_sessions >= 20),
        heatmap=heatmap
    )
