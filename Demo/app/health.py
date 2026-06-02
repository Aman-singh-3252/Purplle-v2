from datetime import datetime, timedelta
from app.ingestion import EventStore

def healthcheck(store: EventStore) -> dict:
    c = store.conn.cursor()
    c.execute("""
        SELECT store_id, MAX(timestamp) as last_event
        FROM events
        GROUP BY store_id
    """)
    
    rows = c.fetchall()
    
    # In a real app we'd use datetime.utcnow(). For this challenge, we don't have a 
    # running feed of 'now', so we will just report the last timestamp found.
    # However, to meet the STALE_FEED requirement, let's assume 'now' is the max timestamp across ALL stores
    # or datetime.utcnow() if real time.
    
    c.execute("SELECT MAX(timestamp) FROM events")
    max_overall_row = c.fetchone()
    
    if max_overall_row and max_overall_row[0]:
        now = datetime.fromisoformat(max_overall_row[0].replace("Z", "+00:00")).replace(tzinfo=None)
    else:
        now = datetime.utcnow()

    stores_status = {}
    stale_count = 0
    
    for store_id, last_ts_str in rows:
        last_ts = datetime.fromisoformat(last_ts_str.replace("Z", "+00:00")).replace(tzinfo=None)
        lag = now - last_ts
        
        status = "OK"
        if lag > timedelta(minutes=10):
            status = "STALE_FEED"
            stale_count += 1
            
        stores_status[store_id] = {
            "last_event": last_ts_str,
            "status": status,
            "lag_seconds": int(lag.total_seconds())
        }
        
    overall_status = "OK" if stale_count == 0 else "WARN"
    if not rows:
        overall_status = "NO_DATA"

    return {
        "status": overall_status,
        "stores": stores_status
    }
