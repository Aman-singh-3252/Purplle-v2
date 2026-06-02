from app.ingestion import EventStore
from app.models import FunnelSnapshot
from app.metrics import get_converted_visitors

def compute_funnel(store: EventStore, store_id: str) -> FunnelSnapshot:
    c = store.conn.cursor()
    
    # Entered: Count of unique visitors with ENTRY events
    c.execute("""
        SELECT COUNT(DISTINCT visitor_id)
        FROM events
        WHERE store_id = ? AND is_staff = 0 AND event_type = 'ENTRY'
    """, (store_id,))
    row = c.fetchone()
    entered = row[0] if row else 0

    # Zone Visited: Count of unique visitors with ZONE_ENTER or ZONE_DWELL events
    c.execute("""
        SELECT COUNT(DISTINCT visitor_id)
        FROM events
        WHERE store_id = ? AND is_staff = 0 AND event_type IN ('ZONE_ENTER', 'ZONE_DWELL')
    """, (store_id,))
    row = c.fetchone()
    zone_visited = row[0] if row else 0

    # Billing Queue: Count of unique visitors with BILLING_QUEUE_JOIN events
    c.execute("""
        SELECT COUNT(DISTINCT visitor_id)
        FROM events
        WHERE store_id = ? AND is_staff = 0 AND event_type = 'BILLING_QUEUE_JOIN'
    """, (store_id,))
    row = c.fetchone()
    billing_queue = row[0] if row else 0

    # Purchased: Unique visitors correlated with POS transactions
    converted_visitors = get_converted_visitors(store, store_id)
    purchased = len(converted_visitors)
    
    # Calculate drop-off percentages
    # entered -> zone_visited -> billing_queue -> purchased
    drop_off_percentages = {}
    
    if entered > 0:
        drop_off_percentages['entry_to_zone'] = ((entered - zone_visited) / entered) * 100
    else:
        drop_off_percentages['entry_to_zone'] = 0.0
        
    if zone_visited > 0:
        drop_off_percentages['zone_to_billing'] = ((zone_visited - billing_queue) / zone_visited) * 100
    else:
        drop_off_percentages['zone_to_billing'] = 0.0
        
    if billing_queue > 0:
        drop_off_percentages['billing_to_purchase'] = ((billing_queue - purchased) / billing_queue) * 100
    else:
        drop_off_percentages['billing_to_purchase'] = 0.0

    return FunnelSnapshot(
        entered=entered,
        zone_visited=zone_visited,
        billing_queue=billing_queue,
        purchased=purchased,
        drop_off_percentages=drop_off_percentages
    )
