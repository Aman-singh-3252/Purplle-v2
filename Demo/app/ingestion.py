import sqlite3
import threading
from collections.abc import Iterable
from datetime import datetime

from app.models import IngestResult, StoreEvent

DB_PATH = "store_events.db"

class EventStore:
    def __init__(self) -> None:
        self.local = threading.local()
        self._init_db()

    @property
    def conn(self) -> sqlite3.Connection:
        if not hasattr(self.local, "conn"):
            self.local.conn = sqlite3.connect(DB_PATH, check_same_thread=False)
            self.local.conn.row_factory = sqlite3.Row
        return self.local.conn

    def _init_db(self) -> None:
        c = self.conn.cursor()
        c.execute("""
            CREATE TABLE IF NOT EXISTS events (
                event_id TEXT PRIMARY KEY,
                store_id TEXT,
                camera_id TEXT,
                visitor_id TEXT,
                event_type TEXT,
                timestamp DATETIME,
                zone_id TEXT,
                dwell_ms INTEGER,
                is_staff BOOLEAN,
                confidence REAL,
                metadata TEXT
            )
        """)
        c.execute("CREATE INDEX IF NOT EXISTS idx_store_ts ON events(store_id, timestamp)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_visitor ON events(visitor_id)")
        self.conn.commit()

    def ingest(self, events: Iterable[StoreEvent]) -> IngestResult:
        accepted = 0
        duplicates = 0
        
        c = self.conn.cursor()
        import json
        
        for event in events:
            try:
                c.execute("""
                    INSERT INTO events (
                        event_id, store_id, camera_id, visitor_id, event_type, 
                        timestamp, zone_id, dwell_ms, is_staff, confidence, metadata
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    event.event_id, event.store_id, event.camera_id, event.visitor_id, 
                    event.event_type.value, event.timestamp.isoformat(), event.zone_id, 
                    event.dwell_ms, event.is_staff, event.confidence, json.dumps(event.metadata)
                ))
                accepted += 1
            except sqlite3.IntegrityError:
                duplicates += 1
                
        self.conn.commit()
        
        c.execute("SELECT COUNT(*) FROM events")
        total_seen = c.fetchone()[0]

        return IngestResult(
            accepted=accepted,
            duplicates=duplicates,
            total_seen=total_seen,
        )
