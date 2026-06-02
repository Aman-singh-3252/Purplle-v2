import uuid
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field
import json
from datetime import datetime

class EventType(str, Enum):
    ENTRY = "ENTRY"
    EXIT = "EXIT"
    ZONE_ENTER = "ZONE_ENTER"
    ZONE_EXIT = "ZONE_EXIT"
    ZONE_DWELL = "ZONE_DWELL"
    BILLING_QUEUE_JOIN = "BILLING_QUEUE_JOIN"
    BILLING_QUEUE_ABANDON = "BILLING_QUEUE_ABANDON"
    REENTRY = "REENTRY"

class EventMetadata(BaseModel):
    queue_depth: Optional[int] = None
    sku_zone: Optional[str] = None
    snapshot_base64: Optional[str] = None
    session_seq: int

class Event(BaseModel):
    event_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    store_id: str
    camera_id: str
    visitor_id: str
    event_type: EventType
    timestamp: str
    zone_id: Optional[str] = None
    dwell_ms: int = 0
    is_staff: bool = False
    confidence: float
    metadata: EventMetadata

class EventEmitter:
    def __init__(self, output_file: str):
        self.output_file = output_file
        # Touch file to ensure it exists without truncating it
        with open(self.output_file, 'a') as f:
            pass

    def emit(self, event: Event):
        with open(self.output_file, 'a') as f:
            f.write(event.model_dump_json() + '\n')
