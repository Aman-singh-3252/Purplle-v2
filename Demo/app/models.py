from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class EventType(str, Enum):
    ENTRY = "ENTRY"
    EXIT = "EXIT"
    ZONE_ENTER = "ZONE_ENTER"
    ZONE_EXIT = "ZONE_EXIT"
    ZONE_DWELL = "ZONE_DWELL"
    BILLING_QUEUE_JOIN = "BILLING_QUEUE_JOIN"
    BILLING_QUEUE_ABANDON = "BILLING_QUEUE_ABANDON"
    REENTRY = "REENTRY"


class StoreEvent(BaseModel):
    event_id: str = Field(..., min_length=1)
    store_id: str = Field(..., min_length=1)
    camera_id: str = Field(..., min_length=1)
    visitor_id: str = Field(..., min_length=1)
    event_type: EventType
    timestamp: datetime
    zone_id: Optional[str] = None
    dwell_ms: int = 0
    is_staff: bool = False
    confidence: float = Field(ge=0.0, le=1.0)
    metadata: dict[str, Any] = Field(default_factory=dict)

# Alias Event for external convenience as requested
Event = StoreEvent

# ----------------------------------------------------
# Phase 0: Internal Data Models
# ----------------------------------------------------

class Visitor(BaseModel):
    visitor_id: str
    is_staff: bool = False
    first_seen: datetime
    last_seen: datetime

class ZoneVisit(BaseModel):
    zone_id: str
    entered_at: datetime
    exited_at: Optional[datetime] = None
    total_dwell_ms: int = 0

class Transaction(BaseModel):
    transaction_id: str
    store_id: str
    timestamp: datetime
    basket_value_inr: float

class Session(BaseModel):
    visitor_id: str
    store_id: str
    entry_time: datetime
    exit_time: Optional[datetime] = None
    zone_visits: list[ZoneVisit] = Field(default_factory=list)
    transaction: Optional[Transaction] = None

class Store(BaseModel):
    store_id: str
    city: str
    open_hours: str
    cameras: list[str] = Field(default_factory=list)
    zones: list[str] = Field(default_factory=list)


class IngestResult(BaseModel):
    accepted: int
    duplicates: int
    total_seen: int
    failed: int = 0
    errors: list[dict] = Field(default_factory=list)


class MetricSnapshot(BaseModel):
    unique_visitors: int
    conversion_rate: float
    avg_dwell_per_zone: dict[str, float]
    queue_depth: int
    abandonment_rate: float


class FunnelSnapshot(BaseModel):
    entered: int
    zone_visited: int
    billing_queue: int
    purchased: int
    drop_off_percentages: dict[str, float]


class HeatmapData(BaseModel):
    zone_id: str
    visit_frequency: int
    avg_dwell: float
    normalized_score: float

class HeatmapResponse(BaseModel):
    data_confidence: bool
    heatmap: list[HeatmapData]

class Anomaly(BaseModel):
    name: str
    severity: str
    message: str
    suggested_action: str
    snapshot_base64: Optional[str] = None
