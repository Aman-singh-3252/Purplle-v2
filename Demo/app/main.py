from fastapi import FastAPI, HTTPException
from typing import Any

from app.anomalies import detect_anomalies
from app.funnel import compute_funnel
from app.health import healthcheck
from app.ingestion import EventStore
from app.metrics import compute_metrics, compute_heatmap
from app.models import Anomaly, FunnelSnapshot, IngestResult, MetricSnapshot, StoreEvent, HeatmapResponse


from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="Store Intelligence API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

store = EventStore()


@app.get("/health")
def health() -> dict[str, Any]:
    return healthcheck(store)

from pydantic import ValidationError

@app.post("/events/ingest", response_model=IngestResult)
def ingest_events(events: list[dict]) -> IngestResult:
    if len(events) > 500:
        raise HTTPException(status_code=400, detail="Batch size exceeds maximum of 500 events.")
        
    valid_events = []
    errors = []
    
    for idx, evt in enumerate(events):
        try:
            valid_events.append(StoreEvent.model_validate(evt))
        except ValidationError as e:
            # Create a serializable representation of the errors
            errors.append({
                "index": idx,
                "event_id": evt.get("event_id"),
                "details": str(e)
            })
            
    result = store.ingest(valid_events)
    result.failed = len(errors)
    result.errors = errors
    
    return result


@app.get("/stores/{store_id}/metrics", response_model=MetricSnapshot)
def metrics(store_id: str) -> MetricSnapshot:
    return compute_metrics(store, store_id)


@app.get("/stores/{store_id}/funnel", response_model=FunnelSnapshot)
def funnel(store_id: str) -> FunnelSnapshot:
    return compute_funnel(store, store_id)


@app.get("/stores/{store_id}/heatmap", response_model=HeatmapResponse)
def heatmap(store_id: str) -> HeatmapResponse:
    return compute_heatmap(store, store_id)


@app.get("/stores/{store_id}/anomalies", response_model=list[Anomaly])
def anomalies(store_id: str) -> list[Anomaly]:
    return detect_anomalies(store, store_id)
