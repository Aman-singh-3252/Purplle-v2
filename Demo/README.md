# Store Intelligence

Store Intelligence turns raw retail video clips into structured behavioural events and serves real-time store metrics, funnels, and anomaly detection through a FastAPI application.

## 🚀 Setup & Run (in 5 commands)

1. **Clone the repository:**
   ```bash
   git clone <your-repo-link>
   cd store-intelligence
   ```

2. **Start the Intelligence API (Background):**
   ```bash
   docker compose up -d --build
   ```
   *(The API will be available at `http://localhost:8000`)*

3. **Install Pipeline Dependencies (Local Python):**
   ```bash
   pip install -r pipeline/requirements.txt
   ```
   *(Note: For this challenge, we are using standard library tools to mock the ML pipeline to reduce local setup time, so requirements might be minimal)*

4. **Run the Detection Pipeline:**
   ```bash
   cd pipeline
   ./run.sh
   ```
   *(This processes the CCTV clips and generates the `events.jsonl` output stream).*

5. **Start the Live Web Dashboard! (Bonus Part E):**
   Open `frontend/index.html` in your web browser. 
   Then, in your terminal, run the stream simulator to watch the dashboard populate in real time:
   ```bash
   python simulate_stream.py
   ```

---

## 🏗️ Architecture

- **`pipeline/`**: The Detection Layer. Simulates processing `CCTV Footage` through an ML model (like YOLOv8 + ByteTrack) to generate JSON structured state-change events (e.g., `ENTRY`, `ZONE_DWELL`, `BILLING_QUEUE_JOIN`).
- **`app/`**: The Intelligence API. A FastAPI REST interface that uses SQLite to robustly aggregate incoming events, correlate them with POS transaction windows, and serve real-time analytics.

### API Endpoints
- `POST /events/ingest`: Accepts a batch of events (idempotent).
- `GET /stores/{id}/metrics`: Returns unique visitors, conversion rate, zone dwell, and queue depth.
- `GET /stores/{id}/funnel`: Returns funnel drop-off stats.
- `GET /stores/{id}/heatmap`: Returns normalized zone frequency for UI overlays.
- `GET /stores/{id}/anomalies`: Identifies queue spikes, conversion drops, or dead zones.
- `GET /health`: System status and stale feed detection.

---

## 🧠 Tests & AI Choices

To run unit tests locally (verifying idempotency, funnels, anomalies):
```bash
pip install fastapi uvicorn pydantic pytest pandas requests
pytest tests/
```
Tests include AI prompt documentation directly at the top of the files.

For full architecture details and rationale regarding the selected detection models and event schemas, refer to:
- `docs/DESIGN.md`
- `docs/CHOICES.md`
# Demo
