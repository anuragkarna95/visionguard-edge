# VisionGuard Edge

**Real-Time Industrial Vision, Unsupervised Anomaly Detection & Deterministic PLC Automation MVP**

VisionGuard Edge is an edge-native quality inspection and line-automation platform built for factory floors. It combines an unsupervised **PatchCore** anomaly detector (`timm` WideResNet50-2 → ONNX → OpenVINO / ONNXRuntime), a **sub-10ms PLC rejector controller** (Modbus TCP, USB Serial relay, or simulated GPIO), **secondary optical inspection** (strided OCR, item counting, mm dimensional tolerance), **asynchronous VLM root-cause escalation**, and a high-contrast dark-mode **Industrial HMI Dashboard**.

---

## Architecture

```mermaid
flowchart LR
    CAM["Camera / RTSP / Folder / Synthetic Conveyor"] --> FG["Zero-Backlog FrameGrabber"]
    FG --> PC["PatchCore Engine\n(WideResNet50-2 -> ONNX -> OpenVINO/ORT)"]
    FG --> SEC["Secondary Inspector\n(Strided OCR + OpenCV Count/mm)"]
    PC --> DEC{"Score >= Threshold?"}
    DEC -- "Yes (Reject)" --> PLC["PLCController (<10ms)\nModbus TCP / USB Serial / Sim GPIO"]
    DEC -- "Yes (Snapshot)" --> ALERT["Async Alert Dispatcher\n(Telegram / WhatsApp <2s)"]
    DEC -- "Uncertain (0.45-0.75)" --> VLM["Async VLM Escalation\n(Gemini / Ollama -> Active Learning)"]
    PC & SEC & PLC --> DB[("SQLite WAL\nInspections, Defects, 8h OEE")]
    PC & SEC --> WS["FastAPI WS /ws/stream"] --> HMI["Dark-Mode Industrial HMI"]
```

## Key Capabilities

- **Unsupervised PatchCore Anomaly Detection (`backend/engine.py`)**
  - Extracts multi-scale `layer2 + layer3` features from `timm` `wide_resnet50_2`, projects to 256-D L2-normalized patch embeddings, and exports to ONNX compiled with **OpenVINO CPU** (with **ONNXRuntime** fallback).
  - **1-Click Line Calibration (`calibrate_line`)**: Builds a greedy k-center coreset memory bank from 20–30 golden normal images in under 2 minutes, calibrates `0.0–1.0` score normalization, and generates pixel-level heatmaps + defect bounding boxes.
- **Deterministic Sub-10ms PLC Rejector (`backend/plc_trigger.py`)**
  - Supports `MODBUS_TCP` (`pymodbus`), `USB_SERIAL` (`pyserial` 1-ch relay), and `SIMULATED` GPIO fallback.
  - Energizes coil `0x01` immediately on reject and uses a dedicated non-blocking background worker thread to de-energize after `PLC_PULSE_MS`.
- **Secondary Inspection (`SecondaryInspector`)**
  - Strided OCR (every 10 frames) for batch/lot and expiry regex validation, plus per-frame OpenCV item counting and millimeter dimensional tolerance checks.
- **VLM Root-Cause Escalation & Active Learning**
  - Uncertain detections (`0.45–0.75`) are asynchronously sent to an OpenAI-compatible Gemini or Ollama endpoint for structured JSON root-cause analysis and saved with crops + labels to `data/active_learning/`.
- **Thread-Safe SQLite WAL & Shift OEE (`backend/database.py`)**
  - Tracks every inspection, defect, VLM diagnosis, and rolling 8-hour Shift OEE (Total, Yield %, Rejected, Avg Inference ms, Avg PLC ms).
- **Industrial HMI Dashboard (`frontend/index.html`)**
  - Live WebSocket feed with HUD overlay, PASS/FAIL badge, sensitivity slider, PLC Test Rejector button, 1-click "Calibrate New SKU" wizard, Shift OEE cards, and Live Defect Gallery.

---

## Quickstart (Local)

```bash
# 1. Create virtual environment (Python 3.11 or 3.12 recommended)
python3.12 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 3. Configure environment
cp .env.example .env

# 4. Run VisionGuard Edge
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

Open the live HMI Dashboard at **http://localhost:8000**.  
*(If no physical webcam is attached, VisionGuard Edge automatically falls back to its built-in realistic synthetic industrial conveyor stream.)*

## Quickstart (Docker)

```bash
cp .env.example .env
docker compose up --build
```

---

## REST & WebSocket API

| Endpoint | Method | Description |
| --- | --- | --- |
| `/` | `GET` | Industrial HMI Dashboard |
| `/ws/stream` | `WS` | Live annotated JPEG stream + inspection telemetry |
| `/api/status` | `GET` | System, camera, engine, PLC, and OEE status |
| `/api/config/threshold` | `POST` | Update live anomaly & critical thresholds |
| `/api/config/source` | `POST` | Hot-switch camera source (`0`, `rtsp://...`, path, `synthetic`) |
| `/api/plc/test` | `POST` | Trigger manual PLC rejector pulse (`0x01`) |
| `/api/calibrate/capture` | `POST` | Auto-capture N golden normal frames for an SKU |
| `/api/calibrate/train` | `POST` | Train & hot-deploy greedy k-center coreset for an SKU |
| `/api/calibrate/status` | `GET` | Poll capture & calibration progress |
| `/api/oee` | `GET` | 8-hour Shift OEE telemetry |
| `/api/oee/reset` | `POST` | Reset current shift OEE window |
| `/api/defects` | `GET` | Recent defects with VLM root-cause metadata |
| `/static/defects/{filename}` | `GET` | Captured defect JPEG snapshots |

---

## MVTec AD Benchmarking

Evaluate Image AUROC, F1, average latency (ms), and FPS on any MVTec AD category using 30 golden training images:

```bash
.venv/bin/python scripts/benchmark_mvtec.py --dataset-dir /path/to/mvtec_ad/bottle
```

---

## Project Structure

```text
.
├── backend/
│   ├── alerts.py        # Async Telegram / WhatsApp defect alert dispatcher
│   ├── config.py        # Pydantic Settings runtime configuration
│   ├── database.py      # Thread-safe SQLite (WAL) & 8-hour Shift OEE
│   ├── engine.py        # PatchCore (WideResNet50-2 ONNX/OpenVINO), OCR/CV, VLM hook
│   ├── main.py          # FastAPI app, zero-backlog FrameGrabber, WS/REST routes
│   └── plc_trigger.py   # Sub-10ms Modbus TCP / USB Serial / Simulated PLC controller
├── frontend/
│   └── index.html       # Dark-mode Industrial HMI Dashboard (Tailwind + Vanilla JS)
├── scripts/
│   └── benchmark_mvtec.py
├── data/                # Runtime artifacts (gitignored)
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env.example
```
