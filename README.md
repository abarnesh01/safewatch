# SafeWatch

SafeWatch is a modular Python prototype for analyzing CCTV/video frames for person detections and rule-based behavioral threat signals. It combines camera capture, YOLO-based person detection, MediaPipe pose estimation, optical-flow analysis, temporal rule detectors, SQLite incident logging, a Streamlit dashboard, and a FastAPI service. The repository contains optional face-recognition/watchlist modules; those are sensitive capabilities and should remain disabled unless deployment has an approved purpose, lawful basis, notice/consent process, access controls, and a documented retention policy.

SafeWatch is research software, not a certified safety product. It must not be used as the sole basis for security, employment, law-enforcement, or other consequential decisions. Alerts require trained human review. No legal compliance or detection-accuracy claim is made here.

## Problem and research motivation

Video monitoring systems can generate many low-value alerts and can expose more personal data than an operational purpose requires. SafeWatch provides a codebase in which researchers can study temporal behavior rules, multi-signal fusion, alert burden, runtime performance, and privacy-aware evidence handling. It does not currently ship benchmark results or a validated, calibrated model for any threat class.

## Implemented architecture

```text
Configured camera/video source
  -> CameraStream / FrameSampler
  -> PersonDetector (YOLO, local IoU tracker)
  -> PoseEstimator + OpticalFlowAnalyzer
  -> VelocityTracker + threat rule detectors
  -> ThreatEngine (temporal confirmation / correlation)
  -> AlertManager -> SQLite incident log, optional snapshot/alerts
  -> FastAPI routes and Streamlit dashboard (separate processes)
```

The main loop is in `main.py`. Detection uses local per-process models. The implemented PersonDetector tracker and several temporal detector/classifier states are process-level; camera-scoped isolation is incomplete and multi-camera identity/state contamination remains a limitation. `FusionEngine`, risk/heatmap, face matching and cloud sync packages exist, but not all are connected to the live threat decision path. Do not interpret a module's presence as an end-to-end feature.

The API and dashboard are separate entry points. The current Docker image starts `main.py`; Compose's published API/dashboard ports do not by themselves start Uvicorn or Streamlit. Start those services explicitly as described below until deployment orchestration is corrected.

## Installation

Use Python 3.10 or a project-compatible environment. Heavy computer-vision dependencies can vary by OS, CUDA runtime, and Python version, so validate the compatible package wheels for your platform before installation. The dependency manifests are currently unpinned; fully reproducible binary environments are not yet guaranteed.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
```

CPU-only and NVIDIA GPU environments may require different PyTorch/ONNX Runtime wheels. `req_no_torch.txt` is a reduced alternative manifest but is not a lock file. Never commit `.env`, credentials, embeddings, private watchlists, video, snapshots, or datasets.

## Configuration and credentials

Edit `config.yaml` for camera sources, detection, pose, threats, alerts, storage, and privacy mode. Camera sources can be local device indexes or RTSP URLs; protect RTSP credentials and avoid putting them in Git. Model assets must exist at their configured paths. Pose options are read from the `pose` section.

For dashboard authentication, set explicit `DEFAULT_ADMIN_USER` and `DEFAULT_ADMIN_PASS` values in the environment before first startup. No predictable admin account is created when these are absent. For production, `SAFEWATCH_SECRET_KEY` must be a unique secret of at least 32 characters, and an explicit admin username and password of at least 12 characters are required by `ConfigManager`. Rotate secrets through an operationally controlled process; do not copy example placeholders into production.

Privacy modes in `config.yaml`:

- `PUBLIC`: blur the full detected person region in alert/snapshot frames.
- `INTERNAL`: blur people whose identity is unknown or marked Visitor.
- `SECURITY_ONLY`: no redaction; restrict outputs and access accordingly.

The detector produces person boxes, not dedicated face boxes. The current redaction therefore blurs the full person region, and it is wired to the alert/snapshot frame path. It does not establish privacy coverage for every API, recording, dashboard, or forensic export path. Test and verify the exact output boundary used in your deployment.

## Running

Core analysis (requires a valid camera configuration and model/dependencies):

```bash
python main.py
```

Dashboard (separate terminal):

```bash
streamlit run dashboard/app.py --server.port 8501
```

API (separate terminal):

```bash
uvicorn api.server:app --host 127.0.0.1 --port 8000
```

The API currently has incomplete endpoint security and includes placeholder data in some routes. Bind only to a trusted local network and do not expose it to the public Internet until authentication/authorization, origin restrictions, upload validation, and truthful DB-backed responses are completed. The WebSocket endpoint also needs access control. The dashboard's session login does not automatically protect the API.

## API and dashboard

The API is defined in `api/server.py`, with route packages in `api/routes/`. The Streamlit dashboard is in `dashboard/app.py`. The API health endpoint is a basic process-level check, not evidence that the camera, detector, or database is healthy. Several routes remain scaffolding/placeholders; validate any returned records against the database before operational use.

## Tests

Run the dependency-light evaluation tests with:

```bash
python -m unittest tests.test_evaluation -v
```

Run all repository tests after installing compatible project dependencies:

```bash
python -m unittest discover -s tests -v
```

Some existing detector/capture/alert tests require OpenCV, Loguru, MediaPipe, and other packages. Existing tests are not yet a comprehensive integration suite; the detector suite contains a vacuous assertion and needs stronger positive/negative behavioral scenarios.

## Evaluation methodology

The offline framework in `evaluation/evaluate.py` computes per-class precision, recall and F1, a confusion matrix, false alarms per camera-hour, and means for supplied latency/FPS/CPU/GPU/memory observations plus privacy redaction coverage. Unavailable metrics are emitted as `null`; the tool does not invent measurements.

Input is JSON Lines with one record per evaluated clip, for example:

```json
{"camera_id":"cam-a","camera_hours":0.5,"truth_labels":["fall","normal"],"predicted_labels":["fall","normal"],"latency_ms":31.2,"fps":18.4,"cpu_percent":42.0,"memory_mb":812,"privacy_eligible_regions":20,"privacy_redacted_regions":20}
```

Example invocation:

```bash
python -m evaluation.evaluate results/test_predictions.jsonl --output results/metrics.json
```

Freeze model weights, config, thresholds and seeds using validation data only. Keep training, validation and test splits disjoint at the source-video/camera/site level to avoid frame leakage. Tune only on training/validation data; run the test split once for final reporting. Record source/dataset license and consent, split manifests, hashes, model versions, hardware, software environment, random seeds, and exact commands. Collect latency/FPS/resources on the target device under a declared workload. The repository currently contains no validated prediction dataset or benchmark report: precision, recall, F1, false alarms/hour, runtime and redaction coverage are **NOT EVALUATED** for SafeWatch as a product.

## Data, retention and responsible use

Incident metadata and face-related tables are stored in SQLite. Biometric embeddings and identity-linked events are sensitive personal data; the current implementation does not provide encryption-at-rest or complete, audited lifecycle controls. Retention routines are inconsistent and not all are wired into the running app. Before deployment, define retention per data category, test deletion of both records and associated files, restrict access, audit access/export/deletion, secure backups, and provide a documented subject deletion process.

Obtain required permissions and provide notice before recording. Assess applicable laws with qualified counsel; this project does not claim compliance with GDPR, CCPA, or any other regime. Avoid face recognition where less intrusive methods suffice. Evaluate demographic and environmental performance, false alarms, camera placement, lighting, occlusion, and adversarial failure. Maintain human review and an incident appeal/correction process.

## Known limitations

- API authentication/authorization and WebSocket access controls are incomplete; uploads need strict limits and validation.
- Several API/dashboard routes are placeholders; Compose/Docker do not start all promised services.
- Person tracking and temporal detector/classifier state are not fully camera-scoped.
- Fusion, face recognition, analytics, active-learning, and cloud-sync modules are not all connected to runtime decisions.
- Person-region blur is coarse and only wired for the alert/snapshot path; other raw-frame outputs require separate review.
- SQLite singleton/write-worker lifecycle, retention, and file-evidence cleanup need further hardening.
- Requirements are not pinned. CPU/GPU portability and realistic camera resilience are not demonstrated here.
- No performance, accuracy, privacy-coverage, or fairness metrics have been measured for a documented dataset/hardware setup.

## Suggested research experiments

1. Compare rule-only threat detection with held-out temporal sequence models, reporting per-class precision/recall/F1 and false alarms per camera-hour.
2. Evaluate per-camera tracker isolation and detector-state reset strategies on multi-camera videos with overlapping scene coordinates.
3. Perform threshold calibration on validation-only data and report reliability diagrams, expected calibration error, and confidence-stratified errors.
4. Measure latency/FPS/CPU/GPU/memory across CPU and supported GPU setups under one, several, and reconnecting streams.
5. Audit privacy redaction coverage and leakage on snapshots, video evidence, dashboard/API responses, caches, and backups.
6. Conduct camera/site-level generalization and subgroup error analyses before any deployment decision.
