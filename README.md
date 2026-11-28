# SafeWatch

SafeWatch is a modular Python prototype for analyzing CCTV/video frames for person detections and rule-based behavioral threat signals. It combines camera capture, YOLO-based person detection, MediaPipe pose estimation, optical-flow analysis, temporal rule detectors, SQLite incident logging, a Streamlit dashboard, and a FastAPI service. The repository contains optional face-recognition/watchlist modules; those are sensitive capabilities and should remain disabled unless deployment has an approved purpose, lawful basis, notice/consent process, access controls, and a documented retention policy.

SafeWatch is research software, not a certified safety product. It must not be used as the sole basis for security, employment, law-enforcement, or other consequential decisions. Alerts require trained human review. Detector confidence/rule scores and the heuristic fusion outputs are not validated or calibrated probabilities. No legal compliance or detection-accuracy claim is made here.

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

The main loop is in `main.py`. Detection uses local per-process models. PersonDetector tracking IDs and PoseEstimator smoothing histories are camera-scoped. The main runtime owns a separate ThreatEngine per camera. Other classifier state and full runtime isolation still need multi-camera integration validation. `FusionEngine`, risk/heatmap, face matching and cloud sync packages exist, but not all are connected to the live threat decision path. Do not interpret a module's presence as an end-to-end feature.

The API and dashboard are separate entry points. Compose declares core, API, and dashboard services separately and does not publish host ports by default. Services communicate on the internal Compose network; use a reviewed trusted reverse proxy for external access.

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

Biometric matching is disabled by default (`privacy.biometric_enabled: false`). Watchlist API enrollment also requires SAFEWATCH_BIOMETRIC_ENABLED=true and an admin token.

Privacy modes in `config.yaml`:

- `PUBLIC`: blur the full detected person region in alert/snapshot frames.
- `INTERNAL`: blur people whose identity is unknown or marked Visitor.
- `SECURITY_ONLY`: no redaction; core startup fails unless `SAFEWATCH_SECURITY_ONLY_AUTHORIZED=true` is explicitly set after review. This flag is an operator acknowledgment, not an access-control system; keep unredacted outputs on trusted, access-controlled paths.

The detector produces person boxes, not dedicated face boxes. Redaction blurs the full person region on alert/snapshot frames only. Raw recordings and dashboard frame paths have not been comprehensively tested for redaction. API video retrieval is disabled pending authorized, privacy-safe handling. No claim of complete privacy protection is made.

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
SAFEWATCH_API_TOKENS='[{"token":"REPLACE_WITH_A_LONG_RANDOM_SECRET","subject":"operator-1","role":"admin"}]' uvicorn api.server:app --host 127.0.0.1 --port 8000
```

Protected API routes require bearer tokens configured in SAFEWATCH_API_TOKENS (JSON entries with token, subject, and viewer/operator/admin role). Set SAFEWATCH_CORS_ORIGINS to exact allowed origins. WebSocket clients send an initial {"type":"auth","token":"..."} message. API throttling is process-local. Some routes still return placeholder data. Dashboard session authentication is distinct and does not protect the API. Keep services internal or behind a reviewed trusted proxy.

## API and dashboard

The API is defined in `api/server.py`, with route packages in `api/routes/`. The Streamlit dashboard is in `dashboard/app.py`. The API health endpoint is a basic process-level check, not evidence that the camera, detector, or database is healthy. Several routes remain scaffolding/placeholders; validate any returned records against the database before operational use.

## Tests

Run dependency-light evaluator and API authentication-helper tests with:

```bash
python -m unittest tests.test_api_security tests.test_evaluation -v
```

Run all repository tests after installing compatible project dependencies:

```bash
python -m unittest discover -s tests -v
```

The two-camera tracker, bbox-pixel privacy, SQLite worker, and synthetic threat tests require optional OpenCV/Loguru project dependencies and are skipped when those are unavailable. No complete API CORS/WebSocket integration test has run in this dependency-limited environment.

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

Incident metadata and face-related tables are stored in SQLite. Biometric embeddings and identity-linked events are sensitive personal data; the current implementation does not provide encryption-at-rest or complete, audited lifecycle controls. The core's configured database retention pass deletes expired incident, audit, system-log, face-event, and heatmap rows and then removes incident evidence only when its resolved path is inside the snapshots or recordings roots. It does not delete watchlist embeddings or operator-feedback rows, and out-of-root evidence paths are intentionally not unlinked; failures may therefore leave orphaned files. Before deployment, define retention per data category, test deletion of both records and associated files, restrict access, audit access/export/deletion, secure backups, and provide a documented subject deletion process.

Obtain required permissions and provide notice before recording. Assess applicable laws with qualified counsel; this project does not claim compliance with GDPR, CCPA, or any other regime. Avoid face recognition where less intrusive methods suffice. Evaluate demographic and environmental performance, false alarms, camera placement, lighting, occlusion, and adversarial failure. Maintain human review and an incident appeal/correction process.

## Known limitations

- API bearer authentication, role checks, basic throttling, CORS allowlisting, and WebSocket first-message authentication are implemented; throttling is process-local and some routes remain placeholders.
- Several API/dashboard routes are placeholders; Compose defines the core, API, and dashboard separately with no host-published ports by default.
- Person and pose histories and main-loop threat-engine state are camera-scoped; full multi-camera integration has not been run.
- Fusion, face recognition, analytics, active-learning, and cloud-sync modules are not all connected to runtime decisions.
- Person-region blur is coarse and wired for alert/snapshot output; raw recordings/dashboard paths are not proven redacted, and API video retrieval is disabled.
- SQLite write-worker failure accounting and orderly drain/shutdown were hardened; retention still excludes watchlists and operator-feedback rows and cannot guarantee deletion for media paths outside approved roots.
- Requirements are not pinned. CPU/GPU portability and realistic camera resilience are not demonstrated here.
- No performance, accuracy, privacy-coverage, or fairness metrics have been measured for a documented dataset/hardware setup.

## Suggested research experiments

1. Compare rule-only threat detection with held-out temporal sequence models, reporting per-class precision/recall/F1 and false alarms per camera-hour.
2. Evaluate per-camera tracker isolation and detector-state reset strategies on multi-camera videos with overlapping scene coordinates.
3. Perform threshold calibration on validation-only data and report reliability diagrams, expected calibration error, and confidence-stratified errors.
4. Measure latency/FPS/CPU/GPU/memory across CPU and supported GPU setups under one, several, and reconnecting streams.
5. Audit privacy redaction coverage and leakage on snapshots, video evidence, dashboard/API responses, caches, and backups.
6. Conduct camera/site-level generalization and subgroup error analyses before any deployment decision.

### Container deployment notes

Compose is CPU-safe by default and has no `ports:` mappings; the API and dashboard are reachable only to peer services on the private Compose network. To expose a service, add an explicit, reviewed host mapping (prefer loopback-only plus an authenticated TLS reverse proxy) in a deployment override. Do not publish the API or dashboard directly to an untrusted network. The API requires its own token configuration; Streamlit dashboard login remains a separate authentication boundary.

NVIDIA acceleration is optional, not required for CPU use. To enable it, install a compatible NVIDIA Container Toolkit/runtime and compatible PyTorch/ONNX Runtime/CUDA packages, then explicitly configure the core service's GPU device reservation using the Compose version supported by the host. Verify GPU visibility and model runtime on that host; this repository has not measured or validated GPU deployment performance.
