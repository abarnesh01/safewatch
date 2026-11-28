# SafeWatch Technical Report: Architecture, Evaluation, and Responsible Use

**Status:** engineering design report; not a claim of validated detection quality or legal compliance. **Performance and accuracy are NOT EVALUATED** because no fixed, labeled evaluation set or target-hardware run is included in this repository.

## Abstract

SafeWatch is a modular prototype for CCTV/video analysis. The implementation includes frame capture, YOLO person detection, MediaPipe pose estimation, optical-flow features, temporal behavior rules, incident persistence, optional notifications, and separate API/dashboard applications. This report distinguishes code modules from connected runtime behavior, documents a reproducible evaluation contract, and highlights deployment safeguards required before real-world use.

## Motivation and research questions

The system is intended as an experimental platform for examining whether temporal evidence and multiple visual signals can reduce nuisance alerts without unacceptable latency or privacy exposure. Candidate research questions include: (1) how do rule-based threat signals compare with temporal classifiers on camera/site-held-out video? (2) what is the false-alarm burden per camera-hour? (3) how does throughput vary by compute platform and stream count? (4) what information leaks through snapshots and incident exports after redaction?

These are proposed questions, not results established by this repository.

## Method and implemented system

The entrypoint `main.py` loads the YAML configuration and constructs stream, detector, pose, optical-flow, threat, database, alert, and optional intelligence components. For each sampled camera frame, person boxes are generated; pose and flow analysis feed rule detectors and temporal threat processing. Threat reports are persisted and dispatched through `AlertManager`. The API (`api/`) and Streamlit dashboard (`dashboard/`) are separate applications and do not share an automatically supervised process lifecycle.

The `Person` data contract uses `bbox=(x1,y1,x2,y2)`. Face-recognition sampling now uses a per-camera frame counter rather than the global FPS counter, which is reset for telemetry. Pose configuration is read from the `pose` section. The action verification call uses a pose sequence, matching the classifier interface. The modules for fusion, face identity, heatmaps, risk analytics and cloud synchronization are not all connected to the final runtime threat score; their existence must not be described as live end-to-end fusion.

The detector's built-in IoU tracker is not camera-scoped and uses frame-local numeric IDs. Several threat state stores are likewise not isolated by camera. Therefore, concurrent/multi-camera correctness is not established. A next architectural step is to key tracking, pose history, velocity history, detector state, and classifier memory by a stable `(camera_id, person_id)` identity or give each camera isolated component instances.

## Privacy and security design decisions

The default configured privacy mode is `PUBLIC`, which blurs the full detected person region in alert/snapshot frames. The detector has person boxes rather than face boxes, so this is a coarse person-region redaction, not a face-specific privacy guarantee. It is applied at the alert-frame boundary after inference; raw frames are still used internally for analysis. Other output surfaces (recording, API, dashboard, forensic bundles, caches and backups) require independent review and tests.

Predictable administrator credentials have been removed from checked-in configuration. Dashboard bootstrap now requires explicit credentials; production config rejects a missing/short secret or missing/weak admin credentials. This is not a substitute for API authorization: FastAPI routes and WebSocket access remain inadequately protected, and the API must not be Internet-exposed. Biometric embeddings remain sensitive data and currently lack encryption-at-rest and comprehensive lifecycle controls. Do not enable watchlists without explicit governance, access restrictions, deletion/retention controls, and a documented lawful deployment basis. No claim of GDPR/CCPA or other legal compliance is made.

## Reproducible evaluation protocol

### Data governance and splits

Record dataset name/version, source URL or acquisition record, license/permissions, consent/notice status, camera/site/time metadata, labeling guide, annotator agreement, and hashes. Split by source video and preferably by camera/site to prevent adjacent-frame leakage. Use training data for fitting; validation data for thresholds/model selection; reserve test data for a single final evaluation. Never tune thresholds or choose models from test results.

### Metrics and measurement

The CLI `evaluation/evaluate.py` consumes JSONL records with aligned `truth_labels` and `predicted_labels`, `camera_hours`, and optional observed performance/privacy values. It reports per-class precision/recall/F1, confusion matrix, false alarms per camera-hour, and means for the supplied latency, FPS, CPU, GPU, memory and redaction counts. It returns `null` if no valid measurement is supplied and reports sample counts so missing metrics are visible. Align label ontology and event-level matching rules before interpreting the result; the current simple evaluator treats aligned labels as clip-level pairs and does not implement temporal IoU or event matching.

A valid experiment should additionally publish frozen config/model hashes, random seeds, package/runtime versions, hardware and power mode, camera count/resolution/FPS, warm-up duration, repeated runs, confidence intervals, and failure/reconnect scenarios. Profile both end-to-end and component latency. Report metric denominators, class support, and camera-hours.

### Current evidence

The evaluator's behavior is covered with unit tests on synthetic examples only. These tests validate metric arithmetic and missing-data semantics; they are not model-performance evidence. There are no SafeWatch benchmark numbers in this report. Real precision, recall, F1, false alarms/hour, FPS, latency, CPU/GPU use, memory use, and redaction coverage remain **NOT EVALUATED**.

## Reliability and deployment findings

The initial repository audit found that Docker's main process starts only the core engine although Compose publishes API/dashboard ports; several API routes return placeholder data; API authorization and upload hardening are incomplete; a dashboard import path needed correction; and a critical-alert video export referenced an undefined frame packet. Alert processing already persisted incidents, while the main loop also persisted them, allowing duplicates; that duplicate path was removed. The optional video buffer is now an explicit argument rather than an undefined global, but the current main pipeline does not supply such a buffer, so automated critical video export is not established.

Database queue shutdown/error visibility, singleton path behavior, retention wiring, associated-file deletion, dependency pinning, service health checks, and camera-scoped state remain open engineering work. Tests requiring OpenCV/Loguru/model dependencies could not run in the initial environment because those dependencies were absent. This report distinguishes those environment limitations from test failures.

## Limitations and risks

Rule-based events are not calibrated probabilities. Camera angle, occlusion, lighting, distance, frame rate, crowded scenes, environment, and population shifts can change behavior. The code may miss real events or generate false alarms. Identity/watchlist use creates additional biometric risks. API/UI output and raw-frame storage boundaries are not uniformly protected. Model auto-download/version drift and unpinned dependencies weaken reproducibility. Human operators must independently verify any alert.

## Future experiments

1. Build a consented, documented dataset with site-level splits and explicit event-matching rules.
2. Compare baseline rules, optical-flow/pose fusion, and temporal sequence models under a validation-only threshold-selection protocol.
3. Evaluate cross-camera contamination and person-ID switches with isolated versus shared per-camera state.
4. Measure event-level false alarms per camera-hour, calibration, and subgroup error under lighting/occlusion shifts.
5. Benchmark single/multiple cameras, reconnects, CPU/GPU hardware, and cold/warm inference latency.
6. Test redaction coverage across every output/storage path with adversarial visual inspection and automated face/person-region coverage checks.
7. Conduct security review and threat modeling before enabling API access, biometric enrollment, remote alerts, or public deployment.
