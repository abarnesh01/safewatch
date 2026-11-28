"""
SafeWatch — AI-Powered CCTV Threat Detection System
Main entry point for the enterprise production build.
"""

import asyncio
import signal
import sys
import os
import yaml
import time
import psutil
import threading
from pathlib import Path
from loguru import logger
from utils.runtime_isolation import RuntimePath

from database.db_manager import DatabaseManager
from database.incident_logger import IncidentLogger
from capture.stream_manager import StreamManager
from detection.person_detector import PersonDetector
from detection.pose_estimator import PoseEstimator
from detection.optical_flow import OpticalFlowAnalyzer
from classifier.velocity_tracker import VelocityTracker
from detection.zone_manager import ZoneManager
from threats.threat_engine import ThreatEngine
from alerts.alert_manager import AlertManager
from alerts.snapshot_builder import SnapshotBuilder
from alerts.telegram_bot import SafeWatchTelegramBot
from utils.observability import ObservabilityEngine

# Phase 2 Intelligence Layers
from recognition.face_detector import FaceRecognitionSystem
from recognition.watchlist_manager import WatchlistManager
from recognition.face_matcher import FaceMatcher
from analytics.heatmap_generator import HeatmapGenerator
from analytics.risk_analyzer import RiskAnalyzer
from threats.fusion_engine import FusionEngine
from utils.observability import ObservabilityEngine
from privacy.face_blur import PrivacyManager


class SafeWatchApp:
    """The core application coordinator with hardware auto-detection."""

    def __init__(self, config_path: str = "config.yaml") -> None:
        self._config = self._load_config(config_path)
        self._setup_logging()
        
        # Hardware auto-detection
        self._device = self._detect_hardware()
        
        # 1. Initialize Database
        self._db = DatabaseManager(self._config["database"]["path"])
        self._incident_logger = IncidentLogger(self._db)
        
        # 2. Initialize Hardware/Capture
        self._stream_manager = StreamManager(self._config)
        
        # 3. Initialize AI Detectors with auto-detected device
        self._person_detector = PersonDetector(
            model_path=self._config["detection"].get("model_type", "yolov8n.pt"),
            confidence=self._config["detection"].get("person_conf", 0.5),
            device=self._device
        )
        self._pose_estimator = PoseEstimator(config=self._config, device=self._device)
        self._flow_analyzers = {}
        self._prev_frames = {}
        self._velocity_trackers = {}
        
        # 4. Initialize Engines
        self._zone_manager = ZoneManager(self._config)
        self._threat_engines: dict[str, ThreatEngine] = {}
        
        # Phase 2.5: Intelligence & Analytics
        self._biometric_enabled = self._config.get("privacy", {}).get("biometric_enabled", False) is True
        self._face_recognizer = FaceRecognitionSystem(use_gpu=(self._device == "cuda")) if self._biometric_enabled else None
        self._watchlist_manager = WatchlistManager(self._db)
        self._face_matcher = FaceMatcher(self._watchlist_manager)
        self._heatmap_gen = HeatmapGenerator(self._db)
        self._risk_analyzer = RiskAnalyzer(self._db)
        self._fusion_engine = FusionEngine()
        privacy_config = self._config.get("privacy", {})
        privacy_mode = str(privacy_config.get("mode", "PUBLIC")).upper()
        if privacy_mode == "SECURITY_ONLY" and os.getenv("SAFEWATCH_SECURITY_ONLY_AUTHORIZED", "").lower() != "true":
            raise RuntimeError("SECURITY_ONLY requires SAFEWATCH_SECURITY_ONLY_AUTHORIZED=true after explicit review")
        self._privacy_manager = PrivacyManager(privacy_mode)
        self._face_frame_counts: dict[str, int] = {}
        
        # 5. Initialize Alerting
        self._telegram_bot = None
        if self._config["alerts"].get("telegram_enabled", False):
            self._telegram_bot = SafeWatchTelegramBot(self._config)
        
        self._alert_manager = AlertManager(
            config=self._config,
            telegram_bot=self._telegram_bot,
            incident_logger=self._incident_logger
        )
        
        # 0. Runtime Isolation
        RuntimePath.ensure_isolation()
        
        self._running = True
        self._start_cleanup_service()
        
        # Observability
        self._obs = ObservabilityEngine()
        self._last_fps_time = time.time()
        self._frame_count = 0
        
        logger.info(f"SafeWatch App initialized successfully on {self._device.upper()}")

    def _detect_hardware(self) -> str:
        """Detect available hardware acceleration (CUDA, ROCm, etc)."""
        try:
            import onnxruntime as ort
            providers = ort.get_available_providers()
            if 'CUDAExecutionProvider' in providers:
                logger.info("Hardware Acceleration: NVIDIA CUDA detected")
                return "cuda"
            elif 'ROCMExecutionProvider' in providers:
                logger.info("Hardware Acceleration: AMD ROCm detected")
                return "cuda" # YOLO treats ROCm as cuda usually
            elif 'CoreMLExecutionProvider' in providers:
                logger.info("Hardware Acceleration: Apple CoreML detected")
                return "mps"
        except ImportError:
            pass
        
        logger.info("Hardware Acceleration: CPU only")
        return "cpu"

    def _load_config(self, path: str) -> dict:
        with open(path, 'r') as f:
            return yaml.safe_load(f)

    def _setup_logging(self) -> None:
        log_dir = Path(self._config["system"].get("log_dir", "logs"))
        log_dir.mkdir(exist_ok=True)
        logger.add(log_dir / "safewatch.log", rotation="10 MB", level="INFO")
        
        # Validate Git Worktree
        self._validate_worktree()

    def _validate_worktree(self) -> None:
        """Validate repository hygiene and detect accidental tracking of runtime artifacts."""
        import subprocess
        try:
            # Check for dirty worktree (uncommitted changes)
            status = subprocess.run(
                ["git", "status", "--porcelain"],
                capture_output=True, text=True, check=False, cwd=str(Path(__file__).parent)
            )
            if status.stdout.strip():
                logger.warning("Repository worktree is DIRTY. Please commit or stash changes before running production.")
                
            # Check for accidental tracking of runtime directories
            # (If these are in git ls-files, they were added by mistake)
            tracked = subprocess.run(
                ["git", "ls-files", "logs/", "snapshots/", "recordings/", "exports/"],
                capture_output=True, text=True, check=False, cwd=str(Path(__file__).parent)
            )
            if tracked.stdout.strip():
                logger.error("DETECTION FAILURE: Runtime artifacts are being tracked by Git!")
                logger.error("Fix: Run 'git rm -r --cached <dir>' and update .gitignore")
                
        except Exception as e:
            logger.debug(f"Git validation skipped: {e}")

    async def run(self) -> None:
        """Main processing loop."""
        logger.info("Starting SafeWatch surveillance engine...")
        self._incident_logger.add_audit_log("SYSTEM", "ENGINE_START", "PROCESS", "SafeWatch surveillance engine initialized")
        
        # Streams are already initialized in StreamManager.__init__
        self._stream_manager.start_all()
        
        try:
            while self._running:
                # Process each camera stream
                for cam_id in self._stream_manager.get_all_camera_ids():
                    sampler = self._stream_manager.get_sampler(cam_id)
                    if not sampler:
                        continue
                    
                    # Get frame from sampler (one frame at a time for this loop)
                    # Note: In a real async app we might use a different pattern, 
                    # but we'll follow the existing loop structure.
                    frame_packet = next(sampler.get_frame(), None)
                    if not frame_packet:
                        continue
                    
                    # 1. AI Pipeline
                    start_time = time.time()
                    frame = frame_packet["frame"]
                    
                    p_start = time.time()
                    persons = self._person_detector.detect(frame, camera_id=cam_id)
                    self._obs.record_breakdown("PersonDetection", (time.time() - p_start) * 1000)
                    
                    ps_start = time.time()
                    pose_results = self._pose_estimator.estimate(frame, persons, camera_id=cam_id)
                    poses = {pose.person_id: pose for pose in pose_results}
                    self._obs.record_breakdown("PoseEstimation", (time.time() - ps_start) * 1000)
                    
                    f_start = time.time()
                    if cam_id not in self._flow_analyzers:
                        self._flow_analyzers[cam_id] = OpticalFlowAnalyzer(self._config)
                        self._prev_frames[cam_id] = frame
                        
                    prev_frame = self._prev_frames[cam_id]
                    curr_frame = frame
                    flow = self._flow_analyzers[cam_id].analyze(prev_frame, curr_frame)
                    self._prev_frames[cam_id] = curr_frame
                    self._obs.record_breakdown("OpticalFlow", (time.time() - f_start) * 1000)
                    
                    latency = (time.time() - start_time) * 1000
                    
                    # FPS calculation
                    self._frame_count += 1
                    now = time.time()
                    if now - self._last_fps_time >= 1.0:
                        fps = self._frame_count / (now - self._last_fps_time)
                        self._obs.record_fps(fps)
                        self._frame_count = 0
                        self._last_fps_time = now
                    
                    # 2. Update Telemetry
                    self._update_telemetry(cam_id, latency)
                    
                    # 3. Threat Detection
                    if cam_id not in self._velocity_trackers:
                        self._velocity_trackers[cam_id] = VelocityTracker()
                    vt = self._velocity_trackers[cam_id]
                    ts = time.time()
                    for p in persons:
                        if p.id in poses:
                            vt.update(p.id, poses[p.id], ts)
                            
                    # Phase 2.5: Intelligence Pipeline
                    self._heatmap_gen.record_coordinates(cam_id, persons)
                    
                    # Schedule face recognition per camera; global FPS counters reset
                    # periodically and must not control sampling cadence.
                    camera_frame = self._face_frame_counts.get(cam_id, 0) + 1
                    self._face_frame_counts[cam_id] = camera_frame
                    if self._biometric_enabled and self._face_recognizer is not None and camera_frame % 15 == 0:
                        for p in persons:
                            p.identity = {"person_name": "Unknown", "category": "UNKNOWN", "confidence": 0.0, "status": "UNKNOWN"}
                            if p.bbox is not None:
                                x1, y1, x2, y2 = map(int, p.bbox)
                                if x2 > x1 and y2 > y1:
                                    # Constrain ROI to frame boundaries
                                    h, w = frame.shape[:2]
                                    roi = frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
                                    
                                    if roi.size > 0:
                                        faces = self._face_recognizer.detect_and_embed(roi)
                                        if faces:
                                            match = self._face_matcher.match_face(faces[0].embedding)
                                            p.identity = match
                                            
                                            # Async log face event
                                            try:
                                                self._db.execute(
                                                    "INSERT INTO face_events (camera_id, person_name, category, confidence) VALUES (?, ?, ?, ?)",
                                                    (cam_id, match["person_name"], match["category"], match["confidence"])
                                                )
                                            except Exception as e:
                                                logger.debug(f"Face event log failed: {e}")
                            
                    if cam_id not in self._threat_engines:
                        self._threat_engines[cam_id] = ThreatEngine(self._config, zone_manager=self._zone_manager)
                    report = self._threat_engines[cam_id].analyze({
                        "frame": frame,
                        "camera_id": cam_id,
                        "timestamp": ts,
                        "persons": persons,
                        "poses": list(poses.values()),
                        "flow_result": flow,
                        "velocity_tracker": vt
                    })
                    events = report.threats_detected
                    
                    # 4. Alert Handling
                    if events:
                        # Sanitize the exported snapshot/alert frame. Internal AI
                        # processing continues on the original frame.
                        alert_frame = report.annotated_frame if report.annotated_frame is not None else frame
                        alert_frame = self._privacy_manager.apply_privacy(alert_frame.copy(), persons)
                        self._alert_manager.process_threat_report(report, alert_frame)

                await asyncio.sleep(0.01) # Load balancing
                
        except Exception as exc:
            logger.exception("Core engine failure: {}", exc)
        finally:
            self.shutdown()

    def _update_telemetry(self, cam_id: str, latency: float):
        """Update system telemetry and apply adaptive optimization."""
        cpu = psutil.cpu_percent()
        ram = psutil.virtual_memory().percent
        
        # Adaptive AI Optimization Layer
        # If CPU > 85%, increase frame skip across all samplers
        if cpu > 85.0:
            logger.warning(f"High CPU detected ({cpu}%). Throttling inference sampling...")
            for sampler in self._stream_manager._samplers.values():
                sampler.update_skip_rate(min(30, sampler._frame_skip + 1))
        elif cpu < 40.0:
            # Gradually recover if idle
            for sampler in self._stream_manager._samplers.values():
                sampler.update_skip_rate(max(5, sampler._frame_skip - 1))

        logger.debug(f"Telemetry [{cam_id}]: Latency={latency:.1f}ms CPU={cpu}% RAM={ram}%")

    def _start_cleanup_service(self) -> None:
        """Background service to clean up stale runtime artifacts."""
        self._cleanup_stop = threading.Event()
        def cleanup_loop():
            while self._running and not self._cleanup_stop.is_set():
                logger.info("Running scheduled runtime cleanup...")
                try:
                    # Clean telemetry/runtime cache
                    for p in RuntimePath.CACHE.glob("*"):
                        if p.is_file() and p.stat().st_mtime < (time.time() - 3600): # 1 hour
                            p.unlink()

                    # Database Pruning
                    db_retention = self._config.get("database", {}).get("retention_days", 30)
                    self._db.prune_old_data(db_retention)
                            
                except Exception as e:
                    logger.error(f"Cleanup service error: {e}")
                
                self._cleanup_stop.wait(3600) # Run every hour; interruptible on shutdown

        self._cleanup_thread = threading.Thread(target=cleanup_loop, name="CleanupService", daemon=True)
        self._cleanup_thread.start()

    def shutdown(self) -> None:
        logger.info("Shutting down SafeWatch...")
        self._incident_logger.add_audit_log("SYSTEM", "ENGINE_SHUTDOWN", "PROCESS", "SafeWatch surveillance engine shutdown")
        self._running = False
        self._cleanup_stop.set()
        cleanup_thread = getattr(self, "_cleanup_thread", None)
        if cleanup_thread and cleanup_thread.is_alive():
            cleanup_thread.join()
        self._stream_manager.stop_all()
        for engine in self._threat_engines.values():
            engine.shutdown()
        self._pose_estimator.close()
        self._db.close()
        logger.info("SafeWatch shutdown complete")


if __name__ == "__main__":
    app = SafeWatchApp()
    try:
        asyncio.run(app.run())
    except KeyboardInterrupt:
        pass
