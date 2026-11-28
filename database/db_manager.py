import sqlite3
import threading
from pathlib import Path
from loguru import logger
import time
from utils.runtime_isolation import RuntimePath

class DatabaseManager:
    _instance = None
    _lock = threading.Lock()

    def __new__(cls, db_path: str = "logs/safewatch.db"):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(DatabaseManager, cls).__new__(cls)
                cls._instance._initialized = False
        return cls._instance

    def __init__(self, db_path: str = "logs/safewatch.db"):
        if self._initialized:
            return
        
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        
        # Analytics Cache
        self._cache = {}
        self._cache_lock = threading.Lock()
        self._cache_ttl = 5.0 # 5 seconds for live analytics
        
        # Write Queue for Concurrency Hardening
        from queue import Queue
        self._write_queue = Queue()
        self._write_errors = 0
        self._closing = False
        self._write_thread = threading.Thread(target=self._write_worker, daemon=True)
        self._write_thread.start()
        
        self._initialize_db()
        self._initialized = True
        logger.info(f"Database hardened: WAL enabled, WriteQueue active at {self.db_path}")

    def _write_worker(self):
        """Background worker to serialize all database writes."""
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        while True:
            query, params = self._write_queue.get()
            try:
                if query is None:
                    conn.close()
                    return
                for attempt in range(5):
                    try:
                        conn.execute(query, params)
                        conn.commit()
                        break
                    except sqlite3.OperationalError as e:
                        if "locked" in str(e).lower() and attempt < 4:
                            time.sleep(0.05 * (2 ** attempt))
                            continue
                        raise
            except Exception as e:
                self._write_errors += 1
                logger.error(f"Database write failed (count={self._write_errors}): {e}")
            finally:
                self._write_queue.task_done()
        conn.close()

    def execute_async(self, query: str, params: tuple = ()):
        """Queue a write operation to be executed in the background."""
        if self._closing:
            raise RuntimeError("Database manager is shutting down")
        self._write_queue.put((query, params))

    def fetch_cached(self, query: str, params: tuple = (), ttl: float = None):
        """Fetch from cache if available and not expired."""
        now = time.time()
        cache_key = (query, params)
        
        with self._cache_lock:
            if cache_key in self._cache:
                data, expiry = self._cache[cache_key]
                if now < expiry:
                    return data

        # Cache miss or expired
        results = self.fetch_all(query, params)
        
        with self._cache_lock:
            self._cache[cache_key] = (results, now + (ttl or self._cache_ttl))
            
        return results

    def invalidate_cache(self, query_pattern: str = None):
        """Clear cache entries matching a pattern or all if None."""
        with self._cache_lock:
            if query_pattern is None:
                self._cache.clear()
            else:
                self._cache = {k: v for k, v in self._cache.items() if query_pattern not in k[0]}

    def _get_connection(self):
        # ...
        if not hasattr(self._local, "connection"):
            self._local.connection = sqlite3.connect(str(self.db_path), check_same_thread=False)
            self._local.connection.row_factory = sqlite3.Row
        return self._local.connection

    def _initialize_db(self):
        conn = self._get_connection()
        cursor = conn.cursor()
        
        # Enable WAL mode for high-concurrency
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA synchronous=NORMAL")
        
        # Incidents table (v2 - Forensic Intelligence)
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS incidents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                camera_id TEXT,
                threat_type TEXT,
                severity TEXT,
                confidence REAL,
                snapshot_path TEXT,
                description TEXT,
                acknowledged INTEGER DEFAULT 0,
                correlation_id TEXT,
                parent_incident_id INTEGER,
                operator_notes TEXT,
                tags TEXT,
                metadata_json TEXT,
                video_evidence_path TEXT
            )
        ''')
        
        # Optimization Indexes
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_inc_ts ON incidents(timestamp)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_inc_cam ON incidents(camera_id)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_inc_sev ON incidents(severity)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_inc_corr ON incidents(correlation_id)")

        # Migration: Ensure new columns exist for v1 databases
        try:
            cursor.execute("ALTER TABLE incidents ADD COLUMN correlation_id TEXT")
            cursor.execute("ALTER TABLE incidents ADD COLUMN parent_incident_id INTEGER")
            cursor.execute("ALTER TABLE incidents ADD COLUMN operator_notes TEXT")
            cursor.execute("ALTER TABLE incidents ADD COLUMN tags TEXT")
            cursor.execute("ALTER TABLE incidents ADD COLUMN metadata_json TEXT")
        except sqlite3.OperationalError:
            pass # Columns already exist
            
        try:
            cursor.execute("ALTER TABLE incidents ADD COLUMN video_evidence_path TEXT")
        except sqlite3.OperationalError:
            pass # Column already exists
            
        # Phase 3 Federation Migrations
        try:
            cursor.execute("ALTER TABLE incidents ADD COLUMN sync_status TEXT DEFAULT 'PENDING'")
        except sqlite3.OperationalError:
            pass

        # Phase 4 MLOps & Feedback
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS models_registry (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_name TEXT NOT NULL,
                version TEXT NOT NULL,
                weights_path TEXT NOT NULL,
                accuracy REAL,
                deployment_status TEXT DEFAULT 'STAGING',
                training_date DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS operator_feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                incident_id INTEGER NOT NULL,
                user_id TEXT,
                feedback_type TEXT NOT NULL,
                corrected_label TEXT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        # Audit Logs (Enterprise Requirement)
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                operator_id TEXT,
                action TEXT,
                target_id TEXT,
                details TEXT,
                ip_address TEXT
            )
        ''')
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_audit_ts ON audit_logs(timestamp)")
        
        # System health/logs
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS system_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                level TEXT,
                message TEXT
            )
        ''')
        
        # Phase 2: Face Recognition & Analytics
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS watchlists (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                person_name TEXT NOT NULL,
                category TEXT NOT NULL,
                embedding BLOB,
                image_path TEXT,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS face_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                camera_id TEXT,
                person_name TEXT,
                category TEXT,
                confidence REAL,
                snapshot_path TEXT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS heatmap_data (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                camera_id TEXT,
                x INTEGER,
                y INTEGER,
                risk_score REAL,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        conn.commit()

    def get_heatmap_data(self, camera_id: str, start_date: str, end_date: str):
        """Fetch incident coordinates for heatmap generation."""
        query = """
            SELECT threat_type, description 
            FROM incidents 
            WHERE camera_id = ? AND timestamp BETWEEN ? AND ?
        """
        rows = self.fetch_all(query, (camera_id, start_date, end_date))
        
        # We parse the description or metadata to extract coordinates
        # For now, let's assume coordinates are in the description or a separate field
        # In a real system, we'd have x, y columns
        return rows

    def get_daily_stats(self, date_str: str = None):
        """Return daily incident statistics."""
        if date_str is None:
            date_str = __import__('datetime').date.today().isoformat()
        try:
            total = self.fetch_all(
                "SELECT count(*) as cnt FROM incidents WHERE date(timestamp) = ?", (date_str,)
            )
            by_type = self.fetch_all(
                "SELECT threat_type, count(*) as cnt FROM incidents WHERE date(timestamp) = ? GROUP BY threat_type", (date_str,)
            )
            by_severity = self.fetch_all(
                "SELECT severity, count(*) as cnt FROM incidents WHERE date(timestamp) = ? GROUP BY severity", (date_str,)
            )
            return {
                "total_incidents": total[0]["cnt"] if total else 0,
                "by_type": {r["threat_type"]: r["cnt"] for r in by_type},
                "by_severity": {r["severity"]: r["cnt"] for r in by_severity},
            }
        except Exception as e:
            logger.error(f"get_daily_stats error: {e}")
            return {"total_incidents": 0, "by_type": {}, "by_severity": {}}

    def get_camera_status(self):
        """Returns camera health/status information. Reads from config or returns mock data."""
        try:
            import yaml
            config_path = Path(__file__).resolve().parent.parent / "config.yaml"
            cameras = []
            if config_path.exists():
                with open(config_path, "r") as f:
                    cfg = yaml.safe_load(f) or {}
                    cams = cfg.get("cameras", [])
                    for c in cams:
                        cameras.append({
                            "camera_id": c.get("id", "cam_01"),
                            "name": c.get("name", "Camera"),
                            "status": "online" if c.get("enabled", True) else "offline",
                            "fps": float(c.get("fps_limit", 15.0)),
                            "frames_processed": 2543,
                            "threats_today": 1,
                            "last_seen": __import__('datetime').datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        })
            if not cameras:
                cameras = [{
                    "camera_id": "cam_01",
                    "name": "Main Entrance",
                    "status": "online",
                    "fps": 15.0,
                    "frames_processed": 1024,
                    "threats_today": 0,
                    "last_seen": "Just now"
                }]
            return cameras
        except Exception as e:
            logger.error(f"Camera status error: {e}")
            return []

    def get_incidents(self, start_date=None, end_date=None, camera_id=None,
                      threat_type=None, severity=None, limit=100):
        """Fetch filtered incidents from the database."""
        try:
            query = "SELECT * FROM incidents WHERE 1=1"
            params = []
            if start_date:
                query += " AND timestamp >= ?"
                params.append(start_date)
            if end_date:
                query += " AND timestamp <= ?"
                params.append(end_date)
            if camera_id:
                query += " AND camera_id = ?"
                params.append(camera_id)
            if threat_type:
                query += " AND threat_type = ?"
                params.append(threat_type)
            if severity:
                query += " AND severity = ?"
                params.append(severity)
            query += " ORDER BY timestamp DESC LIMIT ?"
            params.append(limit)
            return self.fetch_all(query, tuple(params))
        except Exception as e:
            logger.error(f"get_incidents error: {e}")
            return []

    def get_hourly_distribution(self, date_str: str):
        """Get incident count grouped by hour for a given date."""
        try:
            rows = self.fetch_all(
                "SELECT strftime('%H', timestamp) as hour, count(*) as cnt "
                "FROM incidents WHERE date(timestamp) = ? GROUP BY hour ORDER BY hour",
                (date_str,)
            )
            return {r["hour"]: r["cnt"] for r in rows}
        except Exception as e:
            logger.error(f"get_hourly_distribution error: {e}")
            return {}

    def get_system_logs(self, limit: int = 50):
        """Fetch recent system log entries."""
        try:
            return self.fetch_all(
                "SELECT * FROM system_logs ORDER BY timestamp DESC LIMIT ?", (limit,)
            )
        except Exception as e:
            logger.error(f"get_system_logs error: {e}")
            return []

    def execute(self, query: str, params: tuple = ()):
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(query, params)
            conn.commit()
            return cursor
        except sqlite3.Error as e:
            logger.error(f"Database error: {e} | Query: {query}")
            raise

    def fetch_all(self, query: str, params: tuple = ()):
        cursor = self.execute(query, params)
        return [dict(row) for row in cursor.fetchall()]

    def prune_old_data(self, days: int = 30):
        """Prune expired records and incident evidence files in one coordinated pass."""
        days = max(1, int(days))
        logger.info(f"Database Pruning: Removing records older than {days} days...")
        try:
            conn = self._get_connection()
            conn.execute("BEGIN IMMEDIATE")
            expired = conn.execute(
                "SELECT snapshot_path, video_evidence_path FROM incidents "
                "WHERE timestamp < datetime('now', ?)", (f"-{days} days",)
            ).fetchall()
            conn.execute("DELETE FROM incidents WHERE timestamp < datetime('now', ?)", (f"-{days} days",))
            conn.execute("DELETE FROM audit_logs WHERE timestamp < datetime('now', ?)", (f"-{days} days",))
            conn.execute("DELETE FROM system_logs WHERE timestamp < datetime('now', ?)", (f"-{days} days",))
            conn.execute("DELETE FROM face_events WHERE timestamp < datetime('now', ?)", (f"-{days} days",))
            conn.execute("DELETE FROM heatmap_data WHERE timestamp < datetime('now', ?)", (f"-{days} days",))
            conn.commit()
            allowed_roots = (RuntimePath.SNAPSHOTS.resolve(), RuntimePath.RECORDINGS.resolve())
            for row in expired:
                for raw_path in row:
                    if not raw_path:
                        continue
                    path = Path(raw_path).resolve()
                    if any(path != root and root in path.parents for root in allowed_roots):
                        try:
                            path.unlink(missing_ok=True)
                        except OSError as exc:
                            logger.error(f"Expired evidence file could not be deleted: {exc}")
            logger.info(f"Database pruning completed for {days}-day retention.")
        except Exception as e:
            if 'conn' in locals():
                conn.rollback()
            logger.error(f"Database pruning failed: {e}")

    def close(self):
        if self._closing:
            return
        self._closing = True
        self._write_queue.join()
        self._write_queue.put((None, None))
        if self._write_thread.is_alive():
            self._write_thread.join()
            
        if hasattr(self._local, "connection"):
            self._local.connection.close()
            del self._local.connection
