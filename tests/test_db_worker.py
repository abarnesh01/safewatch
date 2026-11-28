import importlib.util
import tempfile
import unittest
from pathlib import Path


class DatabaseWorkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if importlib.util.find_spec("loguru") is None:
            raise unittest.SkipTest("Loguru is required for DatabaseManager tests")
        from database.db_manager import DatabaseManager
        cls.DatabaseManager = DatabaseManager

    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.DatabaseManager._instance = None
        self.db = self.DatabaseManager(str(Path(self.tempdir.name) / "test.sqlite"))

    def tearDown(self):
        if not self.db._closing:
            self.db.close()
        self.DatabaseManager._instance = None
        self.tempdir.cleanup()

    def test_worker_accounts_for_failed_write_and_continues(self):
        self.db.execute_async("INSERT INTO table_does_not_exist VALUES (1)")
        self.db.execute_async(
            "INSERT INTO system_logs (level, message) VALUES (?, ?)", ("INFO", "after failure")
        )
        self.db._write_queue.join()
        self.assertEqual(self.db._write_errors, 1)
        rows = self.db.fetch_all("SELECT message FROM system_logs")
        self.assertEqual([row["message"] for row in rows], ["after failure"])

    def test_close_drains_and_joins_worker(self):
        self.db.execute_async(
            "INSERT INTO system_logs (level, message) VALUES (?, ?)", ("INFO", "drained")
        )
        self.db.close()
        self.assertFalse(self.db._write_thread.is_alive())
        self.assertEqual(self.db._write_queue.unfinished_tasks, 0)
        with self.assertRaises(RuntimeError):
            self.db.execute_async("SELECT 1")


if __name__ == "__main__":
    unittest.main()
