import importlib.util
import unittest
from collections import defaultdict, deque
from threading import Lock
from types import SimpleNamespace


RUNTIME_AVAILABLE = importlib.util.find_spec("cv2") is not None and importlib.util.find_spec("loguru") is not None


@unittest.skipUnless(RUNTIME_AVAILABLE, "OpenCV and Loguru are required to import ThreatEngine")
class ThreatTemporalTests(unittest.TestCase):
    def setUp(self):
        from threats.threat_engine import ThreatEngine
        self.engine = ThreatEngine.__new__(ThreatEngine)
        self.engine._lock = Lock()
        self.engine._confirmation_frames = 2
        self.engine._smoothing_frames = 5
        self.engine._threat_history = defaultdict(lambda: deque(maxlen=5))
        self.engine._cooldown_seconds = 30.0
        self.engine._cooldowns = defaultdict(float)

    @staticmethod
    def event(confidence=0.8, threat_type="FIGHT", severity="HIGH"):
        return SimpleNamespace(threat_type=threat_type, confidence=confidence, severity=severity)

    def test_positive_requires_consecutive_observations_and_miss_resets_confirmation(self):
        self.assertEqual(self.engine._stabilize_threats([self.event()], "cam-a"), [])
        confirmed = self.engine._stabilize_threats([self.event(0.9)], "cam-a")
        self.assertEqual(len(confirmed), 1)
        self.assertAlmostEqual(confirmed[0].confidence, 0.85)

        self.assertEqual(self.engine._stabilize_threats([], "cam-a"), [])
        self.assertEqual(self.engine._stabilize_threats([self.event()], "cam-a"), [])
        self.assertEqual(len(self.engine._stabilize_threats([self.event()], "cam-a")), 1)

    def test_cooldown_is_camera_scoped(self):
        self.assertEqual(len(self.engine._apply_cooldowns([self.event()], "cam-a", 100)), 1)
        self.assertEqual(self.engine._apply_cooldowns([self.event()], "cam-a", 110), [])
        self.assertEqual(len(self.engine._apply_cooldowns([self.event()], "cam-b", 110)), 1)


if __name__ == "__main__":
    unittest.main()
