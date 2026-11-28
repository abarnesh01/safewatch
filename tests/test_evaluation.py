import unittest

from evaluation.evaluate import evaluate


class EvaluationTests(unittest.TestCase):
    def test_metrics_and_camera_hour_false_alarms(self):
        report = evaluate([{
            "camera_id": "cam-a",
            "camera_hours": 2.0,
            "truth_labels": ["fight", "normal", "fall"],
            "predicted_labels": ["fight", "fight", "normal"],
            "latency_ms": 20,
            "fps": 25,
            "privacy_eligible_regions": 4,
            "privacy_redacted_regions": 3,
        }])
        self.assertEqual(report["per_class"]["fight"]["precision"], 0.5)
        self.assertEqual(report["per_class"]["fight"]["recall"], 1.0)
        self.assertAlmostEqual(report["false_alarms_per_camera_hour"], 0.5)
        self.assertEqual(report["measurements"]["mean_latency_ms"], 20.0)
        self.assertEqual(report["measurements"]["privacy_redaction_coverage"], 0.75)

    def test_missing_measurements_are_not_fabricated(self):
        report = evaluate([])
        self.assertIsNone(report["false_alarms_per_camera_hour"])
        self.assertIsNone(report["measurements"]["mean_fps"])
        self.assertEqual(report["measurement_counts"]["fps"], 0)

    def test_rejects_misaligned_clip_labels(self):
        with self.assertRaises(ValueError):
            evaluate([{"truth_labels": ["fall"], "predicted_labels": []}])


if __name__ == "__main__":
    unittest.main()
