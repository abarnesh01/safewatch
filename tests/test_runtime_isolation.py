import importlib.util
import unittest

CV_AVAILABLE = importlib.util.find_spec("cv2") is not None and importlib.util.find_spec("loguru") is not None


@unittest.skipUnless(CV_AVAILABLE, "OpenCV and Loguru are required for runtime isolation tests")
class RuntimeIsolationTests(unittest.TestCase):
    def test_person_tracker_state_is_independent_between_cameras(self):
        from detection.person_detector import Person, PersonDetector

        detector = PersonDetector.__new__(PersonDetector)
        detector._previous_persons = {}
        detector._next_id = {}
        detector._iou_threshold = 0.3
        det = [{"bbox": (10, 10, 50, 80), "confidence": 0.9}]

        cam_a_first = detector._assign_ids(det, camera_id="camera-a")
        cam_b_first = detector._assign_ids(det, camera_id="camera-b")
        self.assertEqual(cam_a_first[0].id, 1)
        self.assertEqual(cam_b_first[0].id, 1)

        cam_b_new = detector._assign_ids(
            [{"bbox": (150, 150, 190, 220), "confidence": 0.9}], camera_id="camera-b"
        )
        cam_a_again = detector._assign_ids(det, camera_id="camera-a")
        self.assertEqual(cam_b_new[0].id, 2)
        self.assertEqual(cam_a_again[0].id, 1)
        self.assertNotEqual(detector._previous_persons["camera-a"], detector._previous_persons["camera-b"])

    def test_public_mode_blurs_pixels_inside_person_bbox(self):
        import numpy as np
        from detection.person_detector import Person
        from privacy.face_blur import PrivacyManager

        # High-frequency checkerboard verifies actual output pixels change.
        yy, xx = np.indices((120, 120))
        checker = (((xx + yy) % 2) * 255).astype(np.uint8)
        frame = np.repeat(checker[:, :, None], 3, axis=2)
        original = frame.copy()
        person = Person(1, (20, 20, 100, 100), 0.9, (60, 60), 6400, 80, 80)
        output = PrivacyManager("PUBLIC").apply_privacy(frame, [person])

        self.assertFalse(np.array_equal(output[30:90, 30:90], original[30:90, 30:90]))
        self.assertTrue(np.array_equal(output[0:10, 0:10], original[0:10, 0:10]))


if __name__ == "__main__":
    unittest.main()
