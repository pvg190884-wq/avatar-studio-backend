import importlib.util
import pathlib
import unittest

MODULE_PATH = pathlib.Path(__file__).parents[1] / "backend" / "routers" / "create_studio_pose_matching.py"
spec = importlib.util.spec_from_file_location("pose_matching_test_module", MODULE_PATH)
pose = importlib.util.module_from_spec(spec)
assert spec and spec.loader
spec.loader.exec_module(pose)


def profile(**overrides):
    value = {
        "face_width_px": 280,
        "face_height_px": 331,
        "yaw_deg": 0.0,
        "pitch_deg": 0.0,
        "roll_deg": 0.0,
        "expression_index": 0.30,
        "gaze_y": 0.0,
        "quality_score": 0.9,
        "orientation_confidence": "high",
        "orientation_normalized": True,
    }
    value.update(overrides)
    return value


class MaskFirstDecisionTests(unittest.TestCase):
    def test_close_guided_sends_mask_but_skips_pixel_restore(self):
        source = profile(expression_index=0.2816, yaw_deg=12.62, pitch_deg=-159.1, roll_deg=-6.01, gaze_y=-0.0749)
        target = profile(expression_index=0.4322, yaw_deg=5.63, pitch_deg=-156.04, roll_deg=-4.21, gaze_y=-0.0231)
        result = pose.choose_best_source([source], target)
        self.assertEqual(result["match_class"], "CLOSE_GUIDED")
        self.assertTrue(result["face_mask"])
        self.assertFalse(result["pixel_restore"])
        self.assertFalse(result["face_lock"])

    def test_surgical_match_sends_mask_and_restores_pixels(self):
        source = profile(expression_index=0.30, yaw_deg=0, pitch_deg=0, roll_deg=0, gaze_y=0)
        target = profile(expression_index=0.31, yaw_deg=0.5, pitch_deg=0.5, roll_deg=0.5, gaze_y=0.03)
        result = pose.choose_best_source([source], target)
        self.assertEqual(result["match_class"], "PIXEL_LOCK")
        self.assertTrue(result["face_mask"])
        self.assertTrue(result["pixel_restore"])
        self.assertTrue(result["face_lock"])

    def test_best_available_does_not_send_mask(self):
        source = profile(expression_index=0.0, yaw_deg=65, pitch_deg=40, roll_deg=35, gaze_y=0.0)
        target = profile(expression_index=0.8, yaw_deg=-10, pitch_deg=-10, roll_deg=0, gaze_y=0.0)
        result = pose.choose_best_source([source], target)
        self.assertEqual(result["match_class"], "BEST_AVAILABLE")
        self.assertFalse(result["face_mask"])
        self.assertFalse(result["pixel_restore"])


if __name__ == "__main__":
    unittest.main()
