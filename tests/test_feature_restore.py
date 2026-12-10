import io
import math
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from routers.create_studio_face_lock import restore_original_face_features_aligned
from routers.create_studio_pose_matching import choose_best_source


OVAL_IDS = (
    "10", "338", "297", "332", "284", "251", "389", "356", "454",
    "323", "361", "288", "397", "365", "379", "378", "400", "377",
    "152", "148", "176", "149", "150", "136", "172", "58", "132",
    "93", "234", "127", "162", "21", "54", "103", "67", "109",
)
STABLE = ("10", "33", "133", "263", "362", "1", "152", "234", "454")


def _image_bytes(colour):
    image = Image.new("RGB", (512, 768), colour)
    draw = ImageDraw.Draw(image)
    draw.ellipse((176, 150, 336, 370), fill=(210, 160, 130))
    draw.ellipse((210, 220, 238, 235), fill=(30, 25, 20))
    draw.ellipse((274, 220, 302, 235), fill=(30, 25, 20))
    draw.line((245, 285, 267, 285), fill=(120, 70, 60), width=4)
    draw.arc((220, 300, 292, 340), 0, 180, fill=(120, 35, 40), width=4)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _profile(dx=0.0, dy=0.0, yaw=0.0, expression=0.20):
    pts = {}
    # Full oval with a stable clockwise order around the inner face.
    import math
    cx, cy, rx, ry = 256.0 + dx, 260.0 + dy, 80.0, 110.0
    for i, key in enumerate(OVAL_IDS):
        angle = -math.pi / 2 + (2 * math.pi * i / len(OVAL_IDS))
        pts[key] = [(cx + rx * math.cos(angle)) / 512.0, (cy + ry * math.sin(angle)) / 768.0]
    pts.update({
        "10": [(cx) / 512, (cy - 95) / 768],
        "33": [(cx - 36) / 512, (cy - 30) / 768],
        "133": [(cx - 20) / 512, (cy - 30) / 768],
        "263": [(cx + 36) / 512, (cy - 30) / 768],
        "362": [(cx + 20) / 512, (cy - 30) / 768],
        "1": [(cx) / 512, (cy + 5) / 768],
        "152": [(cx) / 512, (cy + 95) / 768],
        "234": [(cx - 78) / 512, (cy + 5) / 768],
        "454": [(cx + 78) / 512, (cy + 5) / 768],
    })
    return {
        "yaw_deg": yaw,
        "pitch_deg": 0.0,
        "roll_deg": 0.0,
        "expression_index": expression,
        "face_width_px": 160,
        "face_height_px": 220,
        "keypoints": pts,
    }


class FeatureRestoreTests(unittest.TestCase):
    def _run_with_profile(self, output_profile, expression=0.20):
        from routers import create_studio_pose_matching as pose_module
        source_pose = _profile(dx=0, dy=0, yaw=0, expression=expression)
        source_pose["face_bbox"] = [176, 150, 160, 220]
        source_pose["image_width"] = 512
        source_pose["image_height"] = 768
        with patch.object(pose_module, "analyse_face_pose", lambda _data: output_profile):
            return restore_original_face_features_aligned(
                _image_bytes((90, 130, 170)),
                _image_bytes((30, 40, 55)),
                source_pose,
            )

    def test_feature_blend_applies_when_pose_and_expression_are_close(self):
        output_profile = _profile(dx=5, dy=-3, yaw=2.0, expression=0.21)
        result, metadata = self._run_with_profile(output_profile, expression=0.20)
        self.assertTrue(metadata["applied"], metadata)
        self.assertEqual(metadata["method"], "mediapipe_inner_face_landmark_blend")
        self.assertIn("alignment", metadata)
        self.assertNotEqual(result, _image_bytes((30, 40, 55)))

    def test_skips_when_generated_head_pose_is_too_different(self):
        output_profile = _profile(dx=5, dy=-3, yaw=18.0, expression=0.21)
        result, metadata = self._run_with_profile(output_profile, expression=0.20)
        self.assertFalse(metadata["applied"])
        self.assertIn("положение головы", metadata["reason"].lower())

    def test_skips_when_expression_is_too_different(self):
        output_profile = _profile(dx=5, dy=-3, yaw=2.0, expression=0.55)
        result, metadata = self._run_with_profile(output_profile, expression=0.20)
        self.assertFalse(metadata["applied"])
        self.assertIn("выражение", metadata["reason"].lower())

    def test_close_pose_enables_feature_restore_without_full_pixel_lock(self):
        source = _profile(yaw=0.0, expression=0.28)
        source.update({"pitch_deg": 0.0, "roll_deg": 0.0, "gaze_y": 0.0, "orientation_confidence": "high", "quality_score": 0.9})
        target = _profile(yaw=7.0, expression=0.43)
        target.update({"pitch_deg": 3.0, "roll_deg": 1.8, "gaze_y": 0.05, "quality_score": 1.0})
        selected = choose_best_source([source], target)
        self.assertEqual(selected["match_class"], "CLOSE_GUIDED")
        self.assertTrue(selected["face_mask"])
        self.assertFalse(selected["pixel_restore"])
        self.assertTrue(selected["feature_restore"])

    def test_close_pose_with_large_expression_delta_skips_feature_restore(self):
        source = _profile(yaw=0.0, expression=0.20)
        source.update({"pitch_deg": 0.0, "roll_deg": 0.0, "gaze_y": 0.0, "orientation_confidence": "high", "quality_score": 0.9})
        target = _profile(yaw=7.0, expression=0.48)
        target.update({"pitch_deg": 3.0, "roll_deg": 1.8, "gaze_y": 0.05, "quality_score": 1.0})
        selected = choose_best_source([source], target)
        self.assertEqual(selected["match_class"], "CLOSE_GUIDED")
        self.assertTrue(selected["face_mask"])
        self.assertFalse(selected["feature_restore"])



# Diagnostic-only regional candidate tests. These never affect the delivered
# provider image; the batch finalizer stores a separate candidate artifact.
from routers.create_studio_face_lock import build_regional_feature_restore_candidate

REGION_IDS = {
    "left_eye_brow": (70, 63, 105, 66, 107, 55, 65, 52, 53, 46, 33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246),
    "right_eye_brow": (300, 293, 334, 296, 336, 285, 295, 282, 283, 276, 263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466),
    "nose": (168, 6, 197, 195, 5, 4, 2, 1, 98, 97, 99, 129, 358, 327, 326, 94, 19),
    "mouth": (61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95, 78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 409, 270, 269, 267, 0, 37, 39, 40, 185),
}


def _regional_profile(dx=0.0, dy=0.0, yaw=0.0):
    points = {}
    boxes = {
        "left_eye_brow": (185.0, 245.0, 45.0, 24.0),
        "right_eye_brow": (327.0, 245.0, 45.0, 24.0),
        "nose": (256.0, 302.0, 24.0, 42.0),
        "mouth": (256.0, 375.0, 58.0, 24.0),
    }
    for region_name, ids in REGION_IDS.items():
        cx, cy, rx, ry = boxes[region_name]
        for index, landmark_id in enumerate(ids):
            angle = -math.pi / 2 + 2.0 * math.pi * index / len(ids)
            x = cx + rx * math.cos(angle) + dx
            y = cy + ry * math.sin(angle) + dy
            points[str(landmark_id)] = [x / 512.0, y / 768.0]
    return {
        "yaw_deg": yaw,
        "pitch_deg": 0.0,
        "roll_deg": 0.0,
        "expression_index": 0.20,
        "face_width_px": 180,
        "face_height_px": 230,
        "keypoints": points,
    }


class RegionalFeatureCandidateTests(unittest.TestCase):
    def test_candidate_is_created_separately_for_stable_regions(self):
        source_profile = _regional_profile()
        target_profile = _regional_profile(dx=5.0, dy=-3.0)
        with patch("routers.create_studio_pose_matching.analyse_face_pose", lambda _data: target_profile):
            candidate, metadata = build_regional_feature_restore_candidate(
                _image_bytes((180, 130, 110)),
                _image_bytes((35, 45, 55)),
                source_profile,
            )
        self.assertTrue(metadata["candidate_ready"], metadata)
        self.assertFalse(metadata["promoted_to_final"])
        self.assertIn("left_eye_brow", metadata["regions_applied"])
        self.assertTrue(candidate)

    def test_candidate_skips_when_template_angle_is_too_different(self):
        source_profile = _regional_profile(yaw=0.0)
        target_profile = _regional_profile(yaw=18.0)
        with patch("routers.create_studio_pose_matching.analyse_face_pose", lambda _data: target_profile):
            candidate, metadata = build_regional_feature_restore_candidate(
                _image_bytes((180, 130, 110)),
                _image_bytes((35, 45, 55)),
                source_profile,
            )
        self.assertIsNone(candidate)
        self.assertFalse(metadata["candidate_ready"])
        self.assertIn("Поза или выражение", metadata["reason"])

    def test_candidate_skips_when_dense_region_landmarks_are_missing(self):
        source_profile = _profile(yaw=0.0, expression=0.20)
        target_profile = _profile(yaw=0.0, expression=0.20)
        with patch("routers.create_studio_pose_matching.analyse_face_pose", lambda _data: target_profile):
            candidate, metadata = build_regional_feature_restore_candidate(
                _image_bytes((180, 130, 110)),
                _image_bytes((35, 45, 55)),
                source_profile,
            )
        self.assertIsNone(candidate)
        self.assertFalse(metadata["candidate_ready"])


# Geometry-preservation regression tests: all regional crops must share one
# similarity transform, never independent local warps.
class FaceGeometryPreservationTests(unittest.TestCase):
    def test_regional_candidate_uses_one_shared_uniform_transform(self):
        source_profile = _regional_profile()
        target_profile = _regional_profile(dx=5.0, dy=-3.0)
        with patch("routers.create_studio_pose_matching.analyse_face_pose", lambda _data: target_profile):
            candidate, metadata = build_regional_feature_restore_candidate(
                _image_bytes((180, 130, 110)),
                _image_bytes((35, 45, 55)),
                source_profile,
            )
        self.assertTrue(metadata["candidate_ready"], metadata)
        self.assertEqual(metadata["transform_model"], "single_similarity_uniform_scale")
        applied = [metadata["regions"][name] for name in metadata["regions_applied"]]
        scales = [item["shared_scale"] for item in applied]
        self.assertTrue(scales)
        self.assertLess(max(scales) - min(scales), 1e-7)
        self.assertLess(metadata["global_alignment"]["anisotropy"], 0.002)

    def test_local_feature_stretch_is_skipped_instead_of_getting_its_own_warp(self):
        source_profile = _regional_profile()
        target_profile = _regional_profile(dx=5.0, dy=-3.0)
        # Distort one eye region in the target. A per-region transform could
        # fit this patch by stretching it; the shared-transform policy must
        # reject only that region and keep the rest aligned as one face.
        ids = REGION_IDS["right_eye_brow"]
        centre_x, centre_y = 327.0 + 5.0, 245.0 - 3.0
        for landmark_id in ids:
            key = str(landmark_id)
            x, y = target_profile["keypoints"][key]
            px, py = x * 512.0, y * 768.0
            px = centre_x + (px - centre_x) * 1.18
            py = centre_y + (py - centre_y) * 0.90
            target_profile["keypoints"][key] = [px / 512.0, py / 768.0]

        with patch("routers.create_studio_pose_matching.analyse_face_pose", lambda _data: target_profile):
            candidate, metadata = build_regional_feature_restore_candidate(
                _image_bytes((180, 130, 110)),
                _image_bytes((35, 45, 55)),
                source_profile,
            )
        self.assertTrue(metadata["candidate_ready"], metadata)
        self.assertNotIn("right_eye_brow", metadata["regions_applied"])
        self.assertIn("left_eye_brow", metadata["regions_applied"])
        self.assertIn("nose", metadata["regions_applied"])
        self.assertIn("единым преобразованием", metadata["regions"]["right_eye_brow"]["reason"].lower())

    def test_full_face_restore_rejects_unexpected_face_scale_ratio(self):
        output_profile = _profile(dx=5, dy=-3, yaw=2.0, expression=0.21)
        output_profile["face_width_px"] = 240
        result, metadata = FeatureRestoreTests()._run_with_profile(output_profile, expression=0.20)
        self.assertFalse(metadata["applied"])
        self.assertGreater(metadata["alignment"]["scale_ratio_error"], 0.12)


if __name__ == "__main__":
    unittest.main()
