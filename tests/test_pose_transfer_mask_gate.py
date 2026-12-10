from pathlib import Path
import sys

import pytest

BACKEND_ROOT = Path(__file__).resolve().parents[1] / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from routers.create_studio_pose_matching import choose_best_source


def _profile(*, yaw, pitch=-155.0, roll=-2.0, expression=0.2, gaze=0.0):
    return {
        "face_width_px": 240,
        "face_height_px": 300,
        "quality_score": 0.9,
        "yaw_deg": yaw,
        "pitch_deg": pitch,
        "roll_deg": roll,
        "expression_index": expression,
        "gaze_y": gaze,
        "orientation_confidence": "high",
    }


def test_half_turn_with_close_real_source_keeps_mask_to_preserve_identity():
    # The latest diagnostic has a 12.78-degree delta. In Pose Modes this is
    # still inside the prior CLOSE_GUIDED envelope, so a real near-half-turn
    # source is preferred over unnecessary face reconstruction.
    source = _profile(yaw=14.8, pitch=-157.3, roll=-1.52, expression=0.2923, gaze=-0.0899)
    target = _profile(yaw=27.58, pitch=-153.94, roll=-8.51, expression=0.4476, gaze=-0.0643)

    result = choose_best_source([source], target)

    assert result["match_class"] == "CLOSE_GUIDED"
    assert result["deltas"]["yaw_deg"] == pytest.approx(12.78)
    assert result["pose_mode"] == "HALF_TURN"
    assert result["pose_transfer_required"] is False
    assert result["face_mask"] is True
    assert result["pixel_restore"] is False
    assert result["feature_restore"] is False
    assert "близкий реальный ракурс" in result["message"].lower()


def test_near_identical_pose_keeps_existing_face_mask_behavior():
    source = _profile(yaw=10.0, pitch=-155.0, roll=-2.0, expression=0.20, gaze=0.02)
    target = _profile(yaw=14.0, pitch=-152.0, roll=-1.0, expression=0.23, gaze=0.04)

    result = choose_best_source([source], target)

    assert result["pose_transfer_required"] is False
    assert result["face_mask"] is True
    assert result["match_class"] == "PIXEL_LOCK"
