from pathlib import Path
import sys

BACKEND_ROOT = Path(__file__).resolve().parents[2]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from routers.create_studio_face_lock import compare_face_geometry_profiles


def _profile(*, width=60, height=90, yaw=0.0, pitch=0.0, roll=0.0, height_delta=0.0):
    # Coordinates are normalized to a 100x120 image. Distances are scaled
    # against the face bbox, so the profile is independent of canvas size.
    points = {
        "33": [0.25, 0.40], "263": [0.75, 0.40],
        "234": [0.20, 0.60], "454": [0.80, 0.60],
        "61": [0.35, 0.70], "291": [0.65, 0.70],
        "1": [0.50, 0.65], "152": [0.50, 0.90],
    }
    if height_delta:
        points["152"] = [0.50, 0.90 + height_delta]
    return {
        "face_bbox": [20, 10, width, height],
        "face_width_px": width,
        "face_height_px": height,
        "yaw_deg": yaw,
        "pitch_deg": pitch,
        "roll_deg": roll,
        "keypoints": points,
    }


def test_same_pose_and_same_face_geometry_is_within_tolerance():
    result = compare_face_geometry_profiles(_profile(), _profile(), (100, 120), (100, 120))
    assert result["status"] == "within_diagnostic_tolerance"
    assert result["warning_metrics"] == []


def test_face_aspect_change_is_flagged_for_visual_review():
    result = compare_face_geometry_profiles(
        _profile(width=60, height=90),
        _profile(width=60, height=110),
        (100, 120),
        (100, 120),
    )
    assert result["status"] == "review"
    assert "face_height_to_width" in result["warning_metrics"]


def test_different_head_pose_is_not_compared_as_a_flattening_warning():
    result = compare_face_geometry_profiles(
        _profile(yaw=0),
        _profile(yaw=18),
        (100, 120),
        (100, 120),
    )
    assert result["status"] == "not_comparable_different_view"
