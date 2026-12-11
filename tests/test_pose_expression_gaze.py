from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from routers.create_studio_pose_matching import (
    _expression_metrics,
    _pose_deltas,
    choose_best_source,
)


def _profile(*, yaw=3.0, pitch=-155.0, roll=0.0, expression=0.36,
             smile_score=0.45, quality=0.92, **extra):
    profile = {
        "face_width_px": 240,
        "face_height_px": 300,
        "quality_score": quality,
        "yaw_deg": yaw,
        "pitch_deg": pitch,
        "roll_deg": roll,
        "expression_index": expression,
        "smile_score": smile_score,
        "smile_detected": smile_score >= 0.28,
        "orientation_confidence": "high",
        "orientation_rotation_ccw": 0,
        "orientation_normalized": False,
    }
    profile.update(extra)
    return profile


def _landmarks_for_mouth(corner_y=0.50, mouth_half_width=0.11):
    points = [SimpleNamespace(x=0.5, y=0.5) for _ in range(478)]
    for index, xy in {
        33: (0.25, 0.40), 263: (0.75, 0.40),
        61: (0.50 - mouth_half_width, corner_y),
        291: (0.50 + mouth_half_width, corner_y),
        13: (0.50, 0.51), 14: (0.50, 0.53),
    }.items():
        points[index] = SimpleNamespace(x=xy[0], y=xy[1])
    return points


def test_smile_metric_detects_raised_corners_and_not_flat_mouth():
    smiling = _expression_metrics(_landmarks_for_mouth(corner_y=0.48, mouth_half_width=0.15), 1000, 1000)
    neutral = _expression_metrics(_landmarks_for_mouth(corner_y=0.52, mouth_half_width=0.11), 1000, 1000)
    assert smiling[1] >= 0.22
    assert neutral[1] < 0.22


def test_wide_but_flat_neutral_mouth_is_not_enough_to_classify_a_smile():
    wide_neutral = _expression_metrics(_landmarks_for_mouth(corner_y=0.52, mouth_half_width=0.14), 1000, 1000)
    assert wide_neutral[1] < 0.28


def test_expression_metrics_ignore_iris_and_pupil_landmarks():
    landmarks = [SimpleNamespace(x=0.5, y=0.5) for _ in range(478)]
    for index, xy in {
        33: (0.25, 0.40), 263: (0.75, 0.40),
        61: (0.39, 0.50), 291: (0.61, 0.50),
        13: (0.50, 0.49), 14: (0.50, 0.53),
    }.items():
        landmarks[index] = SimpleNamespace(x=xy[0], y=xy[1])
    first = _expression_metrics(landmarks, 1000, 1000)

    # Move every iris/pupil landmark dramatically. Mouth-only metrics must
    # remain unchanged because gaze measurement was rolled back completely.
    shifted = list(landmarks)
    for index in range(468, 478):
        shifted[index] = SimpleNamespace(x=0.95 if index < 473 else 0.05, y=0.05)
    second = _expression_metrics(shifted, 1000, 1000)
    assert len(first) == 2
    assert second == pytest.approx(first)



def test_smiling_reference_is_preferred_when_template_smiles():
    neutral_best_pose = _profile(yaw=27.0, smile_score=0.0, expression=0.35)
    smiling_slightly_wider_pose = _profile(yaw=31.0, smile_score=0.45, expression=0.36)
    target = _profile(yaw=29.0, smile_score=0.50, expression=0.37)

    result = choose_best_source([neutral_best_pose, smiling_slightly_wider_pose], target)

    assert result["source_index"] == 1
    assert result["target_smiling"] is True
    assert result["smile_reference_available"] is True
    assert result["smile_priority_applied"] is True
    assert result["selected_source_smiling"] is True


def test_smiling_reference_wins_even_when_its_frontal_pose_is_less_exact():
    neutral_exact = _profile(yaw=1.0, smile_score=0.0, expression=0.36, quality=0.99)
    smiling_close = _profile(yaw=8.0, smile_score=0.52, expression=0.38, quality=0.78)
    target = _profile(yaw=1.0, smile_score=0.50, expression=0.36)
    result = choose_best_source([neutral_exact, smiling_close], target)
    assert result["source_index"] == 1
    assert result["selected_source_smiling"] is True


def test_neutral_reference_does_not_get_hard_locked_under_smiling_template():
    neutral = _profile(yaw=3.0, smile_score=0.0)
    target = _profile(yaw=3.0, smile_score=0.55)
    result = choose_best_source([neutral], target)
    assert result["selected_source_smiling"] is False
    assert result["face_lock"] is False
    assert result["feature_restore"] is False
    assert result["smile_selection_warning"]


def test_current_templates_require_smile_even_when_scene_mesh_under_scores_it():
    smiling = _profile(yaw=4.0, smile_score=0.42)
    neutral = _profile(yaw=3.0, smile_score=0.0)
    target = _profile(yaw=2.0, smile_score=0.0)
    result = choose_best_source([neutral, smiling], target)
    assert result["target_smiling"] is True
    assert result["target_smile_detected_by_mesh"] is False
    assert result["template_requires_smile"] is True
    assert result["source_index"] == 1


def test_direction_of_gaze_is_not_part_of_source_selection_or_pose_deltas():
    # Deliberately conflicting legacy gaze metadata must not change source ranking.
    source_matching_old_gaze = _profile(yaw=25.0, smile_score=0.48, gaze_x=0.0, gaze_y=0.0)
    preferred_source = _profile(yaw=25.0, smile_score=0.48, gaze_x=0.95, gaze_y=-0.95)
    target = _profile(yaw=30.0, smile_score=0.48, gaze_x=0.0, gaze_y=0.0)

    result = choose_best_source(
        [source_matching_old_gaze, preferred_source], target, preferred_source_index=1
    )

    assert result["source_index"] == 1
    assert "gaze_x" not in result["deltas"]
    assert "gaze_y" not in result["deltas"]
    assert "gaze_x" not in _pose_deltas(source_matching_old_gaze, target)
    from routers.create_studio_pose_matching import _orientation_metrics
    orientation_a = _orientation_metrics({**source_matching_old_gaze, "keypoints": {}})
    orientation_b = _orientation_metrics({**preferred_source, "keypoints": {}})
    assert orientation_a == orientation_b
    assert "orientation_gaze_sane" not in orientation_a


def test_large_gaze_difference_does_not_disable_an_otherwise_safe_face_mask():
    source = _profile(yaw=3.0, pitch=-155.0, roll=0.0, expression=0.36,
                      smile_score=0.48, gaze_x=-0.90, gaze_y=0.90)
    target = _profile(yaw=3.0, pitch=-155.0, roll=0.0, expression=0.36,
                      smile_score=0.48, gaze_x=0.90, gaze_y=-0.90)

    result = choose_best_source([source], target)

    assert result["pose_mode"] == "FRONTAL"
    assert result["face_mask"] is True
    assert result["pixel_restore"] is True
    assert result["pose_transfer_required"] is False


def test_iris_pixel_edit_helpers_are_absent_from_pose_matching_module():
    import routers.create_studio_pose_matching as pose_module

    assert not hasattr(pose_module, "add_local_iris_edit_windows")
    assert not hasattr(pose_module, "apply_local_iris_gaze_correction")
    assert not hasattr(pose_module, "correct_generated_gaze_to_template")


def test_batch_route_never_opens_iris_mask_windows_or_rewrites_generated_eyes():
    batch_source = (BACKEND_ROOT / "routers" / "create_studio_gpt_batch.py").read_text(encoding="utf-8")
    assert "add_local_iris_edit_windows" not in batch_source
    assert "correct_generated_gaze_to_template" not in batch_source
    assert 'raw_path + ".gaze.tmp"' not in batch_source
    assert "disabled_to_preserve_natural_eye_rendering" in batch_source


def test_template_prompt_keeps_natural_scene_gaze_without_local_iris_surgery():
    batch_source = (BACKEND_ROOT / "routers" / "create_studio_gpt_batch.py").read_text(encoding="utf-8")
    start = batch_source.index("FACE_TEMPLATE_EXPRESSION_GAZE_PROMPT =")
    end = batch_source.index('""".strip()', start)
    prompt = batch_source[start:end].lower()
    assert "направление взгляда всегда бери из последнего изображения сцены" in prompt
    assert "не направляй глаза в объектив автоматически" in prompt
    assert "не выполняй отдельную локальную перестановку" in prompt
    assert "глаза должны оставаться естественной частью" in prompt
    assert "меняй только положение радужки" not in prompt
