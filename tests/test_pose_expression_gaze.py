from pathlib import Path
from io import BytesIO
import sys
from types import SimpleNamespace

import pytest

BACKEND_ROOT = Path(__file__).resolve().parents[1] / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from routers.create_studio_pose_matching import (
    _expression_metrics,
    _pose_deltas,
    add_local_iris_edit_windows,
    choose_best_source,
)


def _profile(*, yaw, pitch=-155.0, roll=-2.0, expression=0.34,
             smile_score=0.0, gaze_x=0.0, gaze_y=0.0, quality=0.92):
    return {
        "face_width_px": 240,
        "face_height_px": 300,
        "quality_score": quality,
        "yaw_deg": yaw,
        "pitch_deg": pitch,
        "roll_deg": roll,
        "expression_index": expression,
        "smile_score": smile_score,
        "smile_detected": smile_score >= 0.22,
        "gaze_x": gaze_x,
        "gaze_y": gaze_y,
        "orientation_confidence": "high",
        "orientation_rotation_ccw": 0,
        "orientation_normalized": False,
    }


def _landmarks_for_mouth_and_gaze(corner_y=0.50, mouth_half_width=0.11, iris_shift_x=0.0):
    points = [SimpleNamespace(x=0.5, y=0.5) for _ in range(478)]
    # Eye corners and eye lids.
    for index, xy in {
        33: (0.25, 0.40), 133: (0.37, 0.40),
        263: (0.75, 0.40), 362: (0.63, 0.40),
        159: (0.31, 0.38), 145: (0.31, 0.42),
        386: (0.69, 0.38), 374: (0.69, 0.42),
        61: (0.50 - mouth_half_width, corner_y), 291: (0.50 + mouth_half_width, corner_y),
        13: (0.50, 0.51), 14: (0.50, 0.53),
    }.items():
        points[index] = SimpleNamespace(x=xy[0], y=xy[1])
    for index in range(468, 473):
        points[index] = SimpleNamespace(x=0.31 + iris_shift_x, y=0.40)
    for index in range(473, 478):
        points[index] = SimpleNamespace(x=0.69 + iris_shift_x, y=0.40)
    return points


def test_smile_metric_detects_raised_corners_and_not_flat_mouth():
    smiling = _expression_metrics(_landmarks_for_mouth_and_gaze(corner_y=0.48, mouth_half_width=0.15), 1000, 1000)
    neutral = _expression_metrics(_landmarks_for_mouth_and_gaze(corner_y=0.52, mouth_half_width=0.11), 1000, 1000)
    assert smiling[3] >= 0.22
    assert neutral[3] < 0.22




def test_wide_but_flat_neutral_mouth_is_not_enough_to_classify_a_smile():
    wide_neutral = _expression_metrics(_landmarks_for_mouth_and_gaze(corner_y=0.52, mouth_half_width=0.14), 1000, 1000)
    assert wide_neutral[3] < 0.28

def test_expression_metrics_measure_horizontal_gaze_separately_from_head_yaw():
    centered = _expression_metrics(_landmarks_for_mouth_and_gaze(iris_shift_x=0.0), 1000, 1000)
    shifted = _expression_metrics(_landmarks_for_mouth_and_gaze(iris_shift_x=0.02), 1000, 1000)
    assert centered[1] == pytest.approx(0.0)
    assert shifted[1] > centered[1]


def test_smiling_reference_is_preferred_when_template_smiles():
    neutral_best_pose = _profile(yaw=27.0, expression=0.35, smile_score=0.0)
    smiling_slightly_wider_pose = _profile(yaw=31.0, expression=0.36, smile_score=0.45)
    target = _profile(yaw=29.0, expression=0.37, smile_score=0.50)

    result = choose_best_source([neutral_best_pose, smiling_slightly_wider_pose], target)

    assert result["source_index"] == 1
    assert result["target_smiling"] is True
    assert result["smile_reference_available"] is True
    assert result["smile_priority_applied"] is True
    assert result["selected_source_smiling"] is True
    assert result["source_candidate_summary"][0]["selected_pool"] is False
    assert result["source_candidate_summary"][1]["selected_pool"] is True


def test_smiling_reference_wins_even_when_its_frontal_pose_is_less_exact():
    close_neutral = _profile(yaw=5.0, expression=0.34, smile_score=0.0)
    far_smile = _profile(yaw=31.0, expression=0.38, smile_score=0.50)
    target = _profile(yaw=4.0, expression=0.38, smile_score=0.50)

    result = choose_best_source([close_neutral, far_smile], target)

    assert result["source_index"] == 1
    assert result["smile_reference_available"] is True
    assert result["smile_priority_applied"] is True
    assert result["selected_source_smiling"] is True
    assert result["smile_selection_warning"]
    assert result["pose_mode"] == "FRONTAL"
    # Smile is prioritized, but a distant pose must not be hard-masked.
    assert result["face_mask"] is False


def test_horizontal_gaze_delta_is_part_of_source_ranking():
    wrong_gaze = _profile(yaw=27.0, expression=0.36, smile_score=0.45, gaze_x=-0.25)
    matching_gaze = _profile(yaw=27.0, expression=0.36, smile_score=0.45, gaze_x=0.03)
    target = _profile(yaw=27.0, expression=0.36, smile_score=0.45, gaze_x=0.03)

    result = choose_best_source([wrong_gaze, matching_gaze], target)

    assert result["source_index"] == 1
    assert result["deltas"]["gaze_x"] == pytest.approx(0.0)


def test_pose_deltas_report_smile_and_both_gaze_axes():
    source = _profile(yaw=10.0, smile_score=0.30, gaze_x=0.10, gaze_y=-0.10)
    target = _profile(yaw=10.0, smile_score=0.50, gaze_x=0.20, gaze_y=0.10)
    deltas = _pose_deltas(source, target)
    assert deltas["smile"] == pytest.approx(0.20)
    assert deltas["gaze_x"] == pytest.approx(0.10)
    assert deltas["gaze_y"] == pytest.approx(0.20)


def test_neutral_reference_does_not_get_hard_locked_under_smiling_template():
    neutral = _profile(yaw=3.0, expression=0.30, smile_score=0.0)
    smiling_target = _profile(yaw=2.0, expression=0.38, smile_score=0.50)

    result = choose_best_source([neutral], smiling_target)

    assert result["target_smiling"] is True
    assert result["smile_reference_available"] is False
    assert result["smile_selection_warning"]
    assert result["face_mask"] is False
    assert result["pose_transfer_required"] is False


def test_template_prompt_keeps_smile_and_uses_scene_gaze_independently_of_head_turn():
    batch_file = BACKEND_ROOT / "routers" / "create_studio_gpt_batch.py"
    source = batch_file.read_text(encoding="utf-8")
    assert source.count("FACE_TEMPLATE_EXPRESSION_GAZE_PROMPT") >= 4  # definition + three template paths
    assert "не делай нейтральное или серьёзное лицо" in source
    assert "используй именно его как основной ориентир мимики" in source
    assert "если ни один референс не улыбается" in source.lower()
    assert "не направляй глаза в объектив автоматически" in source
    assert "направление взгляда всегда бери из последнего изображения сцены" in source.lower()
    assert "положение головы и направление глаз — разные параметры" in source.lower()
    assert "повторяет наклон головы" in source


def test_current_templates_require_smile_even_when_scene_mesh_under_scores_it():
    smiling = _profile(yaw=4.0, expression=0.36, smile_score=0.42)
    neutral = _profile(yaw=3.0, expression=0.34, smile_score=0.0)
    # The detector says the target does not smile, but the current template set
    # is configured as smile-led and must still prefer a real smiling reference.
    target = _profile(yaw=2.0, expression=0.31, smile_score=0.0)

    result = choose_best_source([neutral, smiling], target)

    assert result["target_smiling"] is True
    assert result["target_smile_detected_by_mesh"] is False
    assert result["template_requires_smile"] is True
    assert result["source_index"] == 1
    assert result["selected_source_smiling"] is True


def test_smiling_reference_is_prioritized_when_template_face_is_not_detected():
    neutral = _profile(yaw=4.0, smile_score=0.0, quality=0.99)
    smiling = _profile(yaw=25.0, smile_score=0.50, quality=0.75)

    result = choose_best_source([neutral, smiling], None)

    assert result["source_index"] == 1
    assert result["smile_priority_applied"] is True
    assert result["selected_source_smiling"] is True


def test_smile_intensity_mismatch_disables_hard_face_mask():
    slight_smile = _profile(yaw=3.0, expression=0.34, smile_score=0.29)
    template_broad_smile = _profile(yaw=3.0, expression=0.42, smile_score=0.56)

    result = choose_best_source([slight_smile], template_broad_smile)

    assert result["selected_source_smiling"] is True
    assert result["smile_priority_applied"] is True
    assert result["face_mask"] is False


def _opaque_face_mask_png(size=(200, 200)):
    from PIL import Image
    image = Image.new("RGBA", size, (255, 255, 255, 255))
    out = BytesIO()
    image.save(out, format="PNG")
    image.close()
    return out.getvalue()


def _eye_profile_for_local_mask():
    return {
        "iris_regions": {
            "left": {"center": [0.35, 0.40], "radius_x": 0.022, "radius_y": 0.014},
            "right": {"center": [0.65, 0.40], "radius_x": 0.022, "radius_y": 0.014},
        },
        "keypoints": {
            "33": [0.25, 0.40], "133": [0.45, 0.40], "159": [0.35, 0.35], "145": [0.35, 0.45],
            "263": [0.55, 0.40], "362": [0.75, 0.40], "386": [0.65, 0.35], "374": [0.65, 0.45],
        },
    }


def test_local_gaze_edit_opens_only_two_small_iris_windows():
    from PIL import Image

    original = _opaque_face_mask_png()
    edited, info = add_local_iris_edit_windows(
        original,
        _eye_profile_for_local_mask(),
        {"gaze_x": 0.14, "gaze_y": 0.11},
    )
    assert info["applied"] is True
    assert info["regions"] == 2
    with Image.open(BytesIO(edited)) as mask:
        alpha = mask.getchannel("A")
        assert alpha.getpixel((70, 80)) < 255
        assert alpha.getpixel((130, 80)) < 255
        assert alpha.getpixel((15, 15)) == 255
        assert alpha.getpixel((100, 150)) == 255


def test_large_gaze_delta_keeps_original_full_face_mask_unchanged():
    original = _opaque_face_mask_png()
    edited, info = add_local_iris_edit_windows(
        original,
        _eye_profile_for_local_mask(),
        {"gaze_x": 0.44, "gaze_y": 0.10},
    )
    assert edited == original
    assert info["applied"] is False
    assert info["reason"] == "gaze_delta_outside_safe_local_range"


def test_missing_iris_landmarks_keeps_original_mask_unchanged():
    original = _opaque_face_mask_png()
    edited, info = add_local_iris_edit_windows(
        original,
        {"keypoints": _eye_profile_for_local_mask()["keypoints"]},
        {"gaze_x": 0.12, "gaze_y": 0.10},
    )
    assert edited == original
    assert info["applied"] is False


def test_gaze_difference_does_not_disable_an_otherwise_safe_frontal_face_mask():
    smiling_source = _profile(yaw=3.0, pitch=-155.0, roll=0.0, expression=0.36, smile_score=0.48, gaze_x=-0.20, gaze_y=0.05)
    target = _profile(yaw=3.0, pitch=-155.0, roll=0.0, expression=0.36, smile_score=0.48, gaze_x=0.10, gaze_y=0.08)
    result = choose_best_source([smiling_source], target)
    assert result["pose_mode"] == "FRONTAL"
    assert result["face_mask"] is True
    assert result["pose_transfer_required"] is False
    assert result["pixel_restore"] is False
    assert result["feature_restore"] is False
