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
    if not batch_file.exists():
        batch_file = Path(__file__).resolve().parent / "reference" / "create_studio_gpt_batch.py"
    source = batch_file.read_text(encoding="utf-8")
    assert source.count("FACE_TEMPLATE_EXPRESSION_GAZE_PROMPT") >= 4  # definition + three template paths
    assert "не делай нейтральное или серьёзное лицо" in source
    assert "используй именно его как основной ориентир мимики" in source
    assert "если ни один референс не улыбается" in source.lower()
    assert "повторяй направление взгляда из шаблона независимо от поворота головы" in source.lower()
    assert "последнем изображении сцены" in source.lower()
    assert "независимо от поворота головы" in source.lower()
    assert "если персонаж смотрит в объектив" in source.lower()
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


def _synthetic_local_gaze_profile(gaze_x=0.0, gaze_y=0.0):
    width, height = 360, 180
    keypoints = {}
    # Image-left eye: outer corner is left, inner corner is right.
    left_contour = {
        33:(0.25,0.42), 246:(0.27,0.395), 161:(0.29,0.385), 160:(0.31,0.38),
        159:(0.335,0.38), 158:(0.36,0.38), 157:(0.38,0.39), 173:(0.40,0.405),
        133:(0.42,0.42), 155:(0.40,0.435), 154:(0.38,0.45), 153:(0.36,0.46),
        145:(0.335,0.46), 144:(0.31,0.46), 163:(0.28,0.45), 7:(0.26,0.435),
    }
    keypoints.update({str(k): list(v) for k,v in left_contour.items()})
    # Image-right eye: preserve the same screen-coordinate gaze convention.
    right_contour = {
        263:(0.75,0.42), 466:(0.74,0.405), 388:(0.72,0.39), 387:(0.69,0.38),
        386:(0.665,0.38), 385:(0.64,0.38), 384:(0.62,0.39), 398:(0.60,0.405),
        362:(0.58,0.42), 382:(0.60,0.435), 381:(0.62,0.45), 380:(0.64,0.46),
        374:(0.665,0.46), 373:(0.69,0.46), 390:(0.72,0.45), 249:(0.73,0.435),
    }
    keypoints.update({str(k): list(v) for k,v in right_contour.items()})
    # Stable synthetic lip contour used by the pixel-integrity guard. The eye
    # postprocessor must never modify any pixels inside this mouth envelope.
    mouth_points = {
        146:(0.435,0.735), 91:(0.445,0.715), 181:(0.455,0.705), 84:(0.470,0.700),
        17:(0.500,0.700), 314:(0.530,0.700), 405:(0.545,0.705), 321:(0.555,0.715),
        375:(0.565,0.735), 308:(0.560,0.750), 324:(0.550,0.760), 318:(0.535,0.765),
        402:(0.520,0.770), 317:(0.500,0.772), 87:(0.480,0.770), 178:(0.465,0.765),
        88:(0.450,0.760), 95:(0.440,0.750), 78:(0.460,0.735), 191:(0.475,0.725),
        80:(0.490,0.720), 81:(0.500,0.718), 82:(0.510,0.720), 312:(0.525,0.725),
        311:(0.540,0.735), 310:(0.545,0.745), 415:(0.535,0.755), 409:(0.520,0.758),
        270:(0.510,0.755), 269:(0.500,0.752), 267:(0.490,0.755), 0:(0.500,0.735),
        37:(0.475,0.710), 39:(0.485,0.705), 40:(0.495,0.704), 185:(0.465,0.715),
        61:(0.435,0.735), 291:(0.565,0.735), 13:(0.500,0.718), 14:(0.500,0.752),
    }
    keypoints.update({str(k): list(v) for k, v in mouth_points.items()})
    # Explicit eye landmarks required by the production geometry helper.
    keypoints.update({
        "263":[0.75,0.42], "362":[0.58,0.42], "386":[0.665,0.38], "374":[0.665,0.46],
    })
    iris_regions = {}
    for name, mid_x in (("left", 0.335), ("right", 0.665)):
        eye_width = 0.17
        eye_height = 0.08
        iris_regions[name] = {
            "center": [mid_x + gaze_x * eye_width, 0.42 + gaze_y * eye_height],
            "radius_x": 0.018,
            "radius_y": 0.025,
        }
    return {
        "image_width": width,
        "image_height": height,
        "face_width_px": 180,
        "face_height_px": 120,
        "quality_score": 0.9,
        "yaw_deg": -10.0,
        "pitch_deg": -160.0,
        "roll_deg": 0.0,
        "smile_score": 0.4,
        "gaze_x": gaze_x,
        "gaze_y": gaze_y,
        "iris_regions": iris_regions,
        "keypoints": keypoints,
    }


def _synthetic_eye_image(profile):
    import cv2
    import numpy as np
    from PIL import Image
    width, height = profile["image_width"], profile["image_height"]
    canvas = np.full((height, width, 3), (110, 145, 180), dtype=np.uint8)
    for name, eye in profile["iris_regions"].items():
        cx = int(round(eye["center"][0] * width))
        cy = int(round(eye["center"][1] * height))
        eye_mid_x = int(round((profile["keypoints"]["33"][0] + profile["keypoints"]["133"][0]) * width / 2)) if name == "left" else int(round((profile["keypoints"]["263"][0] + profile["keypoints"]["362"][0]) * width / 2))
        eye_mid_y = int(round((profile["keypoints"]["159"][1] + profile["keypoints"]["145"][1]) * height / 2)) if name == "left" else int(round((profile["keypoints"]["386"][1] + profile["keypoints"]["374"][1]) * height / 2))
        cv2.ellipse(canvas, (eye_mid_x, eye_mid_y), (23, 8), 0, 0, 360, (245, 245, 245), -1)
        cv2.circle(canvas, (cx, cy), 5, (65, 105, 145), -1)
        cv2.circle(canvas, (cx, cy), 2, (12, 18, 24), -1)
        cv2.circle(canvas, (cx-1, cy-2), 1, (255, 255, 255), -1)
    output = BytesIO()
    Image.fromarray(canvas).save(output, format="PNG")
    return output.getvalue()


def test_local_gaze_postprocess_moves_only_two_irises_toward_template():
    from PIL import Image
    import numpy as np
    from routers.create_studio_pose_matching import apply_local_iris_gaze_correction

    generated = _synthetic_local_gaze_profile(gaze_x=0.0, gaze_y=0.0)
    target = _synthetic_local_gaze_profile(gaze_x=0.07, gaze_y=-0.08)
    original_bytes = _synthetic_eye_image(generated)
    corrected_bytes, info = apply_local_iris_gaze_correction(original_bytes, generated, target)

    assert info["applied"] is True
    assert info["regions"] == 2
    with Image.open(BytesIO(original_bytes)) as a, Image.open(BytesIO(corrected_bytes)) as b:
        original = np.asarray(a.convert("RGB"), dtype=np.int16)
        corrected = np.asarray(b.convert("RGB"), dtype=np.int16)
    # Only small eye-local disks are permitted to change.
    changed = np.max(np.abs(original - corrected), axis=2) > 2
    ys, xs = np.where(changed)
    assert len(xs) > 0
    assert xs.min() > 45 and xs.max() < 315
    assert ys.min() > 45 and ys.max() < 105
    assert not changed[10:30, 10:30].any()


def test_local_gaze_postprocess_uses_bounded_partial_step_for_moderately_large_shift():
    from routers.create_studio_pose_matching import apply_local_iris_gaze_correction

    generated = _synthetic_local_gaze_profile(gaze_x=0.0, gaze_y=0.0)
    # Reproduce the uploaded diagnostic's left-eye delta (-0.2117, +0.195).
    # The correction must take a bounded partial step rather than reject all work.
    target = _synthetic_local_gaze_profile(gaze_x=-0.2117, gaze_y=0.195)
    original_bytes = _synthetic_eye_image(generated)
    corrected_bytes, info = apply_local_iris_gaze_correction(original_bytes, generated, target)

    assert info["applied"] is True
    assert info["regions"] == 2
    assert info["partial_step"] is True
    assert info["correction_scale"] == pytest.approx(0.4, abs=0.001)
    assert info["max_correction_scale"] == pytest.approx(0.4, abs=0.001)
    assert info["requested_gaze_delta"]["left"]["x"] == pytest.approx(-0.2117, abs=0.01)
    assert info["applied_gaze_delta"]["left"]["x"] == pytest.approx(-0.08468, abs=0.001)
    assert info["applied_gaze_delta"]["left"]["y"] == pytest.approx(0.078, abs=0.001)
    assert corrected_bytes != original_bytes


def test_local_gaze_postprocess_never_moves_more_than_40_percent_in_one_pass():
    from routers.create_studio_pose_matching import apply_local_iris_gaze_correction

    generated = _synthetic_local_gaze_profile(gaze_x=0.0, gaze_y=0.0)
    target = _synthetic_local_gaze_profile(gaze_x=0.07, gaze_y=-0.08)
    original_bytes = _synthetic_eye_image(generated)
    corrected_bytes, info = apply_local_iris_gaze_correction(original_bytes, generated, target)

    assert info["applied"] is True
    assert info["correction_scale"] == pytest.approx(0.4, abs=0.001)
    assert info["applied_gaze_delta"]["left"]["x"] == pytest.approx(0.028, abs=0.001)
    assert info["applied_gaze_delta"]["left"]["y"] == pytest.approx(-0.032, abs=0.001)
    assert corrected_bytes != original_bytes


def test_local_gaze_postprocess_fails_closed_for_large_eye_shift():
    from routers.create_studio_pose_matching import apply_local_iris_gaze_correction

    generated = _synthetic_local_gaze_profile(gaze_x=0.0, gaze_y=0.0)
    # An extreme request would require less than the 20% minimum viable
    # fraction to remain inside the existing 0.16 horizontal safety envelope.
    target = _synthetic_local_gaze_profile(gaze_x=1.0, gaze_y=0.0)
    original_bytes = _synthetic_eye_image(generated)
    corrected_bytes, info = apply_local_iris_gaze_correction(original_bytes, generated, target)

    assert corrected_bytes == original_bytes
    assert info["applied"] is False
    assert info["reason"] == "gaze_delta_outside_safe_local_range"


def test_local_gaze_postprocess_fails_closed_when_target_eye_landmarks_missing():
    from routers.create_studio_pose_matching import apply_local_iris_gaze_correction

    generated = _synthetic_local_gaze_profile(gaze_x=0.0, gaze_y=0.0)
    target = _synthetic_local_gaze_profile(gaze_x=0.05, gaze_y=0.0)
    target["keypoints"].pop("466", None)
    original_bytes = _synthetic_eye_image(generated)
    corrected_bytes, info = apply_local_iris_gaze_correction(original_bytes, generated, target)

    assert corrected_bytes == original_bytes
    assert info["applied"] is False
    assert info["reason"] == "eye_landmarks_unavailable"


def test_generated_gaze_wrapper_accepts_only_verified_improvement(monkeypatch):
    import routers.create_studio_pose_matching as pose_module

    generated = _synthetic_local_gaze_profile(gaze_x=0.0, gaze_y=0.0)
    target = _synthetic_local_gaze_profile(gaze_x=0.07, gaze_y=-0.08)
    checked_profiles = iter((generated, target))
    monkeypatch.setattr(pose_module, "analyse_face_pose", lambda _image: next(checked_profiles))
    original_bytes = _synthetic_eye_image(generated)

    corrected_bytes, info = pose_module.correct_generated_gaze_to_template(original_bytes, target)

    assert info["attempted"] is True
    assert info["applied"] is True
    assert info["reason"] == "post_correction_checks_passed"
    assert info["gaze_error_after"] < info["gaze_error_before"]
    assert corrected_bytes != original_bytes


def test_generated_gaze_wrapper_ignores_smile_metric_drift_when_mouth_pixels_are_unchanged(monkeypatch):
    import copy
    import routers.create_studio_pose_matching as pose_module

    generated = _synthetic_local_gaze_profile(gaze_x=0.0, gaze_y=0.0)
    target = _synthetic_local_gaze_profile(gaze_x=0.07, gaze_y=-0.08)
    after = copy.deepcopy(generated)
    after["gaze_x"] = target["gaze_x"]
    after["gaze_y"] = target["gaze_y"]
    # Simulate FaceMesh re-scoring noise: the derived smile score shifts even
    # though the actual mouth pixels are byte-for-byte unchanged.
    after["smile_score"] = generated["smile_score"] + 0.10
    checked_profiles = iter((generated, after))
    monkeypatch.setattr(pose_module, "analyse_face_pose", lambda _image: next(checked_profiles))
    original_bytes = _synthetic_eye_image(generated)

    corrected_bytes, info = pose_module.correct_generated_gaze_to_template(original_bytes, target)

    assert info["applied"] is True
    assert info["pass_count_accepted"] == 1
    assert info["smile_score_metric_delta_first_pass"] == pytest.approx(0.10)
    assert info["smile_pixel_integrity_first_pass"]["verified"] is True
    assert info["smile_pixel_integrity_first_pass"]["changed_pixels"] == 0
    assert corrected_bytes != original_bytes


def test_generated_gaze_wrapper_rejects_any_actual_mouth_pixel_change(monkeypatch):
    import copy
    import routers.create_studio_pose_matching as pose_module
    from PIL import Image

    generated = _synthetic_local_gaze_profile(gaze_x=0.0, gaze_y=0.0)
    target = _synthetic_local_gaze_profile(gaze_x=0.07, gaze_y=-0.08)
    after = copy.deepcopy(generated)
    after["gaze_x"] = target["gaze_x"]
    after["gaze_y"] = target["gaze_y"]
    checked_profiles = iter((generated, after))
    monkeypatch.setattr(pose_module, "analyse_face_pose", lambda _image: next(checked_profiles))
    original_bytes = _synthetic_eye_image(generated)

    def fake_apply(image_bytes, _generated, _target):
        with Image.open(BytesIO(image_bytes)) as opened:
            edited = opened.convert("RGB")
        # Modify a pixel inside the synthetic mouth ROI (around x=0.5, y=0.735).
        edited.putpixel((180, 132), (255, 0, 0))
        out = BytesIO()
        edited.save(out, format="PNG")
        return out.getvalue(), {"applied": True, "regions": 2, "correction_scale": 0.4}

    monkeypatch.setattr(pose_module, "apply_local_iris_gaze_correction", fake_apply)
    corrected_bytes, info = pose_module.correct_generated_gaze_to_template(original_bytes, target)

    assert corrected_bytes == original_bytes
    assert info["applied"] is False
    assert info["reason"] == "post_correction_smile_pixel_integrity_failed"
    assert info["smile_pixel_integrity"]["verified"] is False
    assert info["smile_pixel_integrity"]["changed_pixels"] > 0


def test_two_pass_gaze_accepts_second_pass_when_both_mouth_and_head_geometry_are_unchanged(monkeypatch):
    import copy
    import routers.create_studio_pose_matching as pose_module

    generated = _synthetic_local_gaze_profile(gaze_x=0.0, gaze_y=0.0)
    target = _synthetic_local_gaze_profile(gaze_x=0.07, gaze_y=-0.08)
    after_first = _synthetic_local_gaze_profile(gaze_x=0.028, gaze_y=-0.032)
    after_second = _synthetic_local_gaze_profile(gaze_x=0.0448, gaze_y=-0.0512)
    # The second analysis retains a modest detector drift in smile_score.
    after_first["smile_score"] = generated["smile_score"] + 0.04
    after_second["smile_score"] = generated["smile_score"] + 0.05
    checked_profiles = iter((generated, after_first, after_second))
    monkeypatch.setattr(pose_module, "analyse_face_pose", lambda _image: next(checked_profiles))
    original_bytes = _synthetic_eye_image(generated)

    corrected_bytes, info = pose_module.correct_generated_gaze_to_template(original_bytes, target)

    assert info["applied"] is True
    assert info["pass_count_attempted"] == 2
    assert info["pass_count_accepted"] == 2
    assert info["second_pass_applied"] is True
    assert info["gaze_error_after_second_pass"] < info["gaze_error_after_first_pass"]
    assert info["smile_pixel_integrity_first_pass"]["verified"] is True
    assert info["smile_pixel_integrity_second_pass"]["verified"] is True
    assert corrected_bytes != original_bytes


def test_generated_gaze_wrapper_rolls_back_when_verification_does_not_improve(monkeypatch):
    import routers.create_studio_pose_matching as pose_module

    generated = _synthetic_local_gaze_profile(gaze_x=0.0, gaze_y=0.0)
    target = _synthetic_local_gaze_profile(gaze_x=0.07, gaze_y=-0.08)
    checked_profiles = iter((generated, generated))
    monkeypatch.setattr(pose_module, "analyse_face_pose", lambda _image: next(checked_profiles))
    original_bytes = _synthetic_eye_image(generated)

    corrected_bytes, info = pose_module.correct_generated_gaze_to_template(original_bytes, target)

    assert corrected_bytes == original_bytes
    assert info["applied"] is False
    assert info["reason"] == "post_correction_gaze_did_not_improve"


def test_generated_gaze_wrapper_does_not_block_iris_fix_for_21_degree_pitch_delta(monkeypatch):
    import copy
    import routers.create_studio_pose_matching as pose_module

    generated = _synthetic_local_gaze_profile(gaze_x=0.0, gaze_y=0.0)
    target = _synthetic_local_gaze_profile(gaze_x=0.07, gaze_y=-0.08)
    # This reproduces the reported failure: generated head pitch differs by 21.18°.
    generated.update({"yaw_deg": -17.90, "pitch_deg": -157.29, "roll_deg": -10.05})
    target.update({"yaw_deg": -22.74, "pitch_deg": -178.47, "roll_deg": -15.61})

    # Pixel-only iris movement must leave the generated head geometry unchanged.
    verified_after = copy.deepcopy(generated)
    verified_after["gaze_x"] = target["gaze_x"]
    verified_after["gaze_y"] = target["gaze_y"]
    checked_profiles = iter((generated, verified_after))
    monkeypatch.setattr(pose_module, "analyse_face_pose", lambda _image: next(checked_profiles))
    original_bytes = _synthetic_eye_image(generated)

    corrected_bytes, info = pose_module.correct_generated_gaze_to_template(original_bytes, target)

    assert info["attempted"] is True
    assert info["applied"] is True
    assert info["head_pose_delta"]["pitch_deg"] == pytest.approx(21.18, abs=0.02)
    assert info["head_pose_gate"] == "diagnostic_only_for_iris_local_edit"
    assert info["reason"] == "post_correction_checks_passed"
    assert info["gaze_error_after"] < info["gaze_error_before"]
    assert corrected_bytes != original_bytes


def _synthetic_narrow_upper_eyelid_profile(gaze_y=0.0):
    """Synthetic eye with a naturally lowered upper lid and a slightly occluded iris."""
    profile = _synthetic_local_gaze_profile(gaze_x=0.0, gaze_y=gaze_y)
    # Bring the central upper-lid landmarks down while retaining the same
    # outer eye corners and lower lid. This makes a 40% upward iris step
    # partially overlap the upper eyelid without moving the iris centre outside.
    for point_id, y in {
        "160": 0.395, "159": 0.390, "158": 0.395, "157": 0.400,
        "387": 0.395, "386": 0.390, "385": 0.395, "384": 0.400,
    }.items():
        profile["keypoints"][point_id][1] = y
    eye_mid_y = (0.390 + 0.460) / 2.0
    eye_height = 0.460 - 0.390
    for region in profile["iris_regions"].values():
        region["center"][1] = eye_mid_y + gaze_y * eye_height
    return profile


def test_local_gaze_allows_partial_eyelid_occlusion_and_preserves_lid_pixels():
    import cv2
    import numpy as np
    from PIL import Image
    from routers.create_studio_pose_matching import (
        _eye_gaze_measurements,
        apply_local_iris_gaze_correction,
    )

    generated = _synthetic_narrow_upper_eyelid_profile(gaze_y=0.0)
    target = _synthetic_narrow_upper_eyelid_profile(gaze_y=-0.50)
    original_bytes = _synthetic_eye_image(generated)
    corrected_bytes, info = apply_local_iris_gaze_correction(original_bytes, generated, target)

    assert info["applied"] is True
    assert info["regions"] == 2
    assert info["eyelid_overlap_allowed"] is True
    assert info["eyelid_pixels_preserved"] is True
    assert info["correction_scale"] == pytest.approx(0.40, abs=0.001)
    assert info["reason"] == "both_irises_shifted_with_eyelid_occlusion_clipped"
    assert info["eyes"]["left"]["target_visible_fraction"] < 1.0
    assert info["eyes"]["right"]["target_visible_fraction"] < 1.0
    assert info["eyes"]["left"]["target_visible_fraction"] >= 0.55
    assert info["eyes"]["right"]["target_visible_fraction"] >= 0.55

    with Image.open(BytesIO(original_bytes)) as a, Image.open(BytesIO(corrected_bytes)) as b:
        original = np.asarray(a.convert("RGB"), dtype=np.int16)
        corrected = np.asarray(b.convert("RGB"), dtype=np.int16)

    changed = np.max(np.abs(original - corrected), axis=2) > 2
    generated_eyes = _eye_gaze_measurements(generated)
    protected = np.ones(changed.shape, dtype=np.uint8) * 255
    for eye in generated_eyes.values():
        aperture = np.zeros(changed.shape, dtype=np.uint8)
        cv2.fillPoly(aperture, [np.asarray(eye["contour"], dtype=np.int32)], 255)
        safe_aperture = cv2.erode(aperture, np.ones((3, 3), dtype=np.uint8), iterations=1)
        protected[safe_aperture > 0] = 0
    # No changed pixel may cross the one-pixel eyelid guard or touch another
    # part of the face: only the visible interior of the two eye openings changes.
    assert not changed[protected > 0].any()


def test_local_gaze_rejects_destination_when_iris_centre_leaves_eye_aperture():
    from routers.create_studio_pose_matching import apply_local_iris_gaze_correction

    generated = _synthetic_narrow_upper_eyelid_profile(gaze_y=-0.35)
    target = _synthetic_narrow_upper_eyelid_profile(gaze_y=-1.40)
    original_bytes = _synthetic_eye_image(generated)
    corrected_bytes, info = apply_local_iris_gaze_correction(original_bytes, generated, target)

    assert corrected_bytes == original_bytes
    assert info["applied"] is False
    assert info["reason"] == "target_iris_center_outside_eye_aperture"


def test_generated_gaze_wrapper_accepts_two_verified_bounded_passes(monkeypatch):
    import routers.create_studio_pose_matching as pose_module

    generated = _synthetic_local_gaze_profile(gaze_x=0.0, gaze_y=0.0)
    target = _synthetic_local_gaze_profile(gaze_x=0.07, gaze_y=-0.08)
    # Each pass moves 40% of its remaining delta: 0 -> 0.028 -> 0.0448.
    after_first = _synthetic_local_gaze_profile(gaze_x=0.028, gaze_y=-0.032)
    after_second = _synthetic_local_gaze_profile(gaze_x=0.0448, gaze_y=-0.0512)
    checked_profiles = iter((generated, after_first, after_second))
    monkeypatch.setattr(pose_module, "analyse_face_pose", lambda _image: next(checked_profiles))
    original_bytes = _synthetic_eye_image(generated)

    corrected_bytes, info = pose_module.correct_generated_gaze_to_template(original_bytes, target)

    assert corrected_bytes != original_bytes
    assert info["attempted"] is True
    assert info["applied"] is True
    assert info["reason"] == "two_pass_checks_passed"
    assert info["pass_count_attempted"] == 2
    assert info["pass_count_accepted"] == 2
    assert info["second_pass_attempted"] is True
    assert info["second_pass_applied"] is True
    assert info["correction_scales"] == pytest.approx([0.4, 0.4], abs=0.001)
    assert info["nominal_cumulative_correction_scale"] == pytest.approx(0.64, abs=0.001)
    assert info["gaze_error_after_first_pass"] > info["gaze_error_after_second_pass"]
    assert info["gaze_error_after"] == pytest.approx(info["gaze_error_after_second_pass"], abs=0.0001)
    assert [item["accepted"] for item in info["passes"]] == [True, True]


def test_generated_gaze_wrapper_keeps_first_pass_when_second_pass_fails_verification(monkeypatch):
    import routers.create_studio_pose_matching as pose_module

    generated = _synthetic_local_gaze_profile(gaze_x=0.0, gaze_y=0.0)
    target = _synthetic_local_gaze_profile(gaze_x=0.07, gaze_y=-0.08)
    after_first = _synthetic_local_gaze_profile(gaze_x=0.028, gaze_y=-0.032)
    # The second edit is simulated as producing no further measurable improvement.
    checked_profiles = iter((generated, after_first, after_first))
    monkeypatch.setattr(pose_module, "analyse_face_pose", lambda _image: next(checked_profiles))
    original_bytes = _synthetic_eye_image(generated)
    expected_first_pass, first_info = pose_module.apply_local_iris_gaze_correction(
        original_bytes, generated, target
    )
    assert first_info["applied"] is True

    returned_bytes, info = pose_module.correct_generated_gaze_to_template(original_bytes, target)

    assert returned_bytes == expected_first_pass
    assert info["applied"] is True
    assert info["reason"] == "first_pass_retained_second_pass_verification_failed"
    assert info["pass_count_attempted"] == 2
    assert info["pass_count_accepted"] == 1
    assert info["second_pass_attempted"] is True
    assert info["second_pass_applied"] is False
    assert info["best_pass_retained"] == 1
    assert info["gaze_error_after"] == pytest.approx(info["gaze_error_after_first_pass"], abs=0.0001)
    assert info["passes"][0]["accepted"] is True
    assert info["passes"][1]["accepted"] is False
