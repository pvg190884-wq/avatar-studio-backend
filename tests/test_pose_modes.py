from pathlib import Path
import sys

import pytest

BACKEND_ROOT = Path(__file__).resolve().parents[1] / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from routers.create_studio_pose_matching import choose_best_source, classify_pose_mode


def _profile(*, yaw, pitch=-155.0, roll=-2.0, expression=0.2, gaze=0.0, quality=0.92):
    return {
        "face_width_px": 240,
        "face_height_px": 300,
        "quality_score": quality,
        "yaw_deg": yaw,
        "pitch_deg": pitch,
        "roll_deg": roll,
        "expression_index": expression,
        "gaze_y": gaze,
        "orientation_confidence": "high",
        "orientation_rotation_ccw": 0,
        "orientation_normalized": False,
    }


def test_pose_mode_classifier_has_three_target_bands_and_unknown():
    assert classify_pose_mode(_profile(yaw=4.0)) == "FRONTAL"
    assert classify_pose_mode(_profile(yaw=27.0)) == "HALF_TURN"
    assert classify_pose_mode(_profile(yaw=56.0)) == "PROFILE"
    assert classify_pose_mode({"pitch_deg": -155.0}) == "UNKNOWN"


def test_frontal_target_keeps_mask_even_when_relative_yaw_crosses_transfer_gate():
    # Regression: 12.78 degrees previously disabled the mask even for a frontal target.
    source = _profile(yaw=14.8, pitch=-157.3, roll=-1.52, expression=0.2923, gaze=-0.0899)
    target = _profile(yaw=3.0, pitch=-153.94, roll=-8.51, expression=0.4476, gaze=-0.0643)
    result = choose_best_source([source], target)
    assert result["pose_mode"] == "FRONTAL"
    assert result["pose_transfer_required"] is False
    assert result["face_mask"] is True
    assert result["pixel_restore"] is False


def test_half_turn_matching_real_source_uses_mask_without_reconstruction():
    source = _profile(yaw=27.0, pitch=-155.0, roll=-2.0, expression=0.20)
    target = _profile(yaw=31.0, pitch=-152.0, roll=-1.0, expression=0.23)
    result = choose_best_source([source], target)
    assert result["pose_mode"] == "HALF_TURN"
    assert result["face_mask"] is True
    assert result["pose_transfer_required"] is False


def test_half_turn_without_matching_source_uses_pose_transfer():
    source = _profile(yaw=2.0, pitch=-155.0, roll=-2.0, expression=0.20)
    target = _profile(yaw=28.0, pitch=-153.0, roll=-4.0, expression=0.23)
    result = choose_best_source([source], target)
    assert result["pose_mode"] == "HALF_TURN"
    assert result["face_mask"] is False
    assert result["pose_transfer_required"] is True
    assert result["pose_mode_warning"]


def test_profile_without_side_reference_returns_warning_and_generates_without_mask():
    source = _profile(yaw=3.0, pitch=-155.0, roll=-2.0, expression=0.20)
    target = _profile(yaw=58.0, pitch=-152.0, roll=-4.0, expression=0.23)
    result = choose_best_source([source], target)
    assert result["pose_mode"] == "PROFILE"
    assert result["face_mask"] is False
    assert result["pose_transfer_required"] is True
    assert result["profile_reference_available"] is False
    assert "нет подходящего бокового снимка" in result["pose_mode_warning"].lower()


def test_profile_with_matching_side_reference_keeps_mask():
    source = _profile(yaw=54.0, pitch=-155.0, roll=-2.0, expression=0.20)
    target = _profile(yaw=58.0, pitch=-152.0, roll=-4.0, expression=0.23)
    result = choose_best_source([source], target)
    assert result["pose_mode"] == "PROFILE"
    assert result["profile_reference_available"] is True
    assert result["face_mask"] is True
    assert result["pose_transfer_required"] is False


def test_half_turn_with_close_real_source_uses_mask_at_previous_close_guided_boundary():
    # A real half-turn source that falls inside the previous CLOSE_GUIDED
    # envelope should retain the mask instead of triggering reconstruction.
    source = _profile(yaw=17.0, pitch=-155.0, roll=-2.0, expression=0.20, gaze=0.0)
    target = _profile(yaw=31.0, pitch=-145.0, roll=6.0, expression=0.40, gaze=0.0)
    result = choose_best_source([source], target)
    assert result["pose_mode"] == "HALF_TURN"
    assert result["deltas"]["yaw_deg"] == pytest.approx(14.0)
    assert result["face_mask"] is True
    assert result["pose_transfer_required"] is False


def test_masked_prompt_path_retains_head_geometry_and_body_guards():
    batch_file = BACKEND_ROOT / "routers" / "create_studio_gpt_batch.py"
    source = batch_file.read_text(encoding="utf-8")
    start = source.index("if face_lock_payload:\n", source.index("identity_prompt = _prompt_for_identity_match"))
    end = source.index('prompt += "\\n\\n" + FACE_HAIR_HEADWEAR_INTEGRATION_PROMPT', start)
    masked_branch = source[start:end]
    assert "FACE_MASKED_EDIT_INSTRUCTIONS" in masked_branch
    assert "FACE_GEOMETRY_PRESERVATION_PROMPT" in masked_branch
    assert "FACE_HEAD_BODY_NATURALNESS_PROMPT" in masked_branch


def test_headwear_prompt_is_applied_after_pose_mode_routing():
    batch_file = BACKEND_ROOT / "routers" / "create_studio_gpt_batch.py"
    source = batch_file.read_text(encoding="utf-8")
    start = source.index("if face_lock_payload:\n", source.index("identity_prompt = _prompt_for_identity_match"))
    end = source.index("task_id = str(spec.get(\"task_id\")", start)
    assembly = source[start:end]
    assert assembly.count("FACE_HAIR_HEADWEAR_INTEGRATION_PROMPT") == 1
    assert "детского размера" in source
    assert "никогда не прорастают сквозь" in source
