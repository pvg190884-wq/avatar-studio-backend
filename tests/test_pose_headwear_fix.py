from pathlib import Path
import ast
import io
import sys
from types import SimpleNamespace

import pytest
from PIL import Image, ImageStat

BACKEND_ROOT = Path(__file__).resolve().parents[1] / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from routers.create_studio_pose_matching import (
    PoseMatchingError,
    _body_orientation_metrics_from_landmarks,
    _orientation_metrics,
    _orientation_needs_search,
    choose_best_source,
    normalize_face_reference_bytes,
)


def _pose_landmarks(*, inverted=False, sideways=False):
    pts = [SimpleNamespace(x=0.5, y=0.5, visibility=0.0) for _ in range(33)]
    if sideways:
        nose = (0.50, 0.20)
        left_shoulder, right_shoulder = (0.30, 0.50), (0.30, 0.62)
        left_hip, right_hip = (0.62, 0.50), (0.62, 0.62)
        left_ankle, right_ankle = (0.90, 0.50), (0.90, 0.62)
    elif inverted:
        nose = (0.50, 0.82)
        left_shoulder, right_shoulder = (0.35, 0.72), (0.65, 0.72)
        left_hip, right_hip = (0.40, 0.45), (0.60, 0.45)
        left_ankle, right_ankle = (0.45, 0.10), (0.55, 0.10)
    else:
        nose = (0.50, 0.18)
        left_shoulder, right_shoulder = (0.35, 0.28), (0.65, 0.28)
        left_hip, right_hip = (0.40, 0.55), (0.60, 0.55)
        left_ankle, right_ankle = (0.45, 0.90), (0.55, 0.90)
    coordinates = {
        0: nose,
        11: left_shoulder,
        12: right_shoulder,
        23: left_hip,
        24: right_hip,
        27: left_ankle,
        28: right_ankle,
    }
    for index, (x, y) in coordinates.items():
        pts[index] = SimpleNamespace(x=x, y=y, visibility=0.99)
    return pts


def _face_profile(face_center_y=0.30):
    points = {
        "33": [0.40, face_center_y - 0.08],
        "133": [0.45, face_center_y - 0.08],
        "263": [0.55, face_center_y - 0.08],
        "362": [0.60, face_center_y - 0.08],
        "1": [0.50, face_center_y],
        "13": [0.48, face_center_y + 0.07],
        "14": [0.52, face_center_y + 0.08],
        "61": [0.46, face_center_y + 0.08],
        "291": [0.54, face_center_y + 0.08],
    }
    return {
        "keypoints": points,
        "face_bbox": [400, int(face_center_y * 1000 - 100), 200, 200],
        "face_width_px": 200,
        "face_height_px": 200,
        "image_width": 1000,
        "image_height": 1000,
        "quality_score": 0.9,
        "gaze_y": 0.0,
    }


def test_body_axis_accepts_upright_person():
    metrics = _body_orientation_metrics_from_landmarks(_pose_landmarks(), 1000, 1000)
    assert metrics["body_pose_available"] is True
    assert metrics["body_upright"] is True
    assert metrics["torso_down_cos"] > 0.9


def test_body_axis_rejects_upside_down_person():
    metrics = _body_orientation_metrics_from_landmarks(_pose_landmarks(inverted=True), 1000, 1000)
    assert metrics["body_pose_available"] is True
    assert metrics["body_upright"] is False
    assert metrics["torso_down_cos"] < -0.9


def test_body_axis_rejects_sideways_person():
    metrics = _body_orientation_metrics_from_landmarks(_pose_landmarks(sideways=True), 1000, 1000)
    assert metrics["body_pose_available"] is True
    assert metrics["body_upright"] is False


def test_face_center_near_bottom_triggers_orientation_search_even_with_level_eyes():
    profile = _face_profile(face_center_y=0.78)
    metrics = _orientation_metrics(profile)
    assert metrics["eye_tilt_deg"] < 1.0
    assert metrics["face_position_penalty"] > 30
    assert _orientation_needs_search(profile) is True


def test_face_center_in_upper_half_does_not_add_bottom_penalty():
    metrics = _orientation_metrics(_face_profile(face_center_y=0.28))
    assert metrics["face_position_penalty"] == 0



def test_body_confirmation_prevents_lower_composition_from_triggering_rotation():
    profile = _face_profile(face_center_y=0.70)
    profile["body_upright"] = True
    metrics = _orientation_metrics(profile)
    assert metrics["face_center_y_norm"] == pytest.approx(0.70)
    assert _orientation_needs_search(profile) is False


def test_low_confidence_orientation_is_not_used_for_source_selection():
    low_confidence_profile = {
        "face_width_px": 240,
        "face_height_px": 300,
        "quality_score": 0.9,
        "orientation_confidence": "low",
    }
    with pytest.raises(PoseMatchingError):
        choose_best_source([low_confidence_profile], None)


def test_batch_route_defines_every_referenced_face_prompt_constant():
    batch_file = BACKEND_ROOT / "routers" / "create_studio_gpt_batch.py"
    tree = ast.parse(batch_file.read_text(encoding="utf-8"))
    defined = set()
    loaded = set()
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    defined.add(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            defined.add(node.target.id)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id.startswith("FACE_"):
            loaded.add(node.id)
    assert loaded <= defined
    assert "FACE_HEAD_BODY_NATURALNESS_PROMPT" in defined
    assert "FACE_HAIR_HEADWEAR_INTEGRATION_PROMPT" in defined
    assert "FACE_TEMPLATE_HEAD_POSE_PROMPT" in defined


def test_headwear_prompt_explicitly_fits_hat_to_child_head():
    batch_text = (BACKEND_ROOT / "routers" / "create_studio_gpt_batch.py").read_text(encoding="utf-8")
    assert "детского размера" in batch_text
    assert "макушка пропорциональна черепу" in batch_text
    assert "никогда не прорастают сквозь" in batch_text


def test_normalize_reference_bytes_rotates_pixels_not_only_metadata():
    image = Image.new("RGB", (320, 240), "white")
    pixels = image.load()
    for y in range(10, 70):
        for x in range(10, 70):
            pixels[x, y] = (255, 0, 0)  # top-left block
    for y in range(170, 230):
        for x in range(250, 310):
            pixels[x, y] = (0, 0, 255)  # bottom-right block
    stream = io.BytesIO()
    image.save(stream, format="JPEG", quality=100)
    image.close()

    rotated_bytes, changed = normalize_face_reference_bytes(stream.getvalue(), 180)
    assert changed is True
    rotated = Image.open(io.BytesIO(rotated_bytes)).convert("RGB")
    assert rotated.size == (320, 240)
    # JPEG compression may blend marker pixels slightly; sample neighborhoods.
    red = rotated.crop((250, 170, 310, 230))
    blue = rotated.crop((10, 10, 70, 70))
    red_mean = ImageStat.Stat(red).mean
    blue_mean = ImageStat.Stat(blue).mean
    assert red_mean[0] > red_mean[2]
    assert blue_mean[2] > blue_mean[0]
    rotated.close()


def test_source_selection_is_per_template_pose_not_global():
    def source(yaw):
        return {
            "face_width_px": 220, "face_height_px": 280, "quality_score": 0.9,
            "yaw_deg": yaw, "pitch_deg": 0.0, "roll_deg": 0.0,
            "expression_index": 0.2, "gaze_y": 0.0,
            "orientation_confidence": "high",
        }

    sources = [source(0.0), source(24.0)]
    front_target = source(1.0)
    three_quarter_target = source(23.0)
    first = choose_best_source(sources, front_target)
    second = choose_best_source(sources, three_quarter_target)
    assert first["source_index"] == 0
    assert second["source_index"] == 1


def test_prompts_preserve_template_pose_and_realistic_hat_fit():
    batch_text = (BACKEND_ROOT / "routers" / "create_studio_gpt_batch.py").read_text(encoding="utf-8")
    assert "НЕ выпрямляй голову автоматически" in batch_text
    assert "Не превращай полуоборот или взгляд вверх во фронтальный портрет" in batch_text
    assert "Нижний край естественно прилегает ко лбу" in batch_text
    assert "а не увеличивай голову под головной убор" in batch_text
