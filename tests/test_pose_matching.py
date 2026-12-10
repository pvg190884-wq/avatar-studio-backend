from routers.create_studio_pose_matching import choose_best_source, PoseMatchingError


def profile(yaw=0, pitch=0, roll=0, expression=0.25, gaze=0.0, quality=0.9, width=260):
    return {
        "yaw_deg": yaw,
        "pitch_deg": pitch,
        "roll_deg": roll,
        "expression_index": expression,
        "gaze_y": gaze,
        "quality_score": quality,
        "face_width_px": width,
        "face_bbox": [100, 100, width, width + 20],
        "keypoints": {},
    }


def test_exact_pose_uses_pixel_lock():
    sources = [profile(), profile(yaw=22, expression=0.36)]
    result = choose_best_source(sources, profile(yaw=1, pitch=1, roll=1), preferred_source_index=0)
    assert result["source_index"] == 0
    assert result["match_class"] == "PIXEL_LOCK"
    assert result["face_lock"] is True


def test_template_specific_pose_selects_non_primary_source():
    sources = [profile(yaw=-2, quality=0.95), profile(yaw=20, quality=0.75)]
    result = choose_best_source(sources, profile(yaw=18), preferred_source_index=0)
    assert result["source_index"] == 1
    assert result["match_class"] in {"PIXEL_LOCK", "CLOSE_GUIDED"}
    assert "фото №2" in result["message"]


def test_pose_mismatch_still_returns_best_available_without_pixel_lock():
    sources = [profile(yaw=0, quality=0.95), profile(yaw=-4, quality=0.85)]
    result = choose_best_source(sources, profile(yaw=28, pitch=20, expression=0.75, gaze=0.8), preferred_source_index=0)
    assert result["source_index"] in {0, 1}
    assert result["match_class"] == "BEST_AVAILABLE"
    assert result["face_lock"] is False
    assert "не гарантируется" in result["message"]


def test_scene_without_detectable_face_uses_preferred_real_source_and_continues():
    sources = [profile(quality=0.7), profile(quality=0.95)]
    result = choose_best_source(sources, None, preferred_source_index=0)
    assert result["source_index"] == 0
    assert result["match_class"] == "SCENE_FACE_NOT_DETECTED"
    assert result["face_lock"] is False


def test_no_detectable_source_face_fails_before_paid_generation():
    try:
        choose_best_source([None, None], profile(), preferred_source_index=0)
    except PoseMatchingError as exc:
        assert "платные запросы не отправлялись" in str(exc)
    else:
        raise AssertionError("Expected PoseMatchingError")


def test_unknown_yaw_or_pitch_never_enables_pixel_lock():
    source = profile()
    target = profile()
    source["yaw_deg"] = None
    target["yaw_deg"] = None
    result = choose_best_source([source], target, preferred_source_index=0)
    assert result["match_class"] == "BEST_AVAILABLE"
    assert result["face_lock"] is False


def _landmark_profile(points, width, height, face_width, face_height):
    return {
        "keypoints": {key: [float(value[0]), float(value[1])] for key, value in points.items()},
        "image_width": width,
        "image_height": height,
        "face_width_px": face_width,
        "face_height_px": face_height,
        "quality_score": 0.9,
    }


def test_orientation_metrics_detect_sideways_raster_and_ccw_correction():
    from routers.create_studio_pose_matching import _orientation_metrics

    upright_points = {
        "33": (0.42, 0.36), "133": (0.46, 0.36),
        "263": (0.54, 0.36), "362": (0.58, 0.36),
        "1": (0.50, 0.51),
        "13": (0.48, 0.66), "14": (0.52, 0.66),
        "61": (0.44, 0.65), "291": (0.56, 0.65),
    }
    # Inverse of a 90-degree counter-clockwise turn: (x, y) -> (1-y, x).
    sideways_points = {key: (1.0 - y, x) for key, (x, y) in upright_points.items()}
    sideways = _landmark_profile(sideways_points, 1500, 1000, 500, 400)
    upright = _landmark_profile(upright_points, 1000, 1500, 400, 500)

    sideways_metrics = _orientation_metrics(sideways)
    upright_metrics = _orientation_metrics(upright)

    assert sideways_metrics["eye_tilt_deg"] > 80
    assert sideways_metrics["anatomy_upright"] is False
    assert upright_metrics["eye_tilt_deg"] < 1
    assert upright_metrics["anatomy_upright"] is True
    assert upright_metrics["orientation_score"] < sideways_metrics["orientation_score"]


def test_normalize_face_reference_bytes_physically_rotates_landscape_portrait():
    import io
    from PIL import Image, ImageDraw
    from routers.create_studio_pose_matching import normalize_face_reference_bytes

    image = Image.new("RGB", (300, 180), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 40, 40), fill="red")
    raw = io.BytesIO()
    image.save(raw, format="JPEG", quality=95)
    image.close()

    normalized, changed = normalize_face_reference_bytes(raw.getvalue(), 90)
    assert changed is True
    with Image.open(io.BytesIO(normalized)) as result:
        assert result.size == (180, 300)
        assert result.format == "JPEG"


def test_upright_source_does_not_get_rotated_by_normalizer():
    import io
    from PIL import Image
    from routers.create_studio_pose_matching import normalize_face_reference_bytes

    image = Image.new("RGB", (200, 300), "white")
    raw = io.BytesIO()
    image.save(raw, format="JPEG")
    image.close()
    original = raw.getvalue()
    normalized, changed = normalize_face_reference_bytes(original, 0)
    assert changed is False
    assert normalized == original


def test_auto_orientation_selects_counterclockwise_quarter_turn():
    from types import SimpleNamespace
    from PIL import Image
    import numpy as np
    from routers.create_studio_pose_matching import _profile_with_auto_orientation

    points = [(0.5, 0.5, 0.0) for _ in range(478)]
    set_xy = lambda idx, x, y: points.__setitem__(idx, (x, y, 0.0))
    set_xy(10, 0.50, 0.18)
    set_xy(152, 0.50, 0.75)
    set_xy(234, 0.30, 0.45)
    set_xy(454, 0.70, 0.45)
    set_xy(33, 0.40, 0.38)
    set_xy(133, 0.44, 0.38)
    set_xy(263, 0.56, 0.38)
    set_xy(362, 0.60, 0.38)
    set_xy(1, 0.50, 0.52)
    set_xy(61, 0.43, 0.65)
    set_xy(291, 0.57, 0.65)
    set_xy(13, 0.50, 0.64)
    set_xy(14, 0.50, 0.66)
    for idx, x, y in ((468, 0.42, 0.39), (469, 0.42, 0.39), (470, 0.42, 0.39), (471, 0.42, 0.39), (472, 0.42, 0.39),
                      (473, 0.58, 0.39), (474, 0.58, 0.39), (475, 0.58, 0.39), (476, 0.58, 0.39), (477, 0.58, 0.39)):
        set_xy(idx, x, y)

    upright = list(points)
    sideways = [(1.0 - y, x, z) for x, y, z in upright]
    upside_down = [(1.0 - x, 1.0 - y, z) for x, y, z in upright]
    wrong_way = [(y, 1.0 - x, z) for x, y, z in upright]

    class FakeMesh:
        def __init__(self):
            self.index = 0
            self.landmark_sets = [sideways, upright, upside_down, wrong_way]

        def process(self, _rgb):
            selected = self.landmark_sets[min(self.index, len(self.landmark_sets) - 1)]
            self.index += 1
            landmarks = [SimpleNamespace(x=x, y=y, z=z) for x, y, z in selected]
            return SimpleNamespace(multi_face_landmarks=[SimpleNamespace(landmark=landmarks)])

    image = Image.new("RGB", (300, 200), "white")
    try:
        result = _profile_with_auto_orientation(image, np.zeros((200, 300, 3), dtype=np.uint8), FakeMesh())
    finally:
        image.close()

    assert result is not None
    assert result["orientation_rotation_ccw"] == 90
    assert result["orientation_normalized"] is True
    assert result["orientation_confidence"] in {"high", "medium"}
