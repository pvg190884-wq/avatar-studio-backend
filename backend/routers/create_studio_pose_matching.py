"""CPU-only face-pose matching for Create Studio.

The module analyses up to four real portraits and each template scene with
MediaPipe Face Mesh. It chooses the real portrait whose head pose and coarse
expression are closest to the face in the scene. The scene is never used as
an identity source.

Pose estimates are approximate. They are used for ranking and routing only;
they are not biometric identity verification and never claim exact likeness.
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image, ImageOps


class PoseMatchingError(RuntimeError):
    """Pose engine is unavailable or the input cannot be analysed safely."""


# Stable Face Mesh landmark IDs. The 3D model points are a generic canonical
# face model used only to estimate relative yaw/pitch/roll; they are not an
# identity model.
POSE_LANDMARK_IDS = (1, 152, 33, 263, 61, 291)
POSE_MODEL_POINTS = np.asarray(
    [
        (0.0, 0.0, 0.0),          # nose tip
        (0.0, -330.0, -65.0),    # chin
        (-225.0, 170.0, -135.0), # image-left eye outer corner
        (225.0, 170.0, -135.0),  # image-right eye outer corner
        (-150.0, -150.0, -125.0),# image-left mouth corner
        (150.0, -150.0, -125.0), # image-right mouth corner
    ],
    dtype=np.float64,
)

# Store the stable alignment points plus the complete MediaPipe face oval.
# The extra contour points are required for a softly feathered inner-face
# composite after generation; they do not affect pose scoring.
# Additional local landmarks are retained for diagnostic, region-specific
# restoration candidates. They do not change pose ranking or the production
# mask. The candidate path is observational until explicitly promoted.
ALIGNMENT_LANDMARK_IDS = tuple(dict.fromkeys((
    10, 33, 133, 159, 145, 263, 362, 386, 374,
    1, 152, 61, 291, 13, 14, 234, 454,
    338, 297, 332, 284, 251, 389, 356, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 148, 176, 149, 150,
    136, 172, 58, 132, 93, 127, 162, 21, 54, 103, 67, 109,
    # Left eyebrow and eye contour.
    70, 63, 105, 66, 107, 55, 65, 52, 53, 46,
    7, 163, 144, 153, 154, 155, 173, 157, 158, 160, 161, 246,
    # Right eyebrow and eye contour.
    300, 293, 334, 296, 336, 285, 295, 282, 283, 276,
    249, 390, 373, 380, 381, 382, 398, 384, 385, 387, 388, 466,
    # Nose bridge, tip, wings and nostril boundaries.
    168, 6, 197, 195, 5, 4, 2, 98, 97, 99, 129, 358, 327, 326, 94, 19,
    # Outer and inner lip contour.
    146, 91, 181, 84, 17, 314, 405, 321, 375, 308, 324, 318, 402,
    317, 87, 178, 88, 95, 78, 191, 80, 81, 82, 312, 311, 310,
    415, 409, 270, 269, 267, 0, 37, 39, 40, 185,
)))


def _open_rgb(image_bytes: bytes) -> Image.Image:
    try:
        image = Image.open(io.BytesIO(image_bytes))
        image = ImageOps.exif_transpose(image).convert("RGB")
        image.load()
    except Exception as exc:
        raise PoseMatchingError("Не удалось прочитать изображение для анализа ракурса.") from exc
    if image.width < 160 or image.height < 160:
        raise PoseMatchingError("Изображение слишком маленькое для анализа ракурса (минимум 160×160 px).")
    return image


def _get_face_mesh():
    try:
        import mediapipe as mp
        face_mesh_api = mp.solutions.face_mesh
    except Exception as exc:  # deployment dependency guard
        raise PoseMatchingError(
            "На Backend недоступен MediaPipe Face Mesh. Установите зависимости из обновлённого backend/requirements.txt; "
            "платные запросы не отправлялись."
        ) from exc
    return face_mesh_api.FaceMesh(
        static_image_mode=True,
        max_num_faces=5,
        refine_landmarks=True,
        min_detection_confidence=0.45,
    )


def _landmark_xy(landmarks, landmark_id: int, width: int, height: int) -> tuple[float, float]:
    item = landmarks[landmark_id]
    return float(item.x * width), float(item.y * height)


def _distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _normalised_landmarks(landmarks, width: int, height: int) -> dict[str, list[float]]:
    result: dict[str, list[float]] = {}
    for landmark_id in ALIGNMENT_LANDMARK_IDS:
        item = landmarks[landmark_id]
        result[str(landmark_id)] = [
            round(float(item.x), 7),
            round(float(item.y), 7),
        ]
    return result


def _pose_angles(landmarks, width: int, height: int) -> tuple[float | None, float | None, float]:
    """Return approximate (yaw, pitch, roll) in degrees."""
    try:
        import cv2

        image_points = np.asarray(
            [_landmark_xy(landmarks, idx, width, height) for idx in POSE_LANDMARK_IDS],
            dtype=np.float64,
        )
        focal_length = float(max(width, height))
        camera_matrix = np.asarray(
            [
                [focal_length, 0.0, width / 2.0],
                [0.0, focal_length, height / 2.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        distortion = np.zeros((4, 1), dtype=np.float64)
        solved, rotation_vector, _translation = cv2.solvePnP(
            POSE_MODEL_POINTS,
            image_points,
            camera_matrix,
            distortion,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if solved:
            rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
            angles = cv2.RQDecomp3x3(rotation_matrix)[0]
            pitch, yaw, _pnp_roll = [float(value) for value in angles]
        else:
            # Unknown is not equivalent to a frontal face. Returning None
            # prevents the selector from accidentally enabling pixel locking.
            pitch = yaw = None

        left_eye = _landmark_xy(landmarks, 33, width, height)
        right_eye = _landmark_xy(landmarks, 263, width, height)
        # Roll from the eye line is more stable than the generic 3D estimate.
        roll = math.degrees(math.atan2(right_eye[1] - left_eye[1], right_eye[0] - left_eye[0]))
        return float(yaw), float(pitch), float(roll)
    except Exception:
        # A geometry failure should not make a face unusable. The fallback is
        # deliberately conservative: roll remains measurable, yaw/pitch unknown.
        left_eye = _landmark_xy(landmarks, 33, width, height)
        right_eye = _landmark_xy(landmarks, 263, width, height)
        roll = math.degrees(math.atan2(right_eye[1] - left_eye[1], right_eye[0] - left_eye[0]))
        return None, None, float(roll)


def _expression_metrics(landmarks, width: int, height: int) -> tuple[float, float | None]:
    """Coarse mouth/gaze descriptors; not a semantic emotion classifier."""
    left_eye = _landmark_xy(landmarks, 33, width, height)
    right_eye = _landmark_xy(landmarks, 263, width, height)
    eye_distance = max(_distance(left_eye, right_eye), 1.0)

    mouth_left = _landmark_xy(landmarks, 61, width, height)
    mouth_right = _landmark_xy(landmarks, 291, width, height)
    upper_lip = _landmark_xy(landmarks, 13, width, height)
    lower_lip = _landmark_xy(landmarks, 14, width, height)
    mouth_width = _distance(mouth_left, mouth_right) / eye_distance
    mouth_open = _distance(upper_lip, lower_lip) / eye_distance
    corner_lift = ((upper_lip[1] + lower_lip[1]) / 2.0 - (mouth_left[1] + mouth_right[1]) / 2.0) / eye_distance
    expression_index = (0.55 * mouth_width) + (0.30 * mouth_open) + (0.15 * corner_lift)

    gaze_y_values = []
    if len(landmarks) >= 478:
        for iris_ids, eye_top_id, eye_bottom_id in (
            (range(468, 473), 159, 145),
            (range(473, 478), 386, 374),
        ):
            iris_y = sum(float(landmarks[i].y) for i in iris_ids) / 5.0
            eye_mid_y = (float(landmarks[eye_top_id].y) + float(landmarks[eye_bottom_id].y)) / 2.0
            eye_height = max(abs(float(landmarks[eye_bottom_id].y) - float(landmarks[eye_top_id].y)), 0.004)
            gaze_y_values.append((iris_y - eye_mid_y) / eye_height)
    gaze_y = float(sum(gaze_y_values) / len(gaze_y_values)) if gaze_y_values else None
    return float(expression_index), gaze_y


def _face_quality(image_rgb: np.ndarray, bbox: tuple[int, int, int, int]) -> float:
    """0..1 heuristic for useful face detail: size plus local sharpness."""
    try:
        import cv2
        x, y, w, h = bbox
        crop = image_rgb[max(0, y):min(image_rgb.shape[0], y + h), max(0, x):min(image_rgb.shape[1], x + w)]
        if crop.size == 0:
            return 0.0
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    except Exception:
        sharpness = 80.0
    width_quality = min(1.0, bbox[2] / 220.0)
    sharpness_quality = min(1.0, sharpness / 180.0)
    return round(0.65 * width_quality + 0.35 * sharpness_quality, 4)


def _profile_from_landmarks(landmarks, width: int, height: int, image_rgb: np.ndarray) -> dict[str, Any]:
    xs = [float(point.x) * width for point in landmarks]
    ys = [float(point.y) * height for point in landmarks]
    x0 = max(0, int(math.floor(min(xs))))
    y0 = max(0, int(math.floor(min(ys))))
    x1 = min(width, int(math.ceil(max(xs))))
    y1 = min(height, int(math.ceil(max(ys))))
    bbox = (x0, y0, max(1, x1 - x0), max(1, y1 - y0))
    yaw, pitch, roll = _pose_angles(landmarks, width, height)
    expression_index, gaze_y = _expression_metrics(landmarks, width, height)
    return {
        "face_bbox": [int(v) for v in bbox],
        "face_width_px": int(bbox[2]),
        "face_height_px": int(bbox[3]),
        "yaw_deg": round(yaw, 2) if yaw is not None else None,
        "pitch_deg": round(pitch, 2) if pitch is not None else None,
        "roll_deg": round(roll, 2),
        "expression_index": round(expression_index, 4),
        "gaze_y": round(gaze_y, 4) if gaze_y is not None else None,
        "quality_score": _face_quality(image_rgb, bbox),
        "keypoints": _normalised_landmarks(landmarks, width, height),
    }


def _prepare_detection_image(image_bytes: bytes):
    """Return (PIL image, full RGB, detection RGB) with EXIF already applied."""
    image = _open_rgb(image_bytes)
    try:
        import cv2
        rgb = np.asarray(image, dtype=np.uint8)
        max_edge = 1600
        scale = min(1.0, max_edge / max(image.width, image.height))
        if scale < 1.0:
            detect_width = max(1, int(round(image.width * scale)))
            detect_height = max(1, int(round(image.height * scale)))
            detect_rgb = cv2.resize(rgb, (detect_width, detect_height), interpolation=cv2.INTER_AREA)
        else:
            detect_rgb = rgb
        return image, rgb, detect_rgb
    except Exception:
        image.close()
        raise


def _profile_with_mesh(image: Image.Image, detect_rgb: np.ndarray, face_mesh) -> dict[str, Any] | None:
    detect_height, detect_width = detect_rgb.shape[:2]
    result = face_mesh.process(detect_rgb)
    faces = getattr(result, "multi_face_landmarks", None) or []
    if not faces:
        return None
    profiles = [
        _profile_from_landmarks(face.landmark, detect_width, detect_height, detect_rgb)
        for face in faces
    ]
    selected = max(profiles, key=lambda item: item["face_width_px"] * item["face_height_px"])
    scale = min(1.0, 1600 / max(image.width, image.height))
    if scale < 1.0:
        inv_scale = 1.0 / scale
        x, y, w, h = selected["face_bbox"]
        selected["face_bbox"] = [
            int(round(x * inv_scale)),
            int(round(y * inv_scale)),
            int(round(w * inv_scale)),
            int(round(h * inv_scale)),
        ]
        selected["face_width_px"] = selected["face_bbox"][2]
        selected["face_height_px"] = selected["face_bbox"][3]
    selected["image_width"] = int(image.width)
    selected["image_height"] = int(image.height)
    return selected


def _orientation_metrics(profile: dict[str, Any]) -> dict[str, Any]:
    """Estimate whether the raster itself is upright using facial anatomy.

    This is deliberately separate from PnP yaw/pitch: a portrait can be stored
    sideways in its pixels with no EXIF tag, which makes the 3-D pose angles
    meaningless until the raster is physically rotated.
    """
    points = profile.get("keypoints") or {}
    required = ("33", "133", "263", "362", "1", "13", "14", "61", "291")
    if any(key not in points for key in required):
        return {
            "eye_tilt_deg": None,
            "eye_to_nose_ratio": None,
            "nose_to_mouth_ratio": None,
            "anatomy_upright": False,
            "orientation_score": 1_000.0,
        }

    def xy(key: str) -> tuple[float, float]:
        value = points[key]
        return float(value[0]), float(value[1])

    # Average both corners of each eye. This is less sensitive to one noisy
    # landmark than using a single outer eye corner.
    eye_left = tuple((a + b) / 2.0 for a, b in zip(xy("33"), xy("133")))
    eye_right = tuple((a + b) / 2.0 for a, b in zip(xy("263"), xy("362")))
    dx = eye_right[0] - eye_left[0]
    dy = eye_right[1] - eye_left[1]
    angle = math.degrees(math.atan2(dy, dx))
    eye_tilt = abs(((angle + 90.0) % 180.0) - 90.0)

    eye_mid_y = (eye_left[1] + eye_right[1]) / 2.0
    nose_y = xy("1")[1]
    mouth_y = sum(xy(key)[1] for key in ("13", "14", "61", "291")) / 4.0
    face_height = max(float(profile.get("face_height_px", 1)), 1.0)
    image_height = max(float(profile.get("image_height", 1)), 1.0)
    # keypoints are normalized to the image; convert their vertical distances
    # to face-height units so thresholds behave consistently across sizes.
    normalizer = image_height / face_height
    eye_to_nose = (nose_y - eye_mid_y) * normalizer
    nose_to_mouth = (mouth_y - nose_y) * normalizer
    anatomy_upright = eye_to_nose > 0.045 and nose_to_mouth > 0.015

    # Face Mesh can return plausible eye/nose/mouth ordering for a raster that
    # is still upside down. A useful independent warning is iris placement:
    # (iris centre - eyelid midpoint) / eye height should normally be within
    # roughly +/-0.6 for a child looking near camera. Values beyond 0.85 are
    # usually a landmark/orientation failure, not a valid gaze direction.
    gaze_y = profile.get("gaze_y")
    gaze_abs = abs(float(gaze_y)) if gaze_y is not None else None
    gaze_sane = gaze_abs is None or gaze_abs <= 0.85
    gaze_penalty = 0.0
    if gaze_abs is not None and gaze_abs > 0.55:
        gaze_penalty = min(90.0, 22.0 + (gaze_abs - 0.55) * 70.0)

    face_aspect = float(profile.get("face_width_px", 1)) / max(float(profile.get("face_height_px", 1)), 1.0)
    score = eye_tilt
    score += max(0.0, 0.045 - eye_to_nose) * 260.0
    score += max(0.0, 0.015 - nose_to_mouth) * 320.0
    score += max(0.0, face_aspect - 1.12) * 18.0
    score += max(0.0, 0.55 - float(profile.get("quality_score", 0.5))) * 8.0
    score += gaze_penalty
    return {
        "eye_tilt_deg": round(float(eye_tilt), 2),
        "eye_to_nose_ratio": round(float(eye_to_nose), 4),
        "nose_to_mouth_ratio": round(float(nose_to_mouth), 4),
        "anatomy_upright": bool(anatomy_upright),
        "orientation_gaze_y": round(float(gaze_y), 4) if gaze_y is not None else None,
        "orientation_gaze_sane": bool(gaze_sane),
        "orientation_gaze_penalty": round(float(gaze_penalty), 3),
        "orientation_score": round(float(score), 3),
    }


def _orientation_needs_search(profile: dict[str, Any]) -> bool:
    metrics = _orientation_metrics(profile)
    eye_tilt = metrics.get("eye_tilt_deg")
    face_aspect = float(profile.get("face_width_px", 1)) / max(float(profile.get("face_height_px", 1)), 1.0)
    return (
        eye_tilt is None
        or float(eye_tilt) > 42.0
        or not metrics.get("anatomy_upright", False)
        or not metrics.get("orientation_gaze_sane", True)
        or face_aspect > 1.30
    )


def _detection_rgb_for_image(image: Image.Image) -> np.ndarray:
    import cv2

    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    max_edge = 1600
    scale = min(1.0, max_edge / max(image.width, image.height))
    if scale < 1.0:
        width = max(1, int(round(image.width * scale)))
        height = max(1, int(round(image.height * scale)))
        return cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
    return rgb


def _profile_with_auto_orientation(image: Image.Image, detect_rgb: np.ndarray, face_mesh) -> dict[str, Any] | None:
    """Try quarter-turns only when the pixels appear sideways/upside-down.

    0/90/180/270 degree candidates are ranked by eye-line horizontality and
    anatomical order (eyes -> nose -> mouth). No image is mirrored or warped.
    """
    initial = _profile_with_mesh(image, detect_rgb, face_mesh)
    if initial is None:
        initial_metrics = None
        candidates: list[tuple[float, int, dict[str, Any]]] = []
    else:
        initial_metrics = _orientation_metrics(initial)
        candidates = [(float(initial_metrics["orientation_score"]), 0, initial)]

    if initial is not None and not _orientation_needs_search(initial):
        initial.update({
            **initial_metrics,
            "orientation_rotation_ccw": 0,
            "orientation_normalized": False,
            "orientation_confidence": "high",
        })
        return initial

    for rotation_ccw in (90, 180, 270):
        rotated = image.rotate(rotation_ccw, resample=Image.Resampling.BICUBIC, expand=True)
        try:
            candidate_rgb = _detection_rgb_for_image(rotated)
            candidate = _profile_with_mesh(rotated, candidate_rgb, face_mesh)
            if candidate is None:
                continue
            metrics = _orientation_metrics(candidate)
            candidate.update(metrics)
            candidates.append((float(metrics["orientation_score"]), rotation_ccw, candidate))
        finally:
            rotated.close()

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    best_score, best_rotation, best_profile = candidates[0]
    original_score = float(initial_metrics["orientation_score"]) if initial_metrics is not None else 1_000.0
    score_gain = original_score - best_score
    best_metrics = _orientation_metrics(best_profile)

    # A wide bounding box can trigger the search even when the image is
    # already upright (for example, a three-quarter/profile face). Keep that
    # original when its eye line and anatomical ordering are already sound.
    if (
        best_rotation == 0
        and best_metrics.get("anatomy_upright") is True
        and best_metrics.get("orientation_gaze_sane", True) is True
        and best_metrics.get("eye_tilt_deg") is not None
        and float(best_metrics["eye_tilt_deg"]) <= 35.0
    ):
        initial.update({
            **best_metrics,
            "orientation_rotation_ccw": 0,
            "orientation_normalized": False,
            "orientation_confidence": "high",
        })
        return initial

    # Rotate only when there is a clear geometric win and the resulting
    # candidate has a normal anatomical order. Otherwise keep the original
    # pixels and make the uncertainty visible; do not guess. If the original
    # orientation had no detectable face, a rotated candidate must still score
    # well on its own before it can be accepted.
    confident = (
        best_rotation != 0
        and (initial is None or score_gain >= 12.0)
        and best_score <= 35.0
        and best_metrics.get("anatomy_upright") is True
        and best_metrics.get("orientation_gaze_sane", True) is True
        and best_metrics.get("eye_tilt_deg") is not None
        and float(best_metrics["eye_tilt_deg"]) <= 35.0
    )
    if confident:
        best_profile.update({
            **best_metrics,
            "orientation_rotation_ccw": int(best_rotation),
            "orientation_normalized": True,
            "orientation_confidence": "high" if best_score <= 22.0 else "medium",
            "orientation_score_gain": round(float(score_gain), 3),
        })
        return best_profile

    if initial is None:
        return None
    initial.update({
        **(initial_metrics or {}),
        "orientation_rotation_ccw": 0,
        "orientation_normalized": False,
        "orientation_confidence": "low",
        "orientation_score_gain": round(float(score_gain), 3),
        "orientation_warning": "Автоматический поворот неоднозначен; исходник оставлен без поворота.",
    })
    return initial


def normalize_face_reference_bytes(image_bytes: bytes, rotation_ccw: int) -> tuple[bytes, bool]:
    """Physically apply EXIF and detected quarter-turn to a selected reference.

    Returns (bytes, changed). JPEG is used for rotated/EXIF-normalized inputs,
    with high quality; unchanged images keep their original bytes and format.
    """
    rotation = int(rotation_ccw or 0) % 360
    if rotation not in (0, 90, 180, 270):
        raise PoseMatchingError("Недопустимый угол автоматической ориентации исходника.")

    try:
        raw = Image.open(io.BytesIO(image_bytes))
        exif_orientation = raw.getexif().get(274, 1)
        image = ImageOps.exif_transpose(raw).convert("RGB")
        raw.close()
        changed = rotation != 0 or exif_orientation not in (None, 1)
        if not changed:
            image.close()
            return image_bytes, False
        if rotation:
            rotated = image.rotate(rotation, resample=Image.Resampling.BICUBIC, expand=True)
            image.close()
            image = rotated
        output = io.BytesIO()
        image.save(output, format="JPEG", quality=96, optimize=True, progressive=True)
        image.close()
        return output.getvalue(), True
    except PoseMatchingError:
        raise
    except Exception as exc:
        raise PoseMatchingError("Не удалось нормализовать ориентацию исходной фотографии.") from exc


def analyse_face_pose(image_bytes: bytes) -> dict[str, Any] | None:
    """Analyse the largest visible face in one photo. Returns None if absent."""
    image, _rgb, detect_rgb = _prepare_detection_image(image_bytes)
    try:
        with _get_face_mesh() as face_mesh:
            return _profile_with_mesh(image, detect_rgb, face_mesh)
    except PoseMatchingError:
        raise
    except Exception as exc:
        raise PoseMatchingError(f"Не удалось измерить ракурс лица: {type(exc).__name__}.") from exc
    finally:
        image.close()


def analyse_face_poses(
    image_list: list[dict[str, Any]],
    auto_orient_first_n: int = 0,
) -> list[dict[str, Any] | None]:
    """Analyse references/scenes in one CPU graph; optionally normalize the first N references.

    auto_orient_first_n is used for identity-source uploads only. Template scenes
    are never automatically rotated because their composition is intentional.
    """
    if not image_list:
        return []
    auto_orient_first_n = max(0, min(int(auto_orient_first_n), len(image_list)))
    prepared = []
    try:
        for item in image_list:
            image, _rgb, detect_rgb = _prepare_detection_image(item["data"])
            prepared.append((image, detect_rgb))
        results: list[dict[str, Any] | None] = []
        with _get_face_mesh() as face_mesh:
            for index, (image, detect_rgb) in enumerate(prepared):
                if index < auto_orient_first_n:
                    results.append(_profile_with_auto_orientation(image, detect_rgb, face_mesh))
                else:
                    profile = _profile_with_mesh(image, detect_rgb, face_mesh)
                    if profile is not None:
                        profile.update({
                            "orientation_rotation_ccw": 0,
                            "orientation_normalized": False,
                            "orientation_confidence": "not_applicable",
                        })
                    results.append(profile)
        return results
    except PoseMatchingError:
        raise
    except Exception as exc:
        raise PoseMatchingError(f"Не удалось измерить группу ракурсов: {type(exc).__name__}.") from exc
    finally:
        for image, _detect_rgb in prepared:
            try:
                image.close()
            except Exception:
                pass


def _angle_delta(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    delta = abs(float(a) - float(b)) % 360.0
    return min(delta, 360.0 - delta)


def _pose_deltas(source: dict[str, Any], target: dict[str, Any]) -> dict[str, float | None]:
    source_gaze = source.get("gaze_y")
    target_gaze = target.get("gaze_y")
    yaw_delta = _angle_delta(source.get("yaw_deg"), target.get("yaw_deg"))
    pitch_delta = _angle_delta(source.get("pitch_deg"), target.get("pitch_deg"))
    roll_delta = _angle_delta(source.get("roll_deg"), target.get("roll_deg"))
    return {
        "yaw_deg": round(yaw_delta, 2) if yaw_delta is not None else None,
        "pitch_deg": round(pitch_delta, 2) if pitch_delta is not None else None,
        "roll_deg": round(roll_delta, 2) if roll_delta is not None else None,
        "expression": round(abs(float(source.get("expression_index", 0.0)) - float(target.get("expression_index", 0.0))), 4),
        "gaze_y": round(abs(float(source_gaze) - float(target_gaze)), 4) if source_gaze is not None and target_gaze is not None else None,
    }


def _candidate_cost(profile: dict[str, Any], target: dict[str, Any], preferred: bool) -> tuple[float, dict[str, float | None]]:
    deltas = _pose_deltas(profile, target)
    cost = (
        (2.8 * float(deltas["yaw_deg"]) if deltas["yaw_deg"] is not None else 50.0)
        + (1.8 * float(deltas["pitch_deg"]) if deltas["pitch_deg"] is not None else 28.0)
        + (0.9 * float(deltas["roll_deg"]) if deltas["roll_deg"] is not None else 12.0)
        + 35.0 * float(deltas["expression"] or 0.0)
        + 7.0 * float(deltas["gaze_y"] or 0.0)
    )
    quality = float(profile.get("quality_score", 0.5))
    cost += max(0.0, 0.65 - quality) * 18.0
    orientation_confidence = profile.get("orientation_confidence", "high")
    if orientation_confidence == "low":
        cost += 45.0  # prefer an equally useful source whose physical orientation is resolved
    elif orientation_confidence == "medium":
        cost += 5.0
    if preferred:
        cost -= 2.0  # keep the user's manually selected primary on close ties
    return max(0.0, cost), deltas


def choose_best_source(
    source_profiles: list[dict[str, Any] | None],
    target_profile: dict[str, Any] | None,
    preferred_source_index: int = 0,
) -> dict[str, Any]:
    """Return per-template source index, match class, deltas and UI summary."""
    valid = [
        (index, profile)
        for index, profile in enumerate(source_profiles)
        if profile and int(profile.get("face_width_px", 0)) >= 64
    ]
    if not valid:
        raise PoseMatchingError(
            "Не удалось найти лицо ни на одном из четырёх исходников. Выберите более крупные и резкие оригинальные фотографии; "
            "платные запросы не отправлялись."
        )

    if not target_profile:
        preferred = next((item for item in valid if item[0] == preferred_source_index), None)
        selected_index, selected_profile = preferred or max(valid, key=lambda item: float(item[1].get("quality_score", 0.0)))
        return {
            "source_index": selected_index,
            "source_pose": selected_profile,
            "target_pose": None,
            "deltas": None,
            "match_class": "SCENE_FACE_NOT_DETECTED",
            "face_lock": False,
            "face_mask": False,
            "pixel_restore": False,
            "feature_restore": False,
            "face_lock_skip_reason": "На шаблоне не удалось надёжно измерить лицо; защитная маска и точечная фиксация отключены.",
            "score": None,
            "message": (
                f"Автоподбор: выбрано исходное фото №{selected_index + 1}. "
                "Лицо на шаблоне не удалось измерить, поэтому пиксельная фиксация отключена; проверьте сходство результата."
            ),
        }

    ranked = []
    for index, profile in valid:
        cost, deltas = _candidate_cost(profile, target_profile, index == preferred_source_index)
        ranked.append((cost, index, profile, deltas))
    cost, selected_index, selected_profile, deltas = min(ranked, key=lambda item: item[0])

    source_orientation_confidence = selected_profile.get("orientation_confidence", "high")
    orientation_safe = source_orientation_confidence in {"high", "medium", "not_applicable"}
    # Gaze is deliberately a soft secondary signal. Iris landmarks are more
    # jittery than head pose and can be affected by lighting, eyelids and child
    # expressions. It must not veto an otherwise close frontal match at the
    # previous 0.18 threshold. Out-of-range source gaze is handled earlier by
    # orientation normalization; this delta is only used after that check.
    gaze_delta = deltas["gaze_y"]
    gaze_pixel_ok = gaze_delta is None or float(gaze_delta) <= 0.55
    gaze_close_ok = gaze_delta is None or float(gaze_delta) <= 0.85
    surgical = (
        orientation_safe
        and deltas["yaw_deg"] is not None
        and deltas["pitch_deg"] is not None
        and deltas["roll_deg"] is not None
        and float(deltas["yaw_deg"]) <= 6.0
        and float(deltas["pitch_deg"]) <= 7.0
        and float(deltas["roll_deg"]) <= 5.0
        and float(deltas["expression"] or 0.0) <= 0.12
        and gaze_pixel_ok
    )
    close = (
        orientation_safe
        and deltas["yaw_deg"] is not None
        and deltas["pitch_deg"] is not None
        and deltas["roll_deg"] is not None
        and float(deltas["yaw_deg"]) <= 16.0
        and float(deltas["pitch_deg"]) <= 13.0
        and float(deltas["roll_deg"]) <= 10.0
        and float(deltas["expression"] or 0.0) <= 0.30
        and gaze_close_ok
    )
    face_lock_skip_reason = None
    if surgical:
        match_class = "PIXEL_LOCK"
        face_lock = True
        face_mask = True
        pixel_restore = True
        feature_restore = False
        orientation_note = " Исходник автоматически повёрнут и приведён к вертикальной ориентации." if selected_profile.get("orientation_normalized") else ""
        message = f"Автоподбор: фото №{selected_index + 1}; ракурс и выражение близки к шаблону. Включена защитная маска FaceLock и точечное восстановление оригинала.{orientation_note}"
    elif close:
        match_class = "CLOSE_GUIDED"
        # The source and target geometry are close enough for a protected-mask
        # edit, even when expression differs slightly. Do NOT paste source face
        # pixels afterwards in this mode: that could create a visible seam.
        face_lock = False
        face_mask = True
        pixel_restore = False
        # CLOSE_GUIDED uses a more conservative inner-face feature composite
        # only when the original and template expressions are close enough.
        # The final output is checked again after generation using its own
        # Face Mesh; if pose/alignment does not pass, no pixels are pasted.
        feature_restore = bool(
            float(deltas["yaw_deg"]) <= 9.0
            and float(deltas["pitch_deg"]) <= 8.0
            and float(deltas["roll_deg"]) <= 6.0
            and float(deltas["expression"] or 0.0) <= 0.20
        )
        face_lock_skip_reason = (
            "Защитная маска будет отправлена в OpenAI. После генерации будет предпринята точечная подстановка внутренних черт лица "
            "по ключевым точкам; она применится только при успешном геометрическом контроле."
            if feature_restore else
            "Защитная маска будет отправлена в OpenAI; точечное восстановление пропущено из-за слишком большого отличия позы или выражения."
        )
        message = (
            f"Автоподбор: фото №{selected_index + 1}; ракурс достаточно близкий. "
            + (
                "Включена защитная маска и проверяемое точечное восстановление лица по ключевым точкам."
                if feature_restore else
                "Включена защитная маска; точечное восстановление отключено из-за несовпадения позы/выражения."
            )
        )
    else:
        match_class = "BEST_AVAILABLE"
        face_lock = False
        face_mask = False
        pixel_restore = False
        feature_restore = False
        if not orientation_safe:
            face_lock_skip_reason = "Физическая ориентация выбранного исходника не подтверждена; FaceLock отключён до проверки ориентации."
            message = f"Автоподбор: фото №{selected_index + 1}, но ориентация исходника не подтверждена. Генерация продолжится без пиксельной фиксации; проверьте сходство."
        else:
            face_lock_skip_reason = "Геометрия головы/выражение заметно отличаются от шаблона; точечная фиксация небезопасна."
            message = f"Автоподбор: выбрано лучшее доступное фото №{selected_index + 1}, но ракурс заметно отличается от шаблона. Генерация продолжится; хирургическое сохранение лица не гарантируется."
    if selected_profile.get("orientation_normalized"):
        rotation = int(selected_profile.get("orientation_rotation_ccw", 0) or 0)
        message += f" Исходник автоматически повёрнут на {rotation}° против часовой стрелки и повторно проанализирован."
    if source_orientation_confidence == "low":
        message += " Ориентация исходника неоднозначна; проверьте фотографию вручную."

    return {
        "source_index": selected_index,
        "source_pose": selected_profile,
        "target_pose": target_profile,
        "deltas": deltas,
        "match_class": match_class,
        "face_lock": face_lock,
        "face_mask": bool(face_mask),
        "pixel_restore": bool(pixel_restore),
        "feature_restore": bool(feature_restore),
        "face_lock_skip_reason": face_lock_skip_reason,
        "score": round(float(cost), 3),
        "message": message,
    }
