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


def _get_pose_detector():
    """Optional MediaPipe Pose detector used only to disambiguate 180° rotations.

    FaceMesh alone can return plausible eye/nose/mouth ordering for an upside-down
    raster. A body-axis check provides an independent gravity cue when shoulders
    and torso are visible. If Pose is unavailable, the caller must not guess a
    quarter-turn that cannot be independently verified.
    """
    try:
        import mediapipe as mp
        pose_api = mp.solutions.pose
        return pose_api.Pose(
            static_image_mode=True,
            model_complexity=0,
            enable_segmentation=False,
            min_detection_confidence=0.35,
        )
    except Exception:
        return None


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


SMILE_SCORE_MIN = 0.28
# All current Create Studio templates depict a smiling child. Do not rely on
# FaceMesh smile classification of a small/partly occluded template to decide
# whether smile-aware source selection should run.
TEMPLATE_REQUIRES_SMILE = True


def _expression_metrics(landmarks, width: int, height: int) -> tuple[float, float | None, float | None, float]:
    """Measure mouth expression, smile curvature and two-axis iris gaze."""
    left_eye = _landmark_xy(landmarks, 33, width, height)
    right_eye = _landmark_xy(landmarks, 263, width, height)
    eye_distance = max(_distance(left_eye, right_eye), 1.0)

    mouth_left = _landmark_xy(landmarks, 61, width, height)
    mouth_right = _landmark_xy(landmarks, 291, width, height)
    upper_lip = _landmark_xy(landmarks, 13, width, height)
    lower_lip = _landmark_xy(landmarks, 14, width, height)
    mouth_width = _distance(mouth_left, mouth_right) / eye_distance
    mouth_open = _distance(upper_lip, lower_lip) / eye_distance
    mouth_center_y = (upper_lip[1] + lower_lip[1]) / 2.0
    mouth_corner_y = (mouth_left[1] + mouth_right[1]) / 2.0
    # Use three visual cues rather than lip-corner lift alone: natural mouth
    # width, raised corners and mouth opening. This catches closed-mouth smiles
    # even when perspective or the child's expression makes corner lift weak.
    corner_lift = (mouth_center_y - mouth_corner_y) / eye_distance
    width_component = min(1.0, max(0.0, (mouth_width - 0.45) / 0.22))
    corner_component = min(1.0, max(0.0, corner_lift / 0.05))
    opening_component = min(1.0, max(0.0, mouth_open / 0.10))
    # Mouth width alone is not enough: naturally wide or neutral lips can be
    # misclassified as a smile. Require stronger evidence from lip-corner lift
    # or mouth opening as well as width.
    smile_score = (0.30 * width_component) + (0.50 * corner_component) + (0.20 * opening_component)
    expression_index = (0.55 * mouth_width) + (0.30 * mouth_open) + (0.15 * corner_lift)

    gaze_x_values = []
    gaze_y_values = []
    if len(landmarks) >= 478:
        for iris_ids, eye_top_id, eye_bottom_id, eye_corner_a, eye_corner_b in (
            (range(468, 473), 159, 145, 33, 133),
            (range(473, 478), 386, 374, 263, 362),
        ):
            iris_x = sum(float(landmarks[i].x) for i in iris_ids) / 5.0
            iris_y = sum(float(landmarks[i].y) for i in iris_ids) / 5.0
            corner_a_x = float(landmarks[eye_corner_a].x)
            corner_b_x = float(landmarks[eye_corner_b].x)
            eye_mid_x = (corner_a_x + corner_b_x) / 2.0
            eye_width = max(abs(corner_b_x - corner_a_x), 0.004)
            gaze_x_values.append((iris_x - eye_mid_x) / eye_width)

            eye_mid_y = (float(landmarks[eye_top_id].y) + float(landmarks[eye_bottom_id].y)) / 2.0
            eye_height = max(abs(float(landmarks[eye_bottom_id].y) - float(landmarks[eye_top_id].y)), 0.004)
            gaze_y_values.append((iris_y - eye_mid_y) / eye_height)

    gaze_x = float(sum(gaze_x_values) / len(gaze_x_values)) if gaze_x_values else None
    gaze_y = float(sum(gaze_y_values) / len(gaze_y_values)) if gaze_y_values else None
    return float(expression_index), gaze_x, gaze_y, float(smile_score)


def _profile_smile_score(profile: dict[str, Any] | None) -> float:
    if not profile:
        return 0.0
    try:
        return max(0.0, float(profile.get("smile_score", 0.0) or 0.0))
    except (TypeError, ValueError):
        return 0.0


def _profile_is_smiling(profile: dict[str, Any] | None) -> bool:
    if not profile:
        return False
    explicit = profile.get("smile_detected")
    if explicit is not None:
        return bool(explicit)
    return _profile_smile_score(profile) >= SMILE_SCORE_MIN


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


def _normalised_iris_regions(landmarks) -> dict[str, dict[str, list[float] | float]] | None:
    """Return small normalized iris bounds for optional local gaze edits.

    These points are kept separate from the general alignment keypoints so
    they cannot influence face geometry restoration or identity matching.
    """
    if len(landmarks) < 478:
        return None
    result: dict[str, dict[str, list[float] | float]] = {}
    for name, center_id, rim_ids in (
        ("left", 468, (469, 470, 471, 472)),
        ("right", 473, (474, 475, 476, 477)),
    ):
        center = landmarks[center_id]
        cx, cy = float(center.x), float(center.y)
        rx = max(abs(float(landmarks[i].x) - cx) for i in rim_ids)
        ry = max(abs(float(landmarks[i].y) - cy) for i in rim_ids)
        if not (math.isfinite(cx) and math.isfinite(cy) and math.isfinite(rx) and math.isfinite(ry)):
            return None
        if rx <= 0.0 or ry <= 0.0:
            return None
        result[name] = {
            "center": [round(cx, 7), round(cy, 7)],
            "radius_x": round(rx, 7),
            "radius_y": round(ry, 7),
        }
    return result


def add_local_iris_edit_windows(
    mask_png: bytes,
    source_profile: dict[str, Any] | None,
    gaze_deltas: dict[str, float | None] | None,
    *,
    min_delta: float = 0.06,
    max_delta: float = 0.35,
) -> tuple[bytes, dict[str, Any]]:
    """Open only tiny iris-sized windows in an otherwise protected face mask.

    A missing/uncertain measurement or a large gaze mismatch leaves the mask
    byte-for-byte unchanged. The function never opens eyelids, eye corners,
    brows, cheeks or any other part of the face for editing.
    """
    deltas = gaze_deltas or {}
    known_deltas = [
        abs(float(deltas[name]))
        for name in ("gaze_x", "gaze_y")
        if deltas.get(name) is not None
    ]
    if not known_deltas:
        return mask_png, {"applied": False, "regions": 0, "reason": "gaze_measurement_unavailable"}
    max_gaze_delta = max(known_deltas)
    if max_gaze_delta < float(min_delta):
        return mask_png, {"applied": False, "regions": 0, "reason": "gaze_already_close", "max_delta": round(max_gaze_delta, 4)}
    if max_gaze_delta > float(max_delta):
        return mask_png, {"applied": False, "regions": 0, "reason": "gaze_delta_outside_safe_local_range", "max_delta": round(max_gaze_delta, 4)}
    if not source_profile:
        return mask_png, {"applied": False, "regions": 0, "reason": "source_profile_unavailable", "max_delta": round(max_gaze_delta, 4)}

    iris_regions = source_profile.get("iris_regions") or {}
    keypoints = source_profile.get("keypoints") or {}
    required = ("left", "right")
    if any(name not in iris_regions for name in required):
        return mask_png, {"applied": False, "regions": 0, "reason": "both_iris_regions_required", "max_delta": round(max_gaze_delta, 4)}
    required_points = ("33", "133", "159", "145", "263", "362", "386", "374")
    if any(name not in keypoints for name in required_points):
        return mask_png, {"applied": False, "regions": 0, "reason": "eye_contour_landmarks_unavailable", "max_delta": round(max_gaze_delta, 4)}

    from PIL import Image, ImageChops, ImageDraw, ImageFilter

    try:
        with Image.open(io.BytesIO(mask_png)) as opened:
            mask = opened.convert("RGBA")
        width, height = mask.size
        alpha = mask.getchannel("A")
        windows = Image.new("L", mask.size, 255)
        draw = ImageDraw.Draw(windows)
        eye_specs = (
            ("left", "33", "133", "159", "145"),
            ("right", "263", "362", "386", "374"),
        )
        opened_regions = 0
        for name, corner_a, corner_b, top_id, bottom_id in eye_specs:
            region = iris_regions[name]
            center = region.get("center") or []
            if len(center) != 2:
                continue
            cx = float(center[0]) * width
            cy = float(center[1]) * height
            point_a = keypoints[corner_a]
            point_b = keypoints[corner_b]
            point_top = keypoints[top_id]
            point_bottom = keypoints[bottom_id]
            eye_width = math.hypot(
                (float(point_a[0]) - float(point_b[0])) * width,
                (float(point_a[1]) - float(point_b[1])) * height,
            )
            eye_height = abs(float(point_bottom[1]) - float(point_top[1])) * height
            if eye_width < 12.0 or eye_height < 5.0:
                continue
            eye_left = min(float(point_a[0]), float(point_b[0])) * width
            eye_right = max(float(point_a[0]), float(point_b[0])) * width
            eye_top = min(float(point_top[1]), float(point_bottom[1])) * height
            eye_bottom = max(float(point_top[1]), float(point_bottom[1])) * height
            if not (
                eye_left + eye_width * 0.10 <= cx <= eye_right - eye_width * 0.10
                and eye_top + eye_height * 0.10 <= cy <= eye_bottom - eye_height * 0.10
            ):
                continue
            rx = min(max(float(region.get("radius_x", 0.0)) * width * 1.7, eye_width * 0.10), eye_width * 0.22)
            ry = min(max(float(region.get("radius_y", 0.0)) * height * 1.7, eye_height * 0.18), eye_height * 0.30)
            rx = min(rx, eye_width * 0.22)
            ry = min(ry, eye_height * 0.30)
            if rx < 2.0 or ry < 1.5:
                continue
            # Only the iris/pupil neighbourhood becomes editable. A soft 1 px
            # transition limits a hard circular seam; the rest of the face mask
            # remains exactly as it was.
            draw.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=0)
            opened_regions += 1

        if opened_regions != 2:
            mask.close()
            alpha.close()
            windows.close()
            return mask_png, {"applied": False, "regions": 0, "reason": "could_not_build_both_safe_eye_windows", "max_delta": round(max_gaze_delta, 4)}

        windows = windows.filter(ImageFilter.GaussianBlur(radius=1.0))
        merged_alpha = ImageChops.darker(alpha, windows)
        # Do not report success unless both pupil centres actually intersected
        # opaque protected pixels and produced a real local opening.
        changed = ImageChops.difference(alpha, merged_alpha).getbbox() is not None
        if not changed:
            mask.close()
            alpha.close()
            windows.close()
            merged_alpha.close()
            return mask_png, {"applied": False, "regions": 0, "reason": "eye_windows_outside_protected_mask", "max_delta": round(max_gaze_delta, 4)}

        mask.putalpha(merged_alpha)
        output = io.BytesIO()
        mask.save(output, format="PNG", optimize=True)
        result_bytes = output.getvalue()
        mask.close()
        alpha.close()
        windows.close()
        merged_alpha.close()
        return result_bytes, {
            "applied": True,
            "regions": 2,
            "reason": "iris_pupil_only_local_windows",
            "max_delta": round(max_gaze_delta, 4),
        }
    except Exception:
        # Safety-first: a mask-editing error must never remove face protection.
        return mask_png, {"applied": False, "regions": 0, "reason": "local_gaze_mask_error", "max_delta": round(max_gaze_delta, 4)}


def _profile_from_landmarks(landmarks, width: int, height: int, image_rgb: np.ndarray) -> dict[str, Any]:
    xs = [float(point.x) * width for point in landmarks]
    ys = [float(point.y) * height for point in landmarks]
    x0 = max(0, int(math.floor(min(xs))))
    y0 = max(0, int(math.floor(min(ys))))
    x1 = min(width, int(math.ceil(max(xs))))
    y1 = min(height, int(math.ceil(max(ys))))
    bbox = (x0, y0, max(1, x1 - x0), max(1, y1 - y0))
    yaw, pitch, roll = _pose_angles(landmarks, width, height)
    expression_index, gaze_x, gaze_y, smile_score = _expression_metrics(landmarks, width, height)
    return {
        "face_bbox": [int(v) for v in bbox],
        "face_width_px": int(bbox[2]),
        "face_height_px": int(bbox[3]),
        "yaw_deg": round(yaw, 2) if yaw is not None else None,
        "pitch_deg": round(pitch, 2) if pitch is not None else None,
        "roll_deg": round(roll, 2),
        "expression_index": round(expression_index, 4),
        "smile_score": round(smile_score, 4),
        "smile_detected": bool(smile_score >= SMILE_SCORE_MIN),
        "iris_regions": _normalised_iris_regions(landmarks),
        "gaze_x": round(gaze_x, 4) if gaze_x is not None else None,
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
    """Measure face-level upright cues and face placement in the raster.

    Eye-line horizontality alone is invariant under a 180-degree turn. Face
    placement and the independent body-axis check below are therefore used as
    well. These metrics are orientation QC, not identity verification.
    """
    points = profile.get("keypoints") or {}
    required = ("33", "133", "263", "362", "1", "13", "14", "61", "291")
    if any(key not in points for key in required):
        return {
            "eye_tilt_deg": None,
            "eye_to_nose_ratio": None,
            "nose_to_mouth_ratio": None,
            "anatomy_upright": False,
            "face_center_y_norm": None,
            "face_position_penalty": 100.0,
            "orientation_score": 1_000.0,
        }

    def xy(key: str) -> tuple[float, float]:
        value = points[key]
        return float(value[0]), float(value[1])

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
    normalizer = image_height / face_height
    eye_to_nose = (nose_y - eye_mid_y) * normalizer
    nose_to_mouth = (mouth_y - nose_y) * normalizer
    anatomy_upright = eye_to_nose > 0.045 and nose_to_mouth > 0.015

    gaze_y = profile.get("gaze_y")
    gaze_abs = abs(float(gaze_y)) if gaze_y is not None else None
    gaze_sane = gaze_abs is None or gaze_abs <= 0.85
    gaze_penalty = 0.0
    if gaze_abs is not None and gaze_abs > 0.55:
        gaze_penalty = min(90.0, 22.0 + (gaze_abs - 0.55) * 70.0)

    face_aspect = float(profile.get("face_width_px", 1)) / max(float(profile.get("face_height_px", 1)), 1.0)
    bbox = profile.get("face_bbox") or [0, 0, 0, 0]
    face_center_y = (float(bbox[1]) + float(bbox[3]) / 2.0) / image_height if len(bbox) >= 4 else None
    # On a normal standing portrait the head is in the upper part of the frame.
    # This is only a supporting cue; body pose below has higher priority.
    face_position_penalty = 0.0
    if face_center_y is not None and face_center_y > 0.62:
        face_position_penalty = min(110.0, (face_center_y - 0.62) * 260.0)

    score = eye_tilt
    score += max(0.0, 0.045 - eye_to_nose) * 260.0
    score += max(0.0, 0.015 - nose_to_mouth) * 320.0
    score += max(0.0, face_aspect - 1.12) * 18.0
    score += max(0.0, 0.55 - float(profile.get("quality_score", 0.5))) * 8.0
    score += gaze_penalty + face_position_penalty
    return {
        "eye_tilt_deg": round(float(eye_tilt), 2),
        "eye_to_nose_ratio": round(float(eye_to_nose), 4),
        "nose_to_mouth_ratio": round(float(nose_to_mouth), 4),
        "anatomy_upright": bool(anatomy_upright),
        "orientation_gaze_y": round(float(gaze_y), 4) if gaze_y is not None else None,
        "orientation_gaze_sane": bool(gaze_sane),
        "orientation_gaze_penalty": round(float(gaze_penalty), 3),
        "face_center_y_norm": round(float(face_center_y), 4) if face_center_y is not None else None,
        "face_position_penalty": round(float(face_position_penalty), 3),
        "orientation_score": round(float(score), 3),
    }


def _body_orientation_metrics_from_landmarks(landmarks, width: int, height: int) -> dict[str, Any]:
    """Return a gravity-oriented score from MediaPipe Pose landmarks.

    We use the shoulder-to-hip direction plus nose-to-shoulder ordering. The
    ankle axis is a secondary cue when a full-body reference is visible. This
    remains useful for three-quarter body poses; if visibility is insufficient,
    status is unknown rather than pretending the image is upright.
    """
    def point(index: int, threshold: float = 0.30):
        try:
            item = landmarks[index]
            visibility = float(getattr(item, "visibility", 1.0))
            if visibility < threshold:
                return None
            return (float(item.x), float(item.y))
        except Exception:
            return None

    def midpoint(a, b):
        if a is None or b is None:
            return None
        return ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)

    def down_cos(a, b):
        if a is None or b is None:
            return None
        dx = b[0] - a[0]
        dy = b[1] - a[1]
        length = math.hypot(dx, dy)
        if length < 0.025:
            return None
        return dy / length

    nose = point(0, 0.20)
    left_shoulder, right_shoulder = point(11), point(12)
    left_hip, right_hip = point(23), point(24)
    left_ankle, right_ankle = point(27, 0.20), point(28, 0.20)
    shoulders = midpoint(left_shoulder, right_shoulder)
    hips = midpoint(left_hip, right_hip)
    ankles = midpoint(left_ankle, right_ankle)

    torso_down = down_cos(shoulders, hips)
    legs_down = down_cos(hips, ankles)
    nose_to_shoulders = (shoulders[1] - nose[1]) if shoulders is not None and nose is not None else None

    shoulder_line_ok = None
    if left_shoulder is not None and right_shoulder is not None:
        shoulder_width = max(math.hypot(right_shoulder[0] - left_shoulder[0], right_shoulder[1] - left_shoulder[1]), 1e-6)
        shoulder_line_ok = abs(right_shoulder[1] - left_shoulder[1]) / shoulder_width <= 0.65

    available = torso_down is not None or nose_to_shoulders is not None
    if not available:
        return {
            "body_pose_available": False,
            "body_upright": None,
            "body_orientation_score": 0.0,
            "torso_down_cos": None,
            "legs_down_cos": round(float(legs_down), 4) if legs_down is not None else None,
            "nose_to_shoulders_dy": round(float(nose_to_shoulders), 4) if nose_to_shoulders is not None else None,
            "body_orientation_reason": "MediaPipe Pose не обнаружил достаточно видимых ориентиров корпуса.",
        }

    score = 0.0
    upright_votes = []
    if torso_down is not None:
        upright_votes.append(torso_down > 0.25)
        if torso_down < -0.25:
            score += 150.0 + abs(torso_down) * 30.0
        elif torso_down <= 0.25:
            score += 75.0 + (0.25 - torso_down) * 35.0
        else:
            score += (1.0 - torso_down) * 12.0
    if legs_down is not None:
        if legs_down < -0.25:
            score += 65.0 + abs(legs_down) * 20.0
        elif legs_down < -0.05:
            score += 25.0
        else:
            score += max(0.0, 0.20 - legs_down) * 20.0
    if nose_to_shoulders is not None:
        if nose_to_shoulders < 0.015:
            score += 55.0 + min(40.0, abs(nose_to_shoulders) * 100.0)
        else:
            score += max(0.0, 0.08 - nose_to_shoulders) * 30.0
    if shoulder_line_ok is False:
        # A tilted shoulder line is possible in real poses, so this is a mild
        # cue, not a hard fail by itself.
        score += 12.0

    torso_ok = torso_down is None or torso_down > 0.25
    legs_ok = legs_down is None or legs_down > -0.25
    head_ok = nose_to_shoulders is None or nose_to_shoulders > 0.015
    body_upright = bool((torso_down is not None or nose_to_shoulders is not None) and torso_ok and legs_ok and head_ok)
    reason = "Корпус ориентирован вертикально." if body_upright else "Ось головы/корпуса указывает на перевёрнутую или боковую ориентацию."
    return {
        "body_pose_available": True,
        "body_upright": body_upright,
        "body_orientation_score": round(float(score), 3),
        "torso_down_cos": round(float(torso_down), 4) if torso_down is not None else None,
        "legs_down_cos": round(float(legs_down), 4) if legs_down is not None else None,
        "nose_to_shoulders_dy": round(float(nose_to_shoulders), 4) if nose_to_shoulders is not None else None,
        "shoulder_line_ok": shoulder_line_ok,
        "body_orientation_reason": reason,
    }


def _body_orientation_metrics(detect_rgb: np.ndarray, pose_detector) -> dict[str, Any]:
    if pose_detector is None:
        return {
            "body_pose_available": False,
            "body_upright": None,
            "body_orientation_score": 0.0,
            "body_orientation_reason": "MediaPipe Pose недоступен; поворот корпуса не подтверждён.",
        }
    try:
        pose_rgb = detect_rgb
        max_edge = max(pose_rgb.shape[:2])
        if max_edge > 960:
            import cv2
            scale = 960.0 / float(max_edge)
            pose_rgb = cv2.resize(
                pose_rgb,
                (max(1, int(round(pose_rgb.shape[1] * scale))), max(1, int(round(pose_rgb.shape[0] * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        result = pose_detector.process(pose_rgb)
        pose_landmarks = getattr(result, "pose_landmarks", None)
        if pose_landmarks is None:
            return {
                "body_pose_available": False,
                "body_upright": None,
                "body_orientation_score": 0.0,
                "body_orientation_reason": "MediaPipe Pose не обнаружил корпус.",
            }
        return _body_orientation_metrics_from_landmarks(pose_landmarks.landmark, detect_rgb.shape[1], detect_rgb.shape[0])
    except Exception as exc:
        return {
            "body_pose_available": False,
            "body_upright": None,
            "body_orientation_score": 0.0,
            "body_orientation_reason": f"Проверка корпуса недоступна: {type(exc).__name__}.",
        }


def _orientation_needs_search(profile: dict[str, Any]) -> bool:
    metrics = _orientation_metrics(profile)
    eye_tilt = metrics.get("eye_tilt_deg")
    face_aspect = float(profile.get("face_width_px", 1)) / max(float(profile.get("face_height_px", 1)), 1.0)
    body_upright = profile.get("body_upright")
    face_center_y = metrics.get("face_center_y_norm")
    return (
        eye_tilt is None
        or float(eye_tilt) > 42.0
        or not metrics.get("anatomy_upright", False)
        or not metrics.get("orientation_gaze_sane", True)
        or face_aspect > 1.30
        or body_upright is False
        or (face_center_y is not None and float(face_center_y) > 0.62 and body_upright is not True)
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


def _profile_with_auto_orientation(image: Image.Image, detect_rgb: np.ndarray, face_mesh, pose_detector=None) -> dict[str, Any] | None:
    """Choose a raster orientation using face anatomy plus body gravity cues.

    FaceMesh landmarks alone are not sufficient to distinguish 90° from 270°
    for some upside-down reference photos. A candidate rotation is marked high
    confidence only when the transformed body axis is independently upright.
    Ambiguous rotations are left unmodified and are not eligible for FaceLock.
    """
    initial = _profile_with_mesh(image, detect_rgb, face_mesh)
    if initial is None:
        initial_metrics = None
        candidates: list[tuple[float, int, dict[str, Any]]] = []
    else:
        initial_metrics = _orientation_metrics(initial)
        initial_body = _body_orientation_metrics(detect_rgb, pose_detector)
        initial.update(initial_metrics)
        initial.update(initial_body)
        initial_score = float(initial_metrics["orientation_score"]) + float(initial_body.get("body_orientation_score", 0.0))
        candidates = [(initial_score, 0, initial)]

    if initial is not None and not _orientation_needs_search(initial):
        body_ok = initial.get("body_upright") is True
        face_center = initial.get("face_center_y_norm")
        fallback_ok = (
            initial.get("body_pose_available") is False
            and face_center is not None
            and float(face_center) <= 0.60
            and initial.get("anatomy_upright") is True
            and float(initial.get("eye_tilt_deg") or 999.0) <= 30.0
        )
        initial.update({
            "orientation_rotation_ccw": 0,
            "orientation_normalized": False,
            "orientation_confidence": "high" if body_ok else "medium" if fallback_ok else "low",
            "orientation_verified_by_body": bool(body_ok),
        })
        return initial

    for rotation_ccw in (90, 180, 270):
        rotated = image.rotate(rotation_ccw, resample=Image.Resampling.BICUBIC, expand=True)
        try:
            candidate_rgb = _detection_rgb_for_image(rotated)
            candidate = _profile_with_mesh(rotated, candidate_rgb, face_mesh)
            if candidate is None:
                continue
            face_metrics = _orientation_metrics(candidate)
            body_metrics = _body_orientation_metrics(candidate_rgb, pose_detector)
            candidate.update(face_metrics)
            candidate.update(body_metrics)
            total_score = float(face_metrics["orientation_score"]) + float(body_metrics.get("body_orientation_score", 0.0))
            candidates.append((total_score, rotation_ccw, candidate))
        finally:
            rotated.close()

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    best_score, best_rotation, best_profile = candidates[0]
    original_score = float(candidates[0][0]) if initial is None else float(candidates[0][0])
    initial_score = next((score for score, rotation, _ in candidates if rotation == 0), 1_000.0)
    score_gain = initial_score - best_score
    best_metrics = _orientation_metrics(best_profile)
    body_ok = best_profile.get("body_upright") is True
    body_available = best_profile.get("body_pose_available") is True
    face_center = best_metrics.get("face_center_y_norm")

    # A rotated image needs body confirmation. If Pose is unavailable, a single
    # face-only detector cannot safely distinguish two candidates 180° apart.
    opposite_rotation = (best_rotation + 180) % 360
    opposite_score = next((score for score, rotation, _ in candidates if rotation == opposite_rotation), None)
    opposite_is_ambiguous = opposite_score is not None and abs(float(opposite_score) - float(best_score)) < 18.0
    face_only_fallback = (
        not body_available
        and face_center is not None
        and float(face_center) <= 0.54
        and best_metrics.get("anatomy_upright") is True
        and best_metrics.get("orientation_gaze_sane", True) is True
        and best_metrics.get("eye_tilt_deg") is not None
        and float(best_metrics.get("eye_tilt_deg") or 999.0) <= 25.0
        and not opposite_is_ambiguous
        and best_score <= 28.0
    )
    confident = (
        best_rotation != 0
        and score_gain >= 8.0
        and best_metrics.get("anatomy_upright") is True
        and best_metrics.get("orientation_gaze_sane", True) is True
        and best_metrics.get("eye_tilt_deg") is not None
        and float(best_metrics.get("eye_tilt_deg") or 999.0) <= 35.0
        and (body_ok or face_only_fallback)
    )
    if confident:
        best_profile.update({
            **best_metrics,
            "orientation_rotation_ccw": int(best_rotation),
            "orientation_normalized": True,
            "orientation_confidence": "high" if body_ok else "medium",
            "orientation_score_gain": round(float(score_gain), 3),
            "orientation_verified_by_body": bool(body_ok),
            "orientation_opposite_candidate_score": round(float(opposite_score), 3) if opposite_score is not None else None,
            "orientation_opposite_ambiguous": bool(opposite_is_ambiguous),
        })
        return best_profile

    if initial is None:
        return None
    initial.update({
        **(initial_metrics or {}),
        "orientation_rotation_ccw": 0,
        "orientation_normalized": False,
        "orientation_confidence": "low",
        "orientation_verified_by_body": bool(initial.get("body_upright") is True),
        "orientation_score_gain": round(float(score_gain), 3),
        "orientation_warning": (
            "Автоматический поворот не подтверждён независимой проверкой корпуса; исходник не будет автоматически отправлен в OpenAI."
        ),
        "orientation_opposite_candidate_score": round(float(opposite_score), 3) if opposite_score is not None else None,
        "orientation_opposite_ambiguous": bool(opposite_is_ambiguous),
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


def verify_normalized_face_references(
    image_bytes_list: list[bytes],
    require_body_for_rotated: list[bool] | None = None,
) -> list[dict[str, Any]]:
    """Verify several encoded references with one reused FaceMesh/Pose graph."""
    flags = list(require_body_for_rotated or [])
    if len(flags) < len(image_bytes_list):
        flags.extend([False] * (len(image_bytes_list) - len(flags)))
    prepared = []
    results = []
    pose_detector = None
    try:
        for image_bytes in image_bytes_list:
            image, _rgb, detect_rgb = _prepare_detection_image(image_bytes)
            prepared.append((image, detect_rgb))
        with _get_face_mesh() as face_mesh:
            pose_detector = _get_pose_detector()
            for index, (image, detect_rgb) in enumerate(prepared):
                profile = _profile_with_mesh(image, detect_rgb, face_mesh)
                if profile is None:
                    results.append({"verified": False, "reason": "После нормализации лицо не обнаружено.", "profile": None})
                    continue
                body = _body_orientation_metrics(detect_rgb, pose_detector)
                face = _orientation_metrics(profile)
                profile.update(face)
                profile.update(body)
                face_center = face.get("face_center_y_norm")
                face_ok = (
                    face.get("anatomy_upright") is True
                    and face.get("orientation_gaze_sane", True) is True
                    and face.get("eye_tilt_deg") is not None
                    and float(face.get("eye_tilt_deg") or 999.0) <= 35.0
                    and face_center is not None
                    and (float(face_center) <= 0.62 or (body.get("body_upright") is True and float(face_center) <= 0.80))
                )
                body_ok = body.get("body_upright") is True
                body_unknown_fallback = (
                    body.get("body_pose_available") is False
                    and not flags[index]
                    and face_center is not None
                    and float(face_center) <= 0.56
                    and face_ok
                )
                verified = bool(face_ok and (body_ok or body_unknown_fallback))
                profile["orientation_verified_by_body"] = True if body_ok else None if body.get("body_pose_available") is False else False
                results.append({
                    "verified": verified,
                    "confidence": "high" if verified and body_ok else "medium" if verified else "low",
                    "reason": (
                        "Нормализованный JPEG повторно открыт; лицо и ось корпуса ориентированы вертикально."
                        if verified and body_ok
                        else "Нормализованный JPEG прошёл ограниченную проверку положения лица без видимых ориентиров корпуса."
                        if verified
                        else body.get("body_orientation_reason") or "Постпроверка JPEG не подтвердила вертикальную ориентацию лица и корпуса."
                    ),
                    "face_metrics": face,
                    "body_metrics": body,
                    "profile": profile,
                })
        return results
    finally:
        if pose_detector is not None:
            try:
                pose_detector.close()
            except Exception:
                pass
        for image, _detect_rgb in prepared:
            try:
                image.close()
            except Exception:
                pass


def verify_normalized_face_reference(image_bytes: bytes, require_body_for_rotated: bool = False) -> dict[str, Any]:
    """Single-image wrapper around the batch verifier."""
    return verify_normalized_face_references([image_bytes], [require_body_for_rotated])[0]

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



def _eye_gaze_measurements(profile: dict[str, Any] | None) -> dict[str, dict[str, Any]] | None:
    """Measure each iris in its own eye opening, using the same normalized axes as FaceMesh gaze metrics."""
    if not profile:
        return None
    try:
        width = int(profile.get("image_width") or 0)
        height = int(profile.get("image_height") or 0)
        keypoints = profile.get("keypoints") or {}
        iris_regions = profile.get("iris_regions") or {}
        if width < 160 or height < 160:
            return None
        if int(profile.get("face_width_px") or 0) < 110 or int(profile.get("face_height_px") or 0) < 110:
            return None
        if float(profile.get("quality_score", 0.0) or 0.0) < 0.20:
            return None
        specs = {
            "left": {
                "corners": ("33", "133"), "top": "159", "bottom": "145",
                "contour": (33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7),
            },
            "right": {
                "corners": ("263", "362"), "top": "386", "bottom": "374",
                "contour": (263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249),
            },
        }
        result: dict[str, dict[str, Any]] = {}
        for name, spec in specs.items():
            region = iris_regions.get(name) or {}
            center = region.get("center") or []
            point_ids = (*spec["corners"], spec["top"], spec["bottom"])
            if len(center) != 2 or any(pid not in keypoints for pid in point_ids):
                return None
            if any(str(pid) not in keypoints for pid in spec["contour"]):
                return None
            iris_x, iris_y = float(center[0]) * width, float(center[1]) * height
            corner_a = keypoints[spec["corners"][0]]
            corner_b = keypoints[spec["corners"][1]]
            eye_top = keypoints[spec["top"]]
            eye_bottom = keypoints[spec["bottom"]]
            ax, ay = float(corner_a[0]) * width, float(corner_a[1]) * height
            bx, by = float(corner_b[0]) * width, float(corner_b[1]) * height
            tx, ty = float(eye_top[0]) * width, float(eye_top[1]) * height
            dx, dy = float(eye_bottom[0]) * width, float(eye_bottom[1]) * height
            eye_width = abs(bx - ax)
            eye_height = abs(dy - ty)
            if eye_width < 14.0 or eye_height < 5.5:
                return None
            eye_mid_x = (ax + bx) / 2.0
            eye_mid_y = (ty + dy) / 2.0
            gaze_x = (iris_x - eye_mid_x) / eye_width
            gaze_y = (iris_y - eye_mid_y) / eye_height
            rx = float(region.get("radius_x") or 0.0) * width
            ry = float(region.get("radius_y") or 0.0) * height
            if not (math.isfinite(gaze_x) and math.isfinite(gaze_y) and rx >= 2.0 and ry >= 1.5):
                return None
            contour = [
                [int(round(float(keypoints[str(pid)][0]) * width)), int(round(float(keypoints[str(pid)][1]) * height))]
                for pid in spec["contour"]
            ]
            result[name] = {
                "center": (iris_x, iris_y),
                "eye_mid": (eye_mid_x, eye_mid_y),
                "eye_width": eye_width,
                "eye_height": eye_height,
                "gaze_x": gaze_x,
                "gaze_y": gaze_y,
                "radius_x": rx,
                "radius_y": ry,
                "contour": contour,
            }
        return result
    except (TypeError, ValueError, KeyError, OverflowError):
        return None


def apply_local_iris_gaze_correction(
    image_bytes: bytes,
    generated_profile: dict[str, Any] | None,
    target_profile: dict[str, Any] | None,
    *,
    min_delta: float = 0.035,
    max_horizontal_delta: float = 0.16,
    max_vertical_delta: float = 0.22,
) -> tuple[bytes, dict[str, Any]]:
    """Move only iris/pupil pixels a small, measured distance toward the template gaze.

    This is a post-generation pixel operation, not another model call. It fails
    closed unless both eyes are measurable and enough of each destination iris
    remains visible inside its eye opening. Partial natural eyelid occlusion is
    allowed: iris pixels are clipped to a slightly eroded eye-aperture mask so
    eyelid contours remain untouched. The surrounding face geometry is never warped.
    """
    before = _eye_gaze_measurements(generated_profile)
    target = _eye_gaze_measurements(target_profile)
    if before is None or target is None:
        return image_bytes, {"applied": False, "reason": "eye_landmarks_unavailable", "regions": 0}

    requested_deltas: dict[str, tuple[float, float]] = {}
    max_error = 0.0
    any_needed = False
    max_requested_x = 0.0
    max_requested_y = 0.0
    for name in ("left", "right"):
        dx = float(target[name]["gaze_x"]) - float(before[name]["gaze_x"])
        dy = float(target[name]["gaze_y"]) - float(before[name]["gaze_y"])
        requested_deltas[name] = (dx, dy)
        max_error = max(max_error, math.hypot(dx, dy))
        max_requested_x = max(max_requested_x, abs(dx))
        max_requested_y = max(max_requested_y, abs(dy))
        any_needed = any_needed or max(abs(dx), abs(dy)) >= float(min_delta)
    if not any_needed:
        return image_bytes, {"applied": False, "reason": "gaze_already_close", "regions": 0, "max_delta": round(max_error, 4)}

    # Preserve the existing per-eye safety envelope. If the full gaze change is
    # too large, move BOTH irises by the same bounded fraction toward the target
    # instead of rejecting the whole correction. A shared scale preserves the
    # binocular direction; eyelid-contour and post-correction checks still decide
    # whether the partial move is safe. Very large requests remain fail-closed.
    # Keep each pass deliberately conservative: move at most 40% of the
    # requested gaze delta, while retaining the existing absolute per-axis
    # safety envelope. A shared scale keeps both eyes moving coherently.
    max_correction_scale = 0.40
    correction_scale = min(
        max_correction_scale,
        float(max_horizontal_delta) / max_requested_x if max_requested_x > 0 else 1.0,
        float(max_vertical_delta) / max_requested_y if max_requested_y > 0 else 1.0,
    )
    # Fail closed only when the requested displacement is so large that even
    # the existing per-axis limits would permit less than 20% of the move.
    # This replaces the old 0.65 threshold, which rejected the intended 0.40 step.
    min_partial_scale = 0.20
    if correction_scale < min_partial_scale:
        return image_bytes, {
            "applied": False,
            "reason": "gaze_delta_outside_safe_local_range",
            "regions": 0,
            "gaze_delta": {eye: {"x": round(v[0], 4), "y": round(v[1], 4)} for eye, v in requested_deltas.items()},
            "correction_scale": round(correction_scale, 4),
            "max_correction_scale": max_correction_scale,
            "min_partial_scale": min_partial_scale,
        }
    deltas = {
        name: (dx * correction_scale, dy * correction_scale)
        for name, (dx, dy) in requested_deltas.items()
    }

    try:
        import cv2
        import numpy as np
        from PIL import Image

        with Image.open(io.BytesIO(image_bytes)) as opened:
            rgb = np.asarray(opened.convert("RGB"), dtype=np.uint8)
        height, width = rgb.shape[:2]
        if width != int(generated_profile.get("image_width") or 0) or height != int(generated_profile.get("image_height") or 0):
            return image_bytes, {"applied": False, "reason": "generated_profile_size_mismatch", "regions": 0}
        original = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        working = original.copy()
        eye_details = {}
        plans = []

        for name in ("left", "right"):
            eye = before[name]
            target_eye = target[name]
            dx_norm, dy_norm = deltas[name]
            dx_px = dx_norm * float(eye["eye_width"])
            dy_px = dy_norm * float(eye["eye_height"])
            old_x, old_y = eye["center"]
            new_x, new_y = old_x + dx_px, old_y + dy_px
            rx = max(3, int(round(float(eye["radius_x"]) * 1.18)))
            ry = max(2, int(round(float(eye["radius_y"]) * 1.18)))
            contour = np.asarray(eye["contour"], dtype=np.int32)
            if contour.ndim != 2 or contour.shape[0] < 8:
                return image_bytes, {"applied": False, "reason": "eye_contour_invalid", "regions": 0}
            # Build the visible eye aperture from the existing eyelid contour.
            # A one-pixel erosion keeps the eyelid edge itself protected while
            # allowing the iris ellipse to be naturally clipped where a lid
            # overlaps it. Requiring every ellipse sample to clear the lid by
            # 1 px rejected valid upward/diagonal gazes unnecessarily.
            aperture = np.zeros((height, width), dtype=np.uint8)
            cv2.fillPoly(aperture, [contour], 255)
            aperture_safe = cv2.erode(aperture, np.ones((3, 3), dtype=np.uint8), iterations=1)

            old_point = (int(round(old_x)), int(round(old_y)))
            new_point = (int(round(new_x)), int(round(new_y)))
            if rx < 3 or ry < 2 or old_x < rx or old_y < ry or new_x < rx or new_y < ry or new_x >= width-rx or new_y >= height-ry:
                return image_bytes, {"applied": False, "reason": "iris_region_too_small_or_outside_image", "regions": 0}

            source_ellipse = np.zeros((height, width), dtype=np.uint8)
            target_ellipse = np.zeros((height, width), dtype=np.uint8)
            cv2.ellipse(source_ellipse, old_point, (rx, ry), 0.0, 0, 360, 255, -1, cv2.LINE_AA)
            cv2.ellipse(target_ellipse, new_point, (rx, ry), 0.0, 0, 360, 255, -1, cv2.LINE_AA)
            source_visible = cv2.bitwise_and(source_ellipse, aperture_safe)
            target_visible = cv2.bitwise_and(target_ellipse, aperture_safe)
            source_area = max(1, int(np.count_nonzero(source_ellipse)))
            target_area = max(1, int(np.count_nonzero(target_ellipse)))
            source_visible_fraction = float(np.count_nonzero(source_visible)) / source_area
            target_visible_fraction = float(np.count_nonzero(target_visible)) / target_area
            center_clearance = float(cv2.pointPolygonTest(contour.astype(np.float32), (float(new_x), float(new_y)), True))

            # Allow natural partial eyelid overlap, but keep the pupil centre
            # inside the eye and require a majority of the iris patch to remain
            # visible. The clipped masks ensure no eyelid pixels are erased or
            # painted over. Both eyes must pass before any pixel is changed.
            min_source_visible_fraction = 0.55
            min_target_visible_fraction = 0.55
            if center_clearance < -0.5:
                return image_bytes, {
                    "applied": False,
                    "reason": "target_iris_center_outside_eye_aperture",
                    "regions": 0,
                    "eye": name,
                    "target_visible_fraction": round(target_visible_fraction, 4),
                    "target_center_clearance_px": round(center_clearance, 2),
                    "min_target_visible_fraction": min_target_visible_fraction,
                }
            if target_visible_fraction < min_target_visible_fraction:
                return image_bytes, {
                    "applied": False,
                    "reason": "target_iris_mostly_occluded_by_eyelid",
                    "regions": 0,
                    "eye": name,
                    "target_visible_fraction": round(target_visible_fraction, 4),
                    "target_center_clearance_px": round(center_clearance, 2),
                    "min_target_visible_fraction": min_target_visible_fraction,
                }
            if source_visible_fraction < min_source_visible_fraction or int(np.count_nonzero(source_visible)) < 12:
                return image_bytes, {
                    "applied": False,
                    "reason": "source_iris_insufficiently_visible",
                    "regions": 0,
                    "eye": name,
                    "source_visible_fraction": round(source_visible_fraction, 4),
                    "min_source_visible_fraction": min_source_visible_fraction,
                }

            plans.append({
                "name": name,
                "old_center": (old_x, old_y),
                "new_center": (new_x, new_y),
                "old_point": old_point,
                "new_point": new_point,
                "radii": (rx, ry),
                "source_mask": source_visible,
                "destination_aperture": aperture_safe,
            })
            eye_details[name] = {
                "dx_px": round(dx_px, 2),
                "dy_px": round(dy_px, 2),
                "gaze_before": {"x": round(float(eye["gaze_x"]), 4), "y": round(float(eye["gaze_y"]), 4)},
                "gaze_target": {"x": round(float(target_eye["gaze_x"]), 4), "y": round(float(target_eye["gaze_y"]), 4)},
                "source_visible_fraction": round(source_visible_fraction, 4),
                "target_visible_fraction": round(target_visible_fraction, 4),
                "target_center_clearance_px": round(center_clearance, 2),
                "eyelid_clip_applied": True,
            }

        for plan in plans:
            old_point = plan["old_point"]
            new_point = plan["new_point"]
            source_mask = plan["source_mask"]
            destination_aperture = plan["destination_aperture"]
            # Remove only the visible iris pixels. The one-pixel eyelid guard
            # remains untouched, including where the original iris is occluded.
            cleared = cv2.inpaint(working, source_mask, 2.0, cv2.INPAINT_TELEA)
            matrix = np.asarray([[1.0, 0.0, new_point[0] - old_point[0]], [0.0, 1.0, new_point[1] - old_point[1]]], dtype=np.float32)
            shifted_patch = cv2.warpAffine(original, matrix, (width, height), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            shifted_mask = cv2.warpAffine(source_mask, matrix, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            # Clip the translated pixels to the target eye aperture so the
            # eyelid remains in front of the iris instead of being overwritten.
            shifted_mask = cv2.bitwise_and(shifted_mask, destination_aperture)
            blurred = cv2.GaussianBlur(shifted_mask, (0, 0), sigmaX=1.0, sigmaY=1.0).astype(np.float32) / 255.0
            aperture_alpha = destination_aperture.astype(np.float32) / 255.0
            alpha = np.minimum(blurred, aperture_alpha)[:, :, None]
            working = np.clip(cleared.astype(np.float32) * (1.0 - alpha) + shifted_patch.astype(np.float32) * alpha, 0, 255).astype(np.uint8)

        output = io.BytesIO()
        Image.fromarray(cv2.cvtColor(working, cv2.COLOR_BGR2RGB)).save(output, format="PNG", optimize=True)
        corrected_bytes = output.getvalue()
        return corrected_bytes, {
            "applied": True,
            "method": "opencv_local_iris_translation",
            "reason": "both_irises_shifted_with_eyelid_occlusion_clipped",
            "eyelid_overlap_allowed": True,
            "eyelid_pixels_preserved": True,
            "min_source_visible_fraction": 0.55,
            "min_target_visible_fraction": 0.55,
            "regions": 2,
            "max_normalized_delta": round(max_error, 4),
            "requested_gaze_delta": {eye: {"x": round(v[0], 4), "y": round(v[1], 4)} for eye, v in requested_deltas.items()},
            "applied_gaze_delta": {eye: {"x": round(v[0], 4), "y": round(v[1], 4)} for eye, v in deltas.items()},
            "correction_scale": round(correction_scale, 4),
            "max_correction_scale": max_correction_scale,
            "min_partial_scale": min_partial_scale,
            "partial_step": correction_scale < 0.9999,
            "eyes": eye_details,
        }
    except Exception as exc:
        return image_bytes, {
            "applied": False,
            "reason": f"local_gaze_processing_error:{type(exc).__name__}",
            "regions": 0,
        }


def correct_generated_gaze_to_template(
    image_bytes: bytes,
    target_profile: dict[str, Any] | None,
) -> tuple[bytes, dict[str, Any]]:
    """Align generated iris positions in up to two independently verified local passes.

    Each pass is capped by apply_local_iris_gaze_correction (currently 0.40).
    The second pass starts from the first accepted image/profile and moves only
    toward the remaining template gaze delta. The best verified image is kept;
    a rejected second pass never discards a successful first pass.
    """
    if not target_profile:
        return image_bytes, {"attempted": False, "applied": False, "reason": "template_gaze_unavailable", "regions": 0}
    try:
        generated_profile = analyse_face_pose(image_bytes)
    except Exception as exc:
        return image_bytes, {"attempted": True, "applied": False, "reason": f"generated_face_analysis_failed:{type(exc).__name__}", "regions": 0}
    if not generated_profile:
        return image_bytes, {"attempted": True, "applied": False, "reason": "generated_face_not_detected", "regions": 0}

    # Iris-only correction is independent from head-pose transfer. Head pose is
    # diagnostic only; the eye aperture, bounded step and verification decide.
    pose_delta = _pose_deltas(generated_profile, target_profile)

    def _gaze_error(profile: dict[str, Any] | None) -> float | None:
        if not profile:
            return None
        values = (
            target_profile.get("gaze_x"), target_profile.get("gaze_y"),
            profile.get("gaze_x"), profile.get("gaze_y"),
        )
        if any(value is None for value in values):
            return None
        return math.hypot(
            float(profile["gaze_x"]) - float(target_profile["gaze_x"]),
            float(profile["gaze_y"]) - float(target_profile["gaze_y"]),
        )

    def _smile_region_pixel_integrity(candidate_bytes: bytes) -> dict[str, Any]:
        """Verify the actual mouth/lip pixels are untouched by iris-only editing.

        FaceMesh can slightly change its derived smile_score after an eye-region
        edit even when the mouth itself was never modified. The smile metric is
        therefore diagnostic only here. Pixel equality over the mouth landmark
        envelope is the authoritative safety check for this local operation.
        """
        try:
            keypoints = generated_profile.get("keypoints") or {}
            mouth_ids = (
                146, 91, 181, 84, 17, 314, 405, 321, 375, 308, 324, 318, 402,
                317, 87, 178, 88, 95, 78, 191, 80, 81, 82, 312, 311, 310,
                415, 409, 270, 269, 267, 0, 37, 39, 40, 185, 61, 291, 13, 14,
            )
            points = []
            for landmark_id in mouth_ids:
                point = keypoints.get(str(landmark_id))
                if isinstance(point, (list, tuple)) and len(point) >= 2:
                    x, y = float(point[0]), float(point[1])
                    if math.isfinite(x) and math.isfinite(y) and 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
                        points.append((x, y))
            if len(points) < 8:
                return {"verified": False, "reason": "mouth_landmarks_unavailable", "landmarks_used": len(points)}

            before_image = _open_rgb(image_bytes)
            after_image = _open_rgb(candidate_bytes)
            if before_image.size != after_image.size:
                return {"verified": False, "reason": "image_dimensions_changed"}
            width, height = before_image.size
            face_width = float(generated_profile.get("face_width_px") or max(1, width * 0.25))
            face_height = float(generated_profile.get("face_height_px") or max(1, height * 0.25))
            pad_x = max(3, int(round(face_width * 0.035)))
            pad_y = max(3, int(round(face_height * 0.025)))
            x0 = max(0, int(math.floor(min(point[0] for point in points) * width)) - pad_x)
            y0 = max(0, int(math.floor(min(point[1] for point in points) * height)) - pad_y)
            x1 = min(width, int(math.ceil(max(point[0] for point in points) * width)) + pad_x + 1)
            y1 = min(height, int(math.ceil(max(point[1] for point in points) * height)) + pad_y + 1)
            before_crop = np.asarray(before_image.crop((x0, y0, x1, y1)), dtype=np.int16)
            after_crop = np.asarray(after_image.crop((x0, y0, x1, y1)), dtype=np.int16)
            diff = np.abs(before_crop - after_crop)
            changed_pixels = int(np.count_nonzero(np.max(diff, axis=2)))
            max_channel_delta = int(diff.max()) if diff.size else 0
            return {
                "verified": changed_pixels == 0,
                "reason": "mouth_pixels_unchanged" if changed_pixels == 0 else "mouth_pixels_changed",
                "roi_xyxy": [x0, y0, x1, y1],
                "landmarks_used": len(points),
                "changed_pixels": changed_pixels,
                "max_channel_delta": max_channel_delta,
            }
        except Exception as exc:
            return {"verified": False, "reason": f"mouth_pixel_check_error:{type(exc).__name__}"}

    def _geometry_failure(
        candidate_profile: dict[str, Any] | None,
        candidate_bytes: bytes,
    ) -> tuple[str | None, dict[str, Any]]:
        if not candidate_profile:
            return "post_correction_face_check_failed", {"verified": False, "reason": "face_profile_unavailable"}
        geometry_checks = {
            "yaw_deg": 1.25,
            "pitch_deg": 1.25,
            "roll_deg": 1.25,
        }
        for key, tolerance in geometry_checks.items():
            before_value = generated_profile.get(key)
            after_value = candidate_profile.get(key)
            if before_value is not None and after_value is not None:
                if abs(float(before_value) - float(after_value)) > tolerance:
                    return f"post_correction_geometry_check_failed:{key}", {"verified": False, "reason": f"head_geometry_changed:{key}"}
        smile_integrity = _smile_region_pixel_integrity(candidate_bytes)
        if not smile_integrity.get("verified"):
            return "post_correction_smile_pixel_integrity_failed", smile_integrity
        return None, smile_integrity

    before_error = _gaze_error(generated_profile)
    first_bytes, first_apply_info = apply_local_iris_gaze_correction(
        image_bytes, generated_profile, target_profile
    )
    first_pass = {
        "pass": 1,
        "apply_applied": bool(first_apply_info.get("applied")),
        "accepted": False,
        "correction_scale": first_apply_info.get("correction_scale"),
        "reason": first_apply_info.get("reason"),
    }
    base_info = {
        "attempted": True,
        **first_apply_info,
        "head_pose_delta": pose_delta,
        "head_pose_gate": "diagnostic_only_for_iris_local_edit",
        "pass_count_attempted": 1,
        "pass_count_accepted": 0,
        "passes": [first_pass],
        "gaze_error_before": round(before_error, 4) if before_error is not None else None,
        "gaze_error_after": round(before_error, 4) if before_error is not None else None,
        "gaze_error_after_first_pass": None,
        "gaze_error_after_second_pass": None,
        "second_pass_attempted": False,
        "second_pass_applied": False,
        "best_pass_retained": 0,
        "nominal_cumulative_correction_scale": 0.0,
    }
    if not first_apply_info.get("applied"):
        return image_bytes, base_info

    try:
        first_profile = analyse_face_pose(first_bytes)
    except Exception:
        first_profile = None
    if not first_profile:
        return image_bytes, {
            **base_info,
            "applied": False,
            "reason": "post_correction_face_check_failed",
            "regions": 0,
        }

    first_geometry_failure, first_smile_integrity = _geometry_failure(first_profile, first_bytes)
    first_pass["smile_pixel_integrity"] = first_smile_integrity
    first_error = _gaze_error(first_profile)
    if first_geometry_failure:
        return image_bytes, {
            **base_info,
            "applied": False,
            "reason": first_geometry_failure,
            "regions": 0,
            "smile_pixel_integrity": first_smile_integrity,
            "smile_score_metric_delta": round(abs(float(generated_profile.get("smile_score", 0.0)) - float(first_profile.get("smile_score", 0.0))), 4),
            "gaze_error_after_first_pass": round(first_error, 4) if first_error is not None else None,
        }
    if before_error is None or first_error is None:
        return image_bytes, {
            **base_info,
            "applied": False,
            "reason": "post_correction_gaze_measurement_unavailable",
            "regions": 0,
        }
    if first_error >= before_error - 0.008:
        return image_bytes, {
            **base_info,
            "applied": False,
            "reason": "post_correction_gaze_did_not_improve",
            "regions": 0,
            "gaze_error_after_first_pass": round(first_error, 4),
        }

    # The first pass is now a verified fallback. A second 0.40-limited pass is
    # considered only if the independent post-analysis still reports a
    # meaningful residual gaze error. This avoids over-editing when the global
    # gaze metric is already within tolerance but local landmarks are noisy.
    first_pass.update({
        "accepted": True,
        "reason": "post_correction_checks_passed",
        "gaze_error_before": round(before_error, 4),
        "gaze_error_after": round(first_error, 4),
    })
    best_bytes = first_bytes
    best_profile = first_profile
    best_error = first_error
    if best_error <= 0.008:
        return best_bytes, {
            **base_info,
            **first_apply_info,
            "attempted": True,
            "applied": True,
            "reason": "post_correction_checks_passed",
            "pass_count_attempted": 1,
            "pass_count_accepted": 1,
            "passes": [first_pass],
            "gaze_error_before": round(before_error, 4),
            "gaze_error_after": round(best_error, 4),
            "gaze_error_after_first_pass": round(best_error, 4),
            "gaze_error_after_second_pass": None,
            "second_pass_attempted": False,
            "second_pass_applied": False,
            "second_pass_reason": "global_gaze_error_within_tolerance",
            "smile_pixel_integrity_first_pass": first_smile_integrity,
            "smile_score_metric_delta_first_pass": round(abs(float(generated_profile.get("smile_score", 0.0)) - float(first_profile.get("smile_score", 0.0))), 4),
            "smile_pixel_integrity_second_pass": None,
            "best_pass_retained": 1,
            "nominal_cumulative_correction_scale": float(first_apply_info.get("correction_scale", 0.0)),
        }
    second_bytes, second_apply_info = apply_local_iris_gaze_correction(
        best_bytes, best_profile, target_profile
    )
    second_pass = {
        "pass": 2,
        "apply_applied": bool(second_apply_info.get("applied")),
        "accepted": False,
        "correction_scale": second_apply_info.get("correction_scale"),
        "reason": second_apply_info.get("reason"),
    }
    pass_details = [first_pass, second_pass]

    # If no safe residual move remains, retain the first pass. This is a normal
    # completion, not a failure of the already accepted correction.
    if not second_apply_info.get("applied"):
        reason = (
            "post_correction_checks_passed"
            if second_apply_info.get("reason") == "gaze_already_close"
            else "first_pass_retained_second_pass_not_applied"
        )
        return best_bytes, {
            **base_info,
            **first_apply_info,
            "attempted": True,
            "applied": True,
            "reason": reason,
            "pass_count_attempted": 2,
            "pass_count_accepted": 1,
            "passes": pass_details,
            "gaze_error_before": round(before_error, 4),
            "gaze_error_after": round(best_error, 4),
            "gaze_error_after_first_pass": round(first_error, 4),
            "gaze_error_after_second_pass": None,
            "second_pass_attempted": True,
            "second_pass_applied": False,
            "second_pass_reason": second_apply_info.get("reason"),
            "smile_pixel_integrity_first_pass": first_smile_integrity,
            "smile_score_metric_delta_first_pass": round(abs(float(generated_profile.get("smile_score", 0.0)) - float(first_profile.get("smile_score", 0.0))), 4),
            "smile_pixel_integrity_second_pass": None,
            "best_pass_retained": 1,
            "nominal_cumulative_correction_scale": 0.40,
        }

    try:
        second_profile = analyse_face_pose(second_bytes)
    except Exception:
        second_profile = None
    second_failure, second_smile_integrity = _geometry_failure(second_profile, second_bytes)
    second_pass["smile_pixel_integrity"] = second_smile_integrity
    second_error = _gaze_error(second_profile)
    if second_failure is None and (second_error is None or second_error >= best_error - 0.008):
        second_failure = "post_correction_second_pass_did_not_improve"
    if second_failure:
        second_pass.update({
            "reason": second_failure,
            "gaze_error_before": round(best_error, 4),
            "gaze_error_after": round(second_error, 4) if second_error is not None else None,
        })
        return best_bytes, {
            **base_info,
            **first_apply_info,
            "attempted": True,
            "applied": True,
            "reason": "first_pass_retained_second_pass_verification_failed",
            "pass_count_attempted": 2,
            "pass_count_accepted": 1,
            "passes": pass_details,
            "gaze_error_before": round(before_error, 4),
            "gaze_error_after": round(best_error, 4),
            "gaze_error_after_first_pass": round(first_error, 4),
            "gaze_error_after_second_pass": round(second_error, 4) if second_error is not None else None,
            "second_pass_attempted": True,
            "second_pass_applied": False,
            "second_pass_reason": second_failure,
            "second_pass_smile_pixel_integrity": second_smile_integrity,
            "smile_pixel_integrity_first_pass": first_smile_integrity,
            "smile_score_metric_delta_first_pass": round(abs(float(generated_profile.get("smile_score", 0.0)) - float(first_profile.get("smile_score", 0.0))), 4),
            "smile_pixel_integrity_second_pass": second_smile_integrity,
            "smile_score_metric_delta_second_pass": round(abs(float(generated_profile.get("smile_score", 0.0)) - float(second_profile.get("smile_score", 0.0))), 4) if second_profile else None,
            "best_pass_retained": 1,
            "nominal_cumulative_correction_scale": 0.40,
        }

    second_pass.update({
        "accepted": True,
        "reason": "post_correction_checks_passed",
        "gaze_error_before": round(best_error, 4),
        "gaze_error_after": round(second_error, 4),
    })
    # Sum the two normalized per-eye deltas for a convenient cumulative record.
    cumulative_delta: dict[str, dict[str, float]] = {}
    first_delta = first_apply_info.get("applied_gaze_delta") or {}
    second_delta = second_apply_info.get("applied_gaze_delta") or {}
    for eye in ("left", "right"):
        first_eye = first_delta.get(eye) or {}
        second_eye = second_delta.get(eye) or {}
        cumulative_delta[eye] = {
            "x": round(float(first_eye.get("x", 0.0)) + float(second_eye.get("x", 0.0)), 4),
            "y": round(float(first_eye.get("y", 0.0)) + float(second_eye.get("y", 0.0)), 4),
        }

    return second_bytes, {
        **base_info,
        **second_apply_info,
        "attempted": True,
        "applied": True,
        "reason": "two_pass_checks_passed",
        "pass_count_attempted": 2,
        "pass_count_accepted": 2,
        "passes": pass_details,
        "gaze_error_before": round(before_error, 4),
        "gaze_error_after": round(second_error, 4),
        "gaze_error_after_first_pass": round(first_error, 4),
        "gaze_error_after_second_pass": round(second_error, 4),
        "second_pass_attempted": True,
        "second_pass_applied": True,
        "second_pass_reason": "post_correction_checks_passed",
        "smile_pixel_integrity_first_pass": first_smile_integrity,
        "smile_pixel_integrity_second_pass": second_smile_integrity,
        "smile_score_metric_delta_first_pass": round(abs(float(generated_profile.get("smile_score", 0.0)) - float(first_profile.get("smile_score", 0.0))), 4),
        "smile_score_metric_delta_second_pass": round(abs(float(generated_profile.get("smile_score", 0.0)) - float(second_profile.get("smile_score", 0.0))), 4),
        "best_pass_retained": 2,
        "correction_scale_first_pass": first_apply_info.get("correction_scale"),
        "correction_scale_second_pass": second_apply_info.get("correction_scale"),
        "correction_scales": [first_apply_info.get("correction_scale"), second_apply_info.get("correction_scale")],
        "nominal_cumulative_correction_scale": 1.0 - (1.0 - float(first_apply_info.get("correction_scale", 0.0))) * (1.0 - float(second_apply_info.get("correction_scale", 0.0))),
        "max_normalized_delta": first_apply_info.get("max_normalized_delta"),
        "second_pass_max_normalized_delta": second_apply_info.get("max_normalized_delta"),
        "requested_gaze_delta": first_apply_info.get("requested_gaze_delta"),
        "second_pass_requested_gaze_delta": second_apply_info.get("requested_gaze_delta"),
        "applied_gaze_delta": cumulative_delta,
        "cumulative_applied_gaze_delta": cumulative_delta,
        "first_pass_applied_gaze_delta": first_apply_info.get("applied_gaze_delta"),
        "second_pass_applied_gaze_delta": second_apply_info.get("applied_gaze_delta"),
        "first_pass_eyes": first_apply_info.get("eyes"),
        "second_pass_eyes": second_apply_info.get("eyes"),
    }
def analyse_face_poses(
    image_list: list[dict[str, Any]],
    auto_orient_first_n: int = 0,
) -> list[dict[str, Any] | None]:
    """Analyse references/scenes in one CPU graph; optionally normalize the first N references.

    Source photos are checked with both FaceMesh and Pose; template scenes are
    measured for their intended pose but are never auto-rotated.
    """
    if not image_list:
        return []
    auto_orient_first_n = max(0, min(int(auto_orient_first_n), len(image_list)))
    prepared = []
    pose_detector = None
    try:
        for item in image_list:
            image, _rgb, detect_rgb = _prepare_detection_image(item["data"])
            prepared.append((image, detect_rgb))
        results: list[dict[str, Any] | None] = []
        with _get_face_mesh() as face_mesh:
            if auto_orient_first_n:
                pose_detector = _get_pose_detector()
            for index, (image, detect_rgb) in enumerate(prepared):
                if index < auto_orient_first_n:
                    results.append(_profile_with_auto_orientation(image, detect_rgb, face_mesh, pose_detector))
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
        if pose_detector is not None:
            try:
                pose_detector.close()
            except Exception:
                pass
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
    source_gaze_x, target_gaze_x = source.get("gaze_x"), target.get("gaze_x")
    source_gaze_y, target_gaze_y = source.get("gaze_y"), target.get("gaze_y")
    yaw_delta = _angle_delta(source.get("yaw_deg"), target.get("yaw_deg"))
    pitch_delta = _angle_delta(source.get("pitch_deg"), target.get("pitch_deg"))
    roll_delta = _angle_delta(source.get("roll_deg"), target.get("roll_deg"))
    return {
        "yaw_deg": round(yaw_delta, 2) if yaw_delta is not None else None,
        "pitch_deg": round(pitch_delta, 2) if pitch_delta is not None else None,
        "roll_deg": round(roll_delta, 2) if roll_delta is not None else None,
        "expression": round(abs(float(source.get("expression_index", 0.0)) - float(target.get("expression_index", 0.0))), 4),
        "smile": round(abs(_profile_smile_score(source) - _profile_smile_score(target)), 4),
        "gaze_x": round(abs(float(source_gaze_x) - float(target_gaze_x)), 4) if source_gaze_x is not None and target_gaze_x is not None else None,
        "gaze_y": round(abs(float(source_gaze_y) - float(target_gaze_y)), 4) if source_gaze_y is not None and target_gaze_y is not None else None,
    }


POSE_TRANSFER_YAW_THRESHOLD_DEG = 8.0
POSE_TRANSFER_PITCH_THRESHOLD_DEG = 7.0
POSE_TRANSFER_ROLL_THRESHOLD_DEG = 6.0


def _requires_pose_transfer(deltas: dict[str, float | None] | None) -> bool:
    """Whether the template asks for a head rotation that a protected mask would freeze."""
    if not deltas:
        return False
    thresholds = (
        ("yaw_deg", POSE_TRANSFER_YAW_THRESHOLD_DEG),
        ("pitch_deg", POSE_TRANSFER_PITCH_THRESHOLD_DEG),
        ("roll_deg", POSE_TRANSFER_ROLL_THRESHOLD_DEG),
    )
    return any(
        deltas.get(name) is not None and float(deltas[name]) > limit
        for name, limit in thresholds
    )


# Pose routing is based on the template's absolute yaw, while source selection
# remains based on the relative distance between each real source and template.
# These are conservative routing bands, not biometric identity thresholds.
FRONTAL_MODE_MAX_ABS_YAW_DEG = 12.0
PROFILE_MODE_MIN_ABS_YAW_DEG = 45.0
PROFILE_SOURCE_MIN_ABS_YAW_DEG = 35.0


def _signed_angle_degrees(value: float | None) -> float | None:
    if value is None:
        return None
    return ((float(value) + 180.0) % 360.0) - 180.0


def classify_pose_mode(target_profile: dict[str, Any] | None) -> str:
    """Classify the target scene as FRONTAL, HALF_TURN, PROFILE or UNKNOWN."""
    if not target_profile:
        return "UNKNOWN"
    yaw = _signed_angle_degrees(target_profile.get("yaw_deg"))
    if yaw is None:
        return "UNKNOWN"
    magnitude = abs(yaw)
    if magnitude <= FRONTAL_MODE_MAX_ABS_YAW_DEG:
        return "FRONTAL"
    if magnitude >= PROFILE_MODE_MIN_ABS_YAW_DEG:
        return "PROFILE"
    return "HALF_TURN"


def _profile_yaw_abs(profile: dict[str, Any] | None) -> float | None:
    if not profile:
        return None
    yaw = _signed_angle_degrees(profile.get("yaw_deg"))
    return abs(yaw) if yaw is not None else None


def _candidate_cost(profile: dict[str, Any], target: dict[str, Any], preferred: bool) -> tuple[float, dict[str, float | None]]:
    deltas = _pose_deltas(profile, target)
    cost = (
        (2.8 * float(deltas["yaw_deg"]) if deltas["yaw_deg"] is not None else 50.0)
        + (1.8 * float(deltas["pitch_deg"]) if deltas["pitch_deg"] is not None else 28.0)
        + (0.9 * float(deltas["roll_deg"]) if deltas["roll_deg"] is not None else 12.0)
        + 35.0 * float(deltas["expression"] or 0.0)
        + 28.0 * float(deltas["smile"] or 0.0)
        + 14.0 * float(deltas["gaze_x"] or 0.0)
        + 7.0 * float(deltas["gaze_y"] or 0.0)
    )
    if _profile_is_smiling(target) and not _profile_is_smiling(profile):
        cost += 42.0  # visible smile is a first-class match criterion for these templates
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
        if profile
        and int(profile.get("face_width_px", 0)) >= 64
        and str(profile.get("orientation_confidence", "high")) != "low"
    ]
    if not valid:
        raise PoseMatchingError(
            "Не удалось найти лицо ни на одном из четырёх исходников. Выберите более крупные и резкие оригинальные фотографии; "
            "платные запросы не отправлялись."
        )

    if not target_profile:
        # The current Create Studio template set is smile-led. Even when the
        # template face itself cannot be measured, prefer a verified smiling
        # identity reference over a neutral one.
        smiling_valid = [(index, profile) for index, profile in valid if _profile_is_smiling(profile)]
        selection_pool = smiling_valid or valid
        preferred = next((item for item in selection_pool if item[0] == preferred_source_index), None)
        selected_index, selected_profile = preferred or max(selection_pool, key=lambda item: float(item[1].get("quality_score", 0.0)))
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
            "pose_transfer_required": False,
            "pose_transfer_reason": None,
            "pose_mode": "UNKNOWN",
            "pose_mode_warning": "Не удалось надёжно измерить ракурс лица на шаблоне; режим выбран консервативно.",
            "profile_reference_available": False,
            "target_smiling": TEMPLATE_REQUIRES_SMILE,
            "target_smile_detected_by_mesh": None,
            "template_requires_smile": TEMPLATE_REQUIRES_SMILE,
            "smile_reference_available": bool(smiling_valid),
            "smile_priority_applied": bool(smiling_valid),
            "selected_source_smiling": _profile_is_smiling(selected_profile),
            "smile_selection_warning": None if smiling_valid else "На прошедших проверку исходниках не найден уверенный кадр с улыбкой; мимику нужно взять из шаблона.",
            "source_candidate_summary": [
                {
                    "source_index_1based": index + 1,
                    "smile_detected": _profile_is_smiling(profile),
                    "smile_score": round(_profile_smile_score(profile), 4),
                    "selected_pool": any(index == pool_index for pool_index, _ in selection_pool),
                }
                for index, profile in valid
            ],
            "score": None,
            "message": (
                f"Автоподбор: выбрано исходное фото №{selected_index + 1}. "
                + ("Приоритет отдан проверенному исходнику с улыбкой. " if smiling_valid else "Улыбающийся исходник не обнаружен. ")
                + "Лицо на шаблоне не удалось измерить, поэтому пиксельная фиксация отключена; проверьте сходство результата."
            ),
        }

    pose_mode = classify_pose_mode(target_profile)
    # The user confirmed that every current template contains a smiling child.
    # Treat smile as a template requirement even if landmarks under lighting,
    # angle or partial occlusion under-score the target's mouth expression.
    target_smile_detected = _profile_is_smiling(target_profile)
    target_is_smiling = TEMPLATE_REQUIRES_SMILE or target_smile_detected
    smiling_valid = [(index, profile) for index, profile in valid if _profile_is_smiling(profile)]
    smile_reference_available = bool(smiling_valid)
    smile_priority_applied = False
    selection_pool = valid

    if target_is_smiling and smiling_valid:
        # A real smiling reference wins over a neutral frame for every current
        # template. Pose, gaze and image quality still rank candidates WITHIN
        # the smiling pool; they must not silently replace a smile with neutral
        # expression. Mask safety is decided afterwards, independently.
        selection_pool = smiling_valid
        smile_priority_applied = True

    ranked = []
    candidate_selection_summary = []
    for index, profile in valid:
        cost, deltas = _candidate_cost(profile, target_profile, index == preferred_source_index)
        candidate_selection_summary.append({
            "source_index_1based": index + 1,
            "smile_detected": _profile_is_smiling(profile),
            "smile_score": round(_profile_smile_score(profile), 4),
            "yaw_delta_deg": deltas.get("yaw_deg"),
            "pitch_delta_deg": deltas.get("pitch_deg"),
            "roll_delta_deg": deltas.get("roll_deg"),
            "gaze_x_delta": deltas.get("gaze_x"),
            "gaze_y_delta": deltas.get("gaze_y"),
            "expression_delta": deltas.get("expression"),
            "selection_cost": round(float(cost), 3),
            "selected_pool": any(index == pool_index for pool_index, _ in selection_pool),
        })
        if any(index == pool_index for pool_index, _ in selection_pool):
            ranked.append((cost, index, profile, deltas))
    cost, selected_index, selected_profile, deltas = min(ranked, key=lambda item: item[0])
    selected_source_smiling = _profile_is_smiling(selected_profile)
    smile_selection_warning = None
    if target_is_smiling and not smile_reference_available:
        smile_selection_warning = "В прошедших проверку исходниках не найден уверенный кадр с улыбкой; мимику нужно естественно взять из шаблона, не меняя геометрию лица."
    elif target_is_smiling and not smile_priority_applied:
        smile_selection_warning = "Хотя шаблон требует улыбку, среди проверенных исходников не удалось подтвердить улыбающийся кадр; мимику нужно взять из шаблона."
    if target_is_smiling and selected_source_smiling:
        pose_limits = (20.0, 16.0, 12.0) if pose_mode == "FRONTAL" else (35.0, 25.0, 18.0)
        pose_values = (deltas.get("yaw_deg"), deltas.get("pitch_deg"), deltas.get("roll_deg"))
        if any(value is None or float(value) > limit for value, limit in zip(pose_values, pose_limits)):
            smile_selection_warning = (
                "Выбран улыбающийся исходник, как требует шаблон, но его ракурс отличается; "
                "жёсткая маска будет разрешена только при безопасном совпадении позы и направления глаз."
            )
    pose_transfer_required = _requires_pose_transfer(deltas)
    pose_transfer_reason = (
        "Ракурс шаблона отличается от выбранного оригинала; жёсткая маска зафиксировала бы фронтальное положение головы. "
        "Маска отключена, чтобы OpenAI мог воспроизвести поворот головы по сцене, используя оригиналы как источники личности."
        if pose_transfer_required else None
    )

    source_orientation_confidence = selected_profile.get("orientation_confidence", "high")
    orientation_safe = (
        source_orientation_confidence in {"high", "not_applicable"}
        or (
            source_orientation_confidence == "medium"
            and int(selected_profile.get("orientation_rotation_ccw", 0) or 0) == 0
            and selected_profile.get("orientation_verified_by_body") is not False
        )
    )
    # Gaze is deliberately a soft secondary signal. Iris landmarks are more
    # jittery than head pose and can be affected by lighting, eyelids and child
    # expressions. It must not veto an otherwise close frontal match at the
    # previous 0.18 threshold. Out-of-range source gaze is handled earlier by
    # orientation normalization; this delta is only used after that check.
    gaze_delta = deltas["gaze_y"]
    gaze_x_delta = deltas.get("gaze_x")
    smile_delta_value = float(deltas.get("smile") or 0.0)
    gaze_pixel_ok = (gaze_delta is None or float(gaze_delta) <= 0.55) and (gaze_x_delta is None or float(gaze_x_delta) <= 0.12)
    surgical = (
        orientation_safe
        and deltas["yaw_deg"] is not None
        and deltas["pitch_deg"] is not None
        and deltas["roll_deg"] is not None
        and float(deltas["yaw_deg"]) <= 6.0
        and float(deltas["pitch_deg"]) <= 7.0
        and float(deltas["roll_deg"]) <= 5.0
        and float(deltas["expression"] or 0.0) <= 0.12
        and smile_delta_value <= 0.14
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
        and smile_delta_value <= 0.20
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
        face_lock = False
        pixel_restore = False
        if pose_transfer_required:
            # A protected face mask freezes the source head orientation. When
            # the template asks for a meaningful yaw/pitch/roll change, send
            # the real identity references and the scene without that mask so
            # the model can reconstruct the same child in the target pose.
            face_mask = False
            feature_restore = False
            face_lock_skip_reason = pose_transfer_reason
            message = (
                f"Автоподбор: фото №{selected_index + 1}; сходство ракурса достаточно близкое, "
                "но для поворота головы по шаблону защитная маска отключена. "
                "Оригиналы используются как источники личности, сцена — как обязательный ориентир позы."
            )
        else:
            # Keep the protected mask for near-identical poses. Pixel compositing
            # remains stricter and is not enabled for CLOSE_GUIDED.
            face_mask = True
            feature_restore = bool(
                float(deltas["yaw_deg"]) <= 9.0
                and float(deltas["pitch_deg"]) <= 8.0
                and float(deltas["roll_deg"]) <= 6.0
                and float(deltas["expression"] or 0.0) <= 0.20
                and gaze_pixel_ok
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
                    "Включена защитная маска; точечное восстановление отключено из-за несовпадения выражения."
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
    # The previous one-size-fits-all transfer gate could disable the face mask
    # for a slightly different *frontal* template. Route by the target scene
    # first, then decide whether the selected real source is close enough to lock.
    source_yaw_abs = _profile_yaw_abs(selected_profile)
    target_yaw_abs = _profile_yaw_abs(target_profile)
    yaw_delta_value = deltas.get("yaw_deg")
    pitch_delta_value = deltas.get("pitch_deg")
    roll_delta_value = deltas.get("roll_deg")
    expression_delta_value = float(deltas.get("expression") or 0.0)
    smile_delta_value = float(deltas.get("smile") or 0.0)

    profile_reference_available = False
    if pose_mode == "PROFILE" and target_yaw_abs is not None:
        for _source_index, _source_profile in valid:
            candidate_yaw_abs = _profile_yaw_abs(_source_profile)
            candidate_delta = _angle_delta(_source_profile.get("yaw_deg"), target_profile.get("yaw_deg"))
            if (
                candidate_yaw_abs is not None
                and candidate_yaw_abs >= PROFILE_SOURCE_MIN_ABS_YAW_DEG
                and candidate_delta is not None
                and candidate_delta <= 22.0
            ):
                profile_reference_available = True
                break

    pose_mode_warning = None
    if pose_mode == "FRONTAL":
        # For a frontal scene, preserve the original face instead of invoking
        # 3-D reconstruction merely because a noisy relative angle crossed 8°.
        frontal_source_safe = (
            orientation_safe
            and source_yaw_abs is not None
            and source_yaw_abs <= 20.0
            and bool(close)
        )
        pose_transfer_required = False
        pose_transfer_reason = None
        if frontal_source_safe:
            match_class = "PIXEL_LOCK" if surgical else "CLOSE_GUIDED"
            face_lock = bool(surgical)
            face_mask = True
            pixel_restore = bool(surgical)
            feature_restore = bool(
                float(yaw_delta_value) <= 9.0
                and float(pitch_delta_value) <= 8.0
                and float(roll_delta_value) <= 6.0
                and expression_delta_value <= 0.20
                and smile_delta_value <= 0.16
                and gaze_pixel_ok
            )
            face_lock_skip_reason = (
                None if surgical else
                "Фронтальный режим: защитная маска сохраняет исходную геометрию; пиксельная подстановка не включена, чтобы избежать эффекта наклейки."
            )
            message = (
                f"Режим ФРОНТ: выбрано исходное фото №{selected_index + 1}. "
                "Приоритет — точное сходство и исходная ширина/высота овала; перенос позы отключён. "
                + ("Включена строгая фиксация лица." if surgical else "Включена защитная маска без принудительной подстановки пикселей.")
            )
        else:
            match_class = "BEST_AVAILABLE"
            face_lock = face_mask = pixel_restore = feature_restore = False
            face_lock_skip_reason = "Для фронтального шаблона не найден достаточно близкий и надёжно ориентированный фронтальный оригинал; сохранение формы лица задаётся промптом без жёсткой маски."
            pose_mode_warning = "Среди четырёх исходников нет достаточно близкого фронтального ракурса; сходство нужно проверить вручную."
            message = (
                f"Режим ФРОНТ: выбрано лучшее доступное исходное фото №{selected_index + 1}, "
                "но защитная маска не включена из-за различия ракурса/ориентации. Перенос позы не применяется; приоритет — исходная геометрия лица."
            )

    elif pose_mode == "HALF_TURN":
        # When a real half-turn source already matches the template, treat it
        # like the frontal identity-preserving path: keep the mask and do not
        # reconstruct a new face. Transfer only the residual pose difference.
        # Reuse the established CLOSE_GUIDED envelope from the previous
        # mask-first implementation. This deliberately accepts the closest
        # real half-turn source instead of switching to reconstruction too early.
        half_turn_source_safe = bool(close)
        if half_turn_source_safe:
            pose_transfer_required = False
            pose_transfer_reason = None
            match_class = "PIXEL_LOCK" if surgical else "CLOSE_GUIDED"
            face_lock = bool(surgical)
            face_mask = True
            pixel_restore = bool(surgical)
            feature_restore = bool(
                float(yaw_delta_value) <= 9.0
                and float(pitch_delta_value) <= 8.0
                and float(roll_delta_value) <= 6.0
                and expression_delta_value <= 0.20
                and smile_delta_value <= 0.16
                and gaze_pixel_ok
            )
            face_lock_skip_reason = (
                None if surgical else
                "Режим ПОЛУОБОРОТ: найден реальный исходник близкого ракурса; сохраняем его лицо маской, без дополнительной реконструкции."
            )
            message = (
                f"Режим ПОЛУОБОРОТ: выбран близкий реальный ракурс — фото №{selected_index + 1}. "
                "Сходство защищено маской; дополнительный перенос позы не нужен."
            )
        else:
            face_mask = False
            face_lock = pixel_restore = feature_restore = False
            if _requires_pose_transfer(deltas):
                pose_transfer_required = True
                pose_transfer_reason = (
                    "Для полуоборота выбранный оригинал не совпадает с ракурсом шаблона; защитная маска отключена, "
                    "чтобы не зафиксировать неверную проекцию. Выполняется умеренный перенос всей головы; "
                    "геометрию и индивидуальные пропорции лица нельзя растягивать или округлять."
                )
                pose_mode_warning = "В исходниках нет достаточно близкого полуоборотного кадра; при переносе ракурса возможно некоторое снижение точности сходства."
            else:
                pose_transfer_required = False
                pose_transfer_reason = None
                pose_mode_warning = "Ракурс полуоборота измерен недостаточно уверенно; генерация продолжится без жёсткой маски."
            # Keep the existing source-distance class; only mask/transfer routing changes.
            face_lock_skip_reason = pose_transfer_reason or pose_mode_warning
            message = (
                f"Режим ПОЛУОБОРОТ: выбрано лучшее исходное фото №{selected_index + 1}. "
                + ("Включён осторожный перенос позы из шаблона." if pose_transfer_required else "Перенос позы не включён из-за неопределённости измерения.")
            )

    elif pose_mode == "PROFILE":
        profile_source_safe = (
            orientation_safe
            and source_yaw_abs is not None
            and source_yaw_abs >= PROFILE_SOURCE_MIN_ABS_YAW_DEG
            and yaw_delta_value is not None and float(yaw_delta_value) <= 15.0
            and pitch_delta_value is not None and float(pitch_delta_value) <= 12.0
            and roll_delta_value is not None and float(roll_delta_value) <= 10.0
            and expression_delta_value <= 0.35
            and smile_delta_value <= 0.20
        )
        if profile_source_safe:
            pose_transfer_required = False
            pose_transfer_reason = None
            match_class = "PIXEL_LOCK" if surgical else "CLOSE_GUIDED"
            face_lock = bool(surgical)
            face_mask = True
            pixel_restore = bool(surgical)
            feature_restore = bool(
                float(yaw_delta_value) <= 9.0
                and float(pitch_delta_value) <= 8.0
                and float(roll_delta_value) <= 6.0
                and expression_delta_value <= 0.20
                and smile_delta_value <= 0.16
                and gaze_pixel_ok
            )
            face_lock_skip_reason = (
                None if surgical else
                "Режим ПРОФИЛЬ: найден реальный боковой исходник близкого ракурса; сохраняем видимые особенности без реконструкции."
            )
            message = f"Режим ПРОФИЛЬ: найден подходящий боковой оригинал №{selected_index + 1}; сходство защищено маской."
        else:
            pose_transfer_required = True
            face_lock = face_mask = pixel_restore = feature_restore = False
            match_class = "BEST_AVAILABLE"
            if profile_reference_available:
                pose_mode_warning = "Есть боковой референс, но выбранный ракурс или выражение не совпали достаточно точно; точность профиля требует проверки."
            else:
                pose_mode_warning = "В четырёх исходниках нет подходящего бокового снимка. Профиль будет сгенерирован с предупреждением; точное сходство невидимой стороны лица не гарантируется."
            pose_transfer_reason = (
                "Профильный ракурс отличается от выбранного оригинала; маска отключена, чтобы не зафиксировать неверную проекцию. "
                "Необходимо опираться только на подтверждённые исходниками черты."
            )
            face_lock_skip_reason = pose_transfer_reason
            message = (
                f"Режим ПРОФИЛЬ: выбрано лучшее доступное исходное фото №{selected_index + 1}. "
                "Маска отключена для построения ракурса. " + pose_mode_warning
            )

    else:
        pose_mode_warning = "Не удалось надёжно определить абсолютный ракурс шаблона; применён консервативный режим по относительным углам."

    if target_is_smiling and smile_reference_available and smile_priority_applied:
        message += " Выбран реальный исходник с улыбкой, так как выражение шаблона также улыбчивое."
    elif smile_selection_warning:
        message += " " + smile_selection_warning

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
        "smile_reference_available": smile_reference_available,
        "smile_priority_applied": smile_priority_applied,
        "target_smiling": target_is_smiling,
        "target_smile_detected_by_mesh": target_smile_detected,
        "template_requires_smile": TEMPLATE_REQUIRES_SMILE,
        "selected_source_smiling": selected_source_smiling,
        "smile_selection_warning": smile_selection_warning,
        "source_candidate_summary": candidate_selection_summary,
        "match_class": match_class,
        "face_lock": face_lock,
        "face_mask": bool(face_mask),
        "pixel_restore": bool(pixel_restore),
        "feature_restore": bool(feature_restore),
        "face_lock_skip_reason": face_lock_skip_reason,
        "pose_transfer_required": bool(pose_transfer_required),
        "pose_transfer_reason": pose_transfer_reason,
        "pose_mode": pose_mode,
        "pose_mode_warning": pose_mode_warning,
        "profile_reference_available": bool(profile_reference_available),
        "score": round(float(cost), 3),
        "message": message,
    }
