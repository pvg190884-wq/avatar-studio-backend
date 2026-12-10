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

ALIGNMENT_LANDMARK_IDS = (
    10, 33, 133, 159, 145, 263, 362, 386, 374,
    1, 152, 61, 291, 13, 14, 234, 454,
)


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
    # OpenCV is required for reliable 3D yaw/pitch estimation. Do not silently
    # continue with roll-only matching: that could select the wrong source face.
    try:
        import cv2  # noqa: F401
    except Exception as exc:
        raise PoseMatchingError(
            f"OpenCV недоступен ({type(exc).__name__}: {exc}). Проверьте backend/requirements.txt: "
            "opencv-contrib-python==4.10.0.84. OpenAI не вызывался."
        ) from exc

    try:
        import mediapipe as mp
    except Exception as exc:  # deployment dependency guard
        raise PoseMatchingError(
            f"MediaPipe не импортируется ({type(exc).__name__}: {exc}). Требуются Python 3.12 и "
            "mediapipe==0.10.21. OpenAI не вызывался."
        ) from exc

    # This implementation intentionally uses the legacy FaceMesh Solutions API.
    # MediaPipe 0.10.30+ removed mp.solutions from PyPI wheels, so detect that
    # explicitly instead of returning an opaque ImportError/AttributeError.
    face_mesh_api = getattr(getattr(mp, "solutions", None), "face_mesh", None)
    if face_mesh_api is None:
        version = getattr(mp, "__version__", "unknown")
        raise PoseMatchingError(
            f"Установлен MediaPipe {version}, в котором отсутствует mp.solutions.face_mesh. "
            "Для текущего кода нужна версия mediapipe==0.10.21 и Python 3.12. "
            "Обновите backend/requirements.txt и пересоберите Railway без кэша. OpenAI не вызывался."
        )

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
        rgb = np.asarray(image, dtype=np.uint8)
        max_edge = 1600
        scale = min(1.0, max_edge / max(image.width, image.height))
        if scale < 1.0:
            detect_width = max(1, int(round(image.width * scale)))
            detect_height = max(1, int(round(image.height * scale)))
            # PIL resizing avoids importing OpenCV before the runtime dependency
            # check, so a missing cv2 package produces a precise diagnostic.
            detect_image = image.resize((detect_width, detect_height), Image.Resampling.LANCZOS)
            try:
                detect_rgb = np.asarray(detect_image, dtype=np.uint8)
            finally:
                detect_image.close()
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


def analyse_face_poses(image_list: list[dict[str, Any]]) -> list[dict[str, Any] | None]:
    """Analyse up to 12 references/scenes in one reusable CPU Face Mesh graph."""
    if not image_list:
        return []
    prepared = []
    try:
        for item in image_list:
            image, _rgb, detect_rgb = _prepare_detection_image(item["data"])
            prepared.append((image, detect_rgb))
        results: list[dict[str, Any] | None] = []
        with _get_face_mesh() as face_mesh:
            for image, detect_rgb in prepared:
                results.append(_profile_with_mesh(image, detect_rgb, face_mesh))
        return results
    except PoseMatchingError:
        raise
    except ImportError as exc:
        raise PoseMatchingError(
            f"Не удалось импортировать библиотеку анализа ракурсов ({type(exc).__name__}: {exc}). "
            "Проверьте Python 3.12, mediapipe==0.10.21 и opencv-contrib-python==4.10.0.84. "
            "OpenAI не вызывался."
        ) from exc
    except Exception as exc:
        raise PoseMatchingError(f"Не удалось измерить группу ракурсов: {type(exc).__name__}: {exc}.") from exc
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

    surgical = (
        deltas["yaw_deg"] is not None
        and deltas["pitch_deg"] is not None
        and deltas["roll_deg"] is not None
        and float(deltas["yaw_deg"]) <= 6.0
        and float(deltas["pitch_deg"]) <= 7.0
        and float(deltas["roll_deg"]) <= 5.0
        and float(deltas["expression"] or 0.0) <= 0.12
        and (deltas["gaze_y"] is None or float(deltas["gaze_y"]) <= 0.18)
    )
    close = (
        deltas["yaw_deg"] is not None
        and deltas["pitch_deg"] is not None
        and deltas["roll_deg"] is not None
        and float(deltas["yaw_deg"]) <= 16.0
        and float(deltas["pitch_deg"]) <= 13.0
        and float(deltas["roll_deg"]) <= 10.0
        and float(deltas["expression"] or 0.0) <= 0.30
        and (deltas["gaze_y"] is None or float(deltas["gaze_y"]) <= 0.40)
    )
    if surgical:
        match_class = "PIXEL_LOCK"
        face_lock = True
        message = f"Автоподбор: фото №{selected_index + 1}; ракурс и выражение близки к шаблону. Включена маска FaceLock с проверкой совмещения."
    elif close:
        match_class = "CLOSE_GUIDED"
        face_lock = False
        message = f"Автоподбор: фото №{selected_index + 1}; ракурс близкий, но отличается. Лицо будет адаптировано генерацией без жёсткой подстановки пикселей. Проверьте сходство."
    else:
        match_class = "BEST_AVAILABLE"
        face_lock = False
        message = f"Автоподбор: выбрано лучшее доступное фото №{selected_index + 1}, но ракурс заметно отличается от шаблона. Генерация продолжится; хирургическое сохранение лица не гарантируется."

    return {
        "source_index": selected_index,
        "source_pose": selected_profile,
        "target_pose": target_profile,
        "deltas": deltas,
        "match_class": match_class,
        "face_lock": face_lock,
        "score": round(float(cost), 3),
        "message": message,
    }
