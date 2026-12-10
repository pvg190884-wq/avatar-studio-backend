"""Face/head protection for Create Studio template edits.

The first input image is the authoritative original portrait. For green-screen
photos we build a head-shaped alpha matte using the detected face box plus a
chroma key; for ordinary backgrounds we protect a conservative face oval.
The resulting PNG mask is sent to the Images API (opaque = protected,
transparent = editable). After generation, the same source region is composited
back over the output so facial geometry/details are not left to prompt-following
alone.

The matte is deliberately prepared before queue reservation/provider calls. If
face detection or mask construction fails, the job is rejected before spending.
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps


class FaceLockError(ValueError):
    """The primary source cannot safely be prepared for a face-locked edit."""


@dataclass(frozen=True)
class FaceLockAssets:
    mask_png: bytes
    face_bbox: tuple[int, int, int, int]
    green_screen: bool
    source_width: int
    source_height: int


def _open_rgb(image_bytes: bytes) -> Image.Image:
    try:
        image = Image.open(io.BytesIO(image_bytes))
        image = ImageOps.exif_transpose(image).convert("RGB")
        image.load()
    except Exception as exc:
        raise FaceLockError("Не удалось прочитать главное фото для защиты лица.") from exc
    if image.width < 256 or image.height < 256:
        raise FaceLockError("Главное фото слишком маленькое для надёжного определения лица (минимум 256×256 px).")
    return image


def _detect_primary_face(rgb: np.ndarray, face_bbox_hint: Iterable[int] | None = None) -> tuple[int, int, int, int]:
    if face_bbox_hint is not None:
        try:
            x, y, fw, fh = [int(round(float(value))) for value in face_bbox_hint]
            height, width = rgb.shape[:2]
            if fw >= 48 and fh >= 48 and x >= 0 and y >= 0 and x + fw <= width and y + fh <= height:
                return (x, y, fw, fh)
        except Exception:
            pass
    try:
        import cv2
    except Exception as exc:  # pragma: no cover - deployment dependency guard
        raise FaceLockError(
            "Для защиты лица на Backend не установлен opencv-contrib-python. "
            "Добавьте эту зависимость и повторите подготовку; платная генерация не запускалась."
        ) from exc

    height, width = rgb.shape[:2]
    max_edge = 1800
    scale = min(1.0, max_edge / max(width, height))
    detect_width = max(1, int(round(width * scale)))
    detect_height = max(1, int(round(height * scale)))
    if scale < 1.0:
        resized = cv2.resize(rgb, (detect_width, detect_height), interpolation=cv2.INTER_AREA)
    else:
        resized = rgb

    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
    gray = cv2.equalizeHist(gray)
    minimum = max(40, int(min(detect_width, detect_height) * 0.045))

    cascade_dir = cv2.data.haarcascades
    cascade_names = (
        "haarcascade_frontalface_default.xml",
        "haarcascade_frontalface_alt2.xml",
    )
    found: list[tuple[int, int, int, int]] = []
    for cascade_name in cascade_names:
        detector = cv2.CascadeClassifier(cascade_dir + cascade_name)
        if detector.empty():
            continue
        faces = detector.detectMultiScale(
            gray,
            scaleFactor=1.08,
            minNeighbors=5,
            minSize=(minimum, minimum),
            flags=cv2.CASCADE_SCALE_IMAGE,
        )
        for face in faces:
            x, y, fw, fh = [int(round(value / scale)) for value in face]
            aspect = fw / max(fh, 1)
            center_x = x + fw / 2
            if (
                fw < 48
                or fh < 48
                or not 0.68 <= aspect <= 1.38
                or center_x < width * 0.08
                or center_x > width * 0.92
                or y > height * 0.76
                or fw * fh < width * height * 0.0015
            ):
                continue
            found.append((x, y, fw, fh))
        if found:
            break

    if not found:
        raise FaceLockError(
            "Не удалось уверенно определить лицо на главном фото. Выберите более чёткий фронтальный портрет "
            "или установите главное фото крупнее; платная генерация не запускалась."
        )

    image_center_x = width / 2
    found.sort(
        key=lambda item: (
            item[2] * item[3]
            * (1.0 - 0.22 * abs((item[0] + item[2] / 2) - image_center_x) / max(image_center_x, 1.0))
        ),
        reverse=True,
    )
    return found[0]


def _is_green_screen(rgb: np.ndarray) -> bool:
    height, width = rgb.shape[:2]
    band = max(4, int(min(width, height) * 0.055))
    border = np.zeros((height, width), dtype=bool)
    border[:band, :] = True
    border[-band:, :] = True
    border[:, :band] = True
    border[:, -band:] = True

    pixels = rgb.astype(np.int16)
    red = pixels[:, :, 0]
    green = pixels[:, :, 1]
    blue = pixels[:, :, 2]
    dominant_green = (
        (green > red * 1.18)
        & (green > blue * 1.14)
        & (green > 55)
        & ((green - np.maximum(red, blue)) > 16)
    )
    border_pixels = int(border.sum())
    return bool(border_pixels and dominant_green[border].mean() >= 0.28)


def _draw_head_shape(width: int, height: int, face_bbox: Iterable[int]) -> np.ndarray:
    """A tapered silhouette from crown to jaw; green pixels are keyed separately."""
    x, y, fw, fh = [int(v) for v in face_bbox]
    cx = x + fw / 2
    points = [
        (cx, y - 0.34 * fh),
        (cx + 0.40 * fw, y - 0.30 * fh),
        (cx + 0.74 * fw, y - 0.12 * fh),
        (cx + 0.98 * fw, y + 0.18 * fh),
        (cx + 1.02 * fw, y + 0.42 * fh),
        (cx + 0.96 * fw, y + 0.58 * fh),
        (cx + 0.82 * fw, y + 0.72 * fh),
        (cx + 0.60 * fw, y + 0.82 * fh),
        (cx + 0.35 * fw, y + 0.87 * fh),
        (cx, y + 0.89 * fh),
        (cx - 0.35 * fw, y + 0.87 * fh),
        (cx - 0.60 * fw, y + 0.82 * fh),
        (cx - 0.82 * fw, y + 0.72 * fh),
        (cx - 0.96 * fw, y + 0.58 * fh),
        (cx - 1.02 * fw, y + 0.42 * fh),
        (cx - 0.98 * fw, y + 0.18 * fh),
        (cx - 0.74 * fw, y - 0.12 * fh),
        (cx - 0.40 * fw, y - 0.30 * fh),
    ]
    scale = 4
    shape = Image.new("L", (width * scale, height * scale), 0)
    draw = ImageDraw.Draw(shape)
    draw.polygon(
        [(int(round(px * scale)), int(round(py * scale))) for px, py in points],
        fill=255,
    )
    return np.asarray(shape.resize((width, height), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0


def _draw_face_core(width: int, height: int, face_bbox: Iterable[int]) -> np.ndarray:
    """Opaque inner face zone; excludes most hair/background around the detector box."""
    x, y, fw, fh = [int(v) for v in face_bbox]
    scale = 4
    shape = Image.new("L", (width * scale, height * scale), 0)
    ImageDraw.Draw(shape).ellipse(
        (
            int(round((x + 0.12 * fw) * scale)),
            int(round((y + 0.08 * fh) * scale)),
            int(round((x + 0.88 * fw) * scale)),
            int(round((y + 0.92 * fh) * scale)),
        ),
        fill=255,
    )
    return np.asarray(shape.resize((width, height), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0


def _draw_face_oval(width: int, height: int, face_bbox: Iterable[int]) -> np.ndarray:
    """Conservative fallback when the source has no chroma-key background."""
    x, y, fw, fh = [int(v) for v in face_bbox]
    scale = 4
    shape = Image.new("L", (width * scale, height * scale), 0)
    ImageDraw.Draw(shape).ellipse(
        (
            int(round((x + 0.025 * fw) * scale)),
            int(round((y + 0.015 * fh) * scale)),
            int(round((x + 0.975 * fw) * scale)),
            int(round((y + 0.985 * fh) * scale)),
        ),
        fill=255,
    )
    return np.asarray(shape.resize((width, height), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0


def _green_key_alpha(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pixels = rgb.astype(np.float32)
    red = pixels[:, :, 0]
    green = pixels[:, :, 1]
    blue = pixels[:, :, 2]
    green_excess = green - np.maximum(red, blue)
    # The source background is strongly green. A tighter key keeps the hair
    # edge from retaining the bright-green spill while skin (R > G) stays opaque.
    key_alpha = 1.0 - np.clip((green_excess - 2.0) / (24.0 - 2.0), 0.0, 1.0)
    return np.clip(key_alpha, 0.0, 1.0), green_excess


def _protected_alpha(
    rgb: np.ndarray,
    face_bbox: Iterable[int],
    green_screen: bool,
) -> np.ndarray:
    """Return 8-bit alpha for protected face/head pixels (255=preserve)."""
    height, width = rgb.shape[:2]
    if green_screen:
        alpha = _draw_head_shape(width, height, face_bbox)
        key_alpha, _ = _green_key_alpha(rgb)
        alpha *= key_alpha
        # Keep a solid, unmodified core around all facial features. The larger
        # surrounding head silhouette is chroma-keyed for clean hair edges.
        alpha = np.maximum(alpha, _draw_face_core(width, height, face_bbox))
        blur_radius = max(1.5, min(width, height) * 0.00125)
    else:
        alpha = _draw_face_oval(width, height, face_bbox)
        blur_radius = max(2.0, min(width, height) * 0.0025)

    # Antialias and softly feather only the silhouette edge. The central face
    # remains fully opaque so both eyebrows, eyes, nose, lips and skin detail
    # are copied from the original without blending.
    matte = Image.fromarray(np.uint8(np.clip(alpha * 255.0, 0, 255)), mode="L")
    matte = matte.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    return np.asarray(matte, dtype=np.uint8)


def _remove_green_spill(rgb: np.ndarray, face_bbox: Iterable[int]) -> np.ndarray:
    """Remove green-screen reflection from hair edges without touching the face box."""
    pixels = rgb.astype(np.float32)
    red = pixels[:, :, 0]
    green = pixels[:, :, 1]
    blue = pixels[:, :, 2]
    non_green_max = np.maximum(red, blue)
    green_excess = green - non_green_max
    spill_pixels = green_excess > 3.0

    # The complete detector face rectangle is treated as immutable. Any
    # despill adjustment happens only in hair/background edge pixels outside
    # this rectangle, so brows, eyes, nose, lips, skin and forehead marks are
    # copied byte-for-byte from the source image.
    x, y, fw, fh = [int(v) for v in face_bbox]
    height, width = rgb.shape[:2]
    x0 = max(0, int(x - fw * 0.04))
    x1 = min(width, int(x + fw * 1.04))
    y0 = max(0, int(y - fh * 0.04))
    y1 = min(height, int(y + fh * 1.04))
    spill_pixels[y0:y1, x0:x1] = False

    # Green-screen spill only: cap G slightly above the stronger non-green
    # channel. The protected face rectangle is never color-corrected.
    pixels[:, :, 1][spill_pixels] = np.minimum(
        green[spill_pixels],
        non_green_max[spill_pixels] + 1.0,
    )
    return np.uint8(np.clip(pixels, 0, 255))


def _encode_mask(alpha: np.ndarray) -> bytes:
    height, width = alpha.shape
    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    rgba[:, :, 0:3] = 255
    # OpenAI mask convention: opaque pixels are protected; transparent pixels
    # are editable. This mask applies to the first image[] source.
    rgba[:, :, 3] = alpha
    output = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(output, format="PNG", optimize=True)
    data = output.getvalue()
    if len(data) >= 4 * 1024 * 1024:
        raise FaceLockError("Маска защиты лица превышает 4 МБ. Уменьшите разрешение главного фото без изменения пропорций.")
    return data


def build_face_lock_assets(
    image_bytes: bytes,
    face_bbox_hint: Iterable[int] | None = None,
) -> FaceLockAssets:
    """Build the edit mask before any paid call, using pose-landmarker bounds when supplied."""
    image = _open_rgb(image_bytes)
    rgb = np.asarray(image, dtype=np.uint8)
    face_bbox = _detect_primary_face(rgb, face_bbox_hint=face_bbox_hint)
    green_screen = _is_green_screen(rgb)
    alpha = _protected_alpha(rgb, face_bbox, green_screen)
    protected_pixels = int((alpha >= 240).sum())
    if int(alpha.max()) < 240 or protected_pixels < 2_500:
        raise FaceLockError("Не удалось построить надёжную область защиты лица. Платная генерация не запускалась.")
    # The mask must contain a solid core over the facial features, not only
    # soft translucent edges.
    x, y, fw, fh = face_bbox
    cx, cy = int(x + fw / 2), int(y + fh * 0.52)
    core = alpha[max(0, cy - int(fh * 0.22)):min(image.height, cy + int(fh * 0.22)),
                 max(0, cx - int(fw * 0.28)):min(image.width, cx + int(fw * 0.28))]
    if core.size == 0 or float((core >= 240).mean()) < 0.70:
        raise FaceLockError("Маска не закрывает центральную область лица. Выберите другое главное фото; платная генерация не запускалась.")
    return FaceLockAssets(
        mask_png=_encode_mask(alpha),
        face_bbox=face_bbox,
        green_screen=green_screen,
        source_width=image.width,
        source_height=image.height,
    )


def restore_original_face(
    source_image_bytes: bytes,
    generated_image_bytes: bytes,
    face_bbox: Iterable[int],
    green_screen: bool,
) -> bytes:
    """Composite original protected face/head pixels over the provider output."""
    source = _open_rgb(source_image_bytes)
    try:
        generated = Image.open(io.BytesIO(generated_image_bytes))
        generated = ImageOps.exif_transpose(generated).convert("RGB")
        generated.load()
    except Exception as exc:
        raise FaceLockError("Не удалось открыть готовое изображение для восстановления оригинального лица.") from exc

    source_rgb = np.asarray(source, dtype=np.uint8)
    corrected_rgb = _remove_green_spill(source_rgb, face_bbox) if green_screen else source_rgb
    source_for_composite = Image.fromarray(corrected_rgb, mode="RGB")
    alpha_source = Image.fromarray(
        _protected_alpha(source_rgb, face_bbox, bool(green_screen)),
        mode="L",
    )

    x, y, fw, fh = [int(v) for v in face_bbox]
    face_center_y = min(0.9, max(0.1, (y + fh * 0.42) / max(source.height, 1)))
    target_size = generated.size
    source_fit = ImageOps.fit(
        source_for_composite,
        target_size,
        method=Image.Resampling.LANCZOS,
        centering=(0.5, face_center_y),
    )
    alpha_fit = ImageOps.fit(
        alpha_source,
        target_size,
        method=Image.Resampling.LANCZOS,
        centering=(0.5, face_center_y),
    )

    # Fail closed if aspect-ratio cropping removes a material part of the face
    # region. This happens after generation, so finalization remains resumable;
    # it never causes a second paid provider call.
    alpha_array = np.asarray(alpha_fit, dtype=np.uint8)
    before_alpha = float(np.asarray(alpha_source, dtype=np.float32).sum())
    scale = max(target_size[0] / source.width, target_size[1] / source.height)
    expected_alpha = before_alpha * (scale ** 2)
    retained_ratio = float(alpha_array.astype(np.float32).sum()) / max(expected_alpha, 1.0)
    if retained_ratio < 0.94 or int((alpha_array >= 230).sum()) < 2_500:
        raise FaceLockError(
            "Выбранные пропорции кадра обрезают защищённую область лица. Выберите «Оригинальные пропорции» "
            "или близкий вертикальный формат; повторная генерация не выполняется."
        )

    output = Image.composite(source_fit, generated, alpha_fit)
    buffer = io.BytesIO()
    output.save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()



def restore_original_face_aligned(
    source_image_bytes: bytes,
    generated_image_bytes: bytes,
    face_bbox: Iterable[int],
    green_screen: bool,
    source_pose: dict,
) -> tuple[bytes, dict]:
    """Align and composite the original protected head only when geometry matches.

    This is deliberately strict. If the generated face cannot be reliably
    aligned to the selected source, the provider result is returned untouched
    and the caller records a review warning; no paid retry is triggered.
    """
    try:
        import cv2
        from routers.create_studio_pose_matching import analyse_face_pose, PoseMatchingError
    except Exception as exc:
        return generated_image_bytes, {
            "applied": False,
            "reason": f"Модуль совмещения лица недоступен: {type(exc).__name__}.",
        }

    source = _open_rgb(source_image_bytes)
    try:
        generated = Image.open(io.BytesIO(generated_image_bytes))
        generated = ImageOps.exif_transpose(generated).convert("RGB")
        generated.load()
    except Exception as exc:
        source.close()
        return generated_image_bytes, {
            "applied": False,
            "reason": f"Не удалось прочитать результат для совмещения: {type(exc).__name__}.",
        }

    try:
        generated_profile = analyse_face_pose(generated_image_bytes)
        if not generated_profile:
            return generated_image_bytes, {"applied": False, "reason": "На результате не найдено лицо для безопасного совмещения."}

        original_pose = source_pose or {}
        original_yaw = float(original_pose.get("yaw_deg", 0.0))
        original_pitch = float(original_pose.get("pitch_deg", 0.0))
        original_roll = float(original_pose.get("roll_deg", 0.0))
        output_yaw = float(generated_profile.get("yaw_deg", 0.0))
        output_pitch = float(generated_profile.get("pitch_deg", 0.0))
        output_roll = float(generated_profile.get("roll_deg", 0.0))
        yaw_delta = abs(original_yaw - output_yaw)
        pitch_delta = abs(original_pitch - output_pitch)
        roll_delta = abs(original_roll - output_roll)
        if yaw_delta > 7.0 or pitch_delta > 8.0 or roll_delta > 6.0:
            return generated_image_bytes, {
                "applied": False,
                "reason": "Генерация изменила ракурс головы сильнее допустимого; оригинал не накладывался, чтобы не получить эффект наклейки.",
                "pose_delta": {"yaw_deg": round(yaw_delta, 2), "pitch_deg": round(pitch_delta, 2), "roll_deg": round(roll_delta, 2)},
            }

        source_points_map = original_pose.get("keypoints") or {}
        target_points_map = generated_profile.get("keypoints") or {}
        shared_ids = [
            key for key in ("10", "33", "133", "159", "145", "263", "362", "386", "374", "1", "152", "61", "291", "13", "14", "234", "454")
            if key in source_points_map and key in target_points_map
        ]
        if len(shared_ids) < 8:
            return generated_image_bytes, {"applied": False, "reason": "Недостаточно ключевых точек для надёжного выравнивания лица."}

        source_points = np.asarray(
            [[float(source_points_map[key][0]) * source.width, float(source_points_map[key][1]) * source.height] for key in shared_ids],
            dtype=np.float32,
        )
        target_points = np.asarray(
            [[float(target_points_map[key][0]) * generated.width, float(target_points_map[key][1]) * generated.height] for key in shared_ids],
            dtype=np.float32,
        )
        matrix, inliers = cv2.estimateAffinePartial2D(
            source_points,
            target_points,
            method=cv2.RANSAC,
            ransacReprojThreshold=4.0,
            maxIters=2000,
            confidence=0.995,
            refineIters=10,
        )
        if matrix is None or inliers is None or int(inliers.sum()) < max(7, len(shared_ids) // 2):
            return generated_image_bytes, {"applied": False, "reason": "Ключевые точки не дали устойчивого совмещения лица."}

        projected = cv2.transform(source_points.reshape(1, -1, 2), matrix).reshape(-1, 2)
        residuals = np.linalg.norm(projected - target_points, axis=1)
        median_residual = float(np.median(residuals))
        source_face_width = max(float(source_pose.get("face_width_px", 1)), 1.0)
        relative_residual = median_residual / source_face_width
        scale_x = math.hypot(float(matrix[0, 0]), float(matrix[1, 0]))
        scale_y = math.hypot(float(matrix[0, 1]), float(matrix[1, 1]))
        scale = (scale_x + scale_y) / 2.0
        anisotropy = abs(scale_x - scale_y) / max(scale, 1e-6)
        expected_scale = max(float(generated_profile.get("face_width_px", 1)), 1.0) / source_face_width
        scale_ratio_error = abs(scale - expected_scale) / max(expected_scale, 1e-6)
        rotation = abs(math.degrees(math.atan2(float(matrix[1, 0]), float(matrix[0, 0]))))
        if (
            anisotropy > 0.002
            or scale_ratio_error > 0.12
            or rotation > 10.0
            or relative_residual > 0.025
        ):
            return generated_image_bytes, {
                "applied": False,
                "reason": "Для исходного лица потребовалось слишком сильное преобразование; безопасная подстановка отменена.",
                "alignment": {
                    "scale": round(scale, 4),
                    "expected_scale_from_face_width": round(expected_scale, 4),
                    "scale_ratio_error": round(scale_ratio_error, 5),
                    "anisotropy": round(anisotropy, 6),
                    "rotation_deg": round(rotation, 2),
                    "relative_residual": round(relative_residual, 5),
                    "transform_model": "single_similarity_uniform_scale",
                },
            }

        source_rgb = np.asarray(source, dtype=np.uint8)
        corrected_rgb = _remove_green_spill(source_rgb, face_bbox) if green_screen else source_rgb
        source_rgba = np.dstack((corrected_rgb, _protected_alpha(source_rgb, face_bbox, bool(green_screen))))
        warped = cv2.warpAffine(
            source_rgba,
            matrix,
            (generated.width, generated.height),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        )
        warped_rgb = Image.fromarray(warped[:, :, :3], mode="RGB")
        warped_alpha = Image.fromarray(warped[:, :, 3], mode="L")
        output = Image.composite(warped_rgb, generated, warped_alpha)
        buffer = io.BytesIO()
        output.save(buffer, format="PNG", optimize=True)
        return buffer.getvalue(), {
            "applied": True,
            "method": "mediapipe_landmarks_affine_partial_ransac",
            "alignment": {
                "inliers": int(inliers.sum()),
                "landmarks": len(shared_ids),
                "median_residual_px": round(median_residual, 3),
                "relative_residual": round(relative_residual, 5),
                "scale": round(scale, 4),
                "expected_scale_from_face_width": round(expected_scale, 4),
                "scale_ratio_error": round(scale_ratio_error, 5),
                "anisotropy": round(anisotropy, 6),
                "transform_model": "single_similarity_uniform_scale",
                "rotation_deg": round(rotation, 2),
            },
        }
    except Exception as exc:
        return generated_image_bytes, {
            "applied": False,
            "reason": f"Совмещение лица пропущено из-за ошибки обработки: {type(exc).__name__}.",
        }
    finally:
        try:
            source.close()
        except Exception:
            pass
        try:
            generated.close()
        except Exception:
            pass



# Local feature groups used only to build a non-destructive diagnostic
# candidate. The delivered image is never replaced by this candidate.
_REGIONAL_FEATURE_GROUPS = {
    "left_eye_brow": {
        "ids": (70, 63, 105, 66, 107, 55, 65, 52, 53, 46, 33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246),
        "expand": 1.22,
        "category": "eye",
    },
    "right_eye_brow": {
        "ids": (300, 293, 334, 296, 336, 285, 295, 282, 283, 276, 263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466),
        "expand": 1.22,
        "category": "eye",
    },
    "nose": {
        "ids": (168, 6, 197, 195, 5, 4, 2, 1, 98, 97, 99, 129, 358, 327, 326, 94, 19),
        "expand": 1.28,
        "category": "nose",
    },
    "mouth": {
        "ids": (61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95, 78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 409, 270, 269, 267, 0, 37, 39, 40, 185),
        "expand": 1.22,
        "category": "mouth",
    },
}


def build_regional_feature_restore_candidate(
    source_image_bytes: bytes,
    generated_image_bytes: bytes,
    source_pose: dict,
    max_expression_delta: float = 0.22,
) -> tuple[bytes | None, dict]:
    """Build a diagnostic-only candidate using ONE shared similarity transform.

    All restored feature regions (both eyes/brows, nose and mouth) use the same
    translation, rotation and uniform scale. Independent per-region transforms
    are intentionally forbidden: they can move features relative to one another
    and make the face look stretched, narrowed or assembled from separate parts.
    A region is copied only when its landmarks agree with the shared transform.
    The candidate is never promoted to the delivered image automatically.
    """
    try:
        import cv2
        from routers.create_studio_pose_matching import analyse_face_pose
    except Exception as exc:
        return None, {
            "candidate_ready": False,
            "method": "regional_feature_candidate_skipped",
            "reason": f"Модуль регионального совмещения недоступен: {type(exc).__name__}.",
        }

    source = None
    generated = None
    try:
        source = _open_rgb(source_image_bytes)
        generated = Image.open(io.BytesIO(generated_image_bytes))
        generated = ImageOps.exif_transpose(generated).convert("RGB")
        generated.load()
        dst_pose = analyse_face_pose(generated_image_bytes)
        if not dst_pose:
            return None, {
                "candidate_ready": False,
                "method": "regional_feature_candidate_skipped",
                "reason": "На результате не удалось обнаружить лицо.",
            }

        src = source_pose or {}
        dst = dst_pose

        def angle_delta(a, b):
            delta = abs(float(a) - float(b)) % 360.0
            return min(delta, 360.0 - delta)

        pose_deltas = {}
        for field in ("yaw_deg", "pitch_deg", "roll_deg"):
            a, b = src.get(field), dst.get(field)
            if a is None or b is None:
                return None, {
                    "candidate_ready": False,
                    "method": "regional_feature_candidate_skipped",
                    "reason": f"Нельзя безопасно оценить разницу {field}.",
                }
            pose_deltas[field] = round(angle_delta(a, b), 3)

        expression_a = src.get("expression_index")
        expression_b = dst.get("expression_index")
        expression_delta = (
            abs(float(expression_a) - float(expression_b))
            if expression_a is not None and expression_b is not None else None
        )
        if (
            pose_deltas["yaw_deg"] > 8.5
            or pose_deltas["pitch_deg"] > 8.5
            or pose_deltas["roll_deg"] > 7.5
            or expression_delta is None
            or expression_delta > float(max_expression_delta)
        ):
            return None, {
                "candidate_ready": False,
                "method": "regional_feature_candidate_skipped",
                "reason": "Поза или выражение отличаются сильнее безопасного диапазона; геометрическое восстановление не выполнялось.",
                "pose_delta": pose_deltas,
                "expression_delta": round(expression_delta, 4) if expression_delta is not None else None,
            }

        src_map = src.get("keypoints") or {}
        dst_map = dst.get("keypoints") or {}
        src_h, src_w = source.height, source.width
        dst_h, dst_w = generated.height, generated.width
        source_face_width = max(float(src.get("face_width_px", 1)), 1.0)
        target_face_width = max(float(dst.get("face_width_px", 1)), 1.0)
        expected_scale = target_face_width / source_face_width

        # One global anchor set determines the only permitted transform. It
        # spans the forehead, eye corners, nose bridge/tip, cheeks and chin;
        # mouth landmarks are excluded so expression changes cannot pull the
        # entire face out of shape.
        anchor_ids = (
            "10", "33", "133", "263", "362", "1", "152", "234", "454",
            "168", "6", "197", "195", "5", "4", "2",
        )
        shared_anchor_ids = [key for key in anchor_ids if key in src_map and key in dst_map]
        if len(shared_anchor_ids) < 9:
            return None, {
                "candidate_ready": False,
                "method": "regional_feature_candidate_skipped",
                "reason": "Недостаточно общих стабильных ориентиров для единого совмещения лица.",
                "anchor_landmarks": len(shared_anchor_ids),
                "pose_delta": pose_deltas,
                "expression_delta": round(expression_delta, 4),
            }

        source_anchors = np.asarray(
            [[float(src_map[key][0]) * src_w, float(src_map[key][1]) * src_h] for key in shared_anchor_ids],
            dtype=np.float32,
        )
        target_anchors = np.asarray(
            [[float(dst_map[key][0]) * dst_w, float(dst_map[key][1]) * dst_h] for key in shared_anchor_ids],
            dtype=np.float32,
        )
        matrix, anchor_inliers = cv2.estimateAffinePartial2D(
            source_anchors,
            target_anchors,
            method=cv2.RANSAC,
            ransacReprojThreshold=max(2.0, source_face_width * 0.015),
            maxIters=2500,
            confidence=0.995,
            refineIters=15,
        )
        anchor_inlier_count = int(np.count_nonzero(anchor_inliers)) if anchor_inliers is not None else 0
        minimum_anchor_inliers = max(8, int(math.ceil(len(shared_anchor_ids) * 0.65)))
        if matrix is None or anchor_inliers is None or anchor_inlier_count < minimum_anchor_inliers:
            return None, {
                "candidate_ready": False,
                "method": "regional_feature_candidate_skipped",
                "reason": "Единое совмещение всего лица не прошло проверку стабильных ориентиров.",
                "anchor_landmarks": len(shared_anchor_ids),
                "anchor_inliers": anchor_inlier_count,
                "pose_delta": pose_deltas,
                "expression_delta": round(expression_delta, 4),
            }

        projected_anchors = cv2.transform(source_anchors.reshape(1, -1, 2), matrix).reshape(-1, 2)
        anchor_residuals = np.linalg.norm(projected_anchors - target_anchors, axis=1)
        anchor_inlier_mask = anchor_inliers.reshape(-1).astype(bool)
        anchor_inlier_residuals = anchor_residuals[anchor_inlier_mask]
        global_median = float(np.median(anchor_inlier_residuals))
        global_p90 = float(np.percentile(anchor_inlier_residuals, 90))
        relative_global_median = global_median / source_face_width
        relative_global_p90 = global_p90 / source_face_width

        scale_x = math.hypot(float(matrix[0, 0]), float(matrix[1, 0]))
        scale_y = math.hypot(float(matrix[0, 1]), float(matrix[1, 1]))
        scale = (scale_x + scale_y) / 2.0
        anisotropy = abs(scale_x - scale_y) / max(scale, 1e-6)
        rotation = abs(math.degrees(math.atan2(float(matrix[1, 0]), float(matrix[0, 0]))))
        scale_ratio_error = abs(scale - expected_scale) / max(expected_scale, 1e-6)

        # estimateAffinePartial2D is a similarity transform, not a general
        # affine warp. Keep explicit guards so a future implementation cannot
        # silently introduce different horizontal and vertical scales.
        if (
            anisotropy > 0.002
            or scale_ratio_error > 0.12
            or rotation > 6.0
            or relative_global_median > 0.012
            or relative_global_p90 > 0.028
        ):
            return None, {
                "candidate_ready": False,
                "method": "regional_feature_candidate_skipped",
                "reason": "Единое совмещение потребовало бы изменения пропорций или не прошло контроль геометрии лица.",
                "pose_delta": pose_deltas,
                "expression_delta": round(expression_delta, 4),
                "global_alignment": {
                    "transform_model": "single_similarity_uniform_scale",
                    "anchor_landmarks": len(shared_anchor_ids),
                    "anchor_inliers": anchor_inlier_count,
                    "relative_median": round(relative_global_median, 5),
                    "relative_p90": round(relative_global_p90, 5),
                    "scale": round(scale, 4),
                    "expected_scale_from_face_width": round(expected_scale, 4),
                    "scale_ratio_error": round(scale_ratio_error, 5),
                    "anisotropy": round(anisotropy, 6),
                    "rotation_deg": round(rotation, 2),
                },
            }

        source_rgb = np.asarray(source, dtype=np.uint8)
        current_rgb = np.asarray(generated, dtype=np.uint8).copy()
        # Warp source pixels once. Every region below reuses this exact same
        # mapping, preserving the original distances and relative proportions
        # between the eyes, brows, nose and mouth.
        warped_source_rgb = cv2.warpAffine(
            source_rgb,
            matrix,
            (dst_w, dst_h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )

        region_results = {}
        applied_names = []
        for region_name, config in _REGIONAL_FEATURE_GROUPS.items():
            region_ids = [str(value) for value in config["ids"] if str(value) in src_map and str(value) in dst_map]
            if len(region_ids) < 8:
                region_results[region_name] = {
                    "applied": False,
                    "reason": "Недостаточно общих ключевых точек в этой области.",
                    "landmarks": len(region_ids),
                }
                continue

            source_points = np.asarray(
                [[float(src_map[key][0]) * src_w, float(src_map[key][1]) * src_h] for key in region_ids],
                dtype=np.float32,
            )
            target_points = np.asarray(
                [[float(dst_map[key][0]) * dst_w, float(dst_map[key][1]) * dst_h] for key in region_ids],
                dtype=np.float32,
            )
            projected_points = cv2.transform(source_points.reshape(1, -1, 2), matrix).reshape(-1, 2)
            residuals = np.linalg.norm(projected_points - target_points, axis=1)
            region_inlier_mask = residuals <= max(2.0, source_face_width * 0.015)
            inlier_count = int(np.count_nonzero(region_inlier_mask))
            minimum_inliers = max(6, int(math.ceil(len(region_ids) * 0.65)))
            if inlier_count < minimum_inliers:
                region_results[region_name] = {
                    "applied": False,
                    "reason": "Область не совпадает с единым преобразованием лица; локальное растяжение запрещено.",
                    "landmarks": len(region_ids),
                    "inliers": inlier_count,
                }
                continue

            inlier_residuals = residuals[region_inlier_mask]
            median_residual = float(np.median(inlier_residuals))
            p90_residual = float(np.percentile(inlier_residuals, 90))
            relative_median = median_residual / source_face_width
            relative_p90 = p90_residual / source_face_width
            if relative_median > 0.012 or relative_p90 > 0.028:
                region_results[region_name] = {
                    "applied": False,
                    "reason": "Ошибка совпадения области выше безопасного порога при общем преобразовании.",
                    "landmarks": len(region_ids),
                    "inliers": inlier_count,
                    "relative_median": round(relative_median, 5),
                    "relative_p90": round(relative_p90, 5),
                }
                continue

            # Build a compact matte around the original feature group. The
            # source region is not independently rescaled or repositioned.
            hull = cv2.convexHull(source_points.reshape(-1, 1, 2))
            hull_points = hull.reshape(-1, 2)
            center = hull_points.mean(axis=0, keepdims=True)
            expanded_hull = center + (hull_points - center) * float(config["expand"])
            region_mask = np.zeros((src_h, src_w), dtype=np.uint8)
            cv2.fillConvexPoly(region_mask, np.round(expanded_hull).astype(np.int32), 255)
            dilation = max(1, int(round(source_face_width * 0.012)))
            kernel_size = dilation * 2 + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
            region_mask = cv2.dilate(region_mask, kernel, iterations=1)
            source_sigma = max(1.5, source_face_width * 0.012)
            region_mask = cv2.GaussianBlur(region_mask, (0, 0), sigmaX=source_sigma)
            warped_alpha = cv2.warpAffine(
                region_mask,
                matrix,
                (dst_w, dst_h),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            warped_alpha = cv2.GaussianBlur(
                np.clip(warped_alpha, 0, 255).astype(np.uint8),
                (0, 0),
                sigmaX=max(1.5, float(dst.get("face_width_px", 200)) * 0.012),
            )

            edge = (warped_alpha >= 45) & (warped_alpha <= 210)
            if int(edge.sum()) >= 30:
                source_lab = cv2.cvtColor(warped_source_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
                target_lab = cv2.cvtColor(current_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
                delta = np.median(target_lab[edge] - source_lab[edge], axis=0)
                delta = np.clip(delta, np.asarray([-3.0, -2.0, -2.0]), np.asarray([3.0, 2.0, 2.0]))
                corrected_lab = source_lab + delta.reshape(1, 1, 3)
                region_source_rgb = cv2.cvtColor(np.uint8(np.clip(corrected_lab, 0, 255)), cv2.COLOR_LAB2RGB)
                colour_delta = [round(float(value), 3) for value in delta]
            else:
                region_source_rgb = warped_source_rgb
                colour_delta = [0.0, 0.0, 0.0]

            alpha = warped_alpha.astype(np.float32)[:, :, None] / 255.0
            current_rgb = np.uint8(np.clip(
                region_source_rgb.astype(np.float32) * alpha + current_rgb.astype(np.float32) * (1.0 - alpha),
                0,
                255,
            ))
            applied_names.append(region_name)
            region_results[region_name] = {
                "applied": True,
                "landmarks": len(region_ids),
                "inliers": inlier_count,
                "relative_median": round(relative_median, 5),
                "relative_p90": round(relative_p90, 5),
                "shared_scale": round(scale, 4),
                "shared_rotation_deg": round(rotation, 2),
                "transform_model": "single_similarity_uniform_scale",
                "colour_delta_lab": colour_delta,
            }

        eye_regions = [name for name in applied_names if name in {"left_eye_brow", "right_eye_brow"}]
        support_region = bool({"nose", "mouth"} & set(applied_names))
        if not eye_regions or not support_region:
            return None, {
                "candidate_ready": False,
                "method": "regional_feature_candidate_skipped",
                "reason": "Не прошли одновременно область глаз/бровей и носа/рта; кандидат не создавался.",
                "pose_delta": pose_deltas,
                "expression_delta": round(expression_delta, 4),
                "global_alignment": {
                    "transform_model": "single_similarity_uniform_scale",
                    "anchor_landmarks": len(shared_anchor_ids),
                    "anchor_inliers": anchor_inlier_count,
                    "scale": round(scale, 4),
                    "expected_scale_from_face_width": round(expected_scale, 4),
                    "scale_ratio_error": round(scale_ratio_error, 5),
                    "anisotropy": round(anisotropy, 6),
                    "rotation_deg": round(rotation, 2),
                },
                "regions": region_results,
            }

        output = Image.fromarray(current_rgb, mode="RGB")
        buffer = io.BytesIO()
        output.save(buffer, format="PNG", optimize=True)
        output.close()
        return buffer.getvalue(), {
            "candidate_ready": True,
            "promoted_to_final": False,
            "method": "regional_shared_similarity_candidate",
            "transform_model": "single_similarity_uniform_scale",
            "global_alignment": {
                "anchor_landmarks": len(shared_anchor_ids),
                "anchor_inliers": anchor_inlier_count,
                "relative_median": round(relative_global_median, 5),
                "relative_p90": round(relative_global_p90, 5),
                "scale": round(scale, 4),
                "expected_scale_from_face_width": round(expected_scale, 4),
                "scale_ratio_error": round(scale_ratio_error, 5),
                "anisotropy": round(anisotropy, 6),
                "rotation_deg": round(rotation, 2),
            },
            "regions_applied": applied_names,
            "regions": region_results,
            "pose_delta": pose_deltas,
            "expression_delta": round(expression_delta, 4),
            "note": "Диагностический кандидат: все области совмещены одним равномерным масштабированием. Никакой локальной деформации нет; финальная фотография не изменена.",
        }
    except Exception as exc:
        return None, {
            "candidate_ready": False,
            "method": "regional_feature_candidate_skipped",
            "reason": f"Региональный кандидат не создан из-за ошибки обработки: {type(exc).__name__}.",
        }
    finally:
        if source is not None:
            try:
                source.close()
            except Exception:
                pass
        if generated is not None:
            try:
                generated.close()
            except Exception:
                pass

def restore_original_face_features_aligned(
    source_image_bytes: bytes,
    generated_image_bytes: bytes,
    source_pose: dict,
    max_expression_delta: float = 0.22,
) -> tuple[bytes, dict]:
    """Restore the original inner facial region after a safe landmark alignment.

    Unlike the legacy head composite, this routine copies only the inner face
    skin region (brows, eyes, nose, cheeks and mouth), not the hair silhouette.
    A similarity transform is estimated from stable landmarks and accepted only
    when pose and residual checks pass. The boundary is inset and feathered so
    hair, ears, clothing and scene lighting remain generated. On any ambiguity,
    the provider image is returned unchanged and a reason is recorded.

    This is deliberately not a face-swap or a non-rigid expression transfer:
    the source must already be close in head pose and expression. It preserves
    the selected real face rather than inventing a new expression.
    """
    try:
        import cv2
        from routers.create_studio_pose_matching import analyse_face_pose
    except Exception as exc:
        return generated_image_bytes, {
            "applied": False,
            "method": "inner_face_landmark_blend_skipped",
            "reason": f"Модуль совмещения недоступен: {type(exc).__name__}.",
        }

    source = None
    generated = None
    try:
        source = _open_rgb(source_image_bytes)
        generated = Image.open(io.BytesIO(generated_image_bytes))
        generated = ImageOps.exif_transpose(generated).convert("RGB")
        generated.load()

        generated_pose = analyse_face_pose(generated_image_bytes)
        if not generated_pose:
            return generated_image_bytes, {
                "applied": False,
                "method": "inner_face_landmark_blend_skipped",
                "reason": "На готовом изображении не удалось надёжно найти лицо.",
            }

        src = source_pose or {}
        dst = generated_pose
        src_points_map = src.get("keypoints") or {}
        dst_points_map = dst.get("keypoints") or {}
        # These points describe head placement and rigid facial geometry. Mouth
        # points are intentionally excluded from transform fitting because a
        # small expression change should not pull the whole face out of shape.
        stable_ids = ("10", "33", "133", "263", "362", "1", "152", "234", "454")
        shared_ids = [key for key in stable_ids if key in src_points_map and key in dst_points_map]
        if len(shared_ids) < 7:
            return generated_image_bytes, {
                "applied": False,
                "method": "inner_face_landmark_blend_skipped",
                "reason": "Недостаточно стабильных ключевых точек для совмещения лица.",
            }

        def angle_delta(a, b):
            delta = abs(float(a) - float(b)) % 360.0
            return min(delta, 360.0 - delta)

        pose_deltas = {}
        for field in ("yaw_deg", "pitch_deg", "roll_deg"):
            a, b = src.get(field), dst.get(field)
            if a is None or b is None:
                return generated_image_bytes, {
                    "applied": False,
                    "method": "inner_face_landmark_blend_skipped",
                    "reason": f"Не удалось проверить {field} исходного и готового лица.",
                }
            pose_deltas[field] = round(angle_delta(a, b), 3)

        source_expression = src.get("expression_index")
        generated_expression = dst.get("expression_index")
        expression_delta = None
        if source_expression is not None and generated_expression is not None:
            expression_delta = abs(float(source_expression) - float(generated_expression))
        if expression_delta is None or expression_delta > float(max_expression_delta):
            return generated_image_bytes, {
                "applied": False,
                "method": "inner_face_landmark_blend_skipped",
                "reason": "Выражение лица на результате заметно отличается от выбранного оригинала; перенос мог бы изменить мимику или создать шов.",
                "pose_delta": pose_deltas,
                "expression_delta": round(expression_delta, 4) if expression_delta is not None else None,
                "max_expression_delta": float(max_expression_delta),
            }

        if (
            pose_deltas["yaw_deg"] > 8.5
            or pose_deltas["pitch_deg"] > 8.5
            or pose_deltas["roll_deg"] > 7.5
        ):
            return generated_image_bytes, {
                "applied": False,
                "method": "inner_face_landmark_blend_skipped",
                "reason": "Положение головы на результате отличается слишком сильно; оригинальные черты не накладывались, чтобы избежать эффекта наклейки.",
                "pose_delta": pose_deltas,
                "expression_delta": round(expression_delta, 4),
            }

        src_h, src_w = source.height, source.width
        dst_h, dst_w = generated.height, generated.width
        source_points = np.asarray(
            [[float(src_points_map[key][0]) * src_w, float(src_points_map[key][1]) * src_h] for key in shared_ids],
            dtype=np.float32,
        )
        target_points = np.asarray(
            [[float(dst_points_map[key][0]) * dst_w, float(dst_points_map[key][1]) * dst_h] for key in shared_ids],
            dtype=np.float32,
        )
        source_face_width = max(float(src.get("face_width_px", 1)), 1.0)
        matrix, inliers = cv2.estimateAffinePartial2D(
            source_points,
            target_points,
            method=cv2.RANSAC,
            ransacReprojThreshold=max(3.0, source_face_width * 0.018),
            maxIters=2500,
            confidence=0.995,
            refineIters=15,
        )
        minimum_inliers = max(6, int(math.ceil(len(shared_ids) * 0.67)))
        if matrix is None or inliers is None or int(inliers.sum()) < minimum_inliers:
            return generated_image_bytes, {
                "applied": False,
                "method": "inner_face_landmark_blend_skipped",
                "reason": "Ключевые точки не дали устойчивого геометрического совмещения лица.",
                "inliers": int(inliers.sum()) if inliers is not None else 0,
                "landmarks": len(shared_ids),
                "pose_delta": pose_deltas,
            }

        projected = cv2.transform(source_points.reshape(1, -1, 2), matrix).reshape(-1, 2)
        residuals = np.linalg.norm(projected - target_points, axis=1)
        median_residual = float(np.median(residuals))
        p90_residual = float(np.percentile(residuals, 90))
        relative_median = median_residual / source_face_width
        relative_p90 = p90_residual / source_face_width
        scale_x = math.hypot(float(matrix[0, 0]), float(matrix[1, 0]))
        scale_y = math.hypot(float(matrix[0, 1]), float(matrix[1, 1]))
        scale = (scale_x + scale_y) / 2.0
        anisotropy = abs(scale_x - scale_y) / max(scale, 1e-6)
        expected_scale = max(float(dst.get("face_width_px", 1)), 1.0) / source_face_width
        scale_ratio_error = abs(scale - expected_scale) / max(expected_scale, 1e-6)
        rotation = abs(math.degrees(math.atan2(float(matrix[1, 0]), float(matrix[0, 0]))))
        if (
            anisotropy > 0.002
            or scale_ratio_error > 0.12
            or rotation > 8.0
            or relative_median > 0.022
            or relative_p90 > 0.045
        ):
            return generated_image_bytes, {
                "applied": False,
                "method": "inner_face_landmark_blend_skipped",
                "reason": "Геометрическая ошибка совмещения превышает безопасный порог; восстановление отменено.",
                "alignment": {
                    "inliers": int(inliers.sum()),
                    "landmarks": len(shared_ids),
                    "median_residual_px": round(median_residual, 3),
                    "p90_residual_px": round(p90_residual, 3),
                    "relative_median": round(relative_median, 5),
                    "relative_p90": round(relative_p90, 5),
                    "scale": round(scale, 4),
                    "expected_scale_from_face_width": round(expected_scale, 4),
                    "scale_ratio_error": round(scale_ratio_error, 5),
                    "anisotropy": round(anisotropy, 6),
                    "rotation_deg": round(rotation, 2),
                },
                "pose_delta": pose_deltas,
                "expression_delta": round(expression_delta, 4),
            }

        # Construct a face-only polygon from the full Face Mesh oval. Shrinking
        # it slightly keeps the seam away from hairline, ears and jaw silhouette.
        oval_ids = (
            "10", "338", "297", "332", "284", "251", "389", "356", "454",
            "323", "361", "288", "397", "365", "379", "378", "400", "377",
            "152", "148", "176", "149", "150", "136", "172", "58", "132",
            "93", "234", "127", "162", "21", "54", "103", "67", "109",
        )
        if any(key not in src_points_map for key in oval_ids):
            return generated_image_bytes, {
                "applied": False,
                "method": "inner_face_landmark_blend_skipped",
                "reason": "В профиле исходника отсутствует полный контур лица для мягкого восстановления.",
                "pose_delta": pose_deltas,
            }

        oval = np.asarray(
            [[float(src_points_map[key][0]) * src_w, float(src_points_map[key][1]) * src_h] for key in oval_ids],
            dtype=np.float32,
        )
        center = oval.mean(axis=0, keepdims=True)
        inset_oval = center + (oval - center) * 0.91
        supersample = 3
        mask_image = Image.new("L", (src_w * supersample, src_h * supersample), 0)
        draw = ImageDraw.Draw(mask_image)
        draw.polygon(
            [(int(round(x * supersample)), int(round(y * supersample))) for x, y in inset_oval],
            fill=255,
        )
        mask_image = mask_image.resize((src_w, src_h), Image.Resampling.LANCZOS)
        blur_radius = max(3.0, min(src_w, src_h) * 0.0025)
        mask_image = mask_image.filter(ImageFilter.GaussianBlur(radius=blur_radius))
        source_alpha = np.asarray(mask_image, dtype=np.uint8)
        mask_image.close()

        source_rgb = np.asarray(source, dtype=np.uint8)
        warped_rgb = cv2.warpAffine(
            source_rgb,
            matrix,
            (dst_w, dst_h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        warped_alpha = cv2.warpAffine(
            source_alpha,
            matrix,
            (dst_w, dst_h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        warped_alpha = cv2.GaussianBlur(
            np.clip(warped_alpha, 0, 255).astype(np.uint8),
            (0, 0),
            sigmaX=max(2.0, float(dst.get("face_width_px", 200)) * 0.018),
        )

        generated_rgb = np.asarray(generated, dtype=np.uint8)
        # Match only a restrained low-frequency colour offset in the feathered
        # boundary. The correction is capped; facial texture and geometry are
        # still taken from the real original pixels.
        colour_delta_lab = [0.0, 0.0, 0.0]
        edge = (warped_alpha >= 35) & (warped_alpha <= 210)
        if int(edge.sum()) >= 80:
            source_lab = cv2.cvtColor(warped_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
            target_lab = cv2.cvtColor(generated_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
            delta = np.median(target_lab[edge] - source_lab[edge], axis=0)
            limits = np.asarray([6.0, 4.0, 4.0], dtype=np.float32)
            delta = np.clip(delta, -limits, limits)
            colour_delta_lab = [round(float(value), 3) for value in delta]
            source_lab += delta.reshape(1, 1, 3)
            warped_rgb = cv2.cvtColor(np.uint8(np.clip(source_lab, 0, 255)), cv2.COLOR_LAB2RGB)

        alpha = (warped_alpha.astype(np.float32) / 255.0)[:, :, None]
        composite = np.uint8(np.clip(
            warped_rgb.astype(np.float32) * alpha + generated_rgb.astype(np.float32) * (1.0 - alpha),
            0,
            255,
        ))
        output = Image.fromarray(composite, mode="RGB")
        buffer = io.BytesIO()
        output.save(buffer, format="PNG", optimize=True)
        output.close()

        return buffer.getvalue(), {
            "applied": True,
            "method": "mediapipe_inner_face_landmark_blend",
            "restored_region": "inner_face_features",
            "alignment": {
                "inliers": int(inliers.sum()),
                "landmarks": len(shared_ids),
                "median_residual_px": round(median_residual, 3),
                "p90_residual_px": round(p90_residual, 3),
                "relative_median": round(relative_median, 5),
                "relative_p90": round(relative_p90, 5),
                "scale": round(scale, 4),
                "expected_scale_from_face_width": round(expected_scale, 4),
                "scale_ratio_error": round(scale_ratio_error, 5),
                "anisotropy": round(anisotropy, 6),
                "transform_model": "single_similarity_uniform_scale",
                "rotation_deg": round(rotation, 2),
            },
            "pose_delta": pose_deltas,
            "expression_delta": round(expression_delta, 4),
            "colour_delta_lab": colour_delta_lab,
            "feather_sigma_px": round(max(2.0, float(dst.get("face_width_px", 200)) * 0.018), 2),
        }
    except Exception as exc:
        return generated_image_bytes, {
            "applied": False,
            "method": "inner_face_landmark_blend_skipped",
            "reason": f"Точечное восстановление пропущено из-за ошибки обработки: {type(exc).__name__}.",
        }
    finally:
        if source is not None:
            try:
                source.close()
            except Exception:
                pass
        if generated is not None:
            try:
                generated.close()
            except Exception:
                pass


def _profile_face_shape_metrics(profile: dict, image_width: int, image_height: int) -> dict[str, float] | None:
    """Measure 2D face proportions from FaceMesh points, normalized to the face box.

    This is a conservative diagnostic only. It does not estimate the hidden
    skull, hair volume, neck or body proportions, and must not be interpreted
    as a full 3D head/body measurement.
    """
    points = profile.get("keypoints") or {}
    bbox = profile.get("face_bbox") or []
    if len(bbox) != 4:
        return None
    face_width = max(float(profile.get("face_width_px") or bbox[2] or 0), 1.0)
    face_height = max(float(profile.get("face_height_px") or bbox[3] or 0), 1.0)

    def point(key: str) -> tuple[float, float] | None:
        value = points.get(str(key))
        if not isinstance(value, (list, tuple)) or len(value) < 2:
            return None
        return (float(value[0]) * image_width, float(value[1]) * image_height)

    def distance(first: str, second: str) -> float | None:
        a, b = point(first), point(second)
        if a is None or b is None:
            return None
        return math.hypot(a[0] - b[0], a[1] - b[1])

    eye_span = distance("33", "263")
    cheek_span = distance("234", "454")
    mouth_span = distance("61", "291")
    nose_tip, chin = point("1"), point("152")
    nose_to_chin = math.hypot(nose_tip[0] - chin[0], nose_tip[1] - chin[1]) if nose_tip and chin else None

    metrics = {"face_height_to_width": face_height / face_width}
    if eye_span is not None:
        metrics["eye_span_to_face_width"] = eye_span / face_width
    if cheek_span is not None:
        metrics["cheek_span_to_face_width"] = cheek_span / face_width
    if mouth_span is not None:
        metrics["mouth_width_to_face_width"] = mouth_span / face_width
    if nose_to_chin is not None:
        metrics["nose_to_chin_to_face_height"] = nose_to_chin / face_height
    return metrics


def compare_face_geometry_profiles(
    source_profile: dict,
    generated_profile: dict,
    source_size: tuple[int, int],
    generated_size: tuple[int, int],
    max_pose_delta_deg: float = 8.0,
) -> dict:
    """Compare face proportions only when source and result have similar pose.

    Output is observational metadata for diagnostics. It never edits an image,
    rejects a paid result, or triggers another generation.
    """
    def angle_delta(first, second):
        delta = abs(float(first) - float(second)) % 360.0
        return min(delta, 360.0 - delta)

    pose_delta = {}
    for field in ("yaw_deg", "pitch_deg", "roll_deg"):
        first, second = source_profile.get(field), generated_profile.get(field)
        if first is None or second is None:
            return {
                "status": "unavailable",
                "reason": f"Невозможно сравнить ракурс: отсутствует {field}.",
            }
        pose_delta[field] = round(angle_delta(first, second), 3)

    if any(value > float(max_pose_delta_deg) for value in pose_delta.values()):
        return {
            "status": "not_comparable_different_view",
            "reason": "Ракурс результата отличается от исходника; сравнение фронтальных пропорций может дать ложное срабатывание.",
            "pose_delta_deg": pose_delta,
            "max_pose_delta_deg": float(max_pose_delta_deg),
        }

    source_metrics = _profile_face_shape_metrics(source_profile, source_size[0], source_size[1])
    generated_metrics = _profile_face_shape_metrics(generated_profile, generated_size[0], generated_size[1])
    if not source_metrics or not generated_metrics:
        return {
            "status": "unavailable",
            "reason": "Недостаточно ключевых точек для сравнения пропорций лица.",
            "pose_delta_deg": pose_delta,
        }

    thresholds = {
        "face_height_to_width": 0.12,
        "eye_span_to_face_width": 0.12,
        "cheek_span_to_face_width": 0.14,
        "mouth_width_to_face_width": 0.18,
        "nose_to_chin_to_face_height": 0.14,
    }
    drifts = {}
    warnings = []
    for name, source_value in source_metrics.items():
        generated_value = generated_metrics.get(name)
        if generated_value is None or source_value <= 1e-8:
            continue
        relative_drift = abs(generated_value - source_value) / abs(source_value)
        drifts[name] = round(relative_drift, 4)
        limit = thresholds.get(name, 0.15)
        if relative_drift > limit:
            warnings.append(name)

    return {
        "status": "review" if warnings else "within_diagnostic_tolerance",
        "reason": (
            "Обнаружено изменение одной или нескольких пропорций лица; нужна визуальная проверка."
            if warnings else
            "Измеренные пропорции лица находятся в диагностических пределах при близком ракурсе."
        ),
        "pose_delta_deg": pose_delta,
        "source_metrics": {key: round(value, 5) for key, value in source_metrics.items()},
        "generated_metrics": {key: round(value, 5) for key, value in generated_metrics.items()},
        "relative_drift": drifts,
        "warning_metrics": warnings,
        "thresholds": thresholds,
        "scope": "2D FaceMesh facial proportions only; not a 3D skull, hair, neck or body measurement",
    }


def assess_generated_face_geometry(
    source_image_bytes: bytes,
    generated_image_bytes: bytes,
    source_pose: dict | None,
) -> dict:
    """Create optional diagnostics for head/face proportion changes.

    The comparison is skipped when head pose differs materially. It is never
    used to alter the delivered image. Call only in the opt-in diagnostic path.
    """
    source = None
    generated = None
    try:
        from routers.create_studio_pose_matching import analyse_face_pose

        source = _open_rgb(source_image_bytes)
        generated = Image.open(io.BytesIO(generated_image_bytes))
        generated = ImageOps.exif_transpose(generated).convert("RGB")
        generated.load()
        generated_profile = analyse_face_pose(generated_image_bytes)
        if not generated_profile:
            return {"status": "unavailable", "reason": "На результате не найдено лицо для измерения пропорций."}
        if not source_pose:
            return {"status": "unavailable", "reason": "В задании отсутствует профиль выбранного оригинала."}
        return compare_face_geometry_profiles(
            source_pose,
            generated_profile,
            (source.width, source.height),
            (generated.width, generated.height),
        )
    except Exception as exc:
        return {
            "status": "unavailable",
            "reason": f"Измерение пропорций пропущено: {type(exc).__name__}.",
        }
    finally:
        if source is not None:
            try:
                source.close()
            except Exception:
                pass
        if generated is not None:
            try:
                generated.close()
            except Exception:
                pass
