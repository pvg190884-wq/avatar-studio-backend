"""Постобработка изображений Create Studio после генерации.

Применяет кадрирование, печатный размер/DPI, ICC-профиль, резкость и формат.
Содержимое профилей включено в модуль, отдельные бинарные файлы не нужны.
"""

import base64
import io
import json
import math
from typing import Any

from PIL import Image, ImageCms, ImageFilter, ImageOps

MAX_OUTPUT_PIXELS = 80_000_000

ICC_PROFILES = {
    "sRGB": base64.b64decode("AAACSGxjbXMEQAAAbW50clJHQiBYWVogB+oADAAIABEADAAYYWNzcEFQUEwAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAPbWAAEAAAAA0y1sY21zAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAALZGVzYwAAAQgAAAA0Y3BydAAAATwAAABMd3RwdAAAAYgAAAAUY2hhZAAAAZwAAAAsclhZWgAAAcgAAAAUYlhZWgAAAdwAAAAUZ1hZWgAAAfAAAAAUclRSQwAAAgQAAAAgZ1RSQwAAAgQAAAAgYlRSQwAAAgQAAAAgY2hybQAAAiQAAAAkbWx1YwAAAAAAAAABAAAADGVuVVMAAAAYAAAAHABSAEcAQgAgAGIAdQBpAGwAdAAtAGkAbm1sdWMAAAAAAAAAAQAAAAxlblVTAAAAMAAAABwATgBvACAAYwBvAHAAeQByAGkAZwBoAHQALAAgAHUAcwBlACAAZgByAGUAZQBsAHlYWVogAAAAAAAA9tYAAQAAAADTLXNmMzIAAAAAAAEMQgAABd7///MlAAAHkwAA/ZD///uh///9ogAAA9wAAMBuWFlaIAAAAAAAAG+gAAA49QAAA5BYWVogAAAAAAAAJJ8AAA+EAAC2w1hZWiAAAAAAAABilwAAt4cAABjZcGFyYQAAAAAAAwAAAAJmZgAA8qcAAA1ZAAAT0AAACltjaHJtAAAAAAADAAAAAKPXAABUewAATM0AAJmaAAAmZgAAD1w="),
    "AdobeRGB": base64.b64decode("AAACOGxjbXMEQAAAbW50clJHQiBYWVogB+oADAAIABEADAAYYWNzcEFQUEwAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAPbWAAEAAAAA0y1sY21zAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAALZGVzYwAAAQgAAAA0Y3BydAAAATwAAABMd3RwdAAAAYgAAAAUY2hhZAAAAZwAAAAsclhZWgAAAcgAAAAUYlhZWgAAAdwAAAAUZ1hZWgAAAfAAAAAUclRSQwAAAgQAAAAQZ1RSQwAAAgQAAAAQYlRSQwAAAgQAAAAQY2hybQAAAhQAAAAkbWx1YwAAAAAAAAABAAAADGVuVVMAAAAYAAAAHABSAEcAQgAgAGIAdQBpAGwAdAAtAGkAbm1sdWMAAAAAAAAAAQAAAAxlblVTAAAAMAAAABwATgBvACAAYwBvAHAAeQByAGkAZwBoAHQALAAgAHUAcwBlACAAZgByAGUAZQBsAHlYWVogAAAAAAAA9tYAAQAAAADTLXNmMzIAAAAAAAEMQgAABd7///MlAAAHkwAA/ZD///uh///9ogAAA9wAAMBuWFlaIAAAAAAAAJwYAABPpQAABPxYWVogAAAAAAAAJjEAABAvAAC+m1hZWiAAAAAAAAA0jQAAoCwAAA+VcGFyYQAAAAAAAAAAAAIzAGNocm0AAAAAAAMAAAAAo9cAAFR7AAA1wwAAtcMAACZmAAAPXA=="),
    "DisplayP3": base64.b64decode("AAACSGxjbXMEQAAAbW50clJHQiBYWVogB+oADAAIABEADAAYYWNzcEFQUEwAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAPbWAAEAAAAA0y1sY21zAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAALZGVzYwAAAQgAAAA0Y3BydAAAATwAAABMd3RwdAAAAYgAAAAUY2hhZAAAAZwAAAAsclhZWgAAAcgAAAAUYlhZWgAAAdwAAAAUZ1hZWgAAAfAAAAAUclRSQwAAAgQAAAAgZ1RSQwAAAgQAAAAgYlRSQwAAAgQAAAAgY2hybQAAAiQAAAAkbWx1YwAAAAAAAAABAAAADGVuVVMAAAAYAAAAHABSAEcAQgAgAGIAdQBpAGwAdAAtAGkAbm1sdWMAAAAAAAAAAQAAAAxlblVTAAAAMAAAABwATgBvACAAYwBvAHAAeQByAGkAZwBoAHQALAAgAHUAcwBlACAAZgByAGUAZQBsAHlYWVogAAAAAAAA9tYAAQAAAADTLXNmMzIAAAAAAAEMQgAABd7///MlAAAHkwAA/ZD///uh///9ogAAA9wAAMBuWFlaIAAAAAAAAIPfAAA9v////7tYWVogAAAAAAAAKDgAABELAADIuVhZWiAAAAAAAABKvwAAsTcAAAq5cGFyYQAAAAAAAwAAAAJmZgAA8qcAAA1ZAAAT0AAACltjaHJtAAAAAAADAAAAAK4UAABR7AAAQ9cAALCkAAAmZgAAD1w="),
}

ALLOWED_PLATFORMS = {"universal", "wb", "ozon", "ym", "avito", "print"}
ALLOWED_RATIOS = {"original", "1:1", "3:4", "4:3", "9:16", "16:9"}
PRINT_SIZES_MM = {
    "A4": (210, 297),
    "A3": (297, 420),
    "A2": (420, 594),
    "A1": (594, 841),
}


def _enum(value: Any, allowed: set[str], field: str, default: str) -> str:
    value = str(value if value is not None else default)
    if value not in allowed:
        raise ValueError(f"Недопустимое значение настройки {field}: {value}")
    return value


def _bounded_int(value: Any, field: str, default: int, low: int, high: int) -> int:
    try:
        number = int(str(value if value is not None else default))
    except (TypeError, ValueError):
        raise ValueError(f"Настройка {field} должна быть целым числом")
    if number < low or number > high:
        raise ValueError(f"Настройка {field}: допустимо от {low} до {high}")
    return number


def validate_output_settings(raw: str | dict | None) -> dict | None:
    """Проверяет JSON настроек, полученный из multipart/form-data."""
    if raw in (None, "", "{}"):
        return None
    if isinstance(raw, str):
        if len(raw) > 10_000:
            raise ValueError("Слишком большой блок настроек экспорта")
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            raise ValueError("Настройки экспорта переданы в неверном JSON-формате")
    else:
        data = raw
    if not isinstance(data, dict):
        raise ValueError("Настройки экспорта должны быть объектом")
    if not data:
        return None

    settings = {
        "platform": _enum(data.get("platform"), ALLOWED_PLATFORMS, "назначение", "universal"),
        "ratio": _enum(data.get("ratio"), ALLOWED_RATIOS, "пропорции", "original"),
        "printSize": str(data.get("printSize", "A4")),
        "customWidth": _bounded_int(data.get("customWidth"), "ширина печати", 210, 50, 2000),
        "customHeight": _bounded_int(data.get("customHeight"), "высота печати", 297, 50, 2000),
        "dpi": _bounded_int(data.get("dpi"), "DPI", 300, 150, 600),
        "outputFormat": _enum(data.get("outputFormat"), {"jpg", "png"}, "формат", "jpg"),
        "jpegQuality": _bounded_int(data.get("jpegQuality"), "качество JPG", 92, 85, 100),
        "colorProfile": _enum(data.get("colorProfile"), {"sRGB", "AdobeRGB", "DisplayP3"}, "цветовой профиль", "sRGB"),
        "sharpening": _enum(data.get("sharpening"), {"none", "standard", "high"}, "резкость", "standard"),
    }
    if settings["printSize"] not in {*PRINT_SIZES_MM, "Пользовательский"}:
        raise ValueError("Недопустимый размер печати")
    if settings["platform"] == "print":
        if settings["printSize"] == "Пользовательский":
            width_mm, height_mm = settings["customWidth"], settings["customHeight"]
        else:
            width_mm, height_mm = PRINT_SIZES_MM[settings["printSize"]]
        target_width_px = int(round(width_mm / 25.4 * settings["dpi"]))
        target_height_px = int(round(height_mm / 25.4 * settings["dpi"]))
        target_pixels = target_width_px * target_height_px
        if target_pixels > MAX_OUTPUT_PIXELS:
            raise ValueError(
                f"Выбранный формат печати требует {target_width_px:,} × {target_height_px:,} пикселей "
                f"({target_pixels / 1_000_000:.1f} Мп). Лимит сервиса — "
                f"{MAX_OUTPUT_PIXELS / 1_000_000:.0f} Мп. Уменьшите DPI или размер листа. "
                "Проверка выполнена до платной генерации GPT Image."
            )
    return settings


def _crop_to_ratio(image: Image.Image, ratio: float) -> Image.Image:
    width, height = image.size
    current = width / height
    if math.isclose(current, ratio, rel_tol=0.0001):
        return image
    if current > ratio:
        crop_width = max(1, int(round(height * ratio)))
        left = max(0, (width - crop_width) // 2)
        return image.crop((left, 0, left + crop_width, height))
    crop_height = max(1, int(round(width / ratio)))
    top = max(0, (height - crop_height) // 2)
    return image.crop((0, top, width, top + crop_height))


def _target_size(settings: dict, source_width: int, source_height: int) -> tuple[int, int, int] | None:
    if settings["platform"] != "print":
        return None
    if settings["printSize"] == "Пользовательский":
        width_mm, height_mm = settings["customWidth"], settings["customHeight"]
    else:
        width_mm, height_mm = PRINT_SIZES_MM[settings["printSize"]]
    # Ориентация бумаги соответствует ориентации исходного кадра.
    if source_width > source_height and height_mm > width_mm:
        width_mm, height_mm = height_mm, width_mm
    elif source_height >= source_width and width_mm > height_mm:
        width_mm, height_mm = height_mm, width_mm
    dpi = settings["dpi"]
    width_px = max(1, int(round(width_mm / 25.4 * dpi)))
    height_px = max(1, int(round(height_mm / 25.4 * dpi)))
    if width_px * height_px > MAX_OUTPUT_PIXELS:
        raise ValueError(
            f"Выбранный формат печати требует {width_px:,} × {height_px:,} пикселей "
            f"({width_px * height_px / 1_000_000:.1f} Мп). Лимит сервиса — "
            f"{MAX_OUTPUT_PIXELS / 1_000_000:.0f} Мп. Уменьшите DPI или размер листа."
        )
    return width_px, height_px, dpi


def apply_output_settings(image_bytes: bytes, settings: dict) -> tuple[bytes, str, str, dict]:
    """Возвращает обработанные байты, MIME, расширение и описание результата."""
    if not isinstance(image_bytes, (bytes, bytearray)) or not image_bytes:
        raise ValueError("Генератор вернул пустое изображение")
    try:
        with Image.open(io.BytesIO(image_bytes)) as opened:
            original = ImageOps.exif_transpose(opened).convert("RGBA")
            source_icc = opened.info.get("icc_profile")
    except Exception as exc:
        raise ValueError(f"Не удалось открыть сгенерированное изображение: {exc}")

    original_width, original_height = original.size
    if original_width < 1 or original_height < 1:
        raise ValueError("Сгенерированное изображение имеет неверный размер")

    target = _target_size(settings, original_width, original_height)
    upscaled = False
    if target:
        target_width, target_height, dpi = target
        cropped = _crop_to_ratio(original, target_width / target_height)
        upscaled = target_width > cropped.width or target_height > cropped.height
        if target_width * target_height > MAX_OUTPUT_PIXELS:
            raise ValueError("Слишком большое разрешение печатного файла")
        processed = cropped.resize((target_width, target_height), Image.Resampling.LANCZOS)
    else:
        ratio_text = settings["ratio"]
        ratio_values = {
            "1:1": 1.0,
            "3:4": 3 / 4,
            "4:3": 4 / 3,
            "9:16": 9 / 16,
            "16:9": 16 / 9,
        }
        processed = _crop_to_ratio(original, ratio_values[ratio_text]) if ratio_text != "original" else original
        dpi = None

    alpha = processed.getchannel("A")
    rgb = processed.convert("RGB")
    sharpen = settings["sharpening"]
    if sharpen == "standard":
        rgb = rgb.filter(ImageFilter.UnsharpMask(radius=1.0, percent=115, threshold=3))
    elif sharpen == "high":
        rgb = rgb.filter(ImageFilter.UnsharpMask(radius=1.4, percent=165, threshold=2))

    target_profile_bytes = ICC_PROFILES[settings["colorProfile"]]
    try:
        target_profile = ImageCms.ImageCmsProfile(io.BytesIO(target_profile_bytes))
        input_profile = (
            ImageCms.ImageCmsProfile(io.BytesIO(source_icc))
            if source_icc
            else ImageCms.ImageCmsProfile(io.BytesIO(ICC_PROFILES["sRGB"]))
        )
        rgb = ImageCms.profileToProfile(
            rgb,
            input_profile,
            target_profile,
            outputMode="RGB",
            renderingIntent=ImageCms.Intent.PERCEPTUAL,
        )
    except Exception as exc:
        raise ValueError(f"Не удалось применить цветовой профиль {settings['colorProfile']}: {exc}")

    output = io.BytesIO()
    save_kwargs = {"icc_profile": target_profile_bytes}
    if dpi:
        save_kwargs["dpi"] = (dpi, dpi)

    if settings["outputFormat"] == "jpg":
        background = Image.new("RGB", rgb.size, (255, 255, 255))
        background.paste(rgb, mask=alpha)
        background.save(
            output,
            format="JPEG",
            quality=settings["jpegQuality"],
            subsampling=0 if settings["jpegQuality"] >= 95 else 1,
            optimize=True,
            progressive=True,
            **save_kwargs,
        )
        mime, extension = "image/jpeg", "jpg"
    else:
        rgba = rgb.convert("RGBA")
        rgba.putalpha(alpha)
        rgba.save(output, format="PNG", optimize=True, compress_level=6, **save_kwargs)
        mime, extension = "image/png", "png"

    result = output.getvalue()
    if not result:
        raise ValueError("Постобработка не создала выходной файл")

    info = {
        "width": processed.width,
        "height": processed.height,
        "format": settings["outputFormat"],
        "color_profile": settings["colorProfile"],
        "sharpening": settings["sharpening"],
        "dpi": dpi,
        "platform": settings["platform"],
        "ratio": settings["ratio"],
        "ratio_applied": "paper" if settings["platform"] == "print" else settings["ratio"],
        "print_size": settings["printSize"] if settings["platform"] == "print" else None,
        "upscaled_for_print": bool(upscaled),
    }
    return result, mime, extension, info
