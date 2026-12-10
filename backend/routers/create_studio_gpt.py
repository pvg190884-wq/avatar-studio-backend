
"""
Отдельный GPT Image-маршрут для раздела «Фотореализм».
Существующие Qwen/Wan и RunPod-маршруты не изменяет.

Переменные Railway:
OPENAI_API_KEY                         — секретный ключ OpenAI
GPT_IMAGE_MODEL                        — модель GPT Image
GPT_IMAGE_MAX_CHARGE_USD                — минимальный баланс для запуска
GPT_IMAGE_IMAGE_INPUT_USD_PER_1M        — цена image input за 1 млн токенов
GPT_IMAGE_TEXT_INPUT_USD_PER_1M         — цена text input за 1 млн токенов
GPT_IMAGE_IMAGE_OUTPUT_USD_PER_1M       — цена image output за 1 млн токенов

Цена пользователю = фактическая себестоимость OpenAI × 2.
"""

import os
import math
import hashlib
import asyncio
import base64
import requests

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.orm import Session

from auth_utils import get_current_user_id
from database import get_db
from routers.billing import (
    charge_user as charge_feature,
    get_or_create_user,
)
from routers.runpod_avatar import UNLIMITED_USER_IDS


router = APIRouter(
    prefix="/api/create/realism",
    tags=["create-studio-realism"],
)

OPENAI_API_URL = "https://api.openai.com/v1/images/edits"

GPT_IMAGE_MODEL = os.getenv(
    "GPT_IMAGE_MODEL",
    "gpt-image-2.6-sunburst",
).strip()

MARKUP_MULTIPLIER = 2.0
MAX_IMAGE_BYTES = 80 * 1024 * 1024
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_OPENAI_SINGLE_IMAGE_BYTES = 50 * 1024 * 1024
GPT_IMAGE_QUALITY = os.getenv("GPT_IMAGE_QUALITY", "max").strip().lower()
GPT_IMAGE_COMPLEXITY = os.getenv("GPT_IMAGE_COMPLEXITY", "high").strip().lower()
# The current GPT Image generation guide documents xhigh and max for
# GPT-Image-2.6 Sunburst/Flare and GPT-Image-2.5 Sunburst/Flare.
# Older GPT Image models support up to high. Use max for the professional
# Create Studio modes; retain a safe value for explicitly configured older models.
if GPT_IMAGE_MODEL.startswith(("gpt-image-2.6", "gpt-image-2.5")):
    if GPT_IMAGE_QUALITY not in {"auto", "low", "medium", "high", "xhigh", "max"}:
        GPT_IMAGE_QUALITY = "max"
else:
    if GPT_IMAGE_QUALITY not in {"auto", "low", "medium", "high"}:
        GPT_IMAGE_QUALITY = "high"
if GPT_IMAGE_COMPLEXITY not in {"low", "medium", "high"}:
    GPT_IMAGE_COMPLEXITY = "high"

# Стандартные тарифы модели за 1 млн токенов.
# Их можно изменить через Railway Variables.
DEFAULT_IMAGE_INPUT_RATE = 8.0
DEFAULT_TEXT_INPUT_RATE = 5.0
DEFAULT_IMAGE_OUTPUT_RATE = 30.0

BLOCKED_STEMS = (
    "nude", "naked", "topless", "nsfw", "porn",
    "erotic", "sexual", "genital", "nipple",
    "голый", "голая", "голые", "обнаж",
    "эрот", "порно", "сексуал", "интим",
)


def env_positive_float(name: str, default=None):
    raw = os.getenv(name, "").strip()

    if not raw:
        if default is None:
            raise HTTPException(
                status_code=503,
                detail=f"Не настроена переменная Railway: {name}.",
            )
        return float(default)

    try:
        value = float(raw)
    except ValueError:
        raise HTTPException(
            status_code=503,
            detail=f"Некорректное значение переменной {name}.",
        )

    if not math.isfinite(value) or value <= 0:
        raise HTTPException(
            status_code=503,
            detail=f"Переменная {name} должна быть больше нуля.",
        )

    return value


def get_pricing_config():
    return {
        "max_charge": env_positive_float("GPT_IMAGE_MAX_CHARGE_USD"),
        "image_input_rate": env_positive_float(
            "GPT_IMAGE_IMAGE_INPUT_USD_PER_1M",
            DEFAULT_IMAGE_INPUT_RATE,
        ),
        "text_input_rate": env_positive_float(
            "GPT_IMAGE_TEXT_INPUT_USD_PER_1M",
            DEFAULT_TEXT_INPUT_RATE,
        ),
        "image_output_rate": env_positive_float(
            "GPT_IMAGE_IMAGE_OUTPUT_USD_PER_1M",
            DEFAULT_IMAGE_OUTPUT_RATE,
        ),
    }


def check_consent(consent: bool):
    if not consent:
        raise HTTPException(
            status_code=400,
            detail=(
                "Подтвердите, что у вас есть права на фото "
                "и согласие людей на нём, и что на фото нет детей."
            ),
        )


def check_prompt(prompt: str) -> str:
    prompt = (prompt or "").strip()

    if len(prompt) < 3:
        raise HTTPException(
            status_code=400,
            detail="Опишите, что нужно изменить на фотографии.",
        )

    if len(prompt) > 1000:
        raise HTTPException(
            status_code=400,
            detail="Запрос длиннее 1000 символов.",
        )

    low = prompt.lower()

    if any(stem in low for stem in BLOCKED_STEMS):
        raise HTTPException(
            status_code=400,
            detail="Запрос отклонён фильтром безопасности.",
        )

    return prompt


def check_image(data: bytes, filename: str):
    """Validate an input and develop supported RAW files without downscaling."""
    filename = os.path.basename(filename or "input.jpg")
    if not data:
        raise HTTPException(status_code=400, detail="Загружен пустой файл.")
    if len(data) >= MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Размер исходного файла должен быть меньше 50 МБ.")

    if data.startswith(b"\xff\xd8\xff"):
        return data, "image/jpeg", filename if filename.lower().endswith((".jpg", ".jpeg")) else "input.jpg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return data, "image/png", filename if filename.lower().endswith(".png") else "input.png"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return data, "image/webp", filename if filename.lower().endswith(".webp") else "input.webp"

    extension = os.path.splitext(filename or "")[1].lower()
    raw_extensions = {
        ".arw", ".cr2", ".cr3", ".nef", ".raf", ".orf", ".rw2", ".dng",
        ".pef", ".srw", ".3fr", ".ari", ".bay", ".cap", ".eip", ".erf",
        ".fff", ".gpr", ".iiq", ".k25", ".kdc", ".mdc", ".mef", ".mos",
        ".mrw", ".nrw", ".obm", ".ori", ".rwl", ".x3f",
    }
    if extension not in raw_extensions:
        raise HTTPException(status_code=400, detail="Поддерживаются JPG, PNG, WEBP и RAW: ARW, CR2, CR3, NEF, RAF, ORF, RW2, DNG и другие форматы LibRaw.")

    raw = None
    try:
        import io
        import rawpy
        from PIL import Image
        raw = rawpy.RawPy()
        raw.open_buffer(io.BytesIO(data))
        raw.unpack()
        rgb = raw.postprocess(use_camera_wb=True, no_auto_bright=True, output_bps=8, half_size=False)
        developed = Image.fromarray(rgb)
        converted = b""
        # Сохраняем полное разрешение RAW. Если JPEG превышает лимит одного
        # изображения OpenAI, постепенно уменьшаем только степень сжатия,
        # не уменьшая количество пикселей.
        for jpeg_quality in (98, 96, 94, 92, 90, 88, 85):
            output = io.BytesIO()
            developed.save(
                output,
                format="JPEG",
                quality=jpeg_quality,
                subsampling=0,
                optimize=True,
            )
            converted = output.getvalue()
            if converted and len(converted) < MAX_OPENAI_SINGLE_IMAGE_BYTES:
                break
        if not converted or len(converted) >= MAX_OPENAI_SINGLE_IMAGE_BYTES:
            raise HTTPException(
                status_code=413,
                detail="Проявленный RAW-файл превышает лимит OpenAI 50 МБ даже при высококачественном JPEG-сжатии.",
            )
        return converted, "image/jpeg", os.path.splitext(filename)[0] + ".jpg"
    except HTTPException:
        raise
    except Exception as exc:
        print(f"GPT Image RAW conversion failed: {type(exc).__name__}: {exc}")
        raise HTTPException(status_code=422, detail="Не удалось проявить RAW-файл. Проверьте поддержку камеры установленной версией LibRaw.")
    finally:
        if raw is not None:
            try:
                raw.close()
            except Exception:
                pass


def recommended_output_size(image_data: bytes, fallback: str = "auto") -> str:
    """
    Подбирает размер результата GPT Image 2.6 близкий к 4K, сохраняя
    пропорции референса. Ограничения взяты из Image Generation Guide:
    край <= 3840 px, кратность 16, площадь <= 8 294 400 px.
    Для экстремальных пропорций используем auto.
    """
    if not image_data:
        return fallback

    try:
        import io
        from PIL import Image

        with Image.open(io.BytesIO(image_data)) as image:
            width, height = image.size

        if width < 1 or height < 1:
            return fallback
        aspect = width / height
        if aspect < (1 / 3) or aspect > 3:
            return fallback

        max_edge = 3840
        max_pixels = 8_294_400
        scale = min(
            max_edge / max(width, height),
            math.sqrt(max_pixels / (width * height)),
        )
        target_width = max(16, int(math.floor((width * scale) / 16) * 16))
        target_height = max(16, int(math.floor((height * scale) / 16) * 16))

        while (
            max(target_width, target_height) > max_edge
            or target_width * target_height > max_pixels
        ):
            if target_width >= target_height:
                target_width -= 16
            else:
                target_height -= 16
            if target_width < 16 or target_height < 16:
                return fallback

        if target_width * target_height < 655_360:
            return fallback

        return f"{target_width}x{target_height}"
    except Exception:
        return fallback


def check_balance(db: Session, user_id: str, max_charge: float):
    if user_id in UNLIMITED_USER_IDS:
        return

    user = get_or_create_user(db, user_id)
    balance = float(user.balance_usd or 0)

    if balance < max_charge:
        raise HTTPException(
            status_code=402,
            detail=(
                f"Для запуска нужна доступная сумма не менее "
                f"${max_charge:.2f}. Сейчас на балансе ${balance:.2f}. "
                "Фактическое списание рассчитывается после обработки "
                "по расходу OpenAI × 2."
            ),
        )


def read_token_count(value, field_name: str) -> int:
    try:
        result = int(value)
    except (TypeError, ValueError):
        raise HTTPException(
            status_code=502,
            detail=f"OpenAI не вернул корректное поле {field_name}.",
        )

    if result < 0:
        raise HTTPException(
            status_code=502,
            detail=f"OpenAI вернул некорректное поле {field_name}.",
        )

    return result


def calculate_user_price(usage: dict, pricing: dict) -> dict:
    """
    Расчёт по фактическому usage из ответа Images API.

    Используются:
    input_tokens_details.image_tokens
    input_tokens_details.text_tokens
    output_tokens_details.image_tokens
    """

    if not isinstance(usage, dict):
        raise HTTPException(
            status_code=502,
            detail="OpenAI не вернул данные о расходе токенов. Списание не выполнено.",
        )

    input_details = usage.get("input_tokens_details") or {}
    output_details = usage.get("output_tokens_details")

    if not isinstance(input_details, dict):
        raise HTTPException(
            status_code=502,
            detail="OpenAI вернул некорректные данные о входных токенах.",
        )

    image_input_tokens = read_token_count(
        input_details.get("image_tokens"),
        "input_tokens_details.image_tokens",
    )

    text_input_tokens = read_token_count(
        input_details.get("text_tokens"),
        "input_tokens_details.text_tokens",
    )

    # В Images API output_tokens_details необязателен.
    # GPT Image создаёт изображение, поэтому при отсутствии детализации
    # обязательное usage.output_tokens учитываем как image tokens.
    total_output_tokens = read_token_count(
        usage.get("output_tokens"),
        "output_tokens",
    )

    if output_details is None:
        image_output_tokens = total_output_tokens
        text_output_tokens = 0
    else:
        if not isinstance(output_details, dict):
            raise HTTPException(
                status_code=502,
                detail="OpenAI вернул некорректную детализацию выходных токенов.",
            )

        text_output_tokens = read_token_count(
            output_details.get("text_tokens", 0),
            "output_tokens_details.text_tokens",
        )

        if output_details.get("image_tokens") is None:
            image_output_tokens = total_output_tokens - text_output_tokens
        else:
            image_output_tokens = read_token_count(
                output_details.get("image_tokens"),
                "output_tokens_details.image_tokens",
            )

        if image_output_tokens < 0:
            raise HTTPException(
                status_code=502,
                detail="OpenAI вернул противоречивые данные о выходных токенах.",
            )

    if text_output_tokens:
        raise HTTPException(
            status_code=502,
            detail=(
                "Получен неожиданный тип выходных токенов. "
                "Нужно проверить тариф модели; результат не выдан."
            ),
        )

    if image_output_tokens <= 0:
        raise HTTPException(
            status_code=502,
            detail="OpenAI не вернул данные о токенах выходного изображения.",
        )

    image_input_cost = (
        image_input_tokens * pricing["image_input_rate"] / 1_000_000
    )

    text_input_cost = (
        text_input_tokens * pricing["text_input_rate"] / 1_000_000
    )

    image_output_cost = (
        image_output_tokens * pricing["image_output_rate"] / 1_000_000
    )

    provider_cost = (
        image_input_cost
        + text_input_cost
        + image_output_cost
    )

    if not math.isfinite(provider_cost) or provider_cost <= 0:
        raise HTTPException(
            status_code=502,
            detail="Не удалось рассчитать себестоимость обработки.",
        )

    # Округление вверх до 4 знаков, чтобы не занижать списание.
    user_price = math.ceil(
        provider_cost * MARKUP_MULTIPLIER * 10_000
    ) / 10_000

    return {
        "provider_cost_usd": round(provider_cost, 8),
        "price_usd": round(user_price, 4),
        "image_input_tokens": image_input_tokens,
        "text_input_tokens": text_input_tokens,
        "image_output_tokens": image_output_tokens,
    }


def call_openai(
    prompt: str,
    image_data: bytes = None,
    image_name: str = None,
    image_mime: str = None,
    reference_data: bytes = None,
    reference_name: str = None,
    reference_mime: str = None,
    image_inputs: list[dict] = None,
    mask_data: bytes = None,
    mask_name: str = "face-protection-mask.png",
    quality: str = None,
    complexity: str = None,
    size: str = None,
    safety_identifier: str = None,
) -> dict:
    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise HTTPException(
            status_code=503,
            detail="OPENAI_API_KEY не настроен на сервере.",
        )

    files = []
    if image_inputs:
        for item in image_inputs:
            files.append(("image[]", (item["name"], item["data"], item["mime"])))
    else:
        files.append(("image[]", (image_name, image_data, image_mime)))
        if reference_data:
            files.append(("image[]", (reference_name, reference_data, reference_mime)))
    if not files:
        raise HTTPException(status_code=400, detail="Не передано ни одного исходного изображения.")

    # The mask is applied to the first image[] input. Transparent mask pixels
    # are editable; opaque pixels identify the protected original face area.
    if mask_data:
        files.append(("mask", (mask_name, mask_data, "image/png")))

    headers = {
        "Authorization": f"Bearer {api_key}",
    }

    payload = {
        "model": GPT_IMAGE_MODEL,
        "prompt": prompt,
        "size": size or "auto",
        "quality": quality or GPT_IMAGE_QUALITY,
        "complexity": complexity or GPT_IMAGE_COMPLEXITY,
        "output_format": "png",
    }
    if safety_identifier:
        payload["safety_identifier"] = str(safety_identifier)[:128]

    try:
        response = requests.post(
            OPENAI_API_URL,
            headers=headers,
            data=payload,
            files=files,
            timeout=600,
        )
    except requests.exceptions.Timeout:
        raise HTTPException(
            status_code=504,
            detail="Время ожидания Images API истекло после отправки запроса. Результат и списание не подтверждены; не запускайте повторно до проверки Usage.",
        )
    except requests.exceptions.RequestException:
        raise HTTPException(
            status_code=502,
            detail="Соединение с Images API прервалось после начала запроса. Результат и списание не подтверждены; повтор запрещён до проверки Usage.",
        )

    if response.status_code == 401:
        raise HTTPException(
            status_code=503,
            detail="OpenAI отклонил API-ключ. Проверьте OPENAI_API_KEY.",
        )

    if response.status_code == 429:
        raise HTTPException(
            status_code=429,
            detail="OpenAI отклонил запрос из-за rate limit или лимита API-баланса. Запрос не повторяется автоматически.",
        )

    if 400 <= response.status_code < 500 and response.status_code != 408:
        # A concrete 4xx response is an explicit provider rejection, unlike a
        # transport timeout or 5xx. Keep it a definite failure, not UNKNOWN.
        print(
            "GPT Image API rejected request:",
            response.status_code,
            response.text[:1000],
        )
        raise HTTPException(
            status_code=422,
            detail=f"OpenAI отклонил запрос Images API (HTTP {response.status_code}): {response.text[:700]}",
        )

    if response.status_code == 408 or response.status_code >= 500:
        print(
            "GPT Image API returned an ambiguous server response:",
            response.status_code,
            response.text[:1000],
        )
        raise HTTPException(
            status_code=502,
            detail=f"OpenAI вернул неоднозначный ответ Images API (HTTP {response.status_code}). Не повторяйте запрос до проверки Usage.",
        )

    try:
        result = response.json()
        image_b64 = result["data"][0]["b64_json"]
        usage = result["usage"]

        if not image_b64:
            raise ValueError("Empty image")

        if not isinstance(usage, dict):
            raise ValueError("Missing usage")

        return {
            "image_base64": image_b64,
            "mime": "image/png",
            "usage": usage,
        }

    except (ValueError, KeyError, IndexError, TypeError):
        raise HTTPException(
            status_code=502,
            detail=(
                "OpenAI вернул неполный результат или не передал данные "
                "о расходе токенов. Списание не выполнено."
            ),
        )


@router.get("/prices")
async def realism_prices():
    try:
        pricing = get_pricing_config()
    except HTTPException:
        return {
            "configured": False,
            "model": GPT_IMAGE_MODEL,
            "price_mode": "actual_usage_x2",
        }

    return {
        "configured": bool(os.getenv("OPENAI_API_KEY")),
        "model": GPT_IMAGE_MODEL,
        "quality": GPT_IMAGE_QUALITY,
        "complexity": GPT_IMAGE_COMPLEXITY,
        "price_mode": "actual_usage_x2",
        "markup_multiplier": MARKUP_MULTIPLIER,
        "max_charge_usd": round(pricing["max_charge"], 4),
        "rates_per_1m_tokens": {
            "image_input": pricing["image_input_rate"],
            "text_input": pricing["text_input_rate"],
            "image_output": pricing["image_output_rate"],
        },
    }


@router.post("/image-edit")
async def realism_image_edit(
    image: UploadFile = File(...),
    reference: UploadFile = File(None),
    prompt: str = Form(...),
    consent: bool = Form(False),
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    check_consent(consent)
    prompt = check_prompt(prompt)

    if not os.getenv("OPENAI_API_KEY"):
        raise HTTPException(
            status_code=503,
            detail="OPENAI_API_KEY не настроен на сервере.",
        )

    pricing = get_pricing_config()

    # Предварительная проверка баланса до платного запроса OpenAI.
    check_balance(db, user_id, pricing["max_charge"])

    image_data = await image.read(MAX_UPLOAD_BYTES + 1)
    if len(image_data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Размер исходного файла превышает 50 МБ.")

    image_data, image_mime, image_name = check_image(image_data, image.filename or "input.jpg")

    reference_data = None
    reference_name = None
    reference_mime = None

    if reference is not None and reference.filename:
        reference_data = await reference.read(MAX_UPLOAD_BYTES + 1)
        if len(reference_data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Размер второго файла превышает 50 МБ.")
        reference_data, reference_mime, reference_name = check_image(reference_data, reference.filename)

    if len(image_data) + (len(reference_data) if reference_data else 0) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Подготовленные изображения вместе превышают 80 МБ. Уменьшите суммарный размер исходников без снижения их разрешения.")

    result = await asyncio.to_thread(
        call_openai,
        prompt,
        image_data,
        image_name,
        image_mime,
        reference_data,
        reference_name,
        reference_mime,
        size=recommended_output_size(reference_data or image_data),
        safety_identifier=hashlib.sha256(str(user_id).encode("utf-8")).hexdigest(),
    )

    # Рассчитываем фактическую себестоимость по usage OpenAI.
    billing = calculate_user_price(
        result["usage"],
        pricing,
    )

    price = billing["price_usd"]

    # charge_user повторно проверяет баланс и атомарно списывает сумму.
    # Если параллельный запрос изменил баланс, списание не пройдёт.
    if user_id not in UNLIMITED_USER_IDS:
        charge_feature(
            db,
            user_id,
            price,
            feature="gpt-image-edit",
            units=1,
            note="GPT Image: фактическая себестоимость × 2",
            product="create-studio",
        )

    return {
        "success": True,
        "image_base64": result["image_base64"],
        "mime": result["mime"],
        "mime_type": result["mime"],
        "price_usd": price,
        "provider_cost_usd": billing["provider_cost_usd"],
        "markup_multiplier": MARKUP_MULTIPLIER,
        "usage": {
            "image_input_tokens": billing["image_input_tokens"],
            "text_input_tokens": billing["text_input_tokens"],
            "image_output_tokens": billing["image_output_tokens"],
        },
        "model": GPT_IMAGE_MODEL,
        "quality": GPT_IMAGE_QUALITY,
        "complexity": GPT_IMAGE_COMPLEXITY,
    }
