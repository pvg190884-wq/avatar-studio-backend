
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
MAX_IMAGE_BYTES = 20 * 1024 * 1024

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
    if not data:
        raise HTTPException(
            status_code=400,
            detail="Загружен пустой файл.",
        )

    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Размер фотографии превышает 20 МБ.",
        )

    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg", "input.jpg"

    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png", "input.png"

    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp", "input.webp"

    raise HTTPException(
        status_code=400,
        detail="Поддерживаются JPG, PNG и WEBP.",
    )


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
    image_data: bytes,
    image_name: str,
    image_mime: str,
    reference_data: bytes = None,
    reference_name: str = None,
    reference_mime: str = None,
) -> dict:
    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise HTTPException(
            status_code=503,
            detail="OPENAI_API_KEY не настроен на сервере.",
        )

    files = [
        (
            "image[]",
            (image_name, image_data, image_mime),
        )
    ]

    if reference_data:
        files.append(
            (
                "image[]",
                (
                    reference_name,
                    reference_data,
                    reference_mime,
                ),
            )
        )

    headers = {
        "Authorization": f"Bearer {api_key}",
    }

    payload = {
        "model": GPT_IMAGE_MODEL,
        "prompt": prompt,
        "size": "auto",
        "quality": "high",
        "output_format": "png",
    }

    try:
        response = requests.post(
            OPENAI_API_URL,
            headers=headers,
            data=payload,
            files=files,
            timeout=300,
        )
    except requests.exceptions.Timeout:
        raise HTTPException(
            status_code=504,
            detail="GPT Image не ответил вовремя. Попробуйте ещё раз.",
        )
    except requests.exceptions.RequestException:
        raise HTTPException(
            status_code=502,
            detail="Не удалось связаться с OpenAI.",
        )

    if response.status_code == 401:
        raise HTTPException(
            status_code=503,
            detail="OpenAI отклонил API-ключ. Проверьте OPENAI_API_KEY.",
        )

    if response.status_code == 429:
        raise HTTPException(
            status_code=503,
            detail="Лимит запросов OpenAI или API-баланс исчерпан.",
        )

    if response.status_code >= 400:
        print(
            "GPT Image API error:",
            response.status_code,
            response.text[:1000],
        )
        raise HTTPException(
            status_code=502,
            detail="OpenAI не смог обработать фотографию. Деньги не списаны.",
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

    image_data = await image.read()

    image_mime, image_name = check_image(
        image_data,
        image.filename or "input.jpg",
    )

    reference_data = None
    reference_name = None
    reference_mime = None

    if reference is not None and reference.filename:
        reference_data = await reference.read()

        reference_mime, reference_name = check_image(
            reference_data,
            reference.filename,
        )

        if len(image_data) + len(reference_data) > MAX_IMAGE_BYTES:
            raise HTTPException(
                status_code=413,
                detail="Два изображения вместе превышают 20 МБ.",
            )

    result = await asyncio.to_thread(
        call_openai,
        prompt,
        image_data,
        image_name,
        image_mime,
        reference_data,
        reference_name,
        reference_mime,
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
        "price_usd": price,
        "provider_cost_usd": billing["provider_cost_usd"],
        "markup_multiplier": MARKUP_MULTIPLIER,
        "usage": {
            "image_input_tokens": billing["image_input_tokens"],
            "text_input_tokens": billing["text_input_tokens"],
            "image_output_tokens": billing["image_output_tokens"],
        },
        "model": GPT_IMAGE_MODEL,
    }
