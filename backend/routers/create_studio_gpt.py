
"""
Отдельный GPT Image-маршрут для раздела «Фотореализм».
Существующие Qwen/Wan и RunPod-маршруты не изменяет.

Переменные Railway:
OPENAI_API_KEY       — секретный ключ OpenAI
GPT_IMAGE_MODEL      — модель GPT Image
GPT_IMAGE_PRICE_USD  — цена одной успешной генерации в долларах
"""

import os
import base64
import asyncio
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
)

MAX_IMAGE_BYTES = 20 * 1024 * 1024

BLOCKED_STEMS = (
    "nude", "naked", "topless", "nsfw", "porn",
    "erotic", "sexual", "genital", "nipple",
    "голый", "голая", "голые", "обнаж",
    "эрот", "порно", "сексуал", "интим",
)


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


def get_price() -> float:
    raw_price = os.getenv("GPT_IMAGE_PRICE_USD", "").strip()

    if not raw_price:
        raise HTTPException(
            status_code=503,
            detail="Цена GPT Image ещё не настроена на сервере.",
        )

    try:
        price = float(raw_price)
    except ValueError:
        raise HTTPException(
            status_code=503,
            detail="Некорректная настройка цены GPT Image.",
        )

    if price <= 0:
        raise HTTPException(
            status_code=503,
            detail="Цена GPT Image должна быть больше нуля.",
        )

    return round(price, 4)


def check_balance(db: Session, user_id: str, price: float):
    if user_id in UNLIMITED_USER_IDS:
        return

    user = get_or_create_user(db, user_id)
    balance = float(user.balance_usd or 0)

    if balance < price:
        raise HTTPException(
            status_code=402,
            detail=(
                f"Недостаточно средств. "
                f"Нужно ${price:.2f}, доступно ${balance:.2f}."
            ),
        )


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

        if not image_b64:
            raise ValueError("Empty image")

        return {
            "image_base64": image_b64,
            "mime": "image/png",
        }

    except (ValueError, KeyError, IndexError, TypeError):
        raise HTTPException(
            status_code=502,
            detail="OpenAI вернул некорректный результат.",
        )


@router.get("/prices")
async def realism_prices():
    raw_price = os.getenv("GPT_IMAGE_PRICE_USD", "").strip()

    if not raw_price:
        return {
            "configured": False,
            "model": GPT_IMAGE_MODEL,
        }

    try:
        price = float(raw_price)
    except ValueError:
        return {
            "configured": False,
            "model": GPT_IMAGE_MODEL,
        }

    return {
        "configured": price > 0,
        "price_usd": round(price, 4),
        "model": GPT_IMAGE_MODEL,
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

    price = get_price()
    check_balance(db, user_id, price)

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

    if user_id not in UNLIMITED_USER_IDS:
        charge_feature(
            db,
            user_id,
            price,
            feature="gpt-image-edit",
            units=1,
            note="GPT Image: фотореалистичная обработка",
            product="create-studio",
        )

    return {
        "success": True,
        "image_base64": result["image_base64"],
        "mime": result["mime"],
        "price_usd": price,
        "model": GPT_IMAGE_MODEL,
    }
