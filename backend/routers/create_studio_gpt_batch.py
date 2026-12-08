"""Persistent GPT Image queue for the Create Studio "Тираж" workflow.

The queue is separate from the RunPod/Qwen queue. It stores inputs and job
state in PostgreSQL, processes one GPT Image job at a time per worker, applies
photographer export settings after generation, and charges only successful
results using actual OpenAI token usage × 2.
"""

import asyncio
import base64
import json
import hashlib
import mimetypes
import os
import uuid
from datetime import datetime, timedelta

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy import func
from sqlalchemy.orm import Session

from auth_utils import get_current_user_id
from database import Charge, GPTImageJob, SessionLocal, User, get_db
from routers.billing import get_or_create_user
from routers.create_studio import _check_consent, _check_prompt
from routers.create_studio_gpt import (
    GPT_IMAGE_COMPLEXITY,
    GPT_IMAGE_MODEL,
    GPT_IMAGE_QUALITY,
    MAX_IMAGE_BYTES,
    MAX_UPLOAD_BYTES,
    calculate_user_price,
    call_openai,
    check_image,
    recommended_output_size,
    get_pricing_config,
)
from routers.create_studio_image_output import (
    apply_output_settings,
    validate_output_settings,
)
from routers.runpod_avatar import UNLIMITED_USER_IDS


router = APIRouter(prefix="/api/create/gpt-batch", tags=["create-studio-gpt-batch"])
OUTPUT_DIR = os.getenv("CREATE_OUTPUT_DIR", "data/outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)
MAX_ACTIVE_JOBS_PER_USER = int(os.getenv("GPT_IMAGE_MAX_ACTIVE_JOBS_PER_USER", "50"))
WORKER_POLL_SECONDS = 1.0
STALE_JOB_MINUTES = int(os.getenv("GPT_IMAGE_STALE_JOB_MINUTES", "20"))
_WORKER_LOCK = asyncio.Lock()
_WORKER_TASK = None


def _read_image_upload(data: bytes, filename: str) -> dict:
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Один исходный файл не должен превышать 50 МБ.")
    prepared, mime, safe_name = check_image(data, filename or "input.jpg")
    return {"data": prepared, "mime": mime, "name": safe_name}


async def _consume_upload(upload: UploadFile) -> dict:
    data = await upload.read(MAX_UPLOAD_BYTES + 1)
    if not data:
        raise HTTPException(status_code=400, detail=f"Файл {upload.filename or ''} пуст.")
    return _read_image_upload(data, upload.filename or "input.jpg")


def _reserve_and_create_job(
    db: Session,
    user_id: str,
    job_kind: str,
    prompt: str,
    images: list[dict],
    settings: dict | None,
    pricing: dict,
) -> str:
    job_id = uuid.uuid4().hex
    reserve_amount = float(pricing["max_charge"])

    try:
        active_count = (
            db.query(func.count(GPTImageJob.id))
            .filter(
                GPTImageJob.user_id == user_id,
                GPTImageJob.status.in_(("QUEUED", "IN_PROGRESS")),
            )
            .scalar()
            or 0
        )
        if active_count >= MAX_ACTIVE_JOBS_PER_USER:
            raise HTTPException(
                status_code=429,
                detail=f"У вас уже {active_count} активных GPT-заданий. Дождитесь завершения части очереди.",
            )

        reserved_usd = 0.0
        if user_id not in UNLIMITED_USER_IDS:
            user = get_or_create_user(db, user_id)
            user = (
                db.query(User)
                .filter(User.user_id == user_id)
                .with_for_update()
                .first()
            )
            total_reserved = (
                db.query(func.coalesce(func.sum(GPTImageJob.reserved_usd), 0.0))
                .filter(
                    GPTImageJob.user_id == user_id,
                    GPTImageJob.status.in_(("QUEUED", "IN_PROGRESS")),
                )
                .scalar()
                or 0.0
            )
            available = float(user.balance_usd or 0.0) - float(total_reserved)
            if available < reserve_amount:
                raise HTTPException(
                    status_code=402,
                    detail=(
                        f"Для запуска одного GPT-задания требуется резерв ${reserve_amount:.2f}. "
                        f"Доступно с учётом уже поставленных задач: ${max(available, 0):.2f}. "
                        "Фактическое списание будет рассчитано после генерации по расходу OpenAI × 2."
                    ),
                )
            reserved_usd = reserve_amount

        payload = {
            "prompt": prompt,
            "images": [
                {
                    "name": item["name"],
                    "mime": item["mime"],
                    "data": base64.b64encode(item["data"]).decode("ascii"),
                }
                for item in images
            ],
            "settings": settings,
            "quality": GPT_IMAGE_QUALITY,
            "complexity": GPT_IMAGE_COMPLEXITY,
        }
        db.add(
            GPTImageJob(
                job_id=job_id,
                user_id=user_id,
                job_kind=job_kind,
                status="QUEUED",
                input_data=json.dumps(payload, ensure_ascii=False),
                output_path=None,
                output_mime=None,
                output_info=None,
                price_usd=0.0,
                provider_cost_usd=0.0,
                reserved_usd=reserved_usd,
                charged=0,
                usage_data=None,
                error=None,
                created_at=datetime.utcnow(),
                updated_at=datetime.utcnow(),
            )
        )
        db.commit()
        return job_id
    except Exception:
        db.rollback()
        raise


@router.get("/prices")
async def gpt_batch_prices():
    pricing = get_pricing_config()
    return {
        "configured": bool(os.getenv("OPENAI_API_KEY")),
        "model": GPT_IMAGE_MODEL,
        "quality": GPT_IMAGE_QUALITY,
        "complexity": GPT_IMAGE_COMPLEXITY,
        "price_mode": "actual_usage_x2",
        "max_charge_usd_per_job": round(pricing["max_charge"], 4),
        "rates_per_1m_tokens": {
            "image_input": pricing["image_input_rate"],
            "text_input": pricing["text_input_rate"],
            "image_output": pricing["image_output_rate"],
        },
    }


@router.post("/jobs")
async def enqueue_gpt_image_job(
    image: UploadFile = File(None),
    reference: UploadFile = File(None),
    source_images: list[UploadFile] = File(None),
    prompt: str = Form(...),
    consent: bool = Form(False),
    settings: str = Form("{}"),
    job_kind: str = Form("template"),
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    if not os.getenv("OPENAI_API_KEY"):
        raise HTTPException(status_code=503, detail="OPENAI_API_KEY не настроен на сервере.")

    _check_consent(consent)
    prompt = _check_prompt(prompt)
    pricing = get_pricing_config()

    if job_kind not in {"collage", "template"}:
        raise HTTPException(status_code=400, detail="Неизвестный тип GPT Image задания.")

    images = []
    if job_kind == "collage":
        if image is not None and image.filename:
            raise HTTPException(status_code=400, detail="Для коллажа используйте поле source_images.")
        if not source_images or len(source_images) > 5:
            raise HTTPException(status_code=400, detail="Для референса персонажа загрузите от 1 до 5 исходных фотографий.")
        for upload in source_images:
            if upload and upload.filename:
                images.append(await _consume_upload(upload))
        if not images:
            raise HTTPException(status_code=400, detail="Не получены исходные фотографии персонажа.")
        output_settings = None
    else:
        if image is None or not image.filename:
            raise HTTPException(status_code=400, detail="Не загружено фото личности персонажа.")
        if reference is None or not reference.filename:
            raise HTTPException(status_code=400, detail="Не загружено изображение сцены шаблона.")
        images.append(await _consume_upload(image))
        images.append(await _consume_upload(reference))
        try:
            output_settings = validate_output_settings(settings)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    combined_size = sum(len(item["data"]) for item in images)
    if combined_size > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Подготовленные изображения вместе превышают 80 МБ. Не изменяйте разрешение; при необходимости экспортируйте исходники в JPEG с более высоким коэффициентом сжатия.",
        )

    job_id = _reserve_and_create_job(
        db=db,
        user_id=user_id,
        job_kind=job_kind,
        prompt=prompt,
        images=images,
        settings=output_settings,
        pricing=pricing,
    )
    return {"job_id": job_id, "status": "QUEUED", "model": GPT_IMAGE_MODEL}


def _mark_failed(db: Session, row: GPTImageJob, reason: str) -> None:
    current = db.query(GPTImageJob).filter(GPTImageJob.job_id == row.job_id).with_for_update().first()
    if current is None or current.status == "COMPLETED":
        return
    current.status = "FAILED"
    current.reserved_usd = 0.0
    current.input_data = None
    current.error = (reason or "GPT Image generation failed")[:1500]
    current.updated_at = datetime.utcnow()
    db.commit()


def _finish_success(
    db: Session,
    job_id: str,
    user_id: str,
    output_path: str,
    output_mime: str,
    billing: dict,
    output_info: dict | None = None,
) -> GPTImageJob:
    row = (
        db.query(GPTImageJob)
        .filter(GPTImageJob.job_id == job_id)
        .with_for_update()
        .first()
    )
    if row is None or row.user_id != user_id:
        raise RuntimeError("GPT Image job disappeared before finalization")
    if row.charged:
        return row

    price = float(billing["price_usd"])
    if user_id not in UNLIMITED_USER_IDS:
        user = (
            db.query(User)
            .filter(User.user_id == user_id)
            .with_for_update()
            .first()
        )
        other_reserved = (
            db.query(func.coalesce(func.sum(GPTImageJob.reserved_usd), 0.0))
            .filter(
                GPTImageJob.user_id == user_id,
                GPTImageJob.status.in_(("QUEUED", "IN_PROGRESS")),
                GPTImageJob.job_id != job_id,
            )
            .scalar()
            or 0.0
        )
        available = float(user.balance_usd or 0.0) - float(other_reserved) if user else 0.0
        if not user or available + 1e-9 < price:
            raise HTTPException(
                status_code=402,
                detail=(
                    f"Генерация выполнена, но доступного остатка недостаточно для оплаты ${price:.4f}. "
                    "Задание не выдано и внутренний баланс не списан. Пополните баланс и повторите генерацию."
                ),
            )
        user.balance_usd = float(user.balance_usd or 0.0) - price
        token_note = (
            f"GPT Image 2.6 Sunburst; себестоимость ${billing['provider_cost_usd']:.6f}; "
            f"markup ×2; image input {billing['image_input_tokens']}; "
            f"text input {billing['text_input_tokens']}; image output {billing['image_output_tokens']}"
        )
        db.add(
            Charge(
                user_id=user_id,
                product="create-studio",
                feature="gpt-image-collage" if row.job_kind == "collage" else "gpt-image-template",
                amount_usd=price,
                units=1,
                note=token_note[:500],
            )
        )

    row.price_usd = price
    row.provider_cost_usd = float(billing["provider_cost_usd"])
    row.usage_data = json.dumps(
        {
            "image_input_tokens": billing["image_input_tokens"],
            "text_input_tokens": billing["text_input_tokens"],
            "image_output_tokens": billing["image_output_tokens"],
        },
        ensure_ascii=False,
    )
    row.output_path = output_path
    row.output_mime = output_mime
    row.output_info = json.dumps(output_info, ensure_ascii=False) if output_info else None
    row.input_data = None
    row.reserved_usd = 0.0
    row.charged = 1
    row.status = "COMPLETED"
    row.error = None
    row.updated_at = datetime.utcnow()
    row.completed_at = datetime.utcnow()
    db.commit()
    db.refresh(row)
    return row


async def _process_one_job() -> bool:
    async with _WORKER_LOCK:
        db = SessionLocal()
        try:
            row = (
                db.query(GPTImageJob)
                .filter(GPTImageJob.status == "QUEUED")
                .order_by(GPTImageJob.created_at.asc(), GPTImageJob.id.asc())
                .with_for_update(skip_locked=True)
                .first()
            )
            if row is None:
                return False

            job_id = row.job_id
            user_id = row.user_id
            try:
                payload = json.loads(row.input_data or "{}")
                prompt = payload["prompt"]
                image_inputs = [
                    {
                        "name": item["name"],
                        "mime": item["mime"],
                        "data": base64.b64decode(item["data"], validate=True),
                    }
                    for item in payload["images"]
                ]
                settings = payload.get("settings")
                quality = payload.get("quality", GPT_IMAGE_QUALITY)
                complexity = payload.get("complexity", GPT_IMAGE_COMPLEXITY)
                if not image_inputs:
                    raise ValueError("В задании нет исходных изображений.")
                row.status = "IN_PROGRESS"
                row.started_at = datetime.utcnow()
                row.updated_at = datetime.utcnow()
                db.commit()
            except Exception as exc:
                db.rollback()
                failed = db.query(GPTImageJob).filter(GPTImageJob.job_id == job_id).first()
                if failed:
                    _mark_failed(db, failed, f"Не удалось прочитать данные задания: {exc}")
                return True

            try:
                # Референс персонажа собирается на почти 4K листе 3:2.
                # Для шаблонов соотношение сторон и размер результата
                # рассчитываются по сцене (второе изображение).
                output_size = (
                    "3520x2352"
                    if row.job_kind == "collage"
                    else recommended_output_size(image_inputs[-1]["data"])
                )
                result = await asyncio.to_thread(
                    call_openai,
                    prompt,
                    image_inputs=image_inputs,
                    quality=quality,
                    complexity=complexity,
                    size=output_size,
                    safety_identifier=hashlib.sha256(str(user_id).encode("utf-8")).hexdigest(),
                )
                billing = calculate_user_price(result["usage"], get_pricing_config())
                image_bytes = base64.b64decode(result["image_base64"], validate=True)
                mime = result.get("mime") or "image/png"
                output_info = None
                if settings:
                    image_bytes, mime, extension, output_info = await asyncio.to_thread(
                        apply_output_settings, image_bytes, settings
                    )
                else:
                    extension = "png"

                file_path = os.path.join(OUTPUT_DIR, f"gpt_create_{job_id}.{extension}")
                with open(file_path, "wb") as handle:
                    handle.write(image_bytes)

                try:
                    finished = _finish_success(
                        db, job_id, user_id, file_path, mime, billing, output_info=output_info
                    )
                except Exception:
                    if os.path.exists(file_path):
                        os.remove(file_path)
                    raise

                print(
                    f"gpt-image queue completed: job={job_id} kind={finished.job_kind} "
                    f"model={GPT_IMAGE_MODEL} quality={quality} complexity={complexity} size={output_size} "
                    f"provider_cost=${billing['provider_cost_usd']:.6f} price=${billing['price_usd']:.4f}"
                )
            except HTTPException as exc:
                db.rollback()
                failed = db.query(GPTImageJob).filter(GPTImageJob.job_id == job_id).first()
                if failed:
                    _mark_failed(db, failed, exc.detail or "OpenAI processing failed")
            except Exception as exc:
                db.rollback()
                print(f"GPT Image queue job {job_id} failed: {type(exc).__name__}: {exc}")
                failed = db.query(GPTImageJob).filter(GPTImageJob.job_id == job_id).first()
                if failed:
                    _mark_failed(db, failed, f"Ошибка GPT Image: {type(exc).__name__}: {exc}")
            return True
        finally:
            db.close()


async def _worker_loop():
    while True:
        try:
            processed = await _process_one_job()
            if not processed:
                await asyncio.sleep(WORKER_POLL_SECONDS)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            print(f"GPT Image worker loop error: {type(exc).__name__}: {exc}")
            await asyncio.sleep(2.0)


async def start_gpt_image_worker():
    global _WORKER_TASK
    if _WORKER_TASK is not None and not _WORKER_TASK.done():
        return
    db = SessionLocal()
    try:
        stale_before = datetime.utcnow() - timedelta(minutes=STALE_JOB_MINUTES)
        stale_rows = (
            db.query(GPTImageJob)
            .filter(
                GPTImageJob.status == "IN_PROGRESS",
                GPTImageJob.updated_at < stale_before,
            )
            .all()
        )
        for row in stale_rows:
            _mark_failed(
                db,
                row,
                "Backend был перезапущен во время обращения к OpenAI. Автоповтор отключён, чтобы не создавать повторную платную генерацию. Проверьте API-расход и отправьте задание повторно вручную.",
            )
    finally:
        db.close()
    _WORKER_TASK = asyncio.create_task(_worker_loop(), name="gpt-image-queue-worker")


async def stop_gpt_image_worker():
    global _WORKER_TASK
    if _WORKER_TASK is None:
        return
    _WORKER_TASK.cancel()
    try:
        await _WORKER_TASK
    except asyncio.CancelledError:
        pass
    _WORKER_TASK = None


@router.get("/status/{job_id}")
async def gpt_image_job_status(
    job_id: str,
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    row = (
        db.query(GPTImageJob)
        .filter(GPTImageJob.job_id == job_id, GPTImageJob.user_id == user_id)
        .first()
    )
    if row is None:
        raise HTTPException(status_code=404, detail="GPT Image задание не найдено.")
    output_info = None
    if row.output_info:
        try:
            output_info = json.loads(row.output_info)
        except (TypeError, ValueError):
            output_info = None
    return {
        "job_id": row.job_id,
        "status": row.status,
        "error": row.error,
        "detail": row.error,
        "output_info": output_info,
        "price_usd": round(float(row.price_usd or 0.0), 4) if row.status == "COMPLETED" else None,
        "provider_cost_usd": round(float(row.provider_cost_usd or 0.0), 6) if row.status == "COMPLETED" else None,
        "model": GPT_IMAGE_MODEL,
        "quality": GPT_IMAGE_QUALITY,
        "complexity": GPT_IMAGE_COMPLEXITY,
    }


@router.get("/result/{job_id}")
async def gpt_image_job_result(
    job_id: str,
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    row = (
        db.query(GPTImageJob)
        .filter(GPTImageJob.job_id == job_id, GPTImageJob.user_id == user_id)
        .first()
    )
    if row is None:
        raise HTTPException(status_code=404, detail="GPT Image результат не найден.")
    if row.status != "COMPLETED" or not row.charged:
        raise HTTPException(status_code=402, detail="GPT Image результат ещё не завершён или не оплачен.")
    if not row.output_path or not os.path.exists(row.output_path):
        raise HTTPException(status_code=404, detail="Файл результата недоступен. Проверьте постоянное хранилище Railway.")
    extension = os.path.splitext(row.output_path)[1].lower()
    return FileResponse(
        row.output_path,
        media_type=row.output_mime or mimetypes.guess_type(row.output_path)[0] or "application/octet-stream",
        filename=f"create-studio-gpt-{job_id}{extension}",
    )
