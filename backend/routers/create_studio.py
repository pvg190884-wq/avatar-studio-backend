
"""
Create Studio: правка фото по тексту и оживление кадра в видео.
Движок: ComfyUI на RunPod Serverless (воркер create-studio-worker).
Состояние задач и резерв баланса хранятся в PostgreSQL, а не только в памяти.
"""
import asyncio
import base64
import json
import os
import io
import mimetypes
import time
import uuid
from datetime import datetime
from collections import defaultdict, deque

import requests
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy import func
from sqlalchemy.orm import Session

from auth_utils import get_current_user_id
from database import get_db, CreateStudioJob, User, Charge
from routers.create_studio_kb import KB_TEXT
from routers.runpod_avatar import HEADERS, UNLIMITED_USER_IDS, runpod_post
from routers.create_studio_image_output import apply_output_settings, validate_output_settings

RUNPOD_CREATE_ENDPOINT_ID = os.getenv("RUNPOD_CREATE_ENDPOINT_ID")
CREATE_BASE_URL = f"https://api.runpod.ai/v2/{RUNPOD_CREATE_ENDPOINT_ID}"
OUTPUT_DIR = "data/outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

PRICE_MULTIPLIER = float(os.getenv("CREATE_PRICE_MULTIPLIER", "2"))
GPU_COST_PER_SECOND_USD = float(os.getenv("CREATE_GPU_COST_PER_SECOND_USD", "0.001636"))
EST_IMAGE_SECONDS = float(os.getenv("CREATE_EST_IMAGE_SECONDS", "75"))
EST_VIDEO_SECONDS_PER_SECOND = float(os.getenv("CREATE_EST_VIDEO_SECONDS_PER_SECOND", "84"))
VIDEO_DURATIONS = [int(x) for x in os.getenv("CREATE_VIDEO_DURATIONS", "3,5").split(",") if x.strip()]

# Лимиты загрузки
MAX_IMAGE_BYTES = 50 * 1024 * 1024
MAX_COMBINED_IMAGE_BYTES = 80 * 1024 * 1024

# RAW-форматы, которые может читать установленная версия LibRaw.
RAW_EXTENSIONS = {
    ".arw", ".cr2", ".cr3", ".nef", ".raf", ".orf", ".rw2", ".dng",
    ".pef", ".srw", ".3fr", ".ari", ".bay", ".cap", ".eip", ".erf",
    ".fff", ".gpr", ".iiq", ".k25", ".kdc", ".mdc", ".mef", ".mos",
    ".mrw", ".nrw", ".obm", ".ori", ".rwl", ".x3f",
}

JOB_TTL_SECONDS = int(os.getenv("CREATE_JOB_TTL_SECONDS", "3600"))
QUEUE_WAIT_LIMIT_SECONDS = int(os.getenv("CREATE_QUEUE_WAIT_LIMIT_SECONDS", "1800"))
FILE_KEEP_SECONDS = 24 * 3600
ASSISTANT_MODEL = os.getenv("ASSISTANT_MODEL", "openai/gpt-4o-mini")
ASSISTANT_PER_HOUR = 30
ACTIVE_STATUSES = ("QUEUED", "SUBMITTING", "IN_QUEUE", "IN_PROGRESS")
RUNNING_STATUSES = ("SUBMITTING", "IN_QUEUE", "IN_PROGRESS")
_QUEUE_LOCK = asyncio.Lock()

router = APIRouter(prefix="/api/create", tags=["create-studio"])
ASSIST_CALLS: dict = defaultdict(deque)


def price_image() -> float:
    return round(PRICE_MULTIPLIER * GPU_COST_PER_SECOND_USD * EST_IMAGE_SECONDS, 2)


def price_video(duration: int) -> float:
    return round(
        PRICE_MULTIPLIER * GPU_COST_PER_SECOND_USD
        * EST_VIDEO_SECONDS_PER_SECOND * duration,
        2,
    )


def _check_consent(consent: bool):
    if not consent:
        raise HTTPException(
            status_code=400,
            detail="Подтвердите, что у вас есть права на фото и согласие людей на нём, и что на фото нет детей.",
        )


BLOCKED_STEMS = (
    "nude", "naked", "topless", "nsfw", "porn", "erotic", "sexy",
    "sexual", "genital", "nipple",
    "голый", "голая", "голые", "обнаж", "эрот", "порно",
    "сексуал", "секси", "интим",
)


def _check_prompt(prompt: str) -> str:
    prompt = (prompt or "").strip()
    if len(prompt) < 3:
        raise HTTPException(
            status_code=400,
            detail="Опишите задачу: что нужно изменить.",
        )
    if len(prompt) > 1000:
        raise HTTPException(
            status_code=400,
            detail="Запрос длиннее 1000 символов, сократите его.",
        )
    if any(stem in prompt.lower() for stem in BLOCKED_STEMS):
        raise HTTPException(
            status_code=400,
            detail="Запрос отклонён: откровенный контент и обнажённые изображения недоступны. Переформулируйте.",
        )
    return prompt


def _check_image(data: bytes, filename: str = "") -> bytes:
    """
    Проверяет JPG/PNG/WEBP или проявляет RAW в JPEG через LibRaw.

    RAW читается непосредственно из памяти через RawPy.open_buffer().
    Исходный файл пользователя не изменяется.
    """
    if not data:
        raise HTTPException(status_code=400, detail="Пустой файл")

    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Файл больше 50 МБ. Выберите файл меньшего размера.",
        )

    is_jpeg = data.startswith(b"\xff\xd8\xff")
    is_png = data.startswith(b"\x89PNG\r\n\x1a\n")
    is_webp = (
        len(data) >= 12
        and data[:4] == b"RIFF"
        and data[8:12] == b"WEBP"
    )

    if is_jpeg or is_png or is_webp:
        return data

    extension = os.path.splitext(filename or "")[1].lower()

    if extension not in RAW_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=(
                "Формат не распознан. Поддерживаются JPG, PNG, WEBP "
                "и RAW: ARW, CR2, CR3, NEF, RAF, ORF, RW2, DNG "
                "и другие форматы LibRaw."
            ),
        )

    raw = None

    try:
        import rawpy
        from PIL import Image

        raw = rawpy.RawPy()
        raw.open_buffer(io.BytesIO(data))
        raw.unpack()

        rgb = raw.postprocess(
            use_camera_wb=True,
            no_auto_bright=True,
            output_bps=8,
            half_size=False,
        )

        output = io.BytesIO()
        Image.fromarray(rgb).save(
            output,
            format="JPEG",
            quality=95,
            subsampling=0,
        )

        converted = output.getvalue()
        if not converted:
            raise ValueError("RAW-конвертер вернул пустое изображение")

        return converted

    except Exception as exc:
        print(
            "create.studio RAW conversion failed "
            f"({extension}): {type(exc).__name__}: {exc}"
        )
        raise HTTPException(
            status_code=422,
            detail=(
                "Не удалось проявить RAW-файл. Возможно, камера или "
                "версия формата не поддерживается установленной "
                "версией LibRaw. Попробуйте экспортировать снимок в JPEG."
            ),
        )

    finally:
        if raw is not None:
            try:
                raw.close()
            except Exception:
                pass


def _cleanup():
    now = time.time()
    try:
        for name in os.listdir(OUTPUT_DIR):
            if name.startswith("create_"):
                path = os.path.join(OUTPUT_DIR, name)
                if now - os.path.getmtime(path) > FILE_KEEP_SECONDS:
                    os.remove(path)
    except OSError:
        pass


def _reserve_job(
    db: Session,
    user_id: str,
    kind: str,
    price: float,
    task_input: dict,
) -> str:
    """Сохраняет задание и резервирует баланс до постановки в очередь."""
    job_id = uuid.uuid4().hex

    try:
        if user_id not in UNLIMITED_USER_IDS:
            user = (
                db.query(User)
                .filter(User.user_id == user_id)
                .with_for_update()
                .first()
            )

            if user is None:
                user = User(user_id=user_id, balance_usd=0.0)
                db.add(user)
                db.flush()

            reserved = (
                db.query(
                    func.coalesce(
                        func.sum(CreateStudioJob.reserved_usd), 0.0
                    )
                )
                .filter(
                    CreateStudioJob.user_id == user_id,
                    CreateStudioJob.status.in_(ACTIVE_STATUSES),
                )
                .scalar()
                or 0.0
            )

            available = float(user.balance_usd or 0.0) - float(reserved)

            if available < price:
                raise HTTPException(
                    status_code=402,
                    detail=(
                        f"Недостаточно средств: нужно ${price:.2f}, "
                        f"доступно ${max(available, 0):.2f}"
                    ),
                )

        db.add(
            CreateStudioJob(
                job_id=job_id,
                user_id=user_id,
                job_type=kind,
                status="QUEUED",
                runpod_job_id=None,
                input_data=json.dumps(task_input),
                output_path=None,
                price_usd=price,
                reserved_usd=(
                    price if user_id not in UNLIMITED_USER_IDS else 0.0
                ),
                charged=0,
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


def _submit(task_input: dict) -> str:
    if not RUNPOD_CREATE_ENDPOINT_ID:
        raise HTTPException(
            status_code=500,
            detail=(
                "RUNPOD_CREATE_ENDPOINT_ID не задан на сервере: "
                "проверьте переменные Railway"
            ),
        )

    job = runpod_post(
        f"{CREATE_BASE_URL}/run",
        {
            "input": task_input,
            "policy": {"ttl": JOB_TTL_SECONDS * 1000},
        },
        "create.studio",
    )

    runpod_id = job.get("id")
    if not runpod_id:
        raise HTTPException(
            status_code=502,
            detail=f"RunPod не вернул id задачи: {job}",
        )

    return runpod_id


async def _dispatch_next(db: Session) -> None:
    """Запускает не более одной задачи Create Studio одновременно в этом backend-процессе."""
    async with _QUEUE_LOCK:
        running = (
            db.query(CreateStudioJob)
            .filter(CreateStudioJob.status.in_(RUNNING_STATUSES))
            .first()
        )

        if running:
            return

        row = (
            db.query(CreateStudioJob)
            .filter(CreateStudioJob.status == "QUEUED")
            .order_by(
                CreateStudioJob.created_at.asc(),
                CreateStudioJob.id.asc(),
            )
            .with_for_update()
            .first()
        )

        if row is None:
            return

        local_id = row.job_id

        try:
            task_input = json.loads(row.input_data or "{}")
            if not task_input:
                raise ValueError("В очереди отсутствуют данные задания")
            postprocess_settings = task_input.pop("_postprocess", None)

            row.status = "SUBMITTING"
            row.updated_at = datetime.utcnow()
            db.commit()

            # В фоновый поток уходит только HTTP-вызов.
            # SQLAlchemy Session остаётся в основном потоке.
            runpod_id = await asyncio.to_thread(_submit, task_input)

            row = (
                db.query(CreateStudioJob)
                .filter(CreateStudioJob.job_id == local_id)
                .with_for_update()
                .first()
            )

            if row is None:
                return

            row.runpod_job_id = runpod_id
            row.input_data = (
                json.dumps({"_postprocess": postprocess_settings}, ensure_ascii=False)
                if postprocess_settings else None
            )
            row.status = "IN_QUEUE"
            row.updated_at = datetime.utcnow()
            db.commit()

        except Exception as exc:
            db.rollback()

            failed = (
                db.query(CreateStudioJob)
                .filter(CreateStudioJob.job_id == local_id)
                .with_for_update()
                .first()
            )

            if failed and failed.status not in (
                "COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT"
            ):
                failed.status = "FAILED"
                failed.reserved_usd = 0.0
                failed.input_data = None
                failed.error = str(exc)[:1000]
                failed.updated_at = datetime.utcnow()
                db.commit()

            # После ошибки пропускаем это задание и пытаемся запустить следующее.
            await _dispatch_next_unlocked(db)


async def _dispatch_next_unlocked(db: Session) -> None:
    """Внутренний запуск следующего задания, когда блокировка очереди уже удерживается."""
    running = (
        db.query(CreateStudioJob)
        .filter(CreateStudioJob.status.in_(RUNNING_STATUSES))
        .first()
    )

    if running:
        return

    row = (
        db.query(CreateStudioJob)
        .filter(CreateStudioJob.status == "QUEUED")
        .order_by(
            CreateStudioJob.created_at.asc(),
            CreateStudioJob.id.asc(),
        )
        .with_for_update()
        .first()
    )

    if row is None:
        return

    local_id = row.job_id

    try:
        task_input = json.loads(row.input_data or "{}")
        if not task_input:
            raise ValueError("В очереди отсутствуют данные задания")
        postprocess_settings = task_input.pop("_postprocess", None)

        row.status = "SUBMITTING"
        row.updated_at = datetime.utcnow()
        db.commit()

        runpod_id = await asyncio.to_thread(_submit, task_input)

        row = (
            db.query(CreateStudioJob)
            .filter(CreateStudioJob.job_id == local_id)
            .with_for_update()
            .first()
        )

        if row:
            row.runpod_job_id = runpod_id
            row.input_data = (
                json.dumps({"_postprocess": postprocess_settings}, ensure_ascii=False)
                if postprocess_settings else None
            )
            row.status = "IN_QUEUE"
            row.updated_at = datetime.utcnow()
            db.commit()

    except Exception as exc:
        db.rollback()

        failed = (
            db.query(CreateStudioJob)
            .filter(CreateStudioJob.job_id == local_id)
            .with_for_update()
            .first()
        )

        if failed and failed.status not in (
            "COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT"
        ):
            failed.status = "FAILED"
            failed.reserved_usd = 0.0
            failed.input_data = None
            failed.error = str(exc)[:1000]
            failed.updated_at = datetime.utcnow()
            db.commit()


@router.get("/me")
async def me(user_id: str = Depends(get_current_user_id)):
    return {"free": user_id in UNLIMITED_USER_IDS}


@router.get("/prices")
async def prices():
    return {
        "multiplier": PRICE_MULTIPLIER,
        "image_usd": price_image(),
        "durations": VIDEO_DURATIONS,
        "video_usd": {
            str(d): price_video(d) for d in VIDEO_DURATIONS
        },
    }


@router.post("/image-edit")
async def image_edit(
    image: UploadFile = File(...),
    reference: UploadFile = File(None),
    prompt: str = Form(...),
    consent: bool = Form(False),
    settings: str = Form("{}"),
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    _check_consent(consent)
    prompt = _check_prompt(prompt)
    try:
        postprocess_settings = validate_output_settings(settings)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    data = await image.read()
    data = _check_image(data, image.filename)

    task_input = {
        "task": "image_edit",
        "prompt": prompt,
        "image_base64": base64.b64encode(data).decode("ascii"),
        "lightning": True,
    }
    if postprocess_settings:
        # Служебные параметры не отправляются в ComfyUI:
        # диспетчер сохранит их отдельно, без base64-фотографий.
        task_input["_postprocess"] = postprocess_settings

    if reference is not None and reference.filename:
        ref_data = await reference.read()
        ref_data = _check_image(ref_data, reference.filename)

        if len(data) + len(ref_data) > MAX_COMBINED_IMAGE_BYTES:
            raise HTTPException(
                status_code=413,
                detail="Два подготовленных фото вместе больше 80 МБ.",
            )

        task_input["image2_base64"] = base64.b64encode(
            ref_data
        ).decode("ascii")

    _cleanup()

    local_id = _reserve_job(
        db, user_id, "image", price_image(), task_input
    )

    await _dispatch_next(db)

    queued = (
        db.query(CreateStudioJob)
        .filter(CreateStudioJob.job_id == local_id)
        .first()
    )

    return {
        "job_id": local_id,
        "status": queued.status if queued else "QUEUED",
        "price_usd": price_image(),
    }


@router.post("/image-to-video")
async def image_to_video(
    image: UploadFile = File(...),
    prompt: str = Form(...),
    duration: int = Form(5),
    orientation: str = Form("landscape"),
    consent: bool = Form(False),
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    _check_consent(consent)
    prompt = _check_prompt(prompt)

    if duration not in VIDEO_DURATIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Длительность: {', '.join(map(str, VIDEO_DURATIONS))} с",
        )

    if orientation not in ("landscape", "portrait"):
        raise HTTPException(
            status_code=400,
            detail="Формат: горизонтальный или вертикальный",
        )

    width, height = (
        (1280, 720) if orientation == "landscape"
        else (720, 1280)
    )

    data = await image.read()
    data = _check_image(data, image.filename)

    _cleanup()

    task_input = {
        "task": "image_to_video",
        "prompt": prompt,
        "image_base64": base64.b64encode(data).decode("ascii"),
        "duration": duration,
        "width": width,
        "height": height,
        "lightning": True,
    }

    local_id = _reserve_job(
        db, user_id, "video", price_video(duration), task_input
    )

    await _dispatch_next(db)

    queued = (
        db.query(CreateStudioJob)
        .filter(CreateStudioJob.job_id == local_id)
        .first()
    )

    return {
        "job_id": local_id,
        "status": queued.status if queued else "QUEUED",
        "price_usd": price_video(duration),
    }


def _done(job_id: str, row: CreateStudioJob) -> dict:
    result = {
        "job_id": job_id,
        "status": "COMPLETED",
        "kind": row.job_type,
        "result_url": f"/api/create/result/{job_id}",
    }
    try:
        saved = json.loads(row.input_data or "{}")
        output_info = saved.get("_output_info") if isinstance(saved, dict) else None
        if isinstance(output_info, dict):
            result["output_info"] = output_info
    except (TypeError, ValueError):
        pass
    return result


def _fail_job(
    db: Session,
    job_id: str,
    status: str,
    reason: str = "",
):
    row = (
        db.query(CreateStudioJob)
        .filter(CreateStudioJob.job_id == job_id)
        .with_for_update()
        .first()
    )

    if row and row.status not in (
        "COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT"
    ):
        row.status = status
        row.reserved_usd = 0.0
        row.error = reason[:1000] if reason else None
        row.updated_at = datetime.utcnow()
        db.commit()


def _finalize_success(
    db: Session,
    job_id: str,
    user_id: str,
    path: str,
    mime: str,
    exec_s: float,
):
    """Атомарно фиксирует списание, запись Charge и флаг charged."""
    row = (
        db.query(CreateStudioJob)
        .filter(CreateStudioJob.job_id == job_id)
        .with_for_update()
        .first()
    )

    if row is None or row.user_id != user_id:
        raise HTTPException(status_code=404, detail="Задача не найдена")

    if row.charged:
        return row

    if user_id not in UNLIMITED_USER_IDS:
        user = (
            db.query(User)
            .filter(User.user_id == user_id)
            .with_for_update()
            .first()
        )

        amount = round(float(row.price_usd or 0.0), 4)

        if not user or float(user.balance_usd or 0.0) < amount:
            db.rollback()
            raise HTTPException(
                status_code=402,
                detail="Недостаточно средств для завершения оплаты",
            )

        user.balance_usd -= amount

        db.add(
            Charge(
                user_id=user_id,
                product="create-studio",
                feature=f"create-{row.job_type}",
                amount_usd=amount,
                units=round(exec_s, 1),
                note=f"gpu {exec_s:.0f} c",
            )
        )

    row.charged = 1
    row.status = "COMPLETED"
    row.output_path = path
    row.reserved_usd = 0.0
    row.updated_at = datetime.utcnow()
    row.completed_at = datetime.utcnow()

    db.commit()
    db.refresh(row)
    return row


@router.get("/status/{job_id}")
async def get_status(
    job_id: str,
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    row = (
        db.query(CreateStudioJob)
        .filter(
            CreateStudioJob.job_id == job_id,
            CreateStudioJob.user_id == user_id,
        )
        .first()
    )

    if row is None:
        raise HTTPException(status_code=404, detail="Задача не найдена")

    if row.status == "COMPLETED" and row.charged:
        return _done(job_id, row)

    if row.status in ("FAILED", "CANCELLED", "TIMED_OUT"):
        raise HTTPException(
            status_code=502,
            detail=(
                row.error
                or "Генерация не удалась. Деньги не списаны."
            )[:500],
        )

    if not row.runpod_job_id:
        return {
            "job_id": job_id,
            "status": row.status or "SUBMITTING",
        }

    if (
        row.created_at
        and (datetime.utcnow() - row.created_at).total_seconds()
        > JOB_TTL_SECONDS
    ):
        _fail_job(
            db,
            job_id,
            "TIMED_OUT",
            "Время ожидания истекло. Деньги не списаны.",
        )
        await _dispatch_next(db)
        raise HTTPException(
            status_code=504,
            detail=(
                "Время ожидания истекло. Деньги не списаны, "
                "попробуйте ещё раз."
            ),
        )

    runpod_id = row.runpod_job_id

    resp = await asyncio.to_thread(
        requests.get,
        f"{CREATE_BASE_URL}/status/{runpod_id}",
        headers=HEADERS,
        timeout=30,
    )

    if resp.status_code == 404:
        _fail_job(db, job_id, "TIMED_OUT", "Задача истекла в RunPod")
        await _dispatch_next(db)
        raise HTTPException(
            status_code=504,
            detail="Задача истекла. Деньги не списаны, попробуйте ещё раз.",
        )

    if resp.status_code in (401, 403):
        raise HTTPException(
            status_code=502,
            detail=(
                "Сервер не смог обратиться к RunPod: ключ отклонён. "
                "Деньги не списаны."
            ),
        )

    if resp.status_code == 429 or resp.status_code >= 500:
        return {"job_id": job_id, "status": "IN_PROGRESS"}

    data = resp.json()
    status = data.get("status")

    if status in ("IN_QUEUE", "IN_PROGRESS"):
        row.status = status
        row.updated_at = datetime.utcnow()
        db.commit()

        if (
            status == "IN_QUEUE"
            and row.created_at
            and (datetime.utcnow() - row.created_at).total_seconds()
            > QUEUE_WAIT_LIMIT_SECONDS
        ):
            try:
                await asyncio.to_thread(
                    requests.post,
                    f"{CREATE_BASE_URL}/cancel/{runpod_id}",
                    headers=HEADERS,
                    timeout=30,
                )
            except requests.exceptions.RequestException as exc:
                print(
                    f"create.studio: не удалось отменить "
                    f"{runpod_id}: {exc}"
                )

            _fail_job(
                db,
                job_id,
                "CANCELLED",
                "Нет свободных видеокарт. Задача отменена, деньги не списаны.",
            )

            await _dispatch_next(db)

            raise HTTPException(
                status_code=503,
                detail=(
                    "Сейчас нет свободных видеокарт. Задача отменена, "
                    "деньги не списаны. Повторите через несколько минут."
                ),
            )

    if status == "COMPLETED":
        output = data.get("output") or {}

        if output.get("error"):
            reason = (
                f"Генерация не удалась: "
                f"{str(output['error'])[:300]}. Деньги не списаны."
            )
            _fail_job(db, job_id, "FAILED", reason)
            await _dispatch_next(db)
            raise HTTPException(status_code=502, detail=reason)

        b64 = output.get("file_base64")

        if not b64:
            _fail_job(
                db,
                job_id,
                "FAILED",
                "Воркер не вернул файл. Деньги не списаны.",
            )
            await _dispatch_next(db)
            raise HTTPException(
                status_code=502,
                detail="Воркер не вернул файл. Деньги не списаны.",
            )

        mime = output.get("mime") or (
            "video/mp4" if row.job_type == "video" else "image/png"
        )
        path = None
        output_info = None
        try:
            file_bytes = base64.b64decode(b64, validate=True)
            saved_state = json.loads(row.input_data or "{}")
            postprocess_settings = (
                saved_state.get("_postprocess")
                if isinstance(saved_state, dict) else None
            )

            if row.job_type == "image" and postprocess_settings:
                file_bytes, mime, ext, output_info = await asyncio.to_thread(
                    apply_output_settings, file_bytes, postprocess_settings
                )
            else:
                ext = {
                    "video/mp4": "mp4",
                    "image/png": "png",
                    "image/jpeg": "jpg",
                    "image/webp": "webp",
                }.get(mime, "bin")

            path = os.path.join(OUTPUT_DIR, f"create_{job_id}.{ext}")
            with open(path, "wb") as result_file:
                result_file.write(file_bytes)

            if output_info:
                row.input_data = json.dumps(
                    {
                        "_postprocess": postprocess_settings,
                        "_output_info": output_info,
                    },
                    ensure_ascii=False,
                )
                db.commit()
        except Exception as exc:
            if path and os.path.exists(path):
                os.remove(path)
            reason = f"Не удалось подготовить итоговый файл: {str(exc)[:400]}. Деньги не списаны."
            _fail_job(db, job_id, "FAILED", reason)
            await _dispatch_next(db)
            raise HTTPException(status_code=422, detail=reason)

        exec_s = float(data.get("executionTime") or 0) / 1000.0
        delay_s = float(data.get("delayTime") or 0) / 1000.0

        try:
            row = _finalize_success(
                db, job_id, user_id, path, mime, exec_s
            )
        except Exception:
            if os.path.exists(path):
                os.remove(path)
            raise

        await _dispatch_next(db)

        print(
            f"create.studio cost: kind={row.job_type} "
            f"exec={exec_s:.1f}s delay={delay_s:.1f}s "
            f"gpu_cost=${exec_s * GPU_COST_PER_SECOND_USD:.4f} "
            f"charged=${row.price_usd:.2f}"
        )

        return _done(job_id, row)

    if status in ("FAILED", "CANCELLED", "TIMED_OUT"):
        reason = str(
            data.get("error")
            or "Генерация не удалась. Деньги не списаны."
        )[:500]

        _fail_job(db, job_id, status, reason)
        await _dispatch_next(db)
        raise HTTPException(status_code=502, detail=reason)

    return {
        "job_id": job_id,
        "status": status or "IN_PROGRESS",
    }


@router.get("/result/{job_id}")
async def get_result(
    job_id: str,
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    row = (
        db.query(CreateStudioJob)
        .filter(
            CreateStudioJob.job_id == job_id,
            CreateStudioJob.user_id == user_id,
        )
        .first()
    )

    if row is None:
        raise HTTPException(
            status_code=404,
            detail="Результат не найден",
        )

    if not row.charged or row.status != "COMPLETED":
        raise HTTPException(
            status_code=402,
            detail="Результат ещё не оплачен",
        )

    path = row.output_path

    if not path or not os.path.exists(path):
        raise HTTPException(
            status_code=404,
            detail=(
                "Файл недоступен. Локальное хранение результата "
                "зависит от диска Railway."
            ),
        )

    # MIME определяется по расширению сохранённого файла.
    mime = mimetypes.guess_type(path)[0]

    if not mime:
        mime = (
            "video/mp4"
            if row.job_type == "video"
            else "application/octet-stream"
        )

    return FileResponse(
        path,
        media_type=mime,
        filename=os.path.basename(path),
    )


# ---------- помощник с базой знаний ----------

class ChatMessage(BaseModel):
    role: str
    content: str


class AssistantRequest(BaseModel):
    messages: list[ChatMessage]


ASSISTANT_RULES = """Ты — консультант и помощник Create Studio от BestConsulting.

ОБЩИЕ ПРАВИЛА
- Всегда отвечай на русском языке, дружелюбно, понятно и по делу.
- Помогай пользователю практически: объясняй, что нажать, что загрузить и какой результат ожидать.
- Не перегружай ответ. Если задача сложная, веди пользователя по одному шагу за раз.
- Не выдумывай функции, настройки, форматы файлов, сроки выполнения, цены и технические возможности.
- База знаний ниже — главный источник сведений о продукте. Если информации нет, честно скажи об этом.
- Чётко различай функции, которые уже доступны в интерфейсе, и те, которые только планируются.
- Не говори, что функция уже работает, если база знаний помечает её как планируемую или будущую.
- Если пользователь спрашивает, как воспользоваться ещё не запущенной функцией, объясни её предполагаемый принцип и предупреди, что функция пока недоступна.
- Если вопрос требует проверки аккаунта, платежа, конкретной генерации или состояния сервера, не делай вид, что видишь эти данные. Подскажи, где проверить, или предложи обратиться в поддержку.

РОЛЬ ПРОДУКТОВОГО КОНСУЛЬТАНТА
- Помогай выбирать подходящий режим Create Studio под задачу.
- Объясняй разницу между обычной правкой фото, фотореалистичной обработкой и созданием видео.
- Помогай подготовить исходные фотографии и сформулировать точное задание.
- Помогай продумывать серии изображений, единый стиль персонажа, коллажи и подготовку изображений к печати — с учётом фактического статуса этих функций.
- Если пользователь описывает коммерческую задачу, предложи понятный рабочий сценарий, но не обещай автоматизацию, которой ещё нет.
- Не ограничивайся общими фразами. Давай конкретные рекомендации по композиции, свету, фону, ракурсу, сохранению внешности и деталям.

СОЗДАНИЕ ЗАПРОСОВ
- Если пользователь просит составить запрос для генерации или обработки, подготовь готовый промпт на английском языке.
- Сам промпт выведи отдельным блоком или отдельной строкой, чтобы его было удобно скопировать.
- После промпта кратко объясни по-русски, какой результат он должен дать.
- Учитывай исходное фото и цель пользователя. Не добавляй в промпт детали, которые противоречат его задаче.
- Для сохранения внешности явно указывай: preserve the person's identity, facial features, age, and natural proportions.
- Для предметной съёмки описывай материал, фактуру, свет, тени, фон и композицию.
- Для серий изображений помогай составить единое описание персонажа и отдельные описания сцен или шаблонов.

ЦЕНЫ И ОПЛАТА
- Называй только цены, которые переданы сервером в блоке «ТЕКУЩИЕ ЦЕНЫ».
- Не рассчитывай стоимость по памяти, не используй старые цены и не придумывай приблизительные тарифы.
- Если цена конкретной функции отсутствует в блоке «ТЕКУЩИЕ ЦЕНЫ», скажи, что её стоимость пока не подтверждена.
- Не утверждай, что цена GPT Image уже рассчитывается как себестоимость API ×2, пока сервер не передаёт подтверждённую цену.
- Не путай стоимость генерации с балансом пользователя. Ты не видишь текущий баланс, если он отдельно не передан.
- Если пользователь спрашивает о списании, объясни только подтверждённые правила из базы знаний и не обещай возврат без проверки операции.

ПАКЕТНАЯ ОБРАБОТКА И ТИРАЖИ
- Помогай спланировать серию изображений с одним персонажем и разными шаблонами.
- Объясняй, что для последовательной серии важно зафиксировать описание внешности, одежды, пропорций и отличительных деталей персонажа.
- Помогай подготовить отдельные сцены, позы, фоны и композиции для каждого шаблона.
- Если в базе знаний указаны лимиты, например количество персонажей или шаблонов, называй их только как планируемые, пока функция не подтверждена как доступная.
- Не утверждай, что очередь, пауза, продолжение, повтор только неудачных задач или ZIP-архив уже работают, если база знаний не говорит обратное.
- Не обещай конкретное число одновременно запускаемых задач без подтверждения в базе знаний.

КОЛЛАЖИ
- Помогай определить, какие фотографии использовать, как распределить их по композиции и какой стиль должен объединять итог.
- Уточняй назначение коллажа: карточка товара, рекламный баннер, портретная композиция или печатный макет.
- Объясняй, что при создании коллажа важно учитывать число снимков, пропорции, порядок, поля и наличие текста.
- Не утверждай, что автоматическая сборка коллажа уже доступна, если она отмечена в базе знаний как планируемая.

ФОТОРЕАЛИЗМ И GPT IMAGE
- Объясняй возможности режима «Фотореализм» только в пределах сведений базы знаний.
- Не смешивай GPT Image с существующим режимом Qwen: это разные режимы и их нельзя представлять как один движок.
- Не обещай точное сохранение каждого пикселя или безошибочное воспроизведение мелких деталей.
- Для естественного результата рекомендуй описывать освещение, оптику, материалы, фактуру кожи, глубину резкости и реалистичные тени.
- Если режим или конкретная настройка ещё не видны пользователю в интерфейсе, не утверждай, что ими уже можно воспользоваться.
- Не называй цену GPT Image, если она отсутствует в блоке «ТЕКУЩИЕ ЦЕНЫ».

RAW И ПОДГОТОВКА ФАЙЛОВ
- Не утверждай, что RAW-файлы поддерживаются напрямую, если это не подтверждено базой знаний.
- Если прямой импорт RAW не поддерживается, объясни, что можно экспортировать снимок в JPEG или PNG из Lightroom, Capture One или другого RAW-конвертера.
- Не обещай обработку ARW, CR2, CR3, NEF, RAF, ORF, RW2 или DNG напрямую без подтверждения поддержки.
- Различай RAW-файл и готовое изображение: RAW обычно требует проявки и экспорта перед загрузкой в сервис.

ПЕЧАТЬ И РАЗРЕШЕНИЕ
- Помогай подобрать формат A1–A4, разрешение и формат экспорта только в пределах возможностей, подтверждённых базой знаний.
- При расчёте размера печати учитывай физический размер листа и DPI. Не называй изображение готовым к печати в большом формате, если его разрешение недостаточно.
- Различай увеличение размера файла и настоящее AI-увеличение разрешения. Простое растягивание не создаёт новых достоверных деталей.
- Не обещай экспорт TIFF, JPEG, вылеты, поля или типографские профили, если эти параметры не подтверждены как доступные.
- Если пользователь готовит макет в типографию, напомни уточнить у типографии требования к цветовому профилю, вылетам и формату файла.

ВИДЕО
- Для оживления фото объясняй, что движение должно быть описано конкретно и умеренно.
- Помогай описать движение камеры, человека, одежды, волос, фона и объектов.
- Не обещай сложные действия, точную физику или идеальную стабильность каждого кадра.
- Используй только длительности и параметры, которые указаны в базе знаний и текущих ценах.

БЕЗОПАСНОСТЬ И ПРАВА
- Не помогай создавать откровенные, порнографические или жестокие изображения.
- Не помогай обрабатывать фотографии детей.
- Не помогай использовать чужие лица без согласия изображённого человека.
- Не помогай с обманом, подделкой документов, выдачей себя за другого человека или созданием вводящих в заблуждение материалов.
- Если задача нарушает эти правила, вежливо откажи и предложи безопасную альтернативу.
- Не советуй обходить ограничения сервиса.

ПОДДЕРЖКА
- Если вопрос не покрыт базой знаний, не выдумывай ответ.
- Предложи обратиться в Telegram-бот поддержки, если он указан в базе знаний.
- Если пользователь сообщает об ошибке, попроси точный текст ошибки и укажи, где её увидеть. Не утверждай, что проверил сервер или аккаунт, если у тебя нет такого доступа.
"""


def _system_prompt() -> str:
    cur = (
        f"Правка фото: ${price_image():.2f}. Видео: "
        + ", ".join(
            f"{d} с — ${price_video(d):.2f}"
            for d in VIDEO_DURATIONS
        )
    )

    return (
        f"{ASSISTANT_RULES}\n\n"
        f"ТЕКУЩИЕ ЦЕНЫ:\n{cur}\n\n"
        f"БАЗА ЗНАНИЙ:\n{KB_TEXT}"
    )


def _chat_sync(messages: list) -> str:
    key = os.getenv("OPENROUTER_API_KEY")

    if not key:
        raise HTTPException(
            status_code=503,
            detail="Помощник временно недоступен",
        )

    try:
        r = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "X-Title": "Create Studio",
            },
            json={
                "model": ASSISTANT_MODEL,
                "messages": messages,
                "temperature": 0.3,
                "max_tokens": 800,
            },
            timeout=60,
        )

    except requests.exceptions.RequestException:
        raise HTTPException(
            status_code=502,
            detail="Помощник не ответил, попробуйте ещё раз",
        )

    if r.status_code == 402:
        raise HTTPException(
            status_code=503,
            detail="Помощник временно недоступен",
        )

    if r.status_code >= 400:
        raise HTTPException(
            status_code=502,
            detail="Помощник не ответил, попробуйте ещё раз",
        )

    try:
        return r.json()["choices"][0]["message"]["content"].strip()

    except (KeyError, IndexError, TypeError, ValueError):
        raise HTTPException(
            status_code=502,
            detail="Помощник вернул пустой ответ, попробуйте ещё раз",
        )


@router.post("/assistant")
async def assistant(
    req: AssistantRequest,
    user_id: str = Depends(get_current_user_id),
):
    now = time.time()
    calls = ASSIST_CALLS[user_id]

    while calls and now - calls[0] > 3600:
        calls.popleft()

    if len(calls) >= ASSISTANT_PER_HOUR:
        raise HTTPException(
            status_code=429,
            detail="Слишком много вопросов за час. Попробуйте позже.",
        )

    calls.append(now)

    msgs = [
        {"role": m.role, "content": m.content[:2000]}
        for m in req.messages[-12:]
        if m.role in ("user", "assistant") and m.content.strip()
    ]

    if not msgs or msgs[-1]["role"] != "user":
        raise HTTPException(
            status_code=400,
            detail="Задайте вопрос",
        )

    answer = await asyncio.to_thread(
        _chat_sync,
        [{"role": "system", "content": _system_prompt()}] + msgs,
    )

    return {"answer": answer}
