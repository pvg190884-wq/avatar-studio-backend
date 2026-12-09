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
import io
import mimetypes
import os
import time
import tempfile
import uuid
from datetime import datetime, timedelta

import requests

from fastapi import APIRouter, BackgroundTasks, Body, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy import func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from auth_utils import get_current_user_id
from database import (
    Charge, GPTContactSheetChunk, GPTContactSheetUpload, GPTImageBatch, GPTImageJob,
    SessionLocal, User, get_db,
)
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
    PRINT_SIZES_MM,
    MAX_OUTPUT_PIXELS,
    apply_output_settings,
    validate_output_settings,
)
from routers.runpod_avatar import UNLIMITED_USER_IDS


router = APIRouter(prefix="/api/create/gpt-batch", tags=["create-studio-gpt-batch"])
OUTPUT_DIR = os.getenv("CREATE_OUTPUT_DIR", "data/outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)
MAX_ACTIVE_JOBS_PER_USER = int(os.getenv("GPT_IMAGE_MAX_ACTIVE_JOBS_PER_USER", "50"))
WORKER_POLL_SECONDS = 1.0
OPENAI_BATCH_POLL_SECONDS = max(15, int(os.getenv("GPT_IMAGE_BATCH_POLL_SECONDS", "30")))
OPENAI_BATCH_ENABLED = os.getenv("GPT_IMAGE_OPENAI_BATCH_ENABLED", "true").strip().lower() not in {"0", "false", "no", "off"}
OPENAI_API_ROOT = "https://api.openai.com/v1"
ACTIVE_JOB_STATUSES = ("QUEUED", "IN_PROGRESS", "BATCH_PREPARING", "BATCH_SUBMITTED", "BATCH_IN_PROGRESS", "BATCH_SUBMISSION_UNKNOWN")
_LAST_BATCH_POLL = 0.0
STALE_JOB_MINUTES = int(os.getenv("GPT_IMAGE_STALE_JOB_MINUTES", "20"))
_WORKER_LOCK = asyncio.Lock()
_WORKER_TASK = None

# Contact-sheet upload receives only small JPEG/PNG/WebP previews prepared in
# the browser. RAW originals never traverse this endpoint, avoiding long Railway
# request uploads. Original RAW files remain available to template-generation jobs.
CONTACT_SHEET_CHUNK_BYTES = int(os.getenv("GPT_CONTACT_SHEET_CHUNK_BYTES", str(4 * 1024 * 1024)))
CONTACT_SHEET_CHUNK_BYTES = min(max(CONTACT_SHEET_CHUNK_BYTES, 1 * 1024 * 1024), 8 * 1024 * 1024)
CONTACT_SHEET_MAX_TOTAL_BYTES = 150 * 1024 * 1024
CONTACT_SHEET_MAX_FILES = 5
CONTACT_SHEET_UPLOAD_TTL_HOURS = 48
CONTACT_SHEET_RAW_EXTENSIONS = {
    ".arw", ".cr2", ".cr3", ".nef", ".raf", ".orf", ".rw2", ".dng",
    ".pef", ".srw", ".3fr", ".ari", ".bay", ".cap", ".eip", ".erf",
    ".fff", ".gpr", ".iiq", ".k25", ".kdc", ".mdc", ".mef", ".mos",
    ".mrw", ".nrw", ".obm", ".ori", ".rwl", ".x3f",
}
CONTACT_SHEET_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

# These server-side instructions are appended after the editable template prompt.
# The original portrait is authoritative; identity boards are supplementary only.
FACE_IDENTITY_LOCK_WITH_BOARD = """

ОБЯЗАТЕЛЬНЫЙ ПРИОРИТЕТ — СОХРАНЕНИЕ ЛИЧНОСТИ. Изображение 1 — оригинальная фотография выбранного главного фото; это абсолютный и главный источник лица. Изображение 2 — дополнительный эталон/контактный лист того же человека; он подтверждает внешность, но не имеет права переопределять оригинальное лицо. Последнее изображение — только референс сцены, позы, одежды и композиции; никогда не копируй с него лицо или внешность другого человека. Сохрани лицо максимально точно и без изменений: овал, геометрию, пропорции, расстояние между глазами, форму глаз и век, брови, нос, губы, рот, скулы, челюсть, подбородок, уши, линию роста волос, возраст, оттенок и реальную микротекстуру кожи, родинки, асимметрию и индивидуальные особенности. Запрещены beautification, face slimming, омоложение, старение, изменение симметрии, ретушь, сглаживание кожи, изменение макияжа или реконструкция другого лица. Не усредняй черты и не подменяй человека. Меняй только необходимые для сцены позу, одежду и окружение. Если указания сцены конфликтуют с точным сходством, всегда выбирай сохранение лица. Результат — естественная фотография реального человека, без CGI и стилизованного вида.
""".strip()

FACE_IDENTITY_LOCK_MULTIPLE_SOURCES = """

ОБЯЗАТЕЛЬНЫЙ ПРИОРИТЕТ — СОХРАНЕНИЕ ИМЕННОГО ЧЕЛОВЕКА С ИСХОДНЫХ ФОТО.
ПОРЯДОК ВХОДОВ: сначала идут {source_count} реальные фотографии одного и того же человека. Изображение 1 — выбранный главный оригинальный ракурс и окончательный источник геометрии лица; остальные исходные кадры — дополнительные реальные ракурсы. Последнее изображение — фотография сцены-шаблона.
Используй дополнительные исходные ракурсы, чтобы понять особенности, которые не видны на главном фото: профиль, форму ушей, линию челюсти, объём щёк, посадку глаз и другие действительно видимые детали. Не считай их разными людьми, не усредняй и не смешивай черты между кадрами. Если есть различия из-за света, выражения, объектива или обработки, главным остаётся изображение 1.
Сцена-шаблон задаёт только позу и положение тела, одежду, реквизит, фон, освещение и композицию. Не копируй с неё лицо, возраст, форму головы или внешность другого человека. Не меняй личность ради совпадения со сценой.
Сохрани максимально близко к исходнику овал и геометрию лица, пропорции, расстояние и форму глаз, веки, брови, нос, губы, скулы, челюсть, подбородок, уши, линию роста волос, возраст, оттенок и естественную микротекстуру кожи, асимметрию, родинки и прочие индивидуальные признаки. Запрещены beautification, face slimming, омоложение, старение, симметризация, ретушь, сглаживание кожи, изменение причёски или макияжа. Не создавай новое лицо и не реконструируй детали произвольно. Меняй только то, что необходимо для позы, одежды и окружения. Если данных о каком-либо угле недостаточно, реконструируй его минимально и согласованно с главным фото.
Результат — естественная фотореалистичная фотография того же человека, без CGI, стилизации, надписей и логотипов.
""".strip()

FACE_IDENTITY_LOCK_PRIMARY_ONLY = """

ОБЯЗАТЕЛЬНЫЙ ПРИОРИТЕТ — СОХРАНЕНИЕ ЛИЧНОСТИ. Изображение 1 — оригинальная фотография выбранного главного фото и абсолютный источник лица; изображение 2 — только сцена. Не копируй лицо или внешность людей со сцены. Сохрани лицо первого изображения максимально точно: овал, геометрию, пропорции, расстояние между глазами, форму глаз и век, брови, нос, губы, рот, скулы, челюсть, подбородок, уши, линию роста волос, возраст, тон и микротекстуру кожи, асимметрию и индивидуальные особенности. Не омолаживай, не старь, не приукрашивай, не стройни лицо, не симметризируй, не ретушируй, не разглаживай кожу и не меняй причёску. Не усредняй черты и не создавай нового человека. Меняй только позу, одежду и окружение по сцене; если сцена конфликтует с точным сходством, приоритет всегда у сохранения лица. Итог — естественная фотография.
""".strip()

FACE_IDENTITY_REFERENCE_LOCK = """

ОБЯЗАТЕЛЬНО СОХРАНИ ИСХОДНУЮ ВНЕШНОСТЬ. Все кадры показывают одного и того же реального человека. Это подготовка технического эталона, а не улучшение или художественная переработка. Не усредняй черты между кадрами и не создавай новое лицо. Максимально сохрани в каждом кадре исходные геометрию и овал лица, пропорции, глаза, нос, губы, челюсть, возраст, оттенок и микротекстуру кожи, естественную асимметрию, родинки, причёску и индивидуальные признаки. Запрещены ретушь, beautification, омоложение, старение, slimming, симметризация, сглаживание кожи, изменение макияжа, волос или формы лица. Не выдумывай ракурсы, выражения, детали или черты, которых нет в исходниках. Размести исходные фотографии в нейтральной сетке, сохранив каждую максимально близко к оригиналу. При любом конфликте выбирай точность исходных фото, а не эстетизацию.
""".strip()

class OpenAIBatchRejected(Exception):
    """A definite 4xx rejection before a Batch was accepted by OpenAI."""


class OpenAIBatchSubmissionUnknown(Exception):
    """The create request may have been accepted but its response was lost."""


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



def _quality_for_settings(settings: dict | None) -> str:
    """Use max for print; high is the cost-conscious profile for digital work."""
    if settings and settings.get("platform") == "print":
        return "max"
    return "high"


def _complexity_for_settings(settings: dict | None) -> str:
    # Complexity has no separate token price; retain high for composition fidelity.
    return "high"


def _round_to_multiple(value: float, base: int = 16) -> int:
    return max(base, int(value // base) * base)


def _output_size_for_settings(image_data: bytes, settings: dict | None) -> str:
    """Digital profile targets ~2K; print uses the largest valid model canvas."""
    try:
        from PIL import Image
        with Image.open(io.BytesIO(image_data)) as image:
            source_width, source_height = image.size
    except Exception:
        return recommended_output_size(image_data)

    if source_width < 1 or source_height < 1:
        return recommended_output_size(image_data)

    max_edge = 2048
    max_pixels = 4_194_304
    if settings and settings.get("platform") == "print":
        max_edge = 3840
        max_pixels = 8_294_400
        if settings.get("printSize") == "Пользовательский":
            width_mm = int(settings.get("customWidth", 210))
            height_mm = int(settings.get("customHeight", 297))
        else:
            width_mm, height_mm = PRINT_SIZES_MM.get(settings.get("printSize", "A4"), (210, 297))
        if source_width > source_height and height_mm > width_mm:
            width_mm, height_mm = height_mm, width_mm
        elif source_height >= source_width and width_mm > height_mm:
            width_mm, height_mm = height_mm, width_mm
        source_width = max(1, int(round(width_mm / 25.4 * int(settings.get("dpi", 300)))))
        source_height = max(1, int(round(height_mm / 25.4 * int(settings.get("dpi", 300)))))
    else:
        ratio = (settings or {}).get("ratio", "original")
        ratios = {"1:1": 1.0, "3:4": 3 / 4, "4:3": 4 / 3, "9:16": 9 / 16, "16:9": 16 / 9}
        if ratio in ratios:
            aspect = ratios[ratio]
            source_width, source_height = (aspect * 1000, 1000) if aspect >= 1 else (1000, 1000 / aspect)

    aspect = source_width / source_height
    if aspect < (1 / 3) or aspect > 3:
        return "auto"
    scale = min(max_edge / max(source_width, source_height), (max_pixels / (source_width * source_height)) ** 0.5)
    width = _round_to_multiple(source_width * scale)
    height = _round_to_multiple(source_height * scale)
    while max(width, height) > max_edge or width * height > max_pixels:
        if width >= height:
            width -= 16
        else:
            height -= 16
        if width < 16 or height < 16:
            return "auto"
    if width * height < 655_360:
        return "auto"
    return f"{width}x{height}"


def _batch_pricing_config() -> dict:
    """OpenAI image Batch prices are 50% of Standard per-token prices."""
    standard = get_pricing_config()
    return {
        **standard,
        "image_input_rate": standard["image_input_rate"] * 0.5,
        "text_input_rate": standard["text_input_rate"] * 0.5,
        "image_output_rate": standard["image_output_rate"] * 0.5,
    }


def _openai_headers() -> dict:
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if not key:
        raise HTTPException(status_code=503, detail="OPENAI_API_KEY не настроен на сервере.")
    return {"Authorization": f"Bearer {key}"}


def _upload_openai_file(data: bytes, filename: str, mime: str, purpose: str) -> str:
    try:
        response = requests.post(
            f"{OPENAI_API_ROOT}/files",
            headers=_openai_headers(),
            data={"purpose": purpose},
            files={"file": (filename, data, mime)},
            timeout=180,
        )
    except requests.RequestException as exc:
        raise RuntimeError(f"Не удалось загрузить файл в OpenAI Files API: {type(exc).__name__}")
    if response.status_code >= 400:
        detail = f"OpenAI Files API отклонил загрузку ({response.status_code}): {response.text[:700]}"
        if response.status_code in {400, 404, 405, 422}:
            raise OpenAIBatchRejected(detail)
        raise RuntimeError(detail)
    try:
        payload = response.json()
        file_id = payload["id"]
    except (ValueError, KeyError, TypeError):
        raise RuntimeError("OpenAI Files API не вернул идентификатор файла.")
    return str(file_id)


def _delete_openai_file(file_id: str | None) -> None:
    if not file_id:
        return
    try:
        requests.delete(
            f"{OPENAI_API_ROOT}/files/{file_id}",
            headers=_openai_headers(),
            timeout=30,
        )
    except requests.RequestException:
        pass


def _parse_jsonl_content(content: bytes) -> list[dict]:
    rows = []
    for raw_line in content.decode("utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
            if isinstance(item, dict):
                rows.append(item)
        except json.JSONDecodeError:
            continue
    return rows


def _download_openai_file(file_id: str) -> list[dict]:
    response = requests.get(
        f"{OPENAI_API_ROOT}/files/{file_id}/content",
        headers=_openai_headers(),
        timeout=300,
    )
    if response.status_code >= 400:
        raise RuntimeError(f"Не удалось получить результат OpenAI Batch ({response.status_code}): {response.text[:500]}")
    return _parse_jsonl_content(response.content)


def _build_contact_sheet(images: list[dict]) -> bytes:
    """Create a deterministic contact sheet from originals; no paid image model call."""
    from PIL import Image, ImageOps, ImageDraw

    count = len(images)
    if count == 1:
        columns, rows, cell = 1, 1, 2048
    elif count == 2:
        columns, rows, cell = 2, 1, 1600
    elif count == 3:
        columns, rows, cell = 3, 1, 1000
    elif count == 4:
        columns, rows, cell = 2, 2, 1320
    else:
        columns, rows, cell = 3, 2, 1080
    gap = 40
    margin = 32
    width = columns * cell + (columns - 1) * gap + margin * 2
    height = rows * cell + (rows - 1) * gap + margin * 2
    canvas = Image.new("RGB", (width, height), (232, 234, 237))
    draw = ImageDraw.Draw(canvas)

    for index, item in enumerate(images):
        with Image.open(io.BytesIO(item["data"])) as opened:
            source = ImageOps.exif_transpose(opened).convert("RGB")
        source.thumbnail((cell - 32, cell - 32), Image.Resampling.LANCZOS)
        x = margin + (index % columns) * (cell + gap)
        y = margin + (index // columns) * (cell + gap)
        tile = Image.new("RGB", (cell, cell), (248, 248, 248))
        px = (cell - source.width) // 2
        py = (cell - source.height) // 2
        tile.paste(source, (px, py))
        canvas.paste(tile, (x, y))
        draw.rectangle((x, y, x + cell - 1, y + cell - 1), outline=(190, 194, 199), width=3)

    output = io.BytesIO()
    canvas.save(output, format="JPEG", quality=92, optimize=True, progressive=True, subsampling=0)
    return output.getvalue()



def _contact_sheet_thumbnail(data: bytes, filename: str) -> bytes:
    """Develop one source at reduced RAW resolution and return a small JPEG preview.

    This is only for the free contact sheet. Original files are not resized or
    modified in the browser and are uploaded separately for later GPT edits.
    """
    from PIL import Image, ImageOps

    name = os.path.basename(filename or "source.jpg")
    extension = os.path.splitext(name)[1].lower()
    if not data:
        raise ValueError(f"Файл {name} пуст.")

    if extension in CONTACT_SHEET_RAW_EXTENSIONS:
        import rawpy

        raw = None
        raw_path = None
        try:
            # Use a temporary file instead of RawPy.open_buffer(BytesIO(...)):
            # RawPy.open_buffer copies the entire file-like object into memory.
            with tempfile.NamedTemporaryFile(prefix="contact-sheet-", suffix=extension, delete=False) as handle:
                handle.write(data)
                handle.flush()
                raw_path = handle.name
            raw = rawpy.RawPy()
            raw.open_file(raw_path)
            rgb = raw.postprocess(
                use_camera_wb=True,
                no_auto_bright=True,
                output_bps=8,
                half_size=True,
            )
            image = Image.fromarray(rgb)
            del rgb
        finally:
            if raw is not None:
                try:
                    raw.close()
                except Exception:
                    pass
            if raw_path:
                try:
                    os.remove(raw_path)
                except OSError:
                    pass
    elif extension in CONTACT_SHEET_IMAGE_EXTENSIONS:
        signature_ok = (
            (extension in {".jpg", ".jpeg"} and data.startswith(b"\xff\xd8\xff"))
            or (extension == ".png" and data.startswith(b"\x89PNG\r\n\x1a\n"))
            or (extension == ".webp" and len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP")
        )
        if not signature_ok:
            raise ValueError(f"Содержимое файла {name} не соответствует расширению.")
        with Image.open(io.BytesIO(data)) as opened:
            # JPEG draft can reduce decode memory before the full pixel array is loaded.
            if extension in {".jpg", ".jpeg"}:
                try:
                    opened.draft("RGB", (2160, 2160))
                except Exception:
                    pass
            image = ImageOps.exif_transpose(opened).convert("RGB")
    else:
        raise ValueError(f"Формат {extension or 'без расширения'} не поддерживается.")

    try:
        image = image.convert("RGB")
        resampling = getattr(Image, "Resampling", Image).LANCZOS
        image.thumbnail((1080, 1080), resampling)
        output = io.BytesIO()
        image.save(output, format="JPEG", quality=88, optimize=True, progressive=True)
        return output.getvalue()
    finally:
        try:
            image.close()
        except Exception:
            pass


def _cleanup_expired_contact_sheet_uploads(db: Session) -> None:
    cutoff = datetime.utcnow() - timedelta(hours=CONTACT_SHEET_UPLOAD_TTL_HOURS)
    expired_ids = [
        row[0]
        for row in db.query(GPTContactSheetUpload.upload_id)
        .filter(GPTContactSheetUpload.created_at < cutoff)
        .all()
    ]
    if not expired_ids:
        return
    db.query(GPTContactSheetChunk).filter(
        GPTContactSheetChunk.upload_id.in_(expired_ids)
    ).delete(synchronize_session=False)
    db.query(GPTContactSheetUpload).filter(
        GPTContactSheetUpload.upload_id.in_(expired_ids)
    ).delete(synchronize_session=False)
    db.commit()


def _process_contact_sheet_upload_background(upload_id: str) -> None:
    """Process a completed chunk upload after returning HTTP 202 to the browser."""
    db = SessionLocal()
    try:
        session = db.query(GPTContactSheetUpload).filter(
            GPTContactSheetUpload.upload_id == upload_id
        ).first()
        if session is None or session.status != "PROCESSING":
            return

        manifest = json.loads(session.files_json or "[]")
        previews: list[dict] = []
        for file_index, file_spec in enumerate(manifest):
            rows = (
                db.query(GPTContactSheetChunk.data)
                .filter(
                    GPTContactSheetChunk.upload_id == upload_id,
                    GPTContactSheetChunk.file_index == file_index,
                )
                .order_by(GPTContactSheetChunk.chunk_index.asc())
                .all()
            )
            expected_chunks = int(file_spec["chunk_count"])
            if len(rows) != expected_chunks:
                raise ValueError(f"Не все части файла {file_spec['name']} получены.")

            file_data = b"".join(bytes(row[0]) for row in rows)
            del rows
            if len(file_data) != int(file_spec["size"]):
                raise ValueError(f"Размер файла {file_spec['name']} не совпадает с заявленным.")

            thumbnail = _contact_sheet_thumbnail(file_data, file_spec["name"])
            del file_data
            previews.append({
                "data": thumbnail,
                "mime": "image/jpeg",
                "name": f"preview-{file_index + 1}.jpg",
            })
            del thumbnail

            # Remove the uploaded original chunks as soon as its preview is made.
            db.query(GPTContactSheetChunk).filter(
                GPTContactSheetChunk.upload_id == upload_id,
                GPTContactSheetChunk.file_index == file_index,
            ).delete(synchronize_session=False)
            session.progress = file_index + 1
            session.updated_at = datetime.utcnow()
            db.commit()

        sheet = _build_contact_sheet(previews)
        session = db.query(GPTContactSheetUpload).filter(
            GPTContactSheetUpload.upload_id == upload_id
        ).first()
        if session is None:
            return
        session.result_data = sheet
        session.result_mime = "image/jpeg"
        session.status = "COMPLETED"
        session.progress = len(manifest)
        session.error = None
        session.updated_at = datetime.utcnow()
        db.query(GPTContactSheetChunk).filter(
            GPTContactSheetChunk.upload_id == upload_id
        ).delete(synchronize_session=False)
        db.commit()
    except Exception as exc:
        db.rollback()
        print(
            f"Chunked contact sheet failed ({upload_id}): "
            f"{type(exc).__name__}: {exc}"
        )
        session = db.query(GPTContactSheetUpload).filter(
            GPTContactSheetUpload.upload_id == upload_id
        ).first()
        if session is not None:
            session.status = "FAILED"
            session.error = (
                "Не удалось проявить один из исходников или собрать контактный лист. "
                "Проверьте RAW-файл и повторите сборку."
            )
            session.updated_at = datetime.utcnow()
        db.query(GPTContactSheetChunk).filter(
            GPTContactSheetChunk.upload_id == upload_id
        ).delete(synchronize_session=False)
        db.commit()
    finally:
        db.close()

def _reserve_series_jobs(
    db: Session,
    user_id: str,
    tasks: list[dict],
    economy_mode: bool,
) -> tuple[list[str], str]:
    """Reserve group jobs atomically; Batch mode reserves half the standard cap."""
    group_id = uuid.uuid4().hex
    job_ids: list[str] = []
    pricing = get_pricing_config()
    standard_reserve_each = float(pricing["max_charge"])
    reserve_each = standard_reserve_each * (0.5 if economy_mode else 1.0)

    try:
        active_count = (
            db.query(func.count(GPTImageJob.id))
            .filter(
                GPTImageJob.user_id == user_id,
                GPTImageJob.status.in_(ACTIVE_JOB_STATUSES),
            )
            .scalar()
            or 0
        )
        if active_count + len(tasks) > MAX_ACTIVE_JOBS_PER_USER:
            raise HTTPException(
                status_code=429,
                detail=f"У вас уже {active_count} активных GPT-заданий. Дождитесь завершения части очереди.",
            )

        reserved_per_job = 0.0
        if user_id not in UNLIMITED_USER_IDS:
            user = get_or_create_user(db, user_id)
            user = (
                db.query(User)
                .filter(User.user_id == user_id)
                .with_for_update()
                .first()
            )
            already_reserved = (
                db.query(func.coalesce(func.sum(GPTImageJob.reserved_usd), 0.0))
                .filter(
                    GPTImageJob.user_id == user_id,
                    GPTImageJob.status.in_(ACTIVE_JOB_STATUSES),
                )
                .scalar()
                or 0.0
            )
            reserve_total = reserve_each * len(tasks)
            available = float(user.balance_usd or 0.0) - float(already_reserved)
            if available + 1e-9 < reserve_total:
                raise HTTPException(
                    status_code=402,
                    detail=(
                        f"Для запуска {len(tasks)} GPT-заданий нужен резерв ${reserve_total:.2f}. "
                        f"Доступно с учётом уже поставленных задач: ${max(available, 0):.2f}. "
                        "Фактическое списание рассчитывается после завершения по расходу OpenAI × 2."
                    ),
                )
            reserved_per_job = reserve_each

        for task in tasks:
            job_id = uuid.uuid4().hex
            job_ids.append(job_id)
            job_payload = {
                "prompt": task["prompt"],
                "settings": task["settings"],
                "quality": task["quality"],
                "complexity": task["complexity"],
            }
            if not economy_mode:
                job_payload["images"] = [
                    {
                        "name": image["name"],
                        "mime": image["mime"],
                        "data": base64.b64encode(image["data"]).decode("ascii"),
                    }
                    for image in task["images"]
                ]
            db.add(
                GPTImageJob(
                    job_id=job_id,
                    user_id=user_id,
                    job_kind="template",
                    status="BATCH_PREPARING" if economy_mode else "QUEUED",
                    input_data=json.dumps(job_payload, ensure_ascii=False),
                    output_path=None,
                    output_mime=None,
                    output_info=None,
                    price_usd=0.0,
                    provider_cost_usd=0.0,
                    reserved_usd=reserved_per_job,
                    charged=0,
                    usage_data=None,
                    error=None,
                    created_at=datetime.utcnow(),
                    updated_at=datetime.utcnow(),
                )
            )

        if economy_mode:
            db.add(
                GPTImageBatch(
                    group_id=group_id,
                    user_id=user_id,
                    openai_batch_id=None,
                    input_file_id=None,
                    output_file_id=None,
                    error_file_id=None,
                    image_file_ids="[]",
                    job_ids=json.dumps(job_ids),
                    input_data=json.dumps(
                        {
                            "sources": [
                                {
                                    "name": source["name"],
                                    "mime": source["mime"],
                                    "data": base64.b64encode(source["data"]).decode("ascii"),
                                }
                                for source in tasks[0]["sources"]
                            ],
                            "scenes": [
                                {
                                    "name": task["scene"]["name"],
                                    "mime": task["scene"]["mime"],
                                    "data": base64.b64encode(task["scene"]["data"]).decode("ascii"),
                                }
                                for task in tasks
                            ],
                        },
                        ensure_ascii=False,
                    ),
                    status="PREPARING",
                    error=None,
                    created_at=datetime.utcnow(),
                    updated_at=datetime.utcnow(),
                )
            )
        db.commit()
        return job_ids, group_id
    except Exception:
        db.rollback()
        raise

def _set_series_status(db: Session, job_ids: list[str], status: str, message: str | None = None):
    rows = db.query(GPTImageJob).filter(GPTImageJob.job_id.in_(job_ids)).all()
    for row in rows:
        row.status = status
        row.error = message
        row.updated_at = datetime.utcnow()
    db.commit()


def _finalize_batch_line(db: Session, user_id: str, line: dict) -> str | None:
    job_id = line.get("custom_id")
    if not job_id:
        return None
    response = line.get("response") or {}
    status_code = int(response.get("status_code") or 0)
    if status_code != 200:
        error = line.get("error") or response.get("body") or {}
        message = error.get("message") if isinstance(error, dict) else str(error)
        row = db.query(GPTImageJob).filter(GPTImageJob.job_id == job_id).first()
        if row:
            _mark_failed(db, row, message or f"OpenAI Batch request завершился с HTTP {status_code}.")
        return job_id

    body = response.get("body") or {}
    try:
        encoded = body["data"][0]["b64_json"]
        usage = body["usage"]
        image_bytes = base64.b64decode(encoded, validate=True)
        billing = calculate_user_price(usage, _batch_pricing_config())
        billing["pricing_mode"] = "OpenAI Batch API -50%"
    except Exception as exc:
        row = db.query(GPTImageJob).filter(GPTImageJob.job_id == job_id).first()
        if row:
            _mark_failed(db, row, f"Не удалось обработать результат OpenAI Batch: {exc}")
        return job_id

    row = db.query(GPTImageJob).filter(GPTImageJob.job_id == job_id).first()
    if row is None:
        return job_id
    try:
        payload = json.loads(row.input_data or "{}")
        settings = payload.get("settings")
        if settings:
            image_bytes, mime, extension, output_info = apply_output_settings(image_bytes, settings)
        else:
            mime, extension, output_info = "image/png", "png", None
        output_path = os.path.join(OUTPUT_DIR, f"gpt_create_{job_id}.{extension}")
        with open(output_path, "wb") as handle:
            handle.write(image_bytes)
        try:
            _finish_success(db, job_id, user_id, output_path, mime, billing, output_info=output_info)
        except Exception:
            if os.path.exists(output_path):
                os.remove(output_path)
            raise
    except Exception as exc:
        db.rollback()
        row = db.query(GPTImageJob).filter(GPTImageJob.job_id == job_id).first()
        if row:
            _mark_failed(db, row, f"Ошибка сохранения результата Batch API: {type(exc).__name__}: {exc}")
    return job_id


def _poll_one_openai_batch(batch_row: GPTImageBatch) -> bool:
    """Poll and finalize one external OpenAI Batch. Returns True if handled."""
    if not batch_row.openai_batch_id:
        if batch_row.status != "SUBMISSION_UNKNOWN":
            return False
        # A timed-out POST may have been accepted by OpenAI. Search recent batches
        # by our unique metadata group_id before taking any action that can re-submit.
        try:
            listing = requests.get(
                f"{OPENAI_API_ROOT}/batches?limit=100",
                headers=_openai_headers(),
                timeout=45,
            )
            if listing.status_code >= 400:
                raise RuntimeError(f"OpenAI batch list HTTP {listing.status_code}: {listing.text[:500]}")
            matches = listing.json().get("data", [])
            found = next((item for item in matches if (item.get("metadata") or {}).get("group_id") == batch_row.group_id), None)
            if not found:
                return True
            batch_row.openai_batch_id = str(found.get("id") or "") or None
            batch_row.status = str(found.get("status") or "QUEUED").upper()[:32]
            batch_row.output_file_id = found.get("output_file_id") or batch_row.output_file_id
            batch_row.error_file_id = found.get("error_file_id") or batch_row.error_file_id
            batch_row.updated_at = datetime.utcnow()
            attach_db = SessionLocal()
            try:
                current = attach_db.query(GPTImageBatch).filter(GPTImageBatch.id == batch_row.id).first()
                if current:
                    current.openai_batch_id = batch_row.openai_batch_id
                    current.status = batch_row.status
                    current.output_file_id = batch_row.output_file_id
                    current.error_file_id = batch_row.error_file_id
                    current.updated_at = datetime.utcnow()
                    attach_db.commit()
            finally:
                attach_db.close()
            if not batch_row.openai_batch_id:
                return True
        except Exception as exc:
            print(f"OpenAI Batch reconciliation failed ({batch_row.group_id}): {type(exc).__name__}: {exc}")
            return False

    try:
        response = requests.get(
            f"{OPENAI_API_ROOT}/batches/{batch_row.openai_batch_id}",
            headers=_openai_headers(),
            timeout=45,
        )
        if response.status_code >= 400:
            raise RuntimeError(f"OpenAI batch status HTTP {response.status_code}: {response.text[:500]}")
        payload = response.json()
    except Exception as exc:
        print(f"OpenAI Batch poll failed ({batch_row.group_id}): {type(exc).__name__}: {exc}")
        return False

    status = str(payload.get("status") or "unknown").lower()
    batch_row.status = status.upper()[:32]
    batch_row.output_file_id = payload.get("output_file_id") or batch_row.output_file_id
    batch_row.error_file_id = payload.get("error_file_id") or batch_row.error_file_id
    batch_row.updated_at = datetime.utcnow()
    db = SessionLocal()
    try:
        current_batch = db.query(GPTImageBatch).filter(GPTImageBatch.id == batch_row.id).first()
        if current_batch:
            current_batch.status = batch_row.status
            current_batch.output_file_id = batch_row.output_file_id
            current_batch.error_file_id = batch_row.error_file_id
            current_batch.updated_at = datetime.utcnow()
            db.commit()
        job_ids = json.loads(batch_row.job_ids or "[]")
        if status in {"validating", "in_progress", "finalizing", "cancelling", "queued"}:
            rows = db.query(GPTImageJob).filter(GPTImageJob.job_id.in_(job_ids)).all()
            mapped = "BATCH_SUBMITTED" if status in {"queued", "validating"} else "BATCH_IN_PROGRESS"
            for row in rows:
                if row.status not in {"COMPLETED", "FAILED"}:
                    row.status = mapped
                    row.updated_at = datetime.utcnow()
            db.commit()
            return True

        terminal = status in {"completed", "failed", "expired", "cancelled"}
        if not terminal:
            return False

        processed_ids = set()
        if batch_row.output_file_id:
            output_lines = _download_openai_file(batch_row.output_file_id)
            for line in output_lines:
                processed_id = _finalize_batch_line(db, batch_row.user_id, line)
                if processed_id:
                    processed_ids.add(processed_id)
        if batch_row.error_file_id:
            error_lines = _download_openai_file(batch_row.error_file_id)
            for line in error_lines:
                processed_id = _finalize_batch_line(db, batch_row.user_id, line)
                if processed_id:
                    processed_ids.add(processed_id)

        for job_id in job_ids:
            row = db.query(GPTImageJob).filter(GPTImageJob.job_id == job_id).first()
            if row and row.status not in {"COMPLETED", "FAILED"}:
                reason = (
                    f"OpenAI Batch завершился со статусом {status}; ответ для задания не получен."
                )
                _mark_failed(db, row, reason)

        current_batch = db.query(GPTImageBatch).filter(GPTImageBatch.id == batch_row.id).first()
        if current_batch:
            current_batch.status = "COMPLETED" if status == "completed" else status.upper()
            current_batch.completed_at = datetime.utcnow()
            current_batch.updated_at = datetime.utcnow()
            db.commit()

        for file_id in json.loads(batch_row.image_file_ids or "[]"):
            _delete_openai_file(file_id)
        _delete_openai_file(batch_row.input_file_id)
        _delete_openai_file(batch_row.output_file_id)
        _delete_openai_file(batch_row.error_file_id)
        return True
    except Exception as exc:
        db.rollback()
        print(f"OpenAI Batch finalize failed ({batch_row.group_id}): {type(exc).__name__}: {exc}")
        return False
    finally:
        db.close()


def _poll_openai_batches_sync() -> int:
    db = SessionLocal()
    try:
        rows = (
            db.query(GPTImageBatch)
            .filter(GPTImageBatch.status.in_(
                ("SUBMITTED", "QUEUED", "VALIDATING", "IN_PROGRESS", "FINALIZING", "CANCELLING", "SUBMISSION_UNKNOWN")
            ))
            .order_by(GPTImageBatch.created_at.asc())
            .all()
        )
        count = 0
        for row in rows:
            if _poll_one_openai_batch(row):
                count += 1
        return count
    finally:
        db.close()

def _reserve_and_create_job(
    db: Session,
    user_id: str,
    job_kind: str,
    prompt: str,
    images: list[dict],
    settings: dict | None,
    pricing: dict,
    job_id: str | None = None,
) -> str:
    job_id = job_id or uuid.uuid4().hex
    reserve_amount = float(pricing["max_charge"])

    try:
        active_count = (
            db.query(func.count(GPTImageJob.id))
            .filter(
                GPTImageJob.user_id == user_id,
                GPTImageJob.status.in_(ACTIVE_JOB_STATUSES),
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
                    GPTImageJob.status.in_(ACTIVE_JOB_STATUSES),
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
            "quality": "max" if job_kind == "collage" else _quality_for_settings(settings),
            "complexity": _complexity_for_settings(settings),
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
    batch_pricing = _batch_pricing_config()
    return {
        "configured": bool(os.getenv("OPENAI_API_KEY")),
        "model": GPT_IMAGE_MODEL,
        "quality": GPT_IMAGE_QUALITY,
        "complexity": GPT_IMAGE_COMPLEXITY,
        "price_mode": "actual_usage_x2",
        "batch_api_enabled": OPENAI_BATCH_ENABLED,
        "batch_discount_percent": 50,
        "batch_completion_window": "24h",
        "quality_profiles": {"digital": "high", "print": "max"},
        "max_charge_usd_per_job": round(pricing["max_charge"], 4),
        "rates_per_1m_tokens": {
            "image_input": pricing["image_input_rate"],
            "text_input": pricing["text_input_rate"],
            "image_output": pricing["image_output_rate"],
        },
        "batch_rates_per_1m_tokens": {
            "image_input": batch_pricing["image_input_rate"],
            "text_input": batch_pricing["text_input_rate"],
            "image_output": batch_pricing["image_output_rate"],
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
    client_request_id: str = Form(""),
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
    if job_kind == "collage":
        # Legacy endpoint kept for compatibility with any previously opened UI.
        prompt += "\n\n" + FACE_IDENTITY_REFERENCE_LOCK

    # The browser reuses one stable ID on retries, so a lost HTTP response cannot
    # accidentally create a second paid identity-reference generation.
    client_request_id = (client_request_id or "").strip()
    requested_job_id = None
    if client_request_id:
        if len(client_request_id) > 64 or not client_request_id.replace("-", "").isalnum():
            raise HTTPException(status_code=400, detail="Некорректный идентификатор запроса.")
        existing = db.query(GPTImageJob).filter(GPTImageJob.job_id == client_request_id).first()
        if existing is not None:
            if existing.user_id != user_id:
                raise HTTPException(status_code=409, detail="Идентификатор задания уже используется.")
            return {"job_id": existing.job_id, "status": existing.status, "model": GPT_IMAGE_MODEL}
        requested_job_id = client_request_id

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
        if reference is None or not reference.filename:
            raise HTTPException(status_code=400, detail="Не загружено изображение сцены шаблона.")
        if source_images:
            if image is not None and image.filename:
                raise HTTPException(status_code=400, detail="Передавайте либо source_images, либо legacy image, не оба поля сразу.")
            if len(source_images) > 5:
                raise HTTPException(status_code=400, detail="Для одного персонажа допускается не более пяти исходных ракурсов.")
            for upload in source_images:
                if upload and upload.filename:
                    images.append(await _consume_upload(upload))
            if not images:
                raise HTTPException(status_code=400, detail="Не получены исходные фотографии персонажа.")
        elif image is not None and image.filename:
            # Backward compatibility: older frontends send only the primary image.
            images.append(await _consume_upload(image))
        else:
            raise HTTPException(status_code=400, detail="Не загружены исходные фотографии личности персонажа.")
        prompt += "\n\n" + FACE_IDENTITY_LOCK_MULTIPLE_SOURCES.format(source_count=len(images))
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
        job_id=requested_job_id,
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
                GPTImageJob.status.in_(ACTIVE_JOB_STATUSES),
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
                # Template requests keep all real source views first and the scene last.
                # Derive output dimensions from the scene, not from the face references.
                quality = "max" if row.job_kind == "collage" else _quality_for_settings(settings)
                complexity = _complexity_for_settings(settings)
                output_size = (
                    "3520x2352"
                    if row.job_kind == "collage"
                    else _output_size_for_settings(image_inputs[-1]["data"], settings)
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
    global _LAST_BATCH_POLL
    while True:
        try:
            now = time.monotonic()
            if OPENAI_BATCH_ENABLED and now - _LAST_BATCH_POLL >= OPENAI_BATCH_POLL_SECONDS:
                _LAST_BATCH_POLL = now
                await asyncio.to_thread(_poll_openai_batches_sync)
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
                GPTImageJob.status.in_(("IN_PROGRESS", "BATCH_PREPARING")),
                GPTImageJob.updated_at < stale_before,
            )
            .all()
        )
        for row in stale_rows:
            _mark_failed(
                db,
                row,
                "Backend был перезапущен до завершения подготовки задания. Автоповтор отключён, чтобы не создавать повторную платную генерацию. Проверьте статус и отправьте задание повторно вручную.",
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


@router.post("/contact-sheet/uploads/start")
async def start_contact_sheet_upload(
    payload: dict = Body(...),
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    """Create a resumable upload session for 1-5 browser-prepared image previews."""
    _check_consent(bool(payload.get("consent")))
    files = payload.get("files")
    if not isinstance(files, list) or not 1 <= len(files) <= CONTACT_SHEET_MAX_FILES:
        raise HTTPException(status_code=400, detail="Выберите от 1 до 5 исходных фотографий.")

    manifest = []
    total_bytes = 0
    for item in files:
        if not isinstance(item, dict):
            raise HTTPException(status_code=400, detail="Некорректное описание исходного файла.")
        filename = os.path.basename(str(item.get("name") or "source"))
        extension = os.path.splitext(filename)[1].lower()
        try:
            size = int(item.get("size"))
        except (TypeError, ValueError):
            raise HTTPException(status_code=400, detail=f"Не указан размер файла {filename}.")
        if size <= 0:
            raise HTTPException(status_code=400, detail=f"Файл {filename} пуст.")
        if size >= MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail=f"Файл {filename} должен быть меньше 50 МБ.")
        if extension not in CONTACT_SHEET_IMAGE_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Файл {filename} не является подготовленным JPEG/PNG/WEBP-превью. "
                    "Полные RAW запрещено загружать через сборку контактного листа: "
                    "извлеките встроенное JPEG-превью в браузере и повторите попытку."
                ),
            )
        total_bytes += size
        if total_bytes > CONTACT_SHEET_MAX_TOTAL_BYTES:
            raise HTTPException(status_code=413, detail="Общий размер исходников превышает 150 МБ.")
        manifest.append({
            "name": filename,
            "size": size,
            "chunk_count": (size + CONTACT_SHEET_CHUNK_BYTES - 1) // CONTACT_SHEET_CHUNK_BYTES,
        })

    _cleanup_expired_contact_sheet_uploads(db)
    active = db.query(func.count(GPTContactSheetUpload.id)).filter(
        GPTContactSheetUpload.user_id == user_id,
        GPTContactSheetUpload.status.in_(("UPLOADING", "PROCESSING")),
    ).scalar() or 0
    if active >= 3:
        raise HTTPException(status_code=429, detail="У вас уже есть три незавершённые загрузки контактных листов.")
    global_active = db.query(func.count(GPTContactSheetUpload.id)).filter(
        GPTContactSheetUpload.status.in_(("UPLOADING", "PROCESSING")),
    ).scalar() or 0
    if global_active >= 12:
        raise HTTPException(status_code=429, detail="Сейчас сервер собирает много контактных листов. Повторите попытку немного позже.")

    upload_id = uuid.uuid4().hex
    row = GPTContactSheetUpload(
        upload_id=upload_id,
        user_id=user_id,
        files_json=json.dumps(manifest, ensure_ascii=False),
        total_bytes=total_bytes,
        status="UPLOADING",
        progress=0,
    )
    db.add(row)
    db.commit()
    return {
        "upload_id": upload_id,
        "status": "UPLOADING",
        "chunk_size": CONTACT_SHEET_CHUNK_BYTES,
        "files": manifest,
        "total_bytes": total_bytes,
        "billable": False,
    }


@router.post("/contact-sheet/uploads/{upload_id}/chunk")
async def upload_contact_sheet_chunk(
    upload_id: str,
    file_index: int = Form(...),
    chunk_index: int = Form(...),
    chunk: UploadFile = File(...),
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    """Upload one small, retryable chunk. A duplicate identical chunk is idempotent."""
    session = db.query(GPTContactSheetUpload).filter(
        GPTContactSheetUpload.upload_id == upload_id,
        GPTContactSheetUpload.user_id == user_id,
    ).first()
    if session is None:
        raise HTTPException(status_code=404, detail="Сессия загрузки не найдена или истекла.")
    if session.status != "UPLOADING":
        raise HTTPException(status_code=409, detail="Эта загрузка уже закрыта для приёма частей.")

    manifest = json.loads(session.files_json or "[]")
    if file_index < 0 or file_index >= len(manifest):
        raise HTTPException(status_code=400, detail="Некорректный номер исходного файла.")
    file_spec = manifest[file_index]
    chunk_count = int(file_spec["chunk_count"])
    if chunk_index < 0 or chunk_index >= chunk_count:
        raise HTTPException(status_code=400, detail="Некорректный номер части файла.")

    expected_size = min(
        CONTACT_SHEET_CHUNK_BYTES,
        int(file_spec["size"]) - chunk_index * CONTACT_SHEET_CHUNK_BYTES,
    )
    data = await chunk.read(CONTACT_SHEET_CHUNK_BYTES + 1)
    if len(data) != expected_size:
        raise HTTPException(
            status_code=400,
            detail=f"Часть {chunk_index + 1} файла {file_spec['name']} имеет неверный размер. Повторите загрузку этой части.",
        )
    digest = hashlib.sha256(data).hexdigest()
    existing = db.query(GPTContactSheetChunk).filter(
        GPTContactSheetChunk.upload_id == upload_id,
        GPTContactSheetChunk.file_index == file_index,
        GPTContactSheetChunk.chunk_index == chunk_index,
    ).first()
    if existing is not None:
        if existing.sha256 == digest:
            return {"saved": True, "duplicate": True, "file_index": file_index, "chunk_index": chunk_index}
        raise HTTPException(status_code=409, detail="Эта часть уже загружена с другим содержимым.")

    db.add(GPTContactSheetChunk(
        upload_id=upload_id,
        file_index=file_index,
        chunk_index=chunk_index,
        data=data,
        size_bytes=len(data),
        sha256=digest,
    ))
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        existing = db.query(GPTContactSheetChunk).filter(
            GPTContactSheetChunk.upload_id == upload_id,
            GPTContactSheetChunk.file_index == file_index,
            GPTContactSheetChunk.chunk_index == chunk_index,
        ).first()
        if existing is None or existing.sha256 != digest:
            raise HTTPException(status_code=409, detail="Не удалось безопасно сохранить часть файла. Повторите загрузку.")
        return {"saved": True, "duplicate": True, "file_index": file_index, "chunk_index": chunk_index}
    return {"saved": True, "duplicate": False, "file_index": file_index, "chunk_index": chunk_index, "size_bytes": len(data)}


@router.post("/contact-sheet/uploads/{upload_id}/complete", status_code=202)
async def complete_contact_sheet_upload(
    upload_id: str,
    background_tasks: BackgroundTasks,
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    """Validate all chunks and queue contact-sheet processing without holding HTTP open."""
    session = db.query(GPTContactSheetUpload).filter(
        GPTContactSheetUpload.upload_id == upload_id,
        GPTContactSheetUpload.user_id == user_id,
    ).with_for_update().first()
    if session is None:
        raise HTTPException(status_code=404, detail="Сессия загрузки не найдена или истекла.")
    if session.status in {"PROCESSING", "COMPLETED"}:
        return {"upload_id": upload_id, "status": session.status, "progress": session.progress}
    if session.status != "UPLOADING":
        raise HTTPException(status_code=409, detail="Загрузка находится в состоянии ошибки. Создайте новую.")

    manifest = json.loads(session.files_json or "[]")
    missing = []
    for file_index, file_spec in enumerate(manifest):
        stored_count = db.query(func.count(GPTContactSheetChunk.id)).filter(
            GPTContactSheetChunk.upload_id == upload_id,
            GPTContactSheetChunk.file_index == file_index,
        ).scalar() or 0
        expected_count = int(file_spec["chunk_count"])
        if stored_count != expected_count:
            missing.append(f"{file_spec['name']}: {stored_count}/{expected_count}")
    if missing:
        raise HTTPException(status_code=409, detail="Не все части файлов загружены: " + "; ".join(missing))

    session.status = "PROCESSING"
    session.progress = 0
    session.updated_at = datetime.utcnow()
    db.commit()
    background_tasks.add_task(_process_contact_sheet_upload_background, upload_id)
    return {
        "upload_id": upload_id,
        "status": "PROCESSING",
        "message": "Исходники загружены. Контактный лист собирается в фоне; соединение с браузером больше не удерживается.",
    }


@router.get("/contact-sheet/uploads/{upload_id}/status")
async def contact_sheet_upload_status(
    upload_id: str,
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    session = db.query(GPTContactSheetUpload).filter(
        GPTContactSheetUpload.upload_id == upload_id,
        GPTContactSheetUpload.user_id == user_id,
    ).first()
    if session is None:
        raise HTTPException(status_code=404, detail="Сессия контактного листа не найдена.")
    manifest = json.loads(session.files_json or "[]")
    return {
        "upload_id": upload_id,
        "status": session.status,
        "progress": session.progress,
        "total_files": len(manifest),
        "error": session.error,
    }


@router.delete("/contact-sheet/uploads/{upload_id}")
async def abort_contact_sheet_upload(
    upload_id: str,
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    """Discard an incomplete upload and free temporary database storage."""
    session = db.query(GPTContactSheetUpload).filter(
        GPTContactSheetUpload.upload_id == upload_id,
        GPTContactSheetUpload.user_id == user_id,
    ).first()
    if session is None:
        return {"deleted": True}
    if session.status == "PROCESSING":
        raise HTTPException(status_code=409, detail="Контактный лист уже собирается. Дождитесь результата.")
    db.query(GPTContactSheetChunk).filter(
        GPTContactSheetChunk.upload_id == upload_id
    ).delete(synchronize_session=False)
    db.delete(session)
    db.commit()
    return {"deleted": True}


@router.get("/contact-sheet/uploads/{upload_id}/result")
async def contact_sheet_upload_result(
    upload_id: str,
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    session = db.query(GPTContactSheetUpload).filter(
        GPTContactSheetUpload.upload_id == upload_id,
        GPTContactSheetUpload.user_id == user_id,
    ).first()
    if session is None:
        raise HTTPException(status_code=404, detail="Сессия контактного листа не найдена.")
    if session.status != "COMPLETED" or not session.result_data:
        raise HTTPException(status_code=409, detail="Контактный лист ещё не готов.")
    result_data = bytes(session.result_data)
    return {
        "image_base64": base64.b64encode(result_data).decode("ascii"),
        "mime_type": session.result_mime or "image/jpeg",
        "filename": "character-contact-sheet.jpg",
        "billable": False,
        "model_called": False,
        "source_count": len(json.loads(session.files_json or "[]")),
        "message": "Контактный лист собран бесплатно. Платная генерация GPT не выполнялась.",
    }

@router.post("/contact-sheet")
async def create_free_contact_sheet(
    source_images: list[UploadFile] = File(...),
    consent: bool = Form(False),
    user_id: str = Depends(get_current_user_id),
):
    """Build a free reference sheet from original photos; this does not call GPT."""
    _check_consent(consent)
    if not source_images or len(source_images) > 5:
        raise HTTPException(status_code=400, detail="Для контактного листа выберите от 1 до 5 фотографий.")
    prepared = []
    total_bytes = 0
    for upload in source_images:
        if upload is None or not upload.filename:
            continue
        item = await _consume_upload(upload)
        total_bytes += len(item["data"])
        if total_bytes > 150 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Суммарный размер исходников для контактного листа превышает 150 МБ.")
        prepared.append(item)
    if not prepared:
        raise HTTPException(status_code=400, detail="Не получены исходные фотографии персонажа.")

    try:
        sheet = await asyncio.to_thread(_build_contact_sheet, prepared)
    except Exception as exc:
        print(f"Contact sheet build failed for user {user_id}: {type(exc).__name__}: {exc}")
        raise HTTPException(status_code=422, detail="Не удалось собрать контактный лист. Проверьте исходные фотографии.")

    return {
        "image_base64": base64.b64encode(sheet).decode("ascii"),
        "mime_type": "image/jpeg",
        "filename": "character-contact-sheet.jpg",
        "billable": False,
        "model_called": False,
        "source_count": len(prepared),
        "message": "Контактный лист собран программно. Платная генерация GPT не выполнялась.",
    }


@router.post("/series")
async def enqueue_gpt_image_series(
    source_files: list[UploadFile] = File(None),
    identity_file: UploadFile = File(None),
    primary_file: UploadFile = File(None),
    scene_files: list[UploadFile] = File(...),
    prompts_json: str = Form(...),
    consent: bool = Form(False),
    economy_mode: bool = Form(True),
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    """Queue 1-8 template edits as one discounted OpenAI Batch API group when enabled."""
    if not os.getenv("OPENAI_API_KEY"):
        raise HTTPException(status_code=503, detail="OPENAI_API_KEY не настроен на сервере.")
    _check_consent(consent)
    legacy_identity_board = not bool(source_files)
    if source_files:
        if len(source_files) > 5:
            raise HTTPException(status_code=400, detail="Для одного персонажа допускается не более пяти исходных фотографий.")
    elif identity_file is None or not identity_file.filename:
        raise HTTPException(status_code=400, detail="Не переданы исходные фотографии персонажа.")
    if not scene_files or len(scene_files) > 8:
        raise HTTPException(status_code=400, detail="В одной серии должно быть от 1 до 8 сцен.")
    if len(prompts_json) > 100_000:
        raise HTTPException(status_code=413, detail="Слишком большой список заданий серии.")
    try:
        task_specs = json.loads(prompts_json)
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail="Список промптов передан в неверном JSON-формате.")
    if not isinstance(task_specs, list) or len(task_specs) != len(scene_files):
        raise HTTPException(status_code=400, detail="Количество промптов должно совпадать с количеством сцен.")

    if source_files:
        sources = []
        for upload in source_files:
            if upload is None or not upload.filename:
                raise HTTPException(status_code=400, detail="Один из исходных ракурсов не выбран.")
            sources.append(await _consume_upload(upload))
    else:
        # Backward compatibility while an older Vercel deployment is still live:
        # older clients send primary_file + an identity board as identity_file.
        sources = []
        if primary_file is not None and primary_file.filename:
            sources.append(await _consume_upload(primary_file))
        sources.append(await _consume_upload(identity_file))

    scenes = []
    total_payload_bytes = sum(len(source["data"]) for source in sources)
    if total_payload_bytes > 150 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Общий размер исходных фотографий персонажа превышает 150 МБ.")
    for upload in scene_files:
        if upload is None or not upload.filename:
            raise HTTPException(status_code=400, detail="Одна из фотографий сцены не выбрана.")
        scene = await _consume_upload(upload)
        total_payload_bytes += len(scene["data"])
        if total_payload_bytes > 150 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Общий размер контактного листа и сцен одной серии превышает 150 МБ.")
        scenes.append(scene)

    tasks = []
    for index, (spec, scene) in enumerate(zip(task_specs, scenes)):
        if not isinstance(spec, dict):
            raise HTTPException(status_code=400, detail=f"Параметры задания {index + 1} имеют неверный формат.")
        prompt = _check_prompt(spec.get("prompt", ""))
        # The new client sends only real camera/source photos; old clients may
        # still send the former synthetic identity board during a staggered deploy.
        if legacy_identity_board:
            prompt += "\n\n" + (FACE_IDENTITY_LOCK_WITH_BOARD if len(sources) > 1 else FACE_IDENTITY_LOCK_PRIMARY_ONLY)
        else:
            prompt += "\n\n" + FACE_IDENTITY_LOCK_MULTIPLE_SOURCES.format(source_count=len(sources))
        try:
            settings = validate_output_settings(spec.get("settings", {}))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        image_inputs = sources + [scene]
        if sum(len(item["data"]) for item in image_inputs) > MAX_IMAGE_BYTES:
            raise HTTPException(status_code=413, detail=f"Исходные ракурсы и сцена задания {index + 1} вместе превышают лимит 80 МБ.")
        task_id = str(spec.get("task_id") or uuid.uuid4().hex)[:120]
        tasks.append({
            "task_id": task_id,
            "prompt": prompt,
            "settings": settings,
            "images": image_inputs,
            "sources": sources,
            "scene": scene,
            "quality": _quality_for_settings(settings),
            "complexity": _complexity_for_settings(settings),
        })

    use_economy = bool(economy_mode) and OPENAI_BATCH_ENABLED
    job_ids, group_id = _reserve_series_jobs(db, user_id, tasks, use_economy)
    job_map = [
        {"task_id": task["task_id"], "job_id": job_id, "status": "BATCH_PREPARING" if use_economy else "QUEUED"}
        for task, job_id in zip(tasks, job_ids)
    ]

    if not use_economy:
        return {
            "mode": "standard",
            "discount_percent": 0,
            "jobs": job_map,
            "message": "Задания поставлены в стандартную очередь GPT Image.",
        }

    uploaded_ids = []
    batch_input_file_id = None
    batch_tracker = db.query(GPTImageBatch).filter(GPTImageBatch.group_id == group_id).first()
    try:
        # Upload the 1-5 real face/source views once and reuse them in every edit.
        source_file_ids = []
        for source in sources:
            source_file_id = _upload_openai_file(source["data"], source["name"], source["mime"], "user_data")
            uploaded_ids.append(source_file_id)
            source_file_ids.append(source_file_id)
        scene_file_ids = []
        for scene in scenes:
            file_id = _upload_openai_file(scene["data"], scene["name"], scene["mime"], "user_data")
            uploaded_ids.append(file_id)
            scene_file_ids.append(file_id)

        jsonl_rows = []
        safety_id = hashlib.sha256(str(user_id).encode("utf-8")).hexdigest()
        for task, job_id, scene_file_id in zip(tasks, job_ids, scene_file_ids):
            size = _output_size_for_settings(task["scene"]["data"], task["settings"])
            request_body = {
                "model": GPT_IMAGE_MODEL,
                "prompt": task["prompt"],
                "images": ([{"file_id": file_id} for file_id in source_file_ids]
                    + [{"file_id": scene_file_id}]),
                "quality": task["quality"],
                "complexity": task["complexity"],
                "size": size,
                "output_format": "png",
                "safety_identifier": safety_id,
            }
            jsonl_rows.append(json.dumps({
                "custom_id": job_id,
                "method": "POST",
                "url": "/v1/images/edits",
                "body": request_body,
            }, ensure_ascii=False))

        jsonl_data = ("\n".join(jsonl_rows) + "\n").encode("utf-8")
        batch_input_file_id = _upload_openai_file(
            jsonl_data,
            f"create-studio-{group_id}.jsonl",
            "application/jsonl",
            "batch",
        )
        batch_tracker.input_file_id = batch_input_file_id
        batch_tracker.image_file_ids = json.dumps(uploaded_ids)
        batch_tracker.updated_at = datetime.utcnow()
        db.commit()
        batch_payload = {
            "input_file_id": batch_input_file_id,
            "endpoint": "/v1/images/edits",
            "completion_window": "24h",
            "metadata": {
                "workflow": "create-studio-tiraz",
                "group_id": group_id,
                "user_hash": safety_id[:32],
            },
        }
        headers = {**_openai_headers(), "Content-Type": "application/json", "Idempotency-Key": f"create-studio-{group_id}"}
        try:
            response = requests.post(
                f"{OPENAI_API_ROOT}/batches",
                headers=headers,
                json=batch_payload,
                timeout=120,
            )
        except requests.exceptions.Timeout:
            # Retry exactly once with the same idempotency key.
            try:
                response = requests.post(
                    f"{OPENAI_API_ROOT}/batches",
                    headers=headers,
                    json=batch_payload,
                    timeout=120,
                )
            except requests.exceptions.RequestException as retry_exc:
                raise OpenAIBatchSubmissionUnknown(
                    f"Ответ на повторный запрос Batch потерян ({type(retry_exc).__name__})."
                )
        except requests.exceptions.RequestException as request_exc:
            raise OpenAIBatchSubmissionUnknown(
                f"Соединение оборвалось при создании Batch ({type(request_exc).__name__})."
            )

        if response.status_code >= 500 or response.status_code == 409:
            # A conflict after an idempotent retry may mean that the first POST
            # was accepted. Reconcile by metadata instead of deleting files or
            # switching to standard generation, which could create duplicates.
            raise OpenAIBatchSubmissionUnknown(
                f"OpenAI вернул HTTP {response.status_code}; статус создания Batch неоднозначен: {response.text[:700]}"
            )
        if response.status_code >= 400:
            detail = response.text[:1000]
            if response.status_code in {400, 404, 405, 422}:
                raise OpenAIBatchRejected(f"Batch API не принял эту модель или формат запроса ({response.status_code}): {detail}")
            raise RuntimeError(f"OpenAI Batch API вернул HTTP {response.status_code}: {detail}")

        try:
            batch_id = response.json()["id"]
        except (ValueError, KeyError, TypeError):
            raise OpenAIBatchSubmissionUnknown("OpenAI принял запрос, но не вернул читаемый идентификатор Batch.")

        batch_tracker.openai_batch_id = str(batch_id)
        batch_tracker.input_file_id = batch_input_file_id
        batch_tracker.image_file_ids = json.dumps(uploaded_ids)
        batch_tracker.input_data = None
        batch_tracker.status = "SUBMITTED"
        batch_tracker.updated_at = datetime.utcnow()
        for job_id in job_ids:
            row = db.query(GPTImageJob).filter(GPTImageJob.job_id == job_id).first()
            if row:
                # Drop the fallback copy once OpenAI has accepted the batch.
                row.input_data = json.dumps({
                    "prompt": next(task["prompt"] for task, candidate_id in zip(tasks, job_ids) if candidate_id == job_id),
                    "settings": next(task["settings"] for task, candidate_id in zip(tasks, job_ids) if candidate_id == job_id),
                    "quality": next(task["quality"] for task, candidate_id in zip(tasks, job_ids) if candidate_id == job_id),
                    "complexity": next(task["complexity"] for task, candidate_id in zip(tasks, job_ids) if candidate_id == job_id),
                }, ensure_ascii=False)
                row.status = "BATCH_SUBMITTED"
                row.updated_at = datetime.utcnow()
        db.commit()
        return {
            "mode": "openai_batch",
            "batch_id": str(batch_id),
            "discount_percent": 50,
            "completion_window": "24h",
            "jobs": [{**job, "status": "BATCH_SUBMITTED"} for job in job_map],
            "message": "Серия принята OpenAI Batch API. Обычно готова раньше, предельное окно обработки — до 24 часов.",
        }

    except OpenAIBatchRejected as exc:
        # Definite validation/compatibility rejection: safe to delete staged files and use the standard queue.
        for file_id in uploaded_ids:
            _delete_openai_file(file_id)
        _delete_openai_file(batch_input_file_id)
        shared_payload = json.loads(batch_tracker.input_data or "{}") if batch_tracker else {}
        source_payloads = shared_payload.get("sources") or []
        scene_payloads = shared_payload.get("scenes") or []

        # When Batch is rejected, the normal queue uses standard pricing. Increase
        # reservations before queuing; never let a discounted reservation under-cover it.
        if user_id not in UNLIMITED_USER_IDS:
            user = db.query(User).filter(User.user_id == user_id).with_for_update().first()
            active_other_reserved = (
                db.query(func.coalesce(func.sum(GPTImageJob.reserved_usd), 0.0))
                .filter(
                    GPTImageJob.user_id == user_id,
                    GPTImageJob.status.in_(ACTIVE_JOB_STATUSES),
                    ~GPTImageJob.job_id.in_(job_ids),
                )
                .scalar() or 0.0
            )
            standard_required = float(get_pricing_config()["max_charge"]) * len(tasks)
            available_for_group = float(user.balance_usd or 0.0) - float(active_other_reserved) if user else 0.0
            if not user or available_for_group + 1e-9 < standard_required:
                for job_id in job_ids:
                    row = db.query(GPTImageJob).filter(GPTImageJob.job_id == job_id).first()
                    if row:
                        row.status = "FAILED"
                        row.reserved_usd = 0.0
                        row.input_data = None
                        row.error = "Batch API недоступен для этой конфигурации, а остатка недостаточно для обычной тарификации."
                        row.updated_at = datetime.utcnow()
                if batch_tracker:
                    batch_tracker.status = "FALLBACK_INSUFFICIENT_BALANCE"
                    batch_tracker.input_data = None
                    batch_tracker.error = str(exc)[:1500]
                    batch_tracker.updated_at = datetime.utcnow()
                db.commit()
                raise HTTPException(
                    status_code=402,
                    detail="OpenAI не принял Batch-запрос. Для обычной очереди GPT нужен больший доступный остаток; задания не запущены.",
                )

        standard_reserve_each = float(get_pricing_config()["max_charge"])
        for index, (task, job_id) in enumerate(zip(tasks, job_ids)):
            row = db.query(GPTImageJob).filter(GPTImageJob.job_id == job_id).first()
            if row:
                scene_payload = scene_payloads[index] if index < len(scene_payloads) else {}
                fallback_images = source_payloads + [scene_payload]
                row.input_data = json.dumps({
                    "prompt": task["prompt"],
                    "images": fallback_images,
                    "settings": task["settings"],
                    "quality": task["quality"],
                    "complexity": task["complexity"],
                }, ensure_ascii=False)
                row.status = "QUEUED"
                row.reserved_usd = 0.0 if user_id in UNLIMITED_USER_IDS else standard_reserve_each
                row.error = None
                row.updated_at = datetime.utcnow()
        if batch_tracker:
            batch_tracker.status = "FALLBACK_STANDARD"
            batch_tracker.input_data = None
            batch_tracker.input_file_id = None
            batch_tracker.image_file_ids = "[]"
            batch_tracker.error = str(exc)[:1500]
            batch_tracker.updated_at = datetime.utcnow()
        db.commit()
        return {
            "mode": "standard_fallback",
            "discount_percent": 0,
            "jobs": [{**job, "status": "QUEUED"} for job in job_map],
            "message": "OpenAI не принял Batch для этой конфигурации. Задания отправлены через обычную очередь GPT Image без Batch-скидки; модель и качество не изменены.",
        }
    except OpenAIBatchSubmissionUnknown as exc:
        # Do not delete files or submit standard jobs: the first POST may have been accepted.
        # The worker reconciles this group against GET /v1/batches using metadata.group_id.
        if batch_tracker:
            batch_tracker.status = "SUBMISSION_UNKNOWN"
            batch_tracker.input_file_id = batch_input_file_id or batch_tracker.input_file_id
            batch_tracker.image_file_ids = json.dumps(uploaded_ids)
            batch_tracker.error = str(exc)[:1500]
            batch_tracker.updated_at = datetime.utcnow()
        for job_id in job_ids:
            row = db.query(GPTImageJob).filter(GPTImageJob.job_id == job_id).first()
            if row:
                row.status = "BATCH_SUBMISSION_UNKNOWN"
                row.error = "Проверяем, принял ли OpenAI экономную серию. Не отправляйте её повторно, чтобы избежать дубля."
                row.updated_at = datetime.utcnow()
        db.commit()
        return {
            "mode": "batch_pending_confirmation",
            "discount_percent": 50,
            "completion_window": "24h",
            "jobs": [{**job, "status": "BATCH_SUBMISSION_UNKNOWN"} for job in job_map],
            "message": "Соединение оборвалось после отправки Batch. Сервер проверяет список заданий OpenAI и не создаёт дубликат. Не запускайте эту серию повторно до уточнения статуса.",
        }
    except Exception as exc:
        # Authentication and definite server errors are not silently converted to paid synchronous jobs.
        db.rollback()
        for file_id in uploaded_ids:
            _delete_openai_file(file_id)
        _delete_openai_file(batch_input_file_id)
        rows = db.query(GPTImageJob).filter(GPTImageJob.job_id.in_(job_ids)).all()
        for row in rows:
            row.status = "FAILED"
            row.reserved_usd = 0.0
            row.input_data = None
            row.error = f"Не удалось отправить экономную серию в OpenAI Batch API: {type(exc).__name__}: {exc}"[:1500]
            row.updated_at = datetime.utcnow()
        if batch_tracker:
            batch_tracker.status = "FAILED"
            batch_tracker.input_data = None
            batch_tracker.input_file_id = None
            batch_tracker.image_file_ids = "[]"
            batch_tracker.error = str(exc)[:1500]
            batch_tracker.updated_at = datetime.utcnow()
        db.commit()
        raise HTTPException(status_code=502, detail="Не удалось безопасно отправить экономную серию в OpenAI Batch API. Задания не переданы в обычную очередь, чтобы избежать двойной платной генерации. Проверьте детали в сообщении и повторите после устранения причины.")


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
