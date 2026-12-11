"""Persistent GPT Image queue for the Create Studio "Тираж" workflow.

The queue is separate from the RunPod/Qwen queue. It stores inputs and job
state in PostgreSQL, processes GPT Image jobs with bounded concurrency, applies
photographer export settings after generation, and charges only successful
results using actual OpenAI token usage × 2.
"""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import base64
import json
import hashlib
import io
import mimetypes
import os
import time
import tempfile
import uuid
import zipfile
from datetime import datetime, timedelta

import requests

from fastapi import APIRouter, BackgroundTasks, Body, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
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
from routers.create_studio_face_lock import (
    FaceLockError,
    build_face_lock_assets,
    restore_original_face,
    restore_original_face_aligned,
    restore_original_face_features_aligned,
    build_regional_feature_restore_candidate,
    assess_generated_face_geometry,
)
from routers.create_studio_pose_matching import (
    PoseMatchingError,
    analyse_face_poses,
    add_local_iris_edit_windows,
    correct_generated_gaze_to_template,
    choose_best_source,
    normalize_face_reference_bytes,
    verify_normalized_face_references,
)
from routers.runpod_avatar import UNLIMITED_USER_IDS


router = APIRouter(prefix="/api/create/gpt-batch", tags=["create-studio-gpt-batch"])
OUTPUT_DIR = os.getenv("CREATE_OUTPUT_DIR", "data/outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)
MAX_ACTIVE_JOBS_PER_USER = int(os.getenv("GPT_IMAGE_MAX_ACTIVE_JOBS_PER_USER", "50"))
# Legacy Batch endpoint stays available for old records only. The production
# template flow uses the normal Images API queue below.
MAX_BATCH_JOBS_PER_SERIES = 1
MAX_ACTIVE_BATCH_SERIES_PER_USER = 1
MAX_DIRECT_JOBS_PER_SERIES = 8
MAX_DIRECT_SERIES_UPLOAD_BYTES = int(os.getenv("GPT_IMAGE_DIRECT_SERIES_MAX_UPLOAD_BYTES", str(40 * 1024 * 1024)))
FACE_DIAGNOSTICS_DIR = os.path.join(OUTPUT_DIR, "face-diagnostics")
FACE_DIAGNOSTICS_TTL_HOURS = max(1, int(os.getenv("CREATE_STUDIO_FACE_DIAGNOSTICS_TTL_HOURS", "24")))
GPT_IMAGE_WORKER_CONCURRENCY = min(16, max(1, int(os.getenv("GPT_IMAGE_WORKER_CONCURRENCY", "8"))))
WORKER_POLL_SECONDS = 1.0
OPENAI_BATCH_POLL_SECONDS = max(15, int(os.getenv("GPT_IMAGE_BATCH_POLL_SECONDS", "30")))
OPENAI_BATCH_ENABLED = os.getenv("GPT_IMAGE_OPENAI_BATCH_ENABLED", "true").strip().lower() not in {"0", "false", "no", "off"}
OPENAI_API_ROOT = "https://api.openai.com/v1"
ACTIVE_JOB_STATUSES = ("QUEUED", "IN_PROGRESS", "FINALIZING", "API_SUBMISSION_UNKNOWN", "BATCH_PREPARING", "BATCH_SUBMITTED", "BATCH_IN_PROGRESS", "BATCH_SUBMISSION_UNKNOWN")
_LAST_BATCH_POLL = 0.0
STALE_JOB_MINUTES = int(os.getenv("GPT_IMAGE_STALE_JOB_MINUTES", "20"))
_WORKER_TASK = None

# Contact-sheet upload receives only small JPEG/PNG/WebP previews prepared in
# the browser. RAW originals never traverse this endpoint, avoiding long Railway
# request uploads. Original RAW files remain available to template-generation jobs.
CONTACT_SHEET_CHUNK_BYTES = int(os.getenv("GPT_CONTACT_SHEET_CHUNK_BYTES", str(4 * 1024 * 1024)))
CONTACT_SHEET_CHUNK_BYTES = min(max(CONTACT_SHEET_CHUNK_BYTES, 1 * 1024 * 1024), 8 * 1024 * 1024)
CONTACT_SHEET_MAX_TOTAL_BYTES = 150 * 1024 * 1024
CONTACT_SHEET_MAX_FILES = 4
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
ПРИОРИТЕТ №1 — ТОЧНОЕ СОХРАНЕНИЕ ЛИЧНОСТИ. Изображение 1 — оригинальная фотография выбранного главного ракурса; она является абсолютным источником геометрии и внешности лица. Изображение 2, если присутствует, — обычный программный контактный лист из дополнительных ОРИГИНАЛЬНЫХ фотографий того же человека. Это не сгенерированный эталон: панели показывают реальные снимки без перерисовки. Используй их только для подтверждения реальных ракурсов, не усредняй панели и не меняй из-за них лицо изображения 1.
Последнее изображение — референс сцены. Извлекай из него только позу, положение тела, одежду, реквизит, фон, освещение и композицию. Не копируй с него лицо, возраст, форму головы или внешность другого человека.
Сохрани лицо главного оригинала максимально точно: овал и геометрию, пропорции, расстояние и форму глаз, веки, брови, нос, губы, скулы, челюсть, подбородок, уши, линию роста волос, возраст, оттенок и естественную текстуру кожи, асимметрию, родинки и индивидуальные особенности. Запрещены beautification, face slimming, омоложение, старение, симметризация, ретушь, сглаживание кожи, изменение макияжа, волос или формы лица. Не создавай новое лицо и не реконструируй личность заново. Меняй только необходимые для сцены позу, одежду и окружение. При любом конфликте выбирай сходство с главным оригиналом.
""".strip()

FACE_IDENTITY_LOCK_PRIMARY_ONLY = """

ОБЯЗАТЕЛЬНЫЙ ПРИОРИТЕТ — СОХРАНЕНИЕ ЛИЧНОСТИ. Изображение 1 — оригинальная фотография выбранного главного фото и абсолютный источник лица; изображение 2 — только сцена. Не копируй лицо или внешность людей со сцены. Сохрани лицо первого изображения максимально точно: овал, геометрию, пропорции, расстояние между глазами, форму глаз и век, брови, нос, губы, рот, скулы, челюсть, подбородок, уши, линию роста волос, возраст, тон и микротекстуру кожи, асимметрию и индивидуальные особенности. Не омолаживай, не старь, не приукрашивай, не стройни лицо, не симметризируй, не ретушируй, не разглаживай кожу и не меняй причёску. Не усредняй черты и не создавай нового человека. Меняй только позу, одежду и окружение по сцене; если сцена конфликтует с точным сходством, приоритет всегда у сохранения лица. Итог — естественная фотография.
""".strip()

FACE_MASKED_EDIT_INSTRUCTIONS = """
ОБЯЗАТЕЛЬНЫЙ РЕЖИМ СОХРАНЕНИЯ ЛИЦА (МАСКА + ВОССТАНОВЛЕНИЕ ОРИГИНАЛА). Первое изображение — исходная фотография человека. Непрозрачная область маски защищает лицо: не меняй форму и положение бровей, контур глаз, веки, нос, губы, овал, кожу, отметины, возраст и естественную асимметрию. Только если в маске специально открыты две маленькие области радужек, разрешена минимальная коррекция положения радужки/зрачка внутри существующего глазного отверстия; не меняй их цвет, размер, форму, белки глаз, веки или уголки. Не перемещай, не поворачивай и не масштабируй голову ради изменения взгляда; положение головы следует позе сцены, а глаза — направлению взгляда сцены. Все остальные непрозрачные области лица остаются защищёнными. Прозрачные области маски предназначены для редактирования: меняй одежду, аксессуары, тело ниже защищённой области, фон, реквизит и освещение в соответствии с последним изображением сцены. Дополнительный контактный лист, если он есть, только подтверждает реальные ракурсы того же человека. Ни в коем случае не копируй лицо человека со сцены. Сцена должна подстраиваться под зафиксированное исходное лицо и его положение, а не наоборот. Не выполняй beautification, ретушь или реконструкцию лица.
""".strip()


FACE_POSE_ADAPTIVE_PROMPT = """
ПОДБОР ЛИЧНОСТИ И РАКУРСА. Первое изображение — лучший реальный оригинал этого человека, автоматически выбранный под ракурс конкретного шаблона. Второе изображение, если присутствует, — программный контактный лист остальных настоящих фотографий того же человека; используй его только для подтверждения личности и видимых ракурсов, не усредняй разные кадры и не подменяй первое изображение. Последнее изображение — референс конкретной сцены: повтори направление поворота головы, наклон, положение подбородка и направление взгляда, которые показаны именно в этой сцене. НЕ выпрямляй голову автоматически, НЕ разворачивай глаза и лицо прямо в камеру, если персонаж в шаблоне смотрит в сторону или вверх. Не приклеивай фронтальное лицо к повернутой голове и не деформируй лицо растяжением. Сохраняй индивидуальные черты оригинала — форму обеих бровей, глаз и век, нос, губы, овал, уши, линию волос, возраст, микротекстуру кожи, естественную асимметрию и отметины. Если точный угол шаблона не поддержан исходниками, выбери ближайший естественный ракурс без искусственного выпрямления и без изменения пропорций головы.
""".strip()

FACE_TEMPLATE_HEAD_POSE_PROMPT = """
СОХРАНЕНИЕ РАКУРСА КОНКРЕТНОГО ШАБЛОНА. Голова, шея и плечи должны образовывать естественную позу, показанную в последнем изображении сцены. Сохрани видимый поворот головы влево/вправо, наклон к плечу, поднятие или опускание подбородка и направление взгляда. Не превращай полуоборот или взгляд вверх во фронтальный портрет. Не разворачивай лицо отдельно от черепа и не оставляй шею/плечи в одном направлении при лице, смотрящем в другом. Не меняй позу ради упрощения распознавания. Если исходный ракурс не позволяет точно воспроизвести сцену, используй ближайший естественный поворот, сохраняя узнаваемую геометрию головы.
""".strip()

FACE_POSE_TRANSFER_PROMPT = """
ОБЯЗАТЕЛЬНЫЙ ПЕРЕНОС ПОВОРОТА ГОЛОВЫ ИЗ ШАБЛОНА. В этом задании исходное лицо снято под другим углом, поэтому не сохраняй его фронтальную ориентацию. Изобрази того же ребёнка с поворотом всей головы в трёхмерном пространстве так, как показано в последнем изображении сцены: повтори направление и величину поворота, наклон, положение подбородка и направление взгляда. Это должен быть поворот всей головы вместе с черепом, ушами, щеками, носом, глазами и линией челюсти, а не только перевод зрачков. Допускай естественное перспективное изменение видимости дальней щеки, глаза и уха; не делай обе стороны лица одинаково видимыми искусственно. Сохраняй индивидуальную анатомию, возраст, форму черт и естественную асимметрию исходного ребёнка, не растягивай и не сплющивай лицо. Не копируй внешность ребёнка с шаблона — используй шаблон только как ориентир позы и композиции. Не приклеивай фронтальное лицо на повернутую голову.
""".strip()

FACE_GEOMETRY_POSE_TRANSFER_PROMPT = """
ГЕОМЕТРИЯ ЛИЦА ПРИ ИЗМЕНЕНИИ РАКУРСА. Сохрани анатомические пропорции и индивидуальные черты ребёнка, но не сохраняй фронтальную двумерную проекцию исходника, если шаблон требует полуоборота. Перестрой видимость лица естественной перспективой при повороте всей головы: дальняя щека, глаз и ухо должны быть видны меньше или частично скрыты в соответствии с углом сцены, нос и центральная линия лица должны иметь естественное перспективное смещение. Не применяй неравномерное масштабирование, растяжение, mesh warp или независимое перемещение черт. Не выравнивай глаза по фронтальной оси. Если точный угол нельзя надёжно вывести из реальных ракурсов, выбери ближайший естественный поворот, который всё ещё заметно ближе к сцене, чем фронтальный портрет.
""".strip()

FACE_HEAD_BODY_POSE_TRANSFER_PROMPT = """
СОГЛАСОВАНИЕ ПОВЁРНУТОЙ ГОЛОВЫ С ТЕЛОМ. Положение головы должно следовать сцене и естественно продолжаться через шею к плечам. Поворачивай череп и лицо как единый объём; не оставляй шею, затылок и волосы в прежнем фронтальном положении при повёрнутых только глазах. Сохрани естественный угол линии челюсти, видимость ушей, объём затылка и соединение шеи с плечами. Не возвращай голову во фронтальное положение ради упрощения сходства. Не деформируй голову и не создавай эффект приклеенного лица.
""".strip()

FACE_GEOMETRY_PRESERVATION_PROMPT = """
СОХРАНЯЙ ЕСТЕСТВЕННУЮ ГЕОМЕТРИЮ ЛИЦА И ГОЛОВЫ. Не вытягивай, не сжимай и не уплощай голову или лицо; сохраняй исходное соотношение ширины и высоты, объём лба и щёк, челюсть, подбородок, расстояние и размер глаз, длину носа и расстояния между чертами. Не создавай чрезмерную фронтальную симметрию. Голова должна оставаться цельным трёхмерным объёмом, естественно соединённым с шеей и плечами; её поворот и наклон должны согласовываться с корпусом и перспективой камеры. Не создавай эффект приклеенного фронтального лица на повёрнутом теле. Если поза шаблона конфликтует с реальными ракурсами, адаптируй позу или кадрирование, но не деформируй голову. Запрещены perspective warp, mesh warp и локальное растягивание черт.
""".strip()

FACE_HAIR_HEADWEAR_INTEGRATION_PROMPT = """
ЕСТЕСТВЕННОЕ СОЕДИНЕНИЕ ВОЛОС И ГОЛОВНОГО УБОРА. Если в шаблоне есть шапка, кепка, берет или капюшон, подгони его под фактическую форму и размер головы ребёнка, а не увеличивай голову под головной убор. Головной убор должен быть детского размера: ширина лишь немного больше объёма головы вместе с волосами, макушка пропорциональна черепу, без чрезмерно высокой или широкой «надутой» формы. Нижний край естественно прилегает ко лбу по линии волос; повторяет наклон головы, не съезжает назад и не выглядит надетым только на самую макушку. Не оставляй воздушный зазор и не опускай край на глаза. Ткань находится поверх волос в местах перекрытия, создаёт мягкую контактную тень и слегка сжимает волосы под краем. Волосы выходят только из-под открытых боковых и заднего краёв; никогда не прорастают сквозь вязку, ткань, помпон или верх макушки. Сохраняй исходный цвет, текстуру, кудри, косички, хвостики и пробор; не выдумывай новые пряди, не обрезай волосы резко и не прячь всю причёску ради шапки. Если головного убора нет в сцене, не добавляй его. Голова, головной убор, волосы, уши и шея должны выглядеть частью одного физически правдоподобного снимка.
""".strip()

FACE_HEAD_BODY_NATURALNESS_PROMPT = """
ЕСТЕСТВЕННОЕ ПОЛОЖЕНИЕ ГОЛОВЫ ОТНОСИТЕЛЬНО ТЕЛА. Голова должна выглядеть естественной частью одного реального снимка, а не отдельным фронтальным портретом, приклеенным к телу. Сохраняй правдоподобный трёхмерный объём черепа, исходное соотношение ширины и высоты головы, объём лба и щёк, затылок, челюсть и подбородок. Не вытягивай, не сжимай, не уплощай и не увеличивай голову ради композиции; не меняй расстояния между глазами, носом, ртом и подбородком. Поворот и наклон головы должны согласовываться с шеей, плечами, линией взгляда и перспективой камеры. Не разворачивай лицо фронтально, когда сцена показывает полуоборот или профиль. Шея естественно соединяется с нижней частью головы и плечами, без узкого перешейка, обрыва, двойного контура или эффекта парящей головы. Сохраняй детские пропорции, естественную асимметрию и реальную текстуру кожи. Если поза шаблона конфликтует с исходными ракурсами, предпочти небольшую адаптацию позы или кадрирования вместо деформации головы.
""".strip()

FACE_SCENE_NO_DETECTION_PROMPT = """
Лицо человека на сцене не удалось надёжно измерить. Первое изображение — главный оригинал личности; второе, если есть, — только вспомогательный лист настоящих ракурсов; последнее — образец одежды, окружения, реквизита и композиции. Сохраняй естественную позу и узнаваемость человека по исходным фотографиям. Не копируй лицо со сцены и не придумывай неизвестный ракурс.
""".strip()


FACE_FRONTAL_IDENTITY_PROMPT = """
ФРОНТАЛЬНЫЙ РЕЖИМ — ПРИОРИТЕТ СХОДСТВА. Сохрани исходный овал и отношение ширины лица к высоте, естественную узость щёк, форму челюсти и подбородка, размер и посадку глаз. Не округляй и не утолщай лицо, не расширяй щёки, не увеличивай голову и не меняй расстояния между чертами. Не выполняй перенос позы или повторную реконструкцию лица: адаптируй сцену к естественному фронтальному лицу.
""".strip()

FACE_PROFILE_LIMIT_PROMPT = """
ПРОФИЛЬНЫЙ РЕЖИМ — ОГРАНИЧЕНИЕ РЕФЕРЕНСОВ. Используй боковой оригинал, если он приложен. Если бокового снимка нет, не выдумывай точную форму невидимой стороны лица и не меняй подтверждённые черты. Создай наиболее естественный достижимый боковой/трёхчетвертной ракурс по реальным исходникам; точное сходство невидимой стороны не гарантируется.
""".strip()


FACE_TEMPLATE_EXPRESSION_GAZE_PROMPT = """
МИМИКА И ВЗГЛЯД. Все персонажи в шаблонах улыбаются: не делай нейтральное или серьёзное лицо. Если среди референсов есть кадр с улыбкой, используй именно его как основной ориентир мимики и индивидуального выражения; естественно согласуй интенсивность улыбки с улыбкой в шаблоне, не превращая её в гримасу. Если ни один референс не улыбается, воспроизведи естественную улыбку шаблона, сохраняя геометрию и индивидуальные черты ребёнка. Направление взгляда всегда бери из последнего изображения сцены: прямо, вверх, вниз, в сторону или по диагонали; не направляй глаза в объектив автоматически. Положение головы и направление глаз — разные параметры: голова повторяет поворот и наклон сцены, а радужки/зрачки направлены к той же видимой цели, что и в сцене. Если требуется коррекция, меняй только положение радужки/зрачка внутри существующего глазного отверстия; не меняй форму, размер, цвет глаз, веки, брови или геометрию лица. Если безопасная локальная коррекция невозможна, сохрани исходные глаза и сходство, не перестраивая всё лицо. Не деформируй щёки или рот ради улыбки.
""".strip()


def _build_identity_contact_sheet(
    sources: list[dict],
    source_profiles: list[dict | None],
    selected_index: int,
) -> dict | None:
    """Create a free face-focused sheet from the other original views."""
    from PIL import Image, ImageDraw, ImageFont, ImageOps

    remaining = [
        (index, item, source_profiles[index])
        for index, item in enumerate(sources)
        if index != selected_index and source_profiles[index]
    ][:3]
    if not remaining:
        return None

    board_width = 1536
    board_height = 1536
    margin = 28
    gutter = 20
    cell_width = (board_width - margin * 2 - gutter) // 2
    cell_height = (board_height - margin * 2 - gutter) // 2
    board = Image.new("RGB", (board_width, board_height), (246, 246, 246))
    draw = ImageDraw.Draw(board)
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None

    for slot, (source_index, source, profile) in enumerate(remaining):
        image = None
        try:
            image = Image.open(io.BytesIO(source["data"]))
            image = ImageOps.exif_transpose(image).convert("RGB")
            image.load()
            x, y, fw, fh = [int(value) for value in profile["face_bbox"]]
            # Include hair, ears and upper shoulders, but make the face large
            # enough to show real brow/eye/nose/mouth detail on the board.
            left = max(0, int(x - 0.60 * fw))
            top = max(0, int(y - 0.35 * fh))
            right = min(image.width, int(x + 1.60 * fw))
            bottom = min(image.height, int(y + 1.75 * fh))
            crop = image.crop((left, top, max(left + 1, right), max(top + 1, bottom)))
            crop.thumbnail((cell_width - 12, cell_height - 50), Image.Resampling.LANCZOS)
            col = slot % 2
            row = slot // 2
            cell_x = margin + col * (cell_width + gutter)
            cell_y = margin + row * (cell_height + gutter)
            draw.rectangle((cell_x, cell_y, cell_x + cell_width, cell_y + cell_height), fill=(255, 255, 255), outline=(185, 185, 185), width=2)
            draw.text((cell_x + 12, cell_y + 8), f"Additional original {source_index + 1}", fill=(30, 30, 30), font=font)
            draw_x = cell_x + (cell_width - crop.width) // 2
            draw_y = cell_y + 34 + (cell_height - 42 - crop.height) // 2
            board.paste(crop, (draw_x, draw_y))
            crop.close()
        finally:
            if image is not None:
                image.close()

    output = io.BytesIO()
    board.save(output, format="JPEG", quality=90, optimize=True, subsampling=0)
    board.close()
    return {
        "name": "additional-real-views-face-contact-sheet.jpg",
        "mime": "image/jpeg",
        "data": output.getvalue(),
    }


def _prompt_for_identity_match(match: dict, has_contact_sheet: bool) -> str:
    match_class = str(match.get("match_class") or "BEST_AVAILABLE")
    if match_class == "PIXEL_LOCK":
        prompt = ""
    elif match_class == "CLOSE_GUIDED" and match.get("face_mask"):
        # The protected mask already fixes the face region. Do not append the
        # adaptive-face prompt here: it would contradict the mask instructions
        # by asking the model to reconstruct/adjust the face.
        prompt = ""
    elif match_class == "SCENE_FACE_NOT_DETECTED":
        prompt = FACE_SCENE_NO_DETECTION_PROMPT
    else:
        prompt = FACE_POSE_ADAPTIVE_PROMPT
    if prompt and not has_contact_sheet:
        prompt += "\n\nДополнительного контактного листа нет; используй первое изображение как единственный реальный источник личности."
    return prompt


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
    group_id: str,
) -> tuple[list[str], str]:
    """Persist a Batch-only series before returning control to the browser."""
    if not economy_mode:
        raise HTTPException(
            status_code=400,
            detail="Этот legacy endpoint принимает только Batch-серии. Для новых тиражей используйте /direct-series.",
        )
    if len(tasks) > MAX_BATCH_JOBS_PER_SERIES:
        raise HTTPException(
            status_code=400,
            detail=f"Для защиты от случайных расходов запускайте не более {MAX_BATCH_JOBS_PER_SERIES} шаблонов за одну проверочную серию.",
        )

    existing = db.query(GPTImageBatch).filter(GPTImageBatch.group_id == group_id).first()
    if existing is not None:
        if existing.user_id != user_id:
            raise HTTPException(status_code=409, detail="Идентификатор серии уже принадлежит другому пользователю.")
        return json.loads(existing.job_ids or "[]"), group_id

    job_ids: list[str] = []
    pricing = get_pricing_config()
    # max_charge is the app-side per-job reserve limit; do not halve it here.
    # The Batch rate reduction is already applied to provider usage at finalization.
    reserve_each = float(pricing["max_charge"])

    try:
        # Lock the per-user row for every account, including owners with unlimited
        # in-app balance. This prevents two simultaneous HTTP requests from both
        # passing the one-active-series guard and creating duplicate provider work.
        user = get_or_create_user(db, user_id)
        user = (
            db.query(User)
            .filter(User.user_id == user_id)
            .with_for_update()
            .first()
        )
        if user is None:
            raise HTTPException(status_code=500, detail="Не удалось заблокировать аккаунт для безопасной регистрации серии.")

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

        active_series_count = (
            db.query(func.count(GPTImageBatch.id))
            .filter(
                GPTImageBatch.user_id == user_id,
                GPTImageBatch.status.in_(
                    ("PREPARING", "UPLOADING", "SUBMISSION_UNKNOWN", "SUBMITTED", "QUEUED", "VALIDATING", "IN_PROGRESS", "FINALIZING", "CANCELLING")
                ),
            )
            .scalar()
            or 0
        )
        if active_series_count >= MAX_ACTIVE_BATCH_SERIES_PER_USER:
            raise HTTPException(
                status_code=409,
                detail="У вас уже есть незавершённая Batch-серия. Новая платная серия заблокирована до завершения или подтверждения статуса предыдущей.",
            )

        reserved_per_job = 0.0
        if user_id not in UNLIMITED_USER_IDS:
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
                        f"Для запуска {len(tasks)} GPT-заданий нужен внутренний резерв ${reserve_total:.2f}. "
                        f"Доступно с учётом уже поставленных задач: ${max(available, 0):.2f}. "
                        "Резерв приложения не является балансом OpenAI; фактическая стоимость провайдера определяется по usage."
                    ),
                )
            reserved_per_job = reserve_each

        for task in tasks:
            # Frontend supplies a stable UUID so a lost HTTP response can be reconciled.
            job_id = str(task["task_id"])
            job_ids.append(job_id)
            job_payload = {
                "task_id": job_id,
                "prompt": task["prompt"],
                "settings": task["settings"],
                "quality": task["quality"],
                "complexity": task["complexity"],
            }
            db.add(
                GPTImageJob(
                    job_id=job_id,
                    user_id=user_id,
                    job_kind="template",
                    status="BATCH_PREPARING",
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
    except IntegrityError:
        db.rollback()
        # A concurrent duplicate POST may have won the unique group_id race.
        existing = db.query(GPTImageBatch).filter(GPTImageBatch.group_id == group_id).first()
        if existing is not None and existing.user_id == user_id:
            return json.loads(existing.job_ids or "[]"), group_id
        raise HTTPException(status_code=409, detail="Не удалось безопасно зарегистрировать серию. Проверьте её статус перед повторной отправкой.")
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
    """Persist one Batch result idempotently; keep FINALIZING on transient errors."""
    job_id = line.get("custom_id")
    if not job_id:
        return None

    row = db.query(GPTImageJob).filter(GPTImageJob.job_id == job_id).first()
    if row is None or row.user_id != user_id:
        return job_id
    # A previous poll may already have committed this exact result.
    if row.charged or row.status == "COMPLETED":
        return job_id

    response = line.get("response") or {}
    status_code = int(response.get("status_code") or 0)
    if status_code != 200:
        error = line.get("error") or response.get("body") or {}
        message = error.get("message") if isinstance(error, dict) else str(error)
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
        # Do not silently call this a failed generation: OpenAI may have rendered
        # and charged the image. Keep the Batch in FINALIZING so the same output
        # can be fetched/inspected again; never create a replacement generation.
        raise RuntimeError(
            f"Не удалось извлечь изображение или usage из уже завершённого Batch для {job_id}: {type(exc).__name__}: {exc}"
        ) from exc

    raw_output_path = os.path.join(OUTPUT_DIR, f"gpt_create_{job_id}.png")
    output_path = raw_output_path
    output_mime = "image/png"
    output_info = None
    try:
        # Persist the unmodified provider output first. Local print/export errors
        # must not discard an image that OpenAI has already billed.
        with open(raw_output_path, "wb") as handle:
            handle.write(image_bytes)

        payload = json.loads(row.input_data or "{}")
        settings = payload.get("settings")
        if settings:
            try:
                processed_bytes, processed_mime, extension, processed_info = apply_output_settings(image_bytes, settings)
                processed_path = os.path.join(OUTPUT_DIR, f"gpt_create_{job_id}.{extension}")
                temp_path = processed_path + ".tmp"
                with open(temp_path, "wb") as handle:
                    handle.write(processed_bytes)
                os.replace(temp_path, processed_path)
                if processed_path != raw_output_path and os.path.exists(raw_output_path):
                    os.remove(raw_output_path)
                output_path = processed_path
                output_mime = processed_mime
                output_info = processed_info
            except Exception as export_exc:
                print(
                    f"Batch output settings failed for {job_id}; preserving original PNG: "
                    f"{type(export_exc).__name__}: {export_exc}"
                )

        _finish_success(db, job_id, user_id, output_path, output_mime, billing, output_info=output_info)
    except Exception as exc:
        db.rollback()
        # Do not delete the provider's raw image on a transient database/finalize
        # error. The Batch remains FINALIZING and the next poll can safely process
        # the same custom_id again; _finish_success is idempotent via row.charged.
        raise RuntimeError(
            f"Не удалось завершить сохранение уже созданного изображения {job_id}: {type(exc).__name__}: {exc}"
        ) from exc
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
    # Do not mark a provider-completed Batch as locally completed until every
    # output/error line has been downloaded and persisted. FINALIZING is polled
    # again after transient Railway/storage/database failures.
    provider_status = status.upper()[:32]
    batch_row.status = "FINALIZING" if status in {"completed", "failed", "expired", "cancelled"} else provider_status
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

        # Keep provider output/error files for audit and recovery. The previous
        # cleanup deleted output_file_id immediately after finalization, making
        # the OpenAI dashboard link return "No such File object". Source uploads
        # and JSONL input are safe to remove after every line has been persisted.
        for file_id in json.loads(batch_row.image_file_ids or "[]"):
            _delete_openai_file(file_id)
        _delete_openai_file(batch_row.input_file_id)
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
            .filter(GPTImageBatch.input_data != DIRECT_QUEUE_TRACKER_MARKER)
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
        "batch_only_for_templates": False,
        "standard_fallback_enabled": False,
        "template_execution_mode": "standard_images_api_parallel",
        "max_direct_templates_per_character": MAX_DIRECT_JOBS_PER_SERIES,
        "max_direct_jobs_per_launch": 40,
        "worker_concurrency": GPT_IMAGE_WORKER_CONCURRENCY,
        "legacy_batch_max_jobs_per_series": MAX_BATCH_JOBS_PER_SERIES,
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
    # Template and collage jobs use the same persistent Images API worker as
    # other GPT Image jobs. There is no Batch-to-Standard fallback: this is the
    # primary production path and each job is submitted exactly once.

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
        if not source_images or len(source_images) > 4:
            raise HTTPException(status_code=400, detail="Для референса персонажа загрузите от 1 до 4 исходных фотографий.")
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
            if len(source_images) > 4:
                raise HTTPException(status_code=400, detail="Для одного персонажа допускается не более четырёх исходных фотографий.")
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
        prompt += "\n\n" + FACE_GEOMETRY_PRESERVATION_PROMPT
        prompt += "\n\n" + FACE_HEAD_BODY_NATURALNESS_PROMPT
        prompt += "\n\n" + FACE_HAIR_HEADWEAR_INTEGRATION_PROMPT
        prompt += "\n\n" + FACE_TEMPLATE_EXPRESSION_GAZE_PROMPT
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



DIRECT_QUEUE_TRACKER_MARKER = json.dumps({"mode": "direct_parallel_queue"})


def _reserve_direct_queue_series(
    db: Session,
    user_id: str,
    group_id: str,
    tasks: list[dict],
) -> GPTImageBatch:
    """Atomically register up to eight standard Images API jobs for one character."""
    existing = db.query(GPTImageBatch).filter(GPTImageBatch.group_id == group_id).first()
    if existing is not None:
        if existing.user_id != user_id:
            raise HTTPException(status_code=409, detail="Идентификатор серии уже принадлежит другому пользователю.")
        return existing
    if not tasks or len(tasks) > MAX_DIRECT_JOBS_PER_SERIES:
        raise HTTPException(status_code=400, detail=f"На одного персонажа допускается от 1 до {MAX_DIRECT_JOBS_PER_SERIES} шаблонов за запуск.")

    pricing = get_pricing_config()
    reserve_each = float(pricing["max_charge"])
    try:
        get_or_create_user(db, user_id)
        user = db.query(User).filter(User.user_id == user_id).with_for_update().first()
        if user is None:
            raise HTTPException(status_code=500, detail="Не удалось заблокировать аккаунт для регистрации серии.")

        active_count = (
            db.query(func.count(GPTImageJob.id))
            .filter(GPTImageJob.user_id == user_id, GPTImageJob.status.in_(ACTIVE_JOB_STATUSES))
            .scalar() or 0
        )
        if active_count + len(tasks) > MAX_ACTIVE_JOBS_PER_USER:
            raise HTTPException(
                status_code=429,
                detail=f"У вас уже {active_count} активных GPT-заданий; лимит очереди — {MAX_ACTIVE_JOBS_PER_USER}.",
            )

        reserved_per_job = 0.0
        if user_id not in UNLIMITED_USER_IDS:
            already_reserved = (
                db.query(func.coalesce(func.sum(GPTImageJob.reserved_usd), 0.0))
                .filter(GPTImageJob.user_id == user_id, GPTImageJob.status.in_(ACTIVE_JOB_STATUSES))
                .scalar() or 0.0
            )
            reserve_total = reserve_each * len(tasks)
            available = float(user.balance_usd or 0.0) - float(already_reserved)
            if available + 1e-9 < reserve_total:
                raise HTTPException(
                    status_code=402,
                    detail=(
                        f"Для регистрации {len(tasks)} заданий нужен внутренний резерв ${reserve_total:.2f}; "
                        f"доступно ${max(available, 0.0):.2f}. Это резерв приложения, не баланс OpenAI."
                    ),
                )
            reserved_per_job = reserve_each

        job_ids = []
        now = datetime.utcnow()
        for task in tasks:
            job_id = str(task["task_id"])
            job_ids.append(job_id)
            payload = {
                "prompt": task["prompt"],
                "images": [
                    {
                        "name": image["name"],
                        "mime": image["mime"],
                        "data": base64.b64encode(image["data"]).decode("ascii"),
                    }
                    for image in task["images"]
                ],
                "settings": task["settings"],
                "quality": task["quality"],
                "complexity": task["complexity"],
                "direct_group_id": group_id,
                "face_lock": task.get("face_lock"),
                "identity_match": task.get("identity_match"),
                "face_diagnostics": task.get("face_diagnostics"),
            }
            db.add(GPTImageJob(
                job_id=job_id,
                user_id=user_id,
                job_kind="template",
                status="QUEUED",
                input_data=json.dumps(payload, ensure_ascii=False),
                output_path=None,
                output_mime=None,
                output_info=None,
                price_usd=0.0,
                provider_cost_usd=0.0,
                reserved_usd=reserved_per_job,
                charged=0,
                usage_data=None,
                error=None,
                created_at=now,
                updated_at=now,
            ))

        tracker = GPTImageBatch(
            group_id=group_id,
            user_id=user_id,
            openai_batch_id=None,
            input_file_id=None,
            output_file_id=None,
            error_file_id=None,
            image_file_ids="[]",
            job_ids=json.dumps(job_ids),
            input_data=DIRECT_QUEUE_TRACKER_MARKER,
            status="DIRECT_QUEUE",
            error=None,
            created_at=now,
            updated_at=now,
        )
        db.add(tracker)
        db.commit()
        db.refresh(tracker)
        return tracker
    except IntegrityError:
        db.rollback()
        existing = db.query(GPTImageBatch).filter(GPTImageBatch.group_id == group_id).first()
        if existing is not None and existing.user_id == user_id:
            return existing
        raise HTTPException(status_code=409, detail="Серия уже зарегистрирована. Проверьте её статус; повторная отправка запрещена.")
    except Exception:
        db.rollback()
        raise


@router.post("/direct-series", status_code=202)
async def enqueue_direct_gpt_image_series(
    source_files: list[UploadFile] = File(...),
    scene_files: list[UploadFile] = File(...),
    prompts_json: str = Form(...),
    group_id: str = Form(...),
    consent: bool = Form(False),
    face_diagnostics: bool = Form(False),
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    """Queue up to eight standard Images API edits with per-template pose matching."""
    if not os.getenv("OPENAI_API_KEY"):
        raise HTTPException(status_code=503, detail="OPENAI_API_KEY не настроен на сервере.")
    _check_consent(consent)
    group_id = (group_id or "").strip()
    if not group_id or len(group_id) > 64 or not all(ch.isalnum() or ch in "-_" for ch in group_id):
        raise HTTPException(status_code=400, detail="Передан некорректный идентификатор серии.")

    # Idempotency check happens before reading/uploading the multipart files.
    existing = db.query(GPTImageBatch).filter(GPTImageBatch.group_id == group_id).first()
    if existing is not None:
        if existing.user_id != user_id:
            raise HTTPException(status_code=409, detail="Идентификатор серии уже принадлежит другому пользователю.")
        return _series_status_payload(db, existing)

    if not source_files or len(source_files) > 4:
        raise HTTPException(status_code=400, detail="Передайте от 1 до 4 отдельных оригинальных фотографий персонажа. Контактный лист Backend соберёт автоматически.")
    if not scene_files or len(scene_files) > MAX_DIRECT_JOBS_PER_SERIES:
        raise HTTPException(status_code=400, detail=f"На одного персонажа допускается от 1 до {MAX_DIRECT_JOBS_PER_SERIES} шаблонов.")
    if len(prompts_json) > 50_000:
        raise HTTPException(status_code=413, detail="Слишком большой список параметров заданий.")
    try:
        specs = json.loads(prompts_json)
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail="Список промптов передан в неверном JSON-формате.")
    if not isinstance(specs, list) or len(specs) != len(scene_files):
        raise HTTPException(status_code=400, detail="Количество промптов должно совпадать с количеством сцен.")

    sources = []
    scenes = []
    total_bytes = 0
    for upload in source_files:
        if not upload.filename:
            raise HTTPException(status_code=400, detail="Не выбран один из референсов личности.")
        source = await _consume_upload(upload)
        total_bytes += len(source["data"])
        sources.append(source)
    for upload in scene_files:
        if not upload.filename:
            raise HTTPException(status_code=400, detail="Не выбран файл сцены для одного из шаблонов.")
        scene = await _consume_upload(upload)
        total_bytes += len(scene["data"])
        scenes.append(scene)
    if total_bytes > MAX_DIRECT_SERIES_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Исходные фотографии и сцены превышают лимит размера серии. OpenAI ещё не вызывался.")

    # Analyse all reference photos and scenes before reserving funds or calling
    # OpenAI. One Face Mesh graph is reused for this character's whole group.
    try:
        profiles = await asyncio.to_thread(
            analyse_face_poses,
            sources + scenes,
            auto_orient_first_n=len(sources),
        )
    except PoseMatchingError as exc:
        raise HTTPException(status_code=503, detail=f"Анализ ракурсов недоступен: {exc} OpenAI не вызывался.")
    source_profiles = profiles[:len(sources)]
    scene_profiles = profiles[len(sources):]

    # Apply selected raster rotations for all source photos first. Then run one
    # shared FaceMesh/Pose post-check over the exact encoded bytes that will be
    # used in the contact sheet and sent to OpenAI.
    source_orientation_audit = [None] * len(sources)
    normalized_records = []
    try:
        for source_index, (source, profile) in enumerate(zip(sources, source_profiles)):
            original_name = source.get("name") or f"reference-{source_index + 1}.jpg"
            if not profile:
                normalized_records.append(None)
                source_orientation_audit[source_index] = {
                    "source_index_1based": source_index + 1,
                    "source_name": original_name,
                    "status": "face_not_detected",
                    "rotation_ccw": None,
                    "reason": "Лицо не обнаружено на этом исходнике.",
                }
                continue
            rotation_ccw = int(profile.get("orientation_rotation_ccw", 0) or 0)
            normalized_bytes, changed = normalize_face_reference_bytes(source["data"], rotation_ccw)
            normalized_records.append({
                "source_index": source_index,
                "source_name": original_name,
                "rotation_ccw": rotation_ccw,
                "data": normalized_bytes,
                "changed": bool(changed),
                "candidate_profile": profile,
            })

        verification_records = [item for item in normalized_records if item is not None]
        verifications = await asyncio.to_thread(
            verify_normalized_face_references,
            [item["data"] for item in verification_records],
            [bool(item["rotation_ccw"]) for item in verification_records],
        )
        verification_by_source = {
            item["source_index"]: verification
            for item, verification in zip(verification_records, verifications)
        }

        for source_index, (source, candidate_profile) in enumerate(zip(sources, source_profiles)):
            original_name = source.get("name") or f"reference-{source_index + 1}.jpg"
            if not candidate_profile:
                continue
            record = normalized_records[source_index]
            verification = verification_by_source.get(source_index) or {}
            audit_item = {
                "source_index_1based": source_index + 1,
                "source_name": original_name,
                "rotation_ccw": int(record["rotation_ccw"]),
                "normalization_changed_bytes": bool(record["changed"]),
                "verified": bool(verification.get("verified")),
                "verification_confidence": verification.get("confidence"),
                "reason": verification.get("reason"),
                "body_metrics": verification.get("body_metrics"),
                "face_metrics": verification.get("face_metrics"),
            }
            source_orientation_audit[source_index] = audit_item
            if not verification.get("verified") or not verification.get("profile"):
                source_profiles[source_index] = None
                source["orientation_rejected"] = True
                source["orientation_rejection_reason"] = verification.get("reason") or "Постпроверка JPEG не пройдена."
                continue

            orientation_fields = {
                key: candidate_profile.get(key)
                for key in (
                    "orientation_rotation_ccw", "orientation_normalized", "orientation_score_gain",
                    "orientation_opposite_candidate_score", "orientation_opposite_ambiguous",
                )
            }
            verified_profile = dict(verification["profile"])
            verified_profile.update(orientation_fields)
            verified_profile.update({
                "orientation_confidence": verification.get("confidence") or "low",
                "orientation_verified_by_body": verification.get("body_metrics", {}).get("body_upright") is True,
                "orientation_validation": {
                    "verified": True,
                    "confidence": verification.get("confidence"),
                    "reason": verification.get("reason"),
                    "body_metrics": verification.get("body_metrics"),
                },
                "original_source_name": original_name,
                "orientation_applied_to_upload": bool(record["changed"]),
            })
            source_profiles[source_index] = verified_profile
            source["data"] = record["data"]
            source["mime"] = "image/jpeg" if record["changed"] else source.get("mime", "image/jpeg")
            source["original_name"] = original_name
            source["name"] = (
                f"{os.path.splitext(original_name)[0]}-upright.jpg"
                if record["changed"] else original_name
            )
            verified_profile["normalized_source_name"] = source["name"]
        source_orientation_audit = [item for item in source_orientation_audit if item is not None]
    except PoseMatchingError as exc:
        raise HTTPException(status_code=422, detail=f"Не удалось исправить ориентацию исходника: {exc} OpenAI не вызывался.")
    if not any(profile and int(profile.get("face_width_px", 0)) >= 64 for profile in source_profiles):
        reasons = [item.get("reason") for item in source_orientation_audit if item.get("reason")]
        detail = " Ни один исходник не прошёл независимую проверку вертикальной ориентации; поверните фотографии вручную и загрузите снова."
        if reasons:
            detail += " Причина: " + "; ".join(reasons[:2])
        raise HTTPException(status_code=422, detail="Не удалось безопасно подтвердить ориентацию ни одного исходника." + detail + " OpenAI не вызывался.")

    try:
        specs = [spec if isinstance(spec, dict) else None for spec in specs]
        if any(spec is None for spec in specs):
            raise HTTPException(status_code=400, detail="Параметры одного из заданий имеют неверный формат.")

        tasks = []
        seen_ids = set()
        contact_sheet_cache: dict[int, dict | None] = {}
        face_assets_cache: dict[int, object] = {}
        for index, (spec, scene, target_profile) in enumerate(zip(specs, scenes, scene_profiles)):
            prompt = _check_prompt(spec.get("prompt", ""))
            try:
                settings = validate_output_settings(spec.get("settings", {}))
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc))

            identity_match = choose_best_source(source_profiles, target_profile, preferred_source_index=0)
            selected_index = int(identity_match["source_index"])
            selected_source = sources[selected_index]
            if selected_index not in contact_sheet_cache:
                contact_sheet_cache[selected_index] = _build_identity_contact_sheet(sources, source_profiles, selected_index)
            contact_sheet = contact_sheet_cache[selected_index]

            images = [selected_source]
            if contact_sheet is not None:
                images.append(contact_sheet)
            images.append(scene)
            if sum(len(item["data"]) for item in images) > MAX_IMAGE_BYTES:
                raise HTTPException(status_code=413, detail=f"Изображения для шаблона {index + 1} превышают лимит OpenAI 80 МБ.")

            face_lock_payload = None
            diagnostic_mask_error = None
            # A protected OpenAI edit mask is enabled for both strict PIXEL_LOCK
            # and geometrically close CLOSE_GUIDED matches. Pixel compositing is
            # a separate, stricter operation and remains PIXEL_LOCK-only.
            use_face_mask = bool(identity_match.get("face_mask", identity_match.get("face_lock")))
            restore_original_pixels = bool(identity_match.get("pixel_restore", identity_match.get("face_lock")))
            restore_face_features = bool(identity_match.get("feature_restore", False))
            # Diagnostic mode is opt-in and captures only the first selected
            # template in this character series. It does not alter model,
            # prompt, image inputs, queue concurrency, quality or billing.
            diagnostic_for_task = bool(face_diagnostics and index == 0)
            face_mask_png_for_task = None
            local_gaze_mask_info = {"applied": False, "regions": 0, "reason": "face_mask_not_used"}
            if use_face_mask or diagnostic_for_task:
                if selected_index not in face_assets_cache:
                    try:
                        face_assets_cache[selected_index] = await asyncio.to_thread(
                            build_face_lock_assets,
                            selected_source["data"],
                            identity_match["source_pose"].get("face_bbox"),
                        )
                    except FaceLockError as exc:
                        face_assets_cache[selected_index] = None
                        if use_face_mask:
                            # Fail closed for the mask itself. Keep the selected
                            # real source, but never claim that a protected mask
                            # was used when mask construction failed.
                            identity_match["face_lock"] = False
                            identity_match["face_mask"] = False
                            identity_match["pixel_restore"] = False
                            identity_match["feature_restore"] = False
                            identity_match["match_class"] = "CLOSE_GUIDED"
                            identity_match["face_lock_skip_reason"] = f"Защитная маска не построена: {exc}"
                            identity_match["message"] = (
                                f"Выбрано исходное фото №{selected_index + 1}, но защитная маска не построена ({exc}). "
                                "Генерация продолжится по лучшему реальному ракурсу без FaceLock; сходство нужно проверить."
                            )
                            use_face_mask = False
                            restore_original_pixels = False
                            restore_face_features = False
                        if diagnostic_for_task:
                            diagnostic_mask_error = str(exc)
                face_assets = face_assets_cache.get(selected_index)
                face_mask_png_for_task = face_assets.mask_png if face_assets is not None else None
                if face_assets is not None and use_face_mask:
                    # Keep the complete face protected. When the measured gaze
                    # differs slightly from the template, open only two tiny
                    # iris-sized windows; if confidence/range checks fail, the
                    # original full-face mask is retained unchanged.
                    face_mask_png_for_task, local_gaze_mask_info = add_local_iris_edit_windows(
                        face_mask_png_for_task,
                        identity_match.get("source_pose"),
                        identity_match.get("deltas") or {},
                    )
                    if local_gaze_mask_info.get("applied"):
                        # Pixel/feature restoration would overwrite the new
                        # iris position, so leave those two small areas to the
                        # masked edit while all other face pixels remain locked.
                        restore_original_pixels = False
                        restore_face_features = False
                        identity_match["pixel_restore"] = False
                        identity_match["feature_restore"] = False
                    identity_match["local_gaze_edit_mask_applied"] = bool(local_gaze_mask_info.get("applied"))
                    identity_match["local_gaze_edit_mask_reason"] = local_gaze_mask_info.get("reason")
                    face_lock_payload = {
                        "version": "pose-matched-mask-first-v4-local-iris",
                        "mask_png_b64": base64.b64encode(face_mask_png_for_task).decode("ascii"),
                        "face_bbox": list(face_assets.face_bbox),
                        "green_screen": bool(face_assets.green_screen),
                        "source_pose": identity_match["source_pose"],
                        "restore_original_pixels": bool(restore_original_pixels),
                        "restore_face_features": bool(restore_face_features),
                        "local_gaze_edit_mask_applied": bool(local_gaze_mask_info.get("applied")),
                        "local_gaze_edit_mask_reason": local_gaze_mask_info.get("reason"),
                        "local_gaze_edit_regions": int(local_gaze_mask_info.get("regions", 0)),
                        "mode": (
                            "mask_and_pixel_restore" if restore_original_pixels
                            else "mask_and_feature_restore" if restore_face_features
                            else "mask_only_local_iris" if local_gaze_mask_info.get("applied")
                            else "mask_only"
                        ),
                    }
            else:
                face_assets = None

            face_diagnostics_payload = None
            if diagnostic_for_task:
                face_diagnostics_payload = {
                    "enabled": True,
                    "mask_png_b64": (
                        base64.b64encode(face_mask_png_for_task or face_assets.mask_png).decode("ascii")
                        if face_assets is not None else None
                    ),
                    "mask_error": diagnostic_mask_error,
                    "mask_sent_to_openai": bool(face_lock_payload),
                    "local_gaze_edit_mask_applied": bool(local_gaze_mask_info.get("applied")),
                    "local_gaze_edit_mask_reason": local_gaze_mask_info.get("reason"),
                }

            prompt += "\n\n" + (FACE_IDENTITY_LOCK_MULTIPLE_SOURCES if contact_sheet is not None else FACE_IDENTITY_LOCK_PRIMARY_ONLY)
            identity_prompt = _prompt_for_identity_match(identity_match, contact_sheet is not None)
            if identity_prompt:
                prompt += "\n\n" + identity_prompt
            if face_lock_payload:
                # Preserve the previously validated mask-first path for frontal
                # scenes and for half-turn/profile sources that already match.
                # Keep the geometry/head-body guards that were always present in
                # PoseAndHeadwearFix; the mask alone is not a replacement for them.
                prompt += "\n\n" + FACE_MASKED_EDIT_INSTRUCTIONS
                prompt += "\n\n" + FACE_GEOMETRY_PRESERVATION_PROMPT
                prompt += "\n\n" + FACE_HEAD_BODY_NATURALNESS_PROMPT
            elif identity_match.get("pose_transfer_required"):
                # Only reconstruct pose when no sufficiently close real source
                # exists. Use the transfer-specific geometry guards in this path.
                prompt += "\n\n" + FACE_POSE_TRANSFER_PROMPT
                prompt += "\n\n" + FACE_GEOMETRY_POSE_TRANSFER_PROMPT
                prompt += "\n\n" + FACE_HEAD_BODY_POSE_TRANSFER_PROMPT
            else:
                prompt += "\n\n" + FACE_TEMPLATE_HEAD_POSE_PROMPT
                prompt += "\n\n" + FACE_GEOMETRY_PRESERVATION_PROMPT
                prompt += "\n\n" + FACE_HEAD_BODY_NATURALNESS_PROMPT
            # Keep headwear integration and expression/gaze guidance in every mode.
            prompt += "\n\n" + FACE_HAIR_HEADWEAR_INTEGRATION_PROMPT
            prompt += "\n\n" + FACE_TEMPLATE_EXPRESSION_GAZE_PROMPT
            if identity_match.get("pose_mode") == "FRONTAL":
                prompt += "\n\n" + FACE_FRONTAL_IDENTITY_PROMPT
            elif identity_match.get("pose_mode") == "PROFILE":
                prompt += "\n\n" + FACE_PROFILE_LIMIT_PROMPT

            task_id = str(spec.get("task_id") or uuid.uuid4().hex).strip()
            if len(task_id) > 64 or not all(ch.isalnum() or ch in "-_" for ch in task_id) or task_id in seen_ids:
                raise HTTPException(status_code=400, detail=f"Некорректный или повторяющийся ID задания {index + 1}.")
            seen_ids.add(task_id)

            # Keep compact metadata in the persistent payload. The selected
            # pose profile is retained for post-generation alignment; the UI
            # gets a readable summary and measured deltas.
            public_identity = {
                "source_index": selected_index,
                "source_name": selected_source.get("original_name") or selected_source["name"],
                "normalized_source_name": selected_source["name"],
                "match_class": identity_match["match_class"],
                "face_lock": bool(face_lock_payload),
                "face_mask_sent": bool(face_lock_payload),
                "pixel_restore_enabled": bool(face_lock_payload and face_lock_payload.get("restore_original_pixels")),
                "feature_restore_enabled": bool(face_lock_payload and face_lock_payload.get("restore_face_features")),
                "local_gaze_edit_mask_applied": bool(local_gaze_mask_info.get("applied")),
                "local_gaze_edit_mask_reason": local_gaze_mask_info.get("reason"),
                "face_lock_skip_reason": identity_match.get("face_lock_skip_reason"),
                "pose_transfer_required": bool(identity_match.get("pose_transfer_required")),
                "pose_transfer_reason": identity_match.get("pose_transfer_reason"),
                "pose_mode": identity_match.get("pose_mode"),
                "pose_mode_warning": identity_match.get("pose_mode_warning"),
                "profile_reference_available": bool(identity_match.get("profile_reference_available")),
                "deltas": identity_match.get("deltas"),
                "score": identity_match.get("score"),
                "smile_reference_available": bool(identity_match.get("smile_reference_available")),
                "smile_priority_applied": bool(identity_match.get("smile_priority_applied")),
                "target_smiling": bool(identity_match.get("target_smiling")),
                "target_smile_detected_by_mesh": identity_match.get("target_smile_detected_by_mesh"),
                "template_requires_smile": bool(identity_match.get("template_requires_smile")),
                "selected_source_smiling": bool(identity_match.get("selected_source_smiling")),
                "smile_selection_warning": identity_match.get("smile_selection_warning"),
                "source_candidate_summary": identity_match.get("source_candidate_summary"),
                "orientation_rotation_ccw": int(identity_match.get("source_pose", {}).get("orientation_rotation_ccw", 0) or 0),
                "orientation_confidence": identity_match.get("source_pose", {}).get("orientation_confidence"),
                "orientation_normalized": bool(identity_match.get("source_pose", {}).get("orientation_normalized")),
                "orientation_validation": identity_match.get("source_pose", {}).get("orientation_validation"),
                "message": identity_match["message"],
            }
            identity_payload = {
                **public_identity,
                "source_pose": identity_match.get("source_pose"),
                "target_pose": identity_match.get("target_pose"),
                "reference_orientation_audit": source_orientation_audit,
                "head_pose_prompt_version": (
                    "template-pose-transfer-v3-expression-gaze" if identity_match.get("pose_transfer_required")
                    else "template-pose-preserve-v2-expression-gaze"
                ),
                "expression_gaze_prompt_version": "template-smile-priority-template-direction-local-iris-v2",
                "pose_transfer_required": bool(identity_match.get("pose_transfer_required")),
                "pose_transfer_reason": identity_match.get("pose_transfer_reason"),
                "pose_mode": identity_match.get("pose_mode"),
                "pose_mode_warning": identity_match.get("pose_mode_warning"),
                "profile_reference_available": bool(identity_match.get("profile_reference_available")),
                "headwear_prompt_version": "natural-headwear-fit-v3",
            }
            tasks.append({
                "task_id": task_id,
                "prompt": prompt,
                "settings": settings,
                "quality": _quality_for_settings(settings),
                "complexity": _complexity_for_settings(settings),
                "images": images,
                "face_lock": face_lock_payload,
                "identity_match": identity_payload,
                "face_diagnostics": face_diagnostics_payload,
            })
    except PoseMatchingError as exc:
        raise HTTPException(status_code=422, detail=f"Не удалось подобрать ракурс: {exc} OpenAI не вызывался.")

    tracker = _reserve_direct_queue_series(db, user_id, group_id, tasks)
    return _series_status_payload(db, tracker)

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
                    f"Генерация уже выполнена и сохранена, но доступного внутреннего остатка недостаточно для оплаты ${price:.4f}. "
                    "Повторно генерировать нельзя: добавьте средства для завершения оплаты уже готового результата."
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



def _batch_submission_failed(group_id: str, message: str, cleanup_files: bool = True, definite_rejection: bool = False) -> None:
    """Mark a definitely-not-submitted Batch as failed. Never fall back to standard pricing."""
    db = SessionLocal()
    file_ids = []
    input_file_id = None
    try:
        batch = db.query(GPTImageBatch).filter(GPTImageBatch.group_id == group_id).with_for_update().first()
        if batch is None:
            return
        # Network ambiguity may mean OpenAI accepted the Batch. Only an explicit HTTP 4xx
        # response (definite_rejection=True) permits marking it failed.
        if (batch.status == "SUBMISSION_UNKNOWN" or batch.openai_batch_id) and not definite_rejection:
            return
        try:
            file_ids = json.loads(batch.image_file_ids or "[]")
        except Exception:
            file_ids = []
        input_file_id = batch.input_file_id
        batch.status = "FAILED"
        batch.error = (message or "Не удалось подготовить OpenAI Batch.")[:1500]
        batch.input_data = None
        batch.updated_at = datetime.utcnow()
        for job_id in json.loads(batch.job_ids or "[]"):
            row = db.query(GPTImageJob).filter(GPTImageJob.job_id == job_id).first()
            if row and row.status != "COMPLETED":
                row.status = "FAILED"
                row.reserved_usd = 0.0
                row.error = batch.error
                row.updated_at = datetime.utcnow()
        db.commit()
    except Exception as exc:
        db.rollback()
        print(f"Failed to mark Batch {group_id} as failed: {type(exc).__name__}: {exc}")
    finally:
        db.close()
    if cleanup_files:
        for file_id in file_ids:
            _delete_openai_file(file_id)
        _delete_openai_file(input_file_id)


def _save_batch_upload_progress(group_id: str, file_ids: list[str], input_file_id: str | None = None) -> None:
    db = SessionLocal()
    try:
        batch = db.query(GPTImageBatch).filter(GPTImageBatch.group_id == group_id).first()
        if batch:
            batch.image_file_ids = json.dumps(file_ids)
            if input_file_id:
                batch.input_file_id = input_file_id
            batch.updated_at = datetime.utcnow()
            db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def _build_batch_image_edit_body(
    prompt: str,
    source_file_ids: list[str],
    scene_file_id: str,
    quality: str,
    complexity: str,
    size: str,
    safety_identifier: str,
) -> dict:
    """Build the documented JSON body for POST /v1/images/edits in a Batch JSONL row."""
    return {
        "model": GPT_IMAGE_MODEL,
        "prompt": prompt,
        # JSON requests use the plural `images` array. The multipart form
        # syntax (`image[]`) is different; do not copy it into Batch JSONL.
        "images": ([{"file_id": file_id} for file_id in source_file_ids]
                   + [{"file_id": scene_file_id}]),
        "quality": quality,
        "complexity": complexity,
        "size": size,
        "output_format": "png",
        "n": 1,
        "safety_identifier": safety_identifier,
    }


def _submit_next_preparing_batch_sync() -> bool:
    """Upload files and submit one Batch off the HTTP request path."""
    db = SessionLocal()
    group_id = None
    snapshot = None
    try:
        row = (
            db.query(GPTImageBatch)
            .filter(GPTImageBatch.status == "PREPARING")
            .order_by(GPTImageBatch.created_at.asc())
            .first()
        )
        if row is None:
            return False
        group_id = row.group_id
        claimed = (
            db.query(GPTImageBatch)
            .filter(GPTImageBatch.id == row.id, GPTImageBatch.status == "PREPARING")
            .update({GPTImageBatch.status: "UPLOADING", GPTImageBatch.updated_at: datetime.utcnow()}, synchronize_session=False)
        )
        if not claimed:
            return False
        snapshot = {
            "user_id": row.user_id,
            "job_ids": json.loads(row.job_ids or "[]"),
            "input_data": json.loads(row.input_data or "{}"),
        }
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()

    uploaded_ids: list[str] = []
    batch_input_file_id = None
    submission_started = False
    try:
        raw_sources = snapshot["input_data"].get("sources") or []
        raw_scenes = snapshot["input_data"].get("scenes") or []
        job_ids = snapshot["job_ids"]
        if not raw_sources or not raw_scenes or len(raw_scenes) != len(job_ids):
            raise ValueError("Сохранённые изображения или список заданий серии неполны.")

        sources = [
            {"name": item["name"], "mime": item["mime"], "data": base64.b64decode(item["data"], validate=True)}
            for item in raw_sources
        ]
        scenes = [
            {"name": item["name"], "mime": item["mime"], "data": base64.b64decode(item["data"], validate=True)}
            for item in raw_scenes
        ]

        source_file_ids = []
        for source in sources:
            file_id = _upload_openai_file(source["data"], source["name"], source["mime"], "user_data")
            uploaded_ids.append(file_id)
            source_file_ids.append(file_id)
            _save_batch_upload_progress(group_id, uploaded_ids)

        scene_file_ids = []
        for scene in scenes:
            file_id = _upload_openai_file(scene["data"], scene["name"], scene["mime"], "user_data")
            uploaded_ids.append(file_id)
            scene_file_ids.append(file_id)
            _save_batch_upload_progress(group_id, uploaded_ids)

        db = SessionLocal()
        try:
            jobs = db.query(GPTImageJob).filter(GPTImageJob.job_id.in_(job_ids)).all()
            jobs_by_id = {job.job_id: job for job in jobs}
            if len(jobs_by_id) != len(job_ids):
                raise ValueError("Не все задания серии найдены в базе данных.")

            jsonl_rows = []
            safety_id = hashlib.sha256(str(snapshot["user_id"]).encode("utf-8")).hexdigest()
            for index, (job_id, scene, scene_file_id) in enumerate(zip(job_ids, scenes, scene_file_ids)):
                row = jobs_by_id[job_id]
                job_payload = json.loads(row.input_data or "{}")
                prompt = job_payload["prompt"]
                settings = job_payload.get("settings")
                quality = job_payload.get("quality", _quality_for_settings(settings))
                complexity = job_payload.get("complexity", _complexity_for_settings(settings))
                size = _output_size_for_settings(scene["data"], settings)
                request_body = _build_batch_image_edit_body(
                    prompt=prompt,
                    source_file_ids=source_file_ids,
                    scene_file_id=scene_file_id,
                    quality=quality,
                    complexity=complexity,
                    size=size,
                    safety_identifier=safety_id,
                )
                jsonl_rows.append(json.dumps({
                    "custom_id": job_id,
                    "method": "POST",
                    "url": "/v1/images/edits",
                    "body": request_body,
                }, ensure_ascii=False))
        finally:
            db.close()

        jsonl_data = ("\n".join(jsonl_rows) + "\n").encode("utf-8")
        batch_input_file_id = _upload_openai_file(
            jsonl_data,
            f"create-studio-{group_id}.jsonl",
            "application/jsonl",
            "batch",
        )
        _save_batch_upload_progress(group_id, uploaded_ids, batch_input_file_id)

        # Persist an ambiguous state BEFORE the network request. After this point
        # the worker must reconcile by metadata; it must never submit standard jobs.
        db = SessionLocal()
        try:
            batch = db.query(GPTImageBatch).filter(GPTImageBatch.group_id == group_id).with_for_update().first()
            if batch is None:
                raise RuntimeError("Запись серии исчезла перед созданием Batch.")
            batch.status = "SUBMISSION_UNKNOWN"
            batch.input_file_id = batch_input_file_id
            batch.image_file_ids = json.dumps(uploaded_ids)
            batch.updated_at = datetime.utcnow()
            for job_id in job_ids:
                job = db.query(GPTImageJob).filter(GPTImageJob.job_id == job_id).first()
                if job and job.status not in {"COMPLETED", "FAILED"}:
                    job.status = "BATCH_SUBMISSION_UNKNOWN"
                    job.error = "Проверяем подтверждение OpenAI Batch. Повторная платная отправка заблокирована."
                    job.updated_at = datetime.utcnow()
            db.commit()
        finally:
            db.close()

        submission_started = True
        headers = {
            **_openai_headers(),
            "Content-Type": "application/json",
            "Idempotency-Key": f"create-studio-{group_id}",
        }
        batch_payload = {
            "input_file_id": batch_input_file_id,
            "endpoint": "/v1/images/edits",
            "completion_window": "24h",
            "metadata": {
                "workflow": "create-studio-tiraz",
                "group_id": group_id,
                "user_hash": hashlib.sha256(str(snapshot["user_id"]).encode("utf-8")).hexdigest()[:32],
            },
        }
        try:
            response = requests.post(
                f"{OPENAI_API_ROOT}/batches",
                headers=headers,
                json=batch_payload,
                timeout=120,
            )
        except requests.RequestException as exc:
            print(f"OpenAI Batch submission is ambiguous for {group_id}: {type(exc).__name__}: {exc}")
            return True

        if response.status_code >= 500 or response.status_code == 409:
            print(f"OpenAI Batch response is ambiguous for {group_id}: HTTP {response.status_code} {response.text[:500]}")
            return True
        if response.status_code >= 400:
            # Definite rejection: fail closed. Never transfer these jobs to standard pricing.
            _batch_submission_failed(
                group_id,
                f"OpenAI отклонил Batch API (HTTP {response.status_code}): {response.text[:900]}. Обычная очередь не запускалась, дополнительных генераций не создано.",
                cleanup_files=True,
                definite_rejection=True,
            )
            return True

        try:
            batch_id = str(response.json()["id"])
        except (ValueError, KeyError, TypeError):
            # The request might have been accepted; keep SUBMISSION_UNKNOWN.
            return True

        db = SessionLocal()
        try:
            batch = db.query(GPTImageBatch).filter(GPTImageBatch.group_id == group_id).with_for_update().first()
            if batch:
                batch.openai_batch_id = batch_id
                batch.input_file_id = batch_input_file_id
                batch.image_file_ids = json.dumps(uploaded_ids)
                batch.input_data = None
                batch.status = "SUBMITTED"
                batch.error = None
                batch.updated_at = datetime.utcnow()
            for job_id in job_ids:
                job = db.query(GPTImageJob).filter(GPTImageJob.job_id == job_id).first()
                if job and job.status not in {"COMPLETED", "FAILED"}:
                    job.status = "BATCH_SUBMITTED"
                    job.error = None
                    job.updated_at = datetime.utcnow()
            db.commit()
        finally:
            db.close()
        print(f"OpenAI Batch accepted: group={group_id} batch={batch_id} jobs={len(job_ids)}")
        return True

    except OpenAIBatchRejected as exc:
        _batch_submission_failed(
            group_id,
            f"OpenAI Files API отклонил подготовку Batch: {exc}. Обычная очередь и платный fallback отключены.",
            cleanup_files=True,
        )
        return True
    except Exception as exc:
        # Before the Batch POST, a failure is safe to mark FAILED. After it starts,
        # preserve the ambiguous state and let metadata reconciliation decide.
        if submission_started:
            print(f"Batch submission remains unknown for {group_id}: {type(exc).__name__}: {exc}")
        else:
            _batch_submission_failed(
                group_id,
                f"Не удалось подготовить Batch: {type(exc).__name__}: {exc}. Генерация не была отправлена; обычная очередь не запускалась.",
                cleanup_files=True,
            )
        return True



def _diagnostic_extension(mime: str | None, name: str | None = None) -> str:
    if mime and mime.lower() in {"image/jpeg", "image/jpg"}:
        return ".jpg"
    if mime and mime.lower() == "image/webp":
        return ".webp"
    if mime and mime.lower() == "image/png":
        return ".png"
    extension = os.path.splitext(str(name or ""))[1].lower()
    return extension if extension in {".jpg", ".jpeg", ".png", ".webp"} else ".bin"


def _prune_face_diagnostics() -> None:
    """Remove expired diagnostic bundles; source photos are retained for 24h only."""
    if not os.path.isdir(FACE_DIAGNOSTICS_DIR):
        return
    cutoff = time.time() - FACE_DIAGNOSTICS_TTL_HOURS * 3600
    for entry in os.scandir(FACE_DIAGNOSTICS_DIR):
        if not entry.is_dir(follow_symlinks=False):
            continue
        try:
            if entry.stat(follow_symlinks=False).st_mtime < cutoff:
                import shutil
                shutil.rmtree(entry.path, ignore_errors=True)
        except OSError:
            continue


def _save_face_diagnostic_bundle(
    *,
    job_id: str,
    payload: dict,
    provider_image_bytes: bytes,
    after_face_lock_bytes: bytes,
    final_delivered_bytes: bytes,
    final_delivered_mime: str | None,
    face_lock_result: dict | None,
    billing: dict,
    regional_candidate_bytes: bytes | None = None,
) -> dict:
    """Save private intermediate artifacts for one explicitly opted-in job."""
    from PIL import Image, ImageOps

    diagnostic = payload.get("face_diagnostics") or {}
    if not diagnostic.get("enabled"):
        return {"available": False, "reason": "not_enabled"}

    _prune_face_diagnostics()
    bundle_dir = os.path.join(FACE_DIAGNOSTICS_DIR, job_id)
    os.makedirs(bundle_dir, exist_ok=True)
    raw_images = payload.get("images") or []
    if not raw_images:
        raise RuntimeError("Нет исходного изображения для диагностического комплекта.")

    source = raw_images[0]
    source_bytes = base64.b64decode(source["data"], validate=True)
    scene = raw_images[-1]
    scene_bytes = base64.b64decode(scene["data"], validate=True)
    source_ext = _diagnostic_extension(source.get("mime"), source.get("name"))
    scene_ext = _diagnostic_extension(scene.get("mime"), scene.get("name"))

    artifacts = {
        f"01-selected-original{source_ext}": source_bytes,
    }
    # The direct-series input order is: selected original, optional free
    # contact sheet of the other real views, then the template scene.
    if len(raw_images) >= 3:
        contact_sheet = raw_images[1]
        contact_bytes = base64.b64decode(contact_sheet["data"], validate=True)
        contact_ext = _diagnostic_extension(contact_sheet.get("mime"), contact_sheet.get("name"))
        artifacts[f"02-additional-real-views{contact_ext}"] = contact_bytes
    artifacts.update({
        f"03-template-scene{scene_ext}": scene_bytes,
        "06-openai-before-face-lock.png": provider_image_bytes,
        "07-after-face-lock.png": after_face_lock_bytes,
        f"08-final-delivered{_diagnostic_extension(final_delivered_mime)}": final_delivered_bytes,
    })
    if regional_candidate_bytes:
        # Experimental candidate is intentionally separate from the delivered
        # file. A reviewer can compare it without risking the accepted result.
        artifacts["09-regional-feature-restore-candidate.png"] = regional_candidate_bytes

    mask_b64 = (
        (payload.get("face_lock") or {}).get("mask_png_b64")
        or diagnostic.get("mask_png_b64")
    )
    mask_bytes = None
    if mask_b64:
        try:
            mask_bytes = base64.b64decode(mask_b64, validate=True)
            if not mask_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
                mask_bytes = None
        except Exception:
            mask_bytes = None
    if mask_bytes:
        artifacts["04-face-mask.png"] = mask_bytes
        try:
            base = Image.open(io.BytesIO(source_bytes))
            base = ImageOps.exif_transpose(base).convert("RGBA")
            mask = Image.open(io.BytesIO(mask_bytes)).convert("RGBA")
            if mask.size != base.size:
                mask = mask.resize(base.size, Image.Resampling.LANCZOS)
            alpha = mask.getchannel("A")
            tint = Image.new("RGBA", base.size, (255, 40, 100, 0))
            tint.putalpha(alpha.point(lambda value: int(value * 0.30)))
            overlay = Image.alpha_composite(base, tint)
            out = io.BytesIO()
            overlay.save(out, format="PNG", optimize=True)
            artifacts["05-mask-overlay.png"] = out.getvalue()
        except Exception as exc:
            print(f"Face diagnostics mask overlay skipped for {job_id}: {type(exc).__name__}: {exc}")

    for filename, data in artifacts.items():
        path = os.path.join(bundle_dir, filename)
        temp_path = path + ".tmp"
        with open(temp_path, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)

    identity = payload.get("identity_match") or {}
    manifest = {
        "job_id": job_id,
        "created_at_utc": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "retention_hours": FACE_DIAGNOSTICS_TTL_HOURS,
        "selected_source_index_1based": (int(identity.get("source_index", 0)) + 1),
        "selected_source_name": identity.get("source_name") or source.get("name"),
        "match_class": identity.get("match_class"),
        "identity_score": identity.get("score"),
        "pose_deltas": identity.get("deltas"),
        "smile_reference_available": bool(identity.get("smile_reference_available")),
        "smile_priority_applied": bool(identity.get("smile_priority_applied")),
        "target_smiling": bool(identity.get("target_smiling")),
        "target_smile_detected_by_mesh": identity.get("target_smile_detected_by_mesh"),
        "template_requires_smile": bool(identity.get("template_requires_smile")),
        "selected_source_smiling": bool(identity.get("selected_source_smiling")),
        "smile_selection_warning": identity.get("smile_selection_warning"),
        "source_candidate_summary": identity.get("source_candidate_summary"),
        "source_pose": identity.get("source_pose"),
        "target_pose": identity.get("target_pose"),
        "reference_orientation_audit": identity.get("reference_orientation_audit"),
        "head_pose_prompt_version": identity.get("head_pose_prompt_version"),
        "expression_gaze_prompt_version": identity.get("expression_gaze_prompt_version"),
        "pose_transfer_required": bool(identity.get("pose_transfer_required")),
        "pose_transfer_reason": identity.get("pose_transfer_reason"),
        "headwear_prompt_version": identity.get("headwear_prompt_version"),
        "face_lock_sent_to_openai": bool((payload.get("face_lock") or {}).get("mask_png_b64")),
        "face_mask_mode": (payload.get("face_lock") or {}).get("mode"),
        "local_gaze_edit_mask_applied": bool((payload.get("face_lock") or {}).get("local_gaze_edit_mask_applied", False)),
        "local_gaze_edit_mask_reason": (payload.get("face_lock") or {}).get("local_gaze_edit_mask_reason"),
        "local_gaze_edit_regions": int((payload.get("face_lock") or {}).get("local_gaze_edit_regions", 0)),
        "local_gaze_correction": identity.get("local_gaze_correction"),
        "pixel_restore_enabled": bool((payload.get("face_lock") or {}).get("restore_original_pixels", False)),
        "feature_restore_enabled": bool((payload.get("face_lock") or {}).get("restore_face_features", False)),
        "face_lock_skip_reason": identity.get("face_lock_skip_reason"),
        "diagnostic_mask_available": bool(mask_bytes),
        "diagnostic_mask_error": diagnostic.get("mask_error"),
        "face_lock_result": face_lock_result,
        "regional_feature_candidate": (face_lock_result or {}).get("regional_candidate"),
        "regional_candidate_is_delivered": False,
        "head_geometry_diagnostics": diagnostic.get("head_geometry"),
        "usage": {
            key: billing.get(key)
            for key in ("provider_cost_usd", "image_input_tokens", "text_input_tokens", "image_output_tokens")
        },
        "artifacts": list(artifacts.keys()),
        "note": "Архив содержит персональные фотографии для диагностики; доступен только владельцу задания и автоматически удаляется по истечении срока хранения. Региональный кандидат, если создан, не является доставленным результатом.",
    }
    manifest_path = os.path.join(bundle_dir, "manifest.json")
    with open(manifest_path + ".tmp", "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(manifest_path + ".tmp", manifest_path)

    return {
        "available": True,
        "download_url": f"/api/create/gpt-batch/diagnostics/{job_id}",
        "expires_at_utc": (datetime.utcnow() + timedelta(hours=FACE_DIAGNOSTICS_TTL_HOURS)).isoformat(timespec="seconds") + "Z",
        "artifact_count": len(artifacts) + 1,
        "face_lock_sent_to_openai": bool((payload.get("face_lock") or {}).get("mask_png_b64")),
    }


def _finalize_saved_job_sync(job_id: str) -> bool:
    """Finish billing/export for an already generated image; never calls OpenAI."""
    db = SessionLocal()
    raw_path = None
    final_path = None
    try:
        row = db.query(GPTImageJob).filter(GPTImageJob.job_id == job_id).with_for_update().first()
        if row is None or row.status != "FINALIZING":
            return False
        raw_path = row.output_path
        if not raw_path or not os.path.isfile(raw_path):
            row.error = "Изображение уже создано, но локальный файл результата недоступен. Повторная генерация запрещена; проверьте постоянное хранилище Railway."
            row.updated_at = datetime.utcnow()
            db.commit()
            return False
        try:
            billing = json.loads(row.usage_data or "{}")
            payload = json.loads(row.input_data or "{}")
        except (TypeError, ValueError):
            raise RuntimeError("Не удалось восстановить usage и параметры уже созданного изображения.")
        if not all(key in billing for key in ("provider_cost_usd", "price_usd", "image_input_tokens", "text_input_tokens", "image_output_tokens")):
            raise RuntimeError("В сохранённой записи отсутствует полный usage; платный запрос не повторяется.")

        with open(raw_path, "rb") as handle:
            image_bytes = handle.read()
        provider_image_bytes = image_bytes  # snapshot before any face restoration

        face_lock = payload.get("face_lock") or None
        identity_match = payload.get("identity_match") or {}
        face_lock_result = billing.get("face_lock_result")
        regional_candidate_bytes = None
        raw_images = payload.get("images") or []
        diagnostics_enabled = bool((payload.get("face_diagnostics") or {}).get("enabled"))
        source_bytes_for_diagnostics = None
        source_pose_for_diagnostics = (face_lock or {}).get("source_pose") or identity_match.get("source_pose")
        if diagnostics_enabled and raw_images:
            try:
                source_bytes_for_diagnostics = base64.b64decode(raw_images[0]["data"], validate=True)
                head_geometry = assess_generated_face_geometry(
                    source_bytes_for_diagnostics,
                    provider_image_bytes,
                    source_pose_for_diagnostics or {},
                )
                payload.setdefault("face_diagnostics", {})["head_geometry"] = head_geometry
            except Exception as diagnostic_geometry_exc:
                payload.setdefault("face_diagnostics", {})["head_geometry"] = {
                    "status": "unavailable",
                    "reason": f"{type(diagnostic_geometry_exc).__name__}: {str(diagnostic_geometry_exc)[:180]}",
                }
        if face_lock and not billing.get("face_lock_attempted"):
            if not raw_images:
                raise RuntimeError("В задании отсутствует оригинал для восстановления защищённого лица.")
            source_bytes = source_bytes_for_diagnostics or base64.b64decode(raw_images[0]["data"], validate=True)
            source_pose = source_pose_for_diagnostics

            if bool(face_lock.get("restore_face_features")):
                # CLOSE_GUIDED: restore only the inner facial features after a
                # fresh pose/landmark check on the provider result. Hair, ears,
                # jaw boundary and scene lighting remain generated.
                composited, face_lock_result = restore_original_face_features_aligned(
                    source_bytes,
                    image_bytes,
                    source_pose or {},
                    max_expression_delta=0.22,
                )
            elif not bool(face_lock.get("restore_original_pixels", True)):
                face_lock_result = {
                    "applied": False,
                    "mask_sent_to_openai": True,
                    "method": "protected_mask_only",
                    "reason": "OpenAI получил защитную маску; дополнительное восстановление пропущено, поскольку поза или выражение не прошли безопасный порог.",
                }
                composited = image_bytes
            elif source_pose:
                composited, face_lock_result = restore_original_face_aligned(
                    source_bytes,
                    image_bytes,
                    face_lock.get("face_bbox"),
                    bool(face_lock.get("green_screen")),
                    source_pose,
                )
            else:
                # Backward compatibility for already-created legacy jobs.
                composited = restore_original_face(
                    source_bytes,
                    image_bytes,
                    face_lock.get("face_bbox"),
                    bool(face_lock.get("green_screen")),
                )
                face_lock_result = {"applied": True, "method": "legacy_bbox_composite"}

            # Optional, diagnostics-only regional candidate. It is never
            # promoted to the delivered image automatically, so a good current
            # result cannot be damaged by an experimental local warp. It runs
            # only after the standard restore skipped and only when the user
            # explicitly enabled FaceLock diagnostics for this job.
            if (
                diagnostics_enabled
                and bool(face_lock.get("restore_face_features"))
                and not bool(face_lock_result.get("applied"))
            ):
                regional_candidate_bytes, regional_candidate_info = build_regional_feature_restore_candidate(
                    source_bytes,
                    provider_image_bytes,
                    source_pose or {},
                    max_expression_delta=0.22,
                )
                face_lock_result["regional_candidate"] = regional_candidate_info

            # A failed geometric alignment is recorded without retrying OpenAI.
            if face_lock_result.get("applied"):
                temp_face_path = raw_path + ".face.tmp"
                with open(temp_face_path, "wb") as handle:
                    handle.write(composited)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temp_face_path, raw_path)
                image_bytes = composited
                output_mime = "image/png"
                row.output_mime = output_mime
            billing["face_lock_attempted"] = True
            billing["face_lock_composited"] = bool(face_lock_result.get("applied"))
            billing["face_lock_result"] = face_lock_result
            row.usage_data = json.dumps(billing, ensure_ascii=False)
            row.updated_at = datetime.utcnow()
            db.commit()

        # If the whole-face mask was intentionally omitted for pose transfer,
        # correct only the two iris regions after generation. This is local CPU
        # post-processing: it does not call OpenAI again and never changes head pose.
        local_gaze_correction = None
        if (
            not face_lock
            and identity_match.get("target_pose")
            and not billing.get("local_gaze_correction_attempted")
        ):
            corrected_bytes, local_gaze_correction = correct_generated_gaze_to_template(
                image_bytes,
                identity_match.get("target_pose"),
            )
            billing["local_gaze_correction_attempted"] = True
            billing["local_gaze_correction"] = local_gaze_correction
            identity_match["local_gaze_correction"] = local_gaze_correction
            payload["identity_match"] = identity_match
            if local_gaze_correction.get("applied"):
                temp_gaze_path = raw_path + ".gaze.tmp"
                with open(temp_gaze_path, "wb") as handle:
                    handle.write(corrected_bytes)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temp_gaze_path, raw_path)
                image_bytes = corrected_bytes
                output_mime = "image/png"
                row.output_mime = output_mime
            row.usage_data = json.dumps(billing, ensure_ascii=False)
            row.updated_at = datetime.utcnow()
            db.commit()
        elif billing.get("local_gaze_correction"):
            local_gaze_correction = billing.get("local_gaze_correction")
            identity_match["local_gaze_correction"] = local_gaze_correction
            payload["identity_match"] = identity_match

        settings = payload.get("settings")
        output_path = raw_path
        output_mime = row.output_mime or "image/png"
        output_info = None
        if settings:
            try:
                processed_bytes, processed_mime, extension, processed_info = apply_output_settings(image_bytes, settings)
                final_path = os.path.join(OUTPUT_DIR, f"gpt_create_{job_id}.{extension}")
                temp_path = final_path + ".tmp"
                with open(temp_path, "wb") as handle:
                    handle.write(processed_bytes)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temp_path, final_path)
                output_path = final_path
                output_mime = processed_mime
                output_info = processed_info
            except Exception as export_exc:
                print(f"Output export failed for {job_id}; preserving provider image: {type(export_exc).__name__}: {export_exc}")

        output_info = dict(output_info or {})
        if identity_match:
            public_identity = {
                key: identity_match.get(key)
                for key in ("source_index", "source_name", "match_class", "face_lock", "deltas", "score", "message", "pose_mode", "pose_mode_warning", "profile_reference_available", "pose_transfer_required", "pose_transfer_reason", "local_gaze_correction")
                if key in identity_match
            }
            if face_lock_result is not None:
                public_identity["face_lock_result"] = face_lock_result
                if face_lock_result.get("applied"):
                    public_identity["message"] = (public_identity.get("message") or "") + " Пиксели исходной области лица совмещены с результатом по ключевым точкам."
                elif face_lock_result.get("mask_sent_to_openai"):
                    public_identity["message"] = (public_identity.get("message") or "") + " Защитная маска лица использовалась при редактировании; повторная подстановка исходных пикселей не выполнялась."
                else:
                    public_identity["message"] = (public_identity.get("message") or "") + " Защитная маска использовалась при генерации, но точечное наложение оригинала пропущено, чтобы избежать эффекта наклейки: " + str(face_lock_result.get("reason") or "совмещение не прошло контроль")
            output_info["identity_match"] = public_identity
        diagnostic_info = None
        if (payload.get("face_diagnostics") or {}).get("enabled"):
            try:
                final_delivered_bytes = None
                if output_path and os.path.isfile(output_path):
                    with open(output_path, "rb") as handle:
                        final_delivered_bytes = handle.read()
                if final_delivered_bytes is None:
                    final_delivered_bytes = image_bytes
                diagnostic_info = _save_face_diagnostic_bundle(
                    job_id=job_id,
                    payload=payload,
                    provider_image_bytes=provider_image_bytes,
                    after_face_lock_bytes=image_bytes,
                    final_delivered_bytes=final_delivered_bytes,
                    final_delivered_mime=output_mime,
                    face_lock_result=face_lock_result,
                    billing=billing,
                    regional_candidate_bytes=regional_candidate_bytes,
                )
            except Exception as diagnostic_exc:
                # Diagnostics are strictly observational: failure must never
                # block delivery, billing finalization, or trigger another API call.
                print(f"Face diagnostics failed for {job_id}: {type(diagnostic_exc).__name__}: {diagnostic_exc}")
                diagnostic_info = {
                    "available": False,
                    "error": f"{type(diagnostic_exc).__name__}: {str(diagnostic_exc)[:240]}",
                }
        if diagnostic_info is not None:
            output_info["face_diagnostics"] = diagnostic_info
        _finish_success(db, job_id, row.user_id, output_path, output_mime, billing, output_info=output_info)
        if output_path != raw_path and raw_path and os.path.exists(raw_path):
            try:
                os.remove(raw_path)
            except OSError:
                pass
        return True
    except Exception as exc:
        db.rollback()
        try:
            row = db.query(GPTImageJob).filter(GPTImageJob.job_id == job_id).first()
            if row and row.status == "FINALIZING":
                row.error = f"Результат OpenAI сохранён; завершаем локальное сохранение/учёт без повторной генерации: {type(exc).__name__}."
                row.updated_at = datetime.utcnow()
                db.commit()
        except Exception:
            db.rollback()
        print(f"GPT Image local finalization pending for {job_id}: {type(exc).__name__}: {exc}")
        return False
    finally:
        db.close()


def _finalize_pending_jobs_sync(limit: int = 20) -> int:
    db = SessionLocal()
    try:
        ids = [row.job_id for row in db.query(GPTImageJob.job_id)
            .filter(GPTImageJob.status == "FINALIZING")
            .order_by(GPTImageJob.updated_at.asc())
            .limit(limit).all()]
    finally:
        db.close()
    done = 0
    for job_id in ids:
        if _finalize_saved_job_sync(job_id):
            done += 1
    return done


async def _process_one_job() -> bool:
    db = SessionLocal()
    provider_call_started = False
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
            face_lock = payload.get("face_lock") if row.job_kind == "template" else None
            mask_data = None
            if face_lock:
                mask_data = base64.b64decode(face_lock.get("mask_png_b64", ""), validate=True)
                if not mask_data.startswith(b"\x89PNG\r\n\x1a\n"):
                    raise ValueError("Повреждена маска защиты лица. OpenAI не вызывался.")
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
            # For face-locked template edits, derive the output canvas from the
            # primary portrait so the protected face region stays registered.
            # The scene remains a reference for clothing/background/style only.
            quality = "max" if row.job_kind == "collage" else _quality_for_settings(settings)
            complexity = _complexity_for_settings(settings)
            output_reference = image_inputs[0]["data"] if face_lock else image_inputs[-1]["data"]
            output_size = (
                "3520x2352"
                if row.job_kind == "collage"
                else _output_size_for_settings(output_reference, settings)
            )
            provider_call_started = True
            result = await asyncio.to_thread(
                call_openai,
                prompt,
                image_inputs=image_inputs,
                mask_data=mask_data,
                quality=quality,
                complexity=complexity,
                size=output_size,
                safety_identifier=hashlib.sha256(str(user_id).encode("utf-8")).hexdigest(),
            )
            billing = calculate_user_price(result["usage"], get_pricing_config())
            image_bytes = base64.b64decode(result["image_base64"], validate=True)
            mime = result.get("mime") or "image/png"
            # Persist the paid provider output and usage BEFORE export/billing.
            # If any later local step fails, the worker can resume FINALIZING
            # without calling OpenAI or paying for a second generation.
            raw_path = os.path.join(OUTPUT_DIR, f"gpt_create_{job_id}.provider.png")
            raw_tmp = raw_path + ".tmp"
            with open(raw_tmp, "wb") as handle:
                handle.write(image_bytes)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(raw_tmp, raw_path)
            current = db.query(GPTImageJob).filter(GPTImageJob.job_id == job_id).with_for_update().first()
            if current is None:
                raise RuntimeError("Задание исчезло после получения результата OpenAI.")
            current.output_path = raw_path
            current.output_mime = mime
            current.usage_data = json.dumps(billing, ensure_ascii=False)
            current.provider_cost_usd = float(billing["provider_cost_usd"])
            current.price_usd = float(billing["price_usd"])
            current.status = "FINALIZING"
            current.error = "Изображение получено от OpenAI; завершаем экспорт и учёт. Повторная генерация запрещена."
            current.updated_at = datetime.utcnow()
            db.commit()

            await asyncio.to_thread(_finalize_saved_job_sync, job_id)
            finished = db.query(GPTImageJob).filter(GPTImageJob.job_id == job_id).first()
            if finished and finished.status == "COMPLETED":
                print(
                    f"gpt-image queue completed: job={job_id} kind={finished.job_kind} "
                    f"model={GPT_IMAGE_MODEL} quality={quality} complexity={complexity} size={output_size} "
                    f"provider_cost=${billing['provider_cost_usd']:.6f} price=${billing['price_usd']:.4f}"
                )
        except HTTPException as exc:
            db.rollback()
            failed = db.query(GPTImageJob).filter(GPTImageJob.job_id == job_id).first()
            if failed and failed.status == "FINALIZING":
                failed.error = f"Результат OpenAI уже сохранён; требуется повторное локальное завершение: {exc.detail or exc.status_code}. Новая генерация не выполняется."
                failed.updated_at = datetime.utcnow()
                db.commit()
            elif failed and provider_call_started and exc.status_code in {502, 504}:
                # A timeout/transport/server error does not prove that the
                # provider did not finish and bill the edit. Keep the stable
                # job blocked; never automatically issue another paid request.
                failed.status = "API_SUBMISSION_UNKNOWN"
                failed.error = "Ответ Images API не подтверждён после начала запроса. Автоповтор запрещён: проверьте OpenAI Usage и логи перед любым ручным действием."
                failed.updated_at = datetime.utcnow()
                db.commit()
            elif failed:
                _mark_failed(db, failed, exc.detail or "OpenAI processing failed")
        except Exception as exc:
            db.rollback()
            print(f"GPT Image queue job {job_id} failed: {type(exc).__name__}: {exc}")
            failed = db.query(GPTImageJob).filter(GPTImageJob.job_id == job_id).first()
            if failed and failed.status == "FINALIZING":
                failed.error = f"Результат OpenAI уже сохранён; локальное завершение будет повторено без новой генерации ({type(exc).__name__})."
                failed.updated_at = datetime.utcnow()
                db.commit()
            elif failed and provider_call_started:
                failed.status = "API_SUBMISSION_UNKNOWN"
                failed.error = "После начала запроса Images API возникла непредвиденная ошибка. Автоповтор запрещён; сначала проверьте OpenAI Usage."
                failed.updated_at = datetime.utcnow()
                db.commit()
            elif failed:
                _mark_failed(db, failed, f"Ошибка подготовки GPT Image: {type(exc).__name__}: {exc}")
        return True
    finally:
        db.close()

async def _worker_loop():
    """Continuous pool: a finished slot is refilled immediately.

    The previous asyncio.gather() design waited for the slowest job of every
    wave of N before starting the next one, which wastes throughput when job
    durations differ. Each running task claims its own row with SKIP LOCKED.
    """
    global _LAST_BATCH_POLL
    running: set = set()
    last_maintenance = 0.0
    last_diagnostic_prune = 0.0
    while True:
        try:
            now = time.monotonic()
            if now - last_maintenance >= 5.0:
                last_maintenance = now
                if now - _LAST_BATCH_POLL >= OPENAI_BATCH_POLL_SECONDS:
                    _LAST_BATCH_POLL = now
                    await asyncio.to_thread(_poll_openai_batches_sync)
                if OPENAI_BATCH_ENABLED:
                    await asyncio.to_thread(_submit_next_preparing_batch_sync)
                await asyncio.to_thread(_finalize_pending_jobs_sync)
                if now - last_diagnostic_prune >= 300.0:
                    last_diagnostic_prune = now
                    await asyncio.to_thread(_prune_face_diagnostics)

            # Top up free slots. A slot that finds no QUEUED row returns False.
            claimed_none = False
            while len(running) < GPT_IMAGE_WORKER_CONCURRENCY and not claimed_none:
                has_queued = await asyncio.to_thread(_has_queued_job_sync)
                if not has_queued:
                    claimed_none = True
                    break
                running.add(asyncio.create_task(_process_one_job()))
                await asyncio.sleep(0.05)  # let the task claim its row first

            if running:
                done, running = await asyncio.wait(
                    running, timeout=WORKER_POLL_SECONDS, return_when=asyncio.FIRST_COMPLETED
                )
                for task in done:
                    exc = task.exception() if not task.cancelled() else None
                    if exc is not None:
                        print(f"GPT Image job task error: {type(exc).__name__}: {exc}")
            else:
                await asyncio.sleep(WORKER_POLL_SECONDS)
        except asyncio.CancelledError:
            for task in running:
                task.cancel()
            raise
        except Exception as exc:
            print(f"GPT Image worker loop error: {type(exc).__name__}: {exc}")
            await asyncio.sleep(2.0)


def _has_queued_job_sync() -> bool:
    db = SessionLocal()
    try:
        return db.query(GPTImageJob.id).filter(GPTImageJob.status == "QUEUED").first() is not None
    finally:
        db.close()


async def start_gpt_image_worker():
    global _WORKER_TASK
    if _WORKER_TASK is not None and not _WORKER_TASK.done():
        return
    asyncio.get_running_loop().set_default_executor(
        ThreadPoolExecutor(max_workers=GPT_IMAGE_WORKER_CONCURRENCY + 8, thread_name_prefix="gpt-image")
    )
    db = SessionLocal()
    try:
        # QUEUED template jobs are now the primary production workflow. Never
        # fail them at startup: the persistent worker resumes queued work safely.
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
            # A worker may have died after sending the Images API request.
            # Preserve the payload/reserve and block retries: IN_PROGRESS alone
            # cannot prove that the provider did not generate or bill the image.
            row.status = "API_SUBMISSION_UNKNOWN"
            row.error = (
                "Backend перезапустился во время запроса Images API. Результат и списание не подтверждены; "
                "автоматический повтор запрещён. Проверьте OpenAI Usage и логи перед ручным решением."
            )
            row.updated_at = datetime.utcnow()
        stale_uploads = (
            db.query(GPTImageBatch)
            .filter(
                GPTImageBatch.status == "UPLOADING",
                GPTImageBatch.updated_at < stale_before,
                GPTImageBatch.openai_batch_id.is_(None),
            )
            .all()
        )
        for batch in stale_uploads:
            batch.status = "FAILED"
            batch.error = "Подготовка файлов Batch прервалась до отправки задания в OpenAI. Платная генерация не запускалась; автоматический повтор отключён."
            batch.input_data = None
            batch.updated_at = datetime.utcnow()
            for job_id in json.loads(batch.job_ids or "[]"):
                job = db.query(GPTImageJob).filter(GPTImageJob.job_id == job_id).first()
                if job and job.status not in {"COMPLETED", "FAILED"}:
                    job.status = "FAILED"
                    job.reserved_usd = 0.0
                    job.error = batch.error
                    job.updated_at = datetime.utcnow()
        db.commit()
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
        raise HTTPException(status_code=400, detail="Выберите от 1 до 4 исходных фотографий.")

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
    if not source_images or len(source_images) > 4:
        raise HTTPException(status_code=400, detail="Для контактного листа выберите от 1 до 4 фотографий.")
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


@router.post("/series", status_code=202)
async def enqueue_gpt_image_series(
    source_files: list[UploadFile] = File(...),
    scene_files: list[UploadFile] = File(...),
    prompts_json: str = Form(...),
    group_id: str = Form(...),
    consent: bool = Form(False),
    economy_mode: bool = Form(True),
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    """Persist a small Batch-only request and return immediately; worker uploads files."""
    if not os.getenv("OPENAI_API_KEY"):
        raise HTTPException(status_code=503, detail="OPENAI_API_KEY не настроен на сервере.")
    _check_consent(consent)
    if not OPENAI_BATCH_ENABLED:
        raise HTTPException(status_code=503, detail="Legacy Batch API отключён на сервере. Новые тиражи используют /direct-series.")
    if not economy_mode:
        raise HTTPException(status_code=400, detail="Этот legacy endpoint предназначен только для Batch API. Новые тиражи используют /direct-series.")

    group_id = (group_id or "").strip()
    if not group_id or len(group_id) > 64 or not all(ch.isalnum() or ch in "-_" for ch in group_id):
        raise HTTPException(status_code=400, detail="Передан некорректный идентификатор серии.")

    # Idempotency: if the first response was lost, the same group_id returns the
    # existing jobs. It never uploads files or creates a second paid Batch.
    existing = db.query(GPTImageBatch).filter(GPTImageBatch.group_id == group_id).first()
    if existing is not None:
        if existing.user_id != user_id:
            raise HTTPException(status_code=409, detail="Идентификатор серии уже принадлежит другому пользователю.")
        return _series_status_payload(db, existing)

    if not source_files or len(source_files) > 2:
        raise HTTPException(status_code=400, detail="Для генерации передайте главное оригинальное фото и, при наличии, один программный лист остальных реальных ракурсов (максимум 2 изображения).")
    if not scene_files or len(scene_files) > MAX_BATCH_JOBS_PER_SERIES:
        raise HTTPException(
            status_code=400,
            detail=f"Для безопасного контрольного запуска выберите от 1 до {MAX_BATCH_JOBS_PER_SERIES} шаблонов за одну серию.",
        )
    if len(prompts_json) > 30_000:
        raise HTTPException(status_code=413, detail="Слишком большой список заданий серии.")
    try:
        task_specs = json.loads(prompts_json)
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail="Список промптов передан в неверном JSON-формате.")
    if not isinstance(task_specs, list) or len(task_specs) != len(scene_files):
        raise HTTPException(status_code=400, detail="Количество промптов должно совпадать с количеством сцен.")

    sources = []
    for upload in source_files:
        if upload is None or not upload.filename:
            raise HTTPException(status_code=400, detail="Не выбран один из референсов личности.")
        sources.append(await _consume_upload(upload))

    scenes = []
    total_payload_bytes = sum(len(source["data"]) for source in sources)
    # The browser must compress refs/scenes before posting; reject oversized input
    # before any OpenAI Files or image-generation API calls are made.
    MAX_SERIES_UPLOAD_BYTES = 15 * 1024 * 1024
    if total_payload_bytes > MAX_SERIES_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Референсы личности превышают 15 МБ. Уменьшите размер JPEG-превью; платные запросы не запускались.")
    for upload in scene_files:
        if upload is None or not upload.filename:
            raise HTTPException(status_code=400, detail="Не выбрана одна из фотографий сцены.")
        scene = await _consume_upload(upload)
        total_payload_bytes += len(scene["data"])
        if total_payload_bytes > MAX_SERIES_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Референсы и сцена превышают 15 МБ. OpenAI не вызывался; сожмите JPEG локально.")
        scenes.append(scene)

    tasks = []
    seen_task_ids = set()
    for index, (spec, scene) in enumerate(zip(task_specs, scenes)):
        if not isinstance(spec, dict):
            raise HTTPException(status_code=400, detail=f"Параметры задания {index + 1} имеют неверный формат.")
        prompt = _check_prompt(spec.get("prompt", ""))
        prompt += "\n\n" + (
            FACE_IDENTITY_LOCK_MULTIPLE_SOURCES
            if len(sources) >= 2
            else FACE_IDENTITY_LOCK_PRIMARY_ONLY
        )
        prompt += "\n\n" + FACE_GEOMETRY_PRESERVATION_PROMPT
        prompt += "\n\n" + FACE_HEAD_BODY_NATURALNESS_PROMPT
        prompt += "\n\n" + FACE_HAIR_HEADWEAR_INTEGRATION_PROMPT
        prompt += "\n\n" + FACE_TEMPLATE_EXPRESSION_GAZE_PROMPT
        try:
            settings = validate_output_settings(spec.get("settings", {}))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        if sum(len(item["data"]) for item in (sources + [scene])) > MAX_IMAGE_BYTES:
            raise HTTPException(status_code=413, detail=f"Изображения для шаблона {index + 1} превышают лимит 80 МБ.")
        task_id = str(spec.get("task_id") or uuid.uuid4().hex).strip()
        if len(task_id) > 64 or not all(ch.isalnum() or ch in "-_" for ch in task_id) or task_id in seen_task_ids:
            raise HTTPException(status_code=400, detail=f"Некорректный или повторяющийся ID задания {index + 1}.")
        seen_task_ids.add(task_id)
        tasks.append({
            "task_id": task_id,
            "prompt": prompt,
            "settings": settings,
            "images": sources + [scene],
            "sources": sources,
            "scene": scene,
            "quality": _quality_for_settings(settings),
            "complexity": _complexity_for_settings(settings),
        })

    job_ids, saved_group_id = _reserve_series_jobs(
        db=db,
        user_id=user_id,
        tasks=tasks,
        economy_mode=True,
        group_id=group_id,
    )
    batch_row = db.query(GPTImageBatch).filter(GPTImageBatch.group_id == saved_group_id).first()
    if batch_row is None:
        raise HTTPException(status_code=500, detail="Серия не сохранилась в очереди. Никаких запросов к OpenAI не выполнялось.")
    return _series_status_payload(db, batch_row)


def _series_status_payload(db: Session, batch_row: GPTImageBatch) -> dict:
    job_ids = json.loads(batch_row.job_ids or "[]")
    rows = db.query(GPTImageJob).filter(GPTImageJob.job_id.in_(job_ids)).all() if job_ids else []
    by_id = {row.job_id: row for row in rows}
    try:
        tracker_mode = json.loads(batch_row.input_data or "{}").get("mode")
    except (TypeError, ValueError, AttributeError):
        tracker_mode = None
    direct_mode = tracker_mode == "direct_parallel_queue"
    jobs = []
    for job_id in job_ids:
        row = by_id.get(job_id)
        if row is None:
            jobs.append({"task_id": job_id, "job_id": job_id, "status": "FAILED", "error": "Задание не найдено в базе данных."})
            continue
        try:
            output_info = json.loads(row.output_info) if row.output_info else None
        except (TypeError, ValueError):
            output_info = None
        identity_match = (output_info or {}).get("identity_match") if isinstance(output_info, dict) else None
        if not identity_match and row.input_data:
            try:
                identity_match = json.loads(row.input_data).get("identity_match")
            except (TypeError, ValueError, AttributeError):
                identity_match = None
        if isinstance(identity_match, dict):
            identity_match = {
                key: identity_match.get(key)
                for key in ("source_index", "source_name", "match_class", "face_lock", "face_mask_sent", "pixel_restore_enabled", "feature_restore_enabled", "face_lock_skip_reason", "deltas", "score", "message", "face_lock_result", "pose_mode", "pose_mode_warning", "profile_reference_available", "pose_transfer_required", "pose_transfer_reason")
                if key in identity_match
            }
        else:
            identity_match = None
        jobs.append({
            "task_id": job_id,
            "job_id": job_id,
            "status": row.status,
            "error": row.error,
            "output_info": output_info,
            "identity_match": identity_match,
            "price_usd": round(float(row.price_usd or 0.0), 4) if row.usage_data else None,
            "provider_cost_usd": round(float(row.provider_cost_usd or 0.0), 6) if row.usage_data else None,
        })
    if direct_mode:
        statuses = [row.status for row in rows]
        if statuses and all(status == "COMPLETED" for status in statuses):
            derived_status = "COMPLETED"
        elif statuses and all(status in {"COMPLETED", "FAILED", "CANCELLED"} for status in statuses):
            derived_status = "PARTIAL" if "COMPLETED" in statuses else "FAILED"
        elif any(status in {"IN_PROGRESS", "FINALIZING", "API_SUBMISSION_UNKNOWN"} for status in statuses):
            derived_status = "IN_PROGRESS"
        else:
            derived_status = "QUEUED"
        if batch_row.status != derived_status:
            batch_row.status = derived_status
            batch_row.updated_at = datetime.utcnow()
            db.commit()

        return {
            "mode": "direct_parallel_queue",
            "group_id": batch_row.group_id,
            "batch_status": derived_status,
            "batch_id": None,
            "discount_percent": 0,
            "standard_fallback": False,
            "submission_policy": "standard_images_api_parallel_no_automatic_retry",
            "model": GPT_IMAGE_MODEL,
            "jobs": jobs,
            "message": "Задания зарегистрированы в постоянной очереди GPT Image и обрабатываются параллельно. Автоматические платные повторы отключены.",
        }

    return {
        "mode": "openai_batch_async",
        "group_id": batch_row.group_id,
        "batch_status": batch_row.status,
        "batch_id": batch_row.openai_batch_id,
        "discount_percent": 50,
        "standard_fallback": False,
        "submission_policy": "batch_only_no_retry_no_standard_fallback",
        "model": GPT_IMAGE_MODEL,
        "jobs": jobs,
        "message": (
            "Серия сохранена. Файлы передаются в OpenAI Batch в фоновой очереди; HTTP-соединение не удерживается. "
            "Обычная очередь и автоматический платный fallback отключены."
            if batch_row.status in {"PREPARING", "UPLOADING", "SUBMISSION_UNKNOWN"}
            else (batch_row.error or "Статус серии обновлён.")
        ),
    }


@router.get("/series/status/{group_id}")
async def gpt_image_series_status(
    group_id: str,
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    batch_row = db.query(GPTImageBatch).filter(
        GPTImageBatch.group_id == group_id,
        GPTImageBatch.user_id == user_id,
    ).first()
    if batch_row is None:
        raise HTTPException(status_code=404, detail="Серия пока не зарегистрирована на сервере. Не создавайте новую серию до проверки сетевого запроса.")
    return _series_status_payload(db, batch_row)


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
    identity_match = (output_info or {}).get("identity_match") if isinstance(output_info, dict) else None
    if not identity_match and row.input_data:
        try:
            identity_match = json.loads(row.input_data).get("identity_match")
        except (TypeError, ValueError, AttributeError):
            identity_match = None
    if isinstance(identity_match, dict):
        identity_match = {
            key: identity_match.get(key)
            for key in ("source_index", "source_name", "match_class", "face_lock", "face_mask_sent", "pixel_restore_enabled", "feature_restore_enabled", "face_lock_skip_reason", "deltas", "score", "message", "face_lock_result", "pose_mode", "pose_mode_warning", "profile_reference_available", "pose_transfer_required", "pose_transfer_reason")
            if key in identity_match
        }
    else:
        identity_match = None
    return {
        "job_id": row.job_id,
        "status": row.status,
        "error": row.error,
        "detail": row.error,
        "output_info": output_info,
        "identity_match": identity_match,
        "price_usd": round(float(row.price_usd or 0.0), 4) if row.usage_data else None,
        "provider_cost_usd": round(float(row.provider_cost_usd or 0.0), 6) if row.usage_data else None,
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


@router.get("/diagnostics/{job_id}")
async def gpt_image_face_diagnostics(
    job_id: str,
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    """Download a private, short-lived diagnostics ZIP for the owning user only."""
    row = db.query(GPTImageJob).filter(
        GPTImageJob.job_id == job_id,
        GPTImageJob.user_id == user_id,
    ).first()
    if row is None:
        raise HTTPException(status_code=404, detail="Диагностическое задание не найдено.")
    try:
        output_info = json.loads(row.output_info or "{}")
    except (TypeError, ValueError):
        output_info = {}
    diagnostic_info = output_info.get("face_diagnostics") if isinstance(output_info, dict) else None
    if not isinstance(diagnostic_info, dict) or not diagnostic_info.get("available"):
        raise HTTPException(status_code=404, detail="Диагностические материалы для этого задания не сохранены.")

    bundle_dir = os.path.abspath(os.path.join(FACE_DIAGNOSTICS_DIR, job_id))
    diagnostics_root = os.path.abspath(FACE_DIAGNOSTICS_DIR)
    if os.path.commonpath([bundle_dir, diagnostics_root]) != diagnostics_root or not os.path.isdir(bundle_dir):
        raise HTTPException(status_code=404, detail="Диагностический архив уже удалён или недоступен.")
    if time.time() - os.path.getmtime(bundle_dir) > FACE_DIAGNOSTICS_TTL_HOURS * 3600:
        import shutil
        shutil.rmtree(bundle_dir, ignore_errors=True)
        raise HTTPException(status_code=410, detail="Срок хранения диагностических материалов истёк.")

    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for root, _dirs, files in os.walk(bundle_dir):
            for filename in files:
                path = os.path.join(root, filename)
                arcname = os.path.relpath(path, bundle_dir)
                zf.write(path, arcname)
    archive.seek(0)
    return StreamingResponse(
        archive,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="create-studio-face-diagnostics-{job_id}.zip"'},
    )
