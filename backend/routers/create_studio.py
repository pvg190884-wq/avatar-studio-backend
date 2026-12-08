
"""
Create Studio: правка фото по тексту и оживление кадра в видео.
Движок: ComfyUI на RunPod Serverless (воркер create-studio-worker).

Схема как у Avatar Studio / Video Studio: отправка и опрос (submit + poll),
общий баланс, деньги списываются только когда результат готов и отдан клиенту.

Переменные окружения (Railway, сервис avatar-studio-backend):
  RUNPOD_CREATE_ENDPOINT_ID      id endpoint create-studio-worker
  OPENROUTER_API_KEY             ключ для помощника (если ещё не задан)
  ASSISTANT_MODEL                модель помощника, по умолчанию openai/gpt-4o-mini
  CREATE_PRICE_MULTIPLIER        во сколько раз цена выше себестоимости, по умолчанию 2
  CREATE_GPU_COST_PER_SECOND_USD цена секунды GPU, по умолчанию 0.001636 (5,89 $/час)
  CREATE_EST_IMAGE_SECONDS       оценка оплачиваемых секунд GPU на одну правку фото
  CREATE_EST_VIDEO_SECONDS_PER_SECOND  оплачиваемых секунд GPU на секунду видео
  CREATE_VIDEO_DURATIONS         доступные длительности, по умолчанию 3,5
  UNLIMITED_USER_IDS             (общая переменная) владельцы: генерации бесплатны

Как пересчитать цену по замерам: после первых генераций в логах Railway есть
строки «create.studio cost»: реальное время выполнения и себестоимость.
Подставьте среднее время (с учётом холодных стартов) в CREATE_EST_*.
"""
import asyncio
import base64
import os
import time
from collections import defaultdict, deque

import requests
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from auth_utils import get_current_user_id
from database import get_db
from routers.billing import charge_user as charge_feature, get_or_create_user
from routers.create_studio_kb import KB_TEXT
from routers.runpod_avatar import HEADERS, UNLIMITED_USER_IDS, runpod_post

RUNPOD_CREATE_ENDPOINT_ID = os.getenv("RUNPOD_CREATE_ENDPOINT_ID")
CREATE_BASE_URL = f"https://api.runpod.ai/v2/{RUNPOD_CREATE_ENDPOINT_ID}"

OUTPUT_DIR = "data/outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------- цены: себестоимость x2 ----------
PRICE_MULTIPLIER = float(os.getenv("CREATE_PRICE_MULTIPLIER", "2"))
GPU_COST_PER_SECOND_USD = float(os.getenv("CREATE_GPU_COST_PER_SECOND_USD", "0.001636"))
EST_IMAGE_SECONDS = float(os.getenv("CREATE_EST_IMAGE_SECONDS", "75"))
EST_VIDEO_SECONDS_PER_SECOND = float(os.getenv("CREATE_EST_VIDEO_SECONDS_PER_SECOND", "84"))
VIDEO_DURATIONS = [int(x) for x in os.getenv("CREATE_VIDEO_DURATIONS", "3,5").split(",") if x.strip()]

MAX_IMAGE_BYTES = 6 * 1024 * 1024  # base64 растёт на треть, а тело запроса RunPod не больше 10 МиБ
JOB_TTL_SECONDS = int(os.getenv("CREATE_JOB_TTL_SECONDS", "3600"))
QUEUE_WAIT_LIMIT_SECONDS = int(os.getenv("CREATE_QUEUE_WAIT_LIMIT_SECONDS", "1800"))
FILE_KEEP_SECONDS = 24 * 3600

ASSISTANT_MODEL = os.getenv("ASSISTANT_MODEL", "openai/gpt-4o-mini")
ASSISTANT_PER_HOUR = 30

router = APIRouter(prefix="/api/create", tags=["create-studio"])

JOBS: dict = {}
RESERVED: dict = defaultdict(float)
ASSIST_CALLS: dict = defaultdict(deque)


def price_image() -> float:
    return round(PRICE_MULTIPLIER * GPU_COST_PER_SECOND_USD * EST_IMAGE_SECONDS, 2)


def price_video(duration: int) -> float:
    return round(PRICE_MULTIPLIER * GPU_COST_PER_SECOND_USD * EST_VIDEO_SECONDS_PER_SECOND * duration, 2)


# ---------- проверки ----------
def _check_consent(consent: bool):
    if not consent:
        raise HTTPException(
            status_code=400,
            detail="Подтвердите, что у вас есть права на фото и согласие людей на нём, и что на фото нет детей.",
        )


# Фильтр запросов: откровенный и обнажённый контент не принимаем
BLOCKED_STEMS = (
    "nude", "naked", "topless", "nsfw", "porn", "erotic", "sexy", "sexual", "genital", "nipple",
    "голый", "голая", "голые", "обнаж", "эрот", "порно", "сексуал", "секси", "интим",
)


def _check_prompt(prompt: str) -> str:
    prompt = (prompt or "").strip()
    if len(prompt) < 3:
        raise HTTPException(status_code=400, detail="Опишите задачу: что нужно изменить.")
    if len(prompt) > 1000:
        raise HTTPException(status_code=400, detail="Запрос длиннее 1000 символов, сократите его.")
    low = prompt.lower()
    if any(stem in low for stem in BLOCKED_STEMS):
        raise HTTPException(
            status_code=400,
            detail="Запрос отклонён: откровенный контент и обнажённые изображения недоступны. Переформулируйте.",
        )
    return prompt


def _check_image(data: bytes):
    if not data:
        raise HTTPException(status_code=400, detail="Пустой файл")
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Фото больше 6 МБ. Загрузите фото поменьше.")
    ok = (
        data.startswith(b"\xff\xd8\xff")
        or data.startswith(b"\x89PNG")
        or (data[:4] == b"RIFF" and data[8:12] == b"WEBP")
    )
    if not ok:
        raise HTTPException(status_code=400, detail="Поддерживаются JPG, PNG и WEBP.")


# ---------- баланс: проверка, резерв, списание ----------
def _ensure_funds(db: Session, user_id: str, price: float):
    if user_id in UNLIMITED_USER_IDS:
        return
    user = get_or_create_user(db, user_id)
    available = float(user.balance_usd or 0.0) - RESERVED[user_id]
    if available < price:
        raise HTTPException(
            status_code=402,
            detail=f"Недостаточно средств: нужно ${price:.2f}, доступно ${max(available, 0):.2f}",
        )


def _release(entry: dict):
    if not entry.get("released"):
        entry["released"] = True
        RESERVED[entry["user_id"]] = max(0.0, RESERVED[entry["user_id"]] - entry["price"])


def _register(job_id: str, user_id: str, kind: str, price: float):
    _cleanup()
    JOBS[job_id] = {
        "user_id": user_id,
        "kind": kind,
        "price": price,
        "paid": False,
        "released": False,
        "lock": asyncio.Lock(),
        "created": time.time(),
        "first_queue": None,
        "path": None,
        "mime": None,
    }
    RESERVED[user_id] += price


def _drop(job_id: str):
    entry = JOBS.pop(job_id, None)
    if entry:
        _release(entry)


def _cleanup():
    now = time.time()
    try:
        for name in os.listdir(OUTPUT_DIR):
            if name.startswith("create_"):
                p = os.path.join(OUTPUT_DIR, name)
                if now - os.path.getmtime(p) > FILE_KEEP_SECONDS:
                    os.remove(p)
    except OSError:
        pass
    for jid in [j for j, e in JOBS.items() if now - e["created"] > 6 * 3600]:
        _drop(jid)


# ---------- RunPod ----------
def _submit(task_input: dict) -> str:
    if not RUNPOD_CREATE_ENDPOINT_ID:
        raise HTTPException(
            status_code=500,
            detail="RUNPOD_CREATE_ENDPOINT_ID не задан на сервере: проверьте переменные Railway",
        )
    job = runpod_post(
        f"{CREATE_BASE_URL}/run",
        {"input": task_input, "policy": {"ttl": JOB_TTL_SECONDS * 1000}},
        "create.studio",
    )
    job_id = job.get("id")
    if not job_id:
        raise HTTPException(status_code=502, detail=f"RunPod не вернул id задачи: {job}")
    return job_id


@router.get("/me")
async def me(user_id: str = Depends(get_current_user_id)):
    """Для владельца (UNLIMITED_USER_IDS) генерации бесплатны: страница не требует баланс."""
    return {"free": user_id in UNLIMITED_USER_IDS}


@router.get("/prices")
async def prices():
    return {
        "multiplier": PRICE_MULTIPLIER,
        "image_usd": price_image(),
        "durations": VIDEO_DURATIONS,
        "video_usd": {str(d): price_video(d) for d in VIDEO_DURATIONS},
    }


@router.post("/image-edit")
async def image_edit(
    image: UploadFile = File(...),
    reference: UploadFile = File(None),
    prompt: str = Form(...),
    consent: bool = Form(False),
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    _check_consent(consent)
    prompt = _check_prompt(prompt)
    data = await image.read()
    _check_image(data)
    task_input = {
        "task": "image_edit",
        "prompt": prompt,
        "image_base64": base64.b64encode(data).decode("ascii"),
        "lightning": True,
    }
    if reference is not None and reference.filename:
        ref_data = await reference.read()
        _check_image(ref_data)
        if len(data) + len(ref_data) > MAX_IMAGE_BYTES:
            raise HTTPException(status_code=413, detail="Два фото вместе больше 6 МБ. Загрузите фото поменьше.")
        task_input["image2_base64"] = base64.b64encode(ref_data).decode("ascii")
    price = price_image()
    _ensure_funds(db, user_id, price)
    job_id = await asyncio.to_thread(_submit, task_input)
    _register(job_id, user_id, "image", price)
    return {"job_id": job_id, "price_usd": price}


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
        raise HTTPException(status_code=400, detail=f"Длительность: {', '.join(map(str, VIDEO_DURATIONS))} с")
    if orientation not in ("landscape", "portrait"):
        raise HTTPException(status_code=400, detail="Формат: горизонтальный или вертикальный")
    width, height = (1280, 720) if orientation == "landscape" else (720, 1280)
    data = await image.read()
    _check_image(data)
    price = price_video(duration)
    _ensure_funds(db, user_id, price)
    job_id = await asyncio.to_thread(
        _submit,
        {
            "task": "image_to_video",
            "prompt": prompt,
            "image_base64": base64.b64encode(data).decode("ascii"),
            "duration": duration,
            "width": width,
            "height": height,
            "lightning": True,
        },
    )
    _register(job_id, user_id, "video", price)
    return {"job_id": job_id, "price_usd": price}


def _done(job_id: str, entry: dict) -> dict:
    return {
        "job_id": job_id,
        "status": "COMPLETED",
        "kind": entry["kind"],
        "result_url": f"/api/create/result/{job_id}",
    }


@router.get("/status/{job_id}")
async def get_status(
    job_id: str,
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    entry = JOBS.get(job_id)
    if entry is None or entry["user_id"] != user_id:
        raise HTTPException(status_code=404, detail="Задача не найдена (возможно, сервер перезапускался)")
    if entry["paid"]:
        return _done(job_id, entry)

    if time.time() - entry["created"] > JOB_TTL_SECONDS:
        _drop(job_id)
        raise HTTPException(status_code=504, detail="Время ожидания истекло. Деньги не списаны, попробуйте ещё раз.")

    resp = await asyncio.to_thread(
        requests.get, f"{CREATE_BASE_URL}/status/{job_id}", headers=HEADERS, timeout=30
    )
    if resp.status_code == 404:
        _drop(job_id)
        raise HTTPException(status_code=504, detail="Задача истекла. Деньги не списаны, попробуйте ещё раз.")
    if resp.status_code in (401, 403):
        raise HTTPException(status_code=502, detail="Сервер не смог обратиться к RunPod: ключ отклонён. Деньги не списаны.")
    if resp.status_code == 429 or resp.status_code >= 500:
        return {"job_id": job_id, "status": "IN_PROGRESS"}

    data = resp.json()
    status = data.get("status")

    if status == "IN_QUEUE":
        first = entry["first_queue"] or time.time()
        entry["first_queue"] = first
        if time.time() - first > QUEUE_WAIT_LIMIT_SECONDS:
            try:
                await asyncio.to_thread(
                    requests.post, f"{CREATE_BASE_URL}/cancel/{job_id}", headers=HEADERS, timeout=30
                )
            except requests.exceptions.RequestException as e:
                print(f"create.studio: не удалось отменить {job_id}: {e}")
            _drop(job_id)
            raise HTTPException(
                status_code=503,
                detail="Сейчас нет свободных видеокарт. Задача отменена, деньги не списаны. Повторите через несколько минут.",
            )

    if status == "COMPLETED":
        output = data.get("output") or {}
        if output.get("error"):
            _drop(job_id)
            raise HTTPException(
                status_code=502,
                detail=f"Генерация не удалась: {str(output['error'])[:300]}. Деньги не списаны.",
            )
        b64 = output.get("file_base64")
        if not b64:
            _drop(job_id)
            raise HTTPException(status_code=502, detail="Воркер не вернул файл. Деньги не списаны.")

        async with entry["lock"]:
            if not entry["paid"]:
                mime = output.get("mime") or ("video/mp4" if entry["kind"] == "video" else "image/png")
                ext = {"video/mp4": "mp4", "image/png": "png", "image/jpeg": "jpg", "image/webp": "webp"}.get(mime, "bin")
                path = os.path.join(OUTPUT_DIR, f"create_{job_id}.{ext}")

                def _write():
                    with open(path, "wb") as f:
                        f.write(base64.b64decode(b64))

                await asyncio.to_thread(_write)
                exec_s = float(data.get("executionTime") or 0) / 1000.0
                delay_s = float(data.get("delayTime") or 0) / 1000.0
                try:
                    if user_id not in UNLIMITED_USER_IDS:
                        charge_feature(
                            db, user_id, entry["price"],
                            feature=f"create-{entry['kind']}",
                            units=round(exec_s, 1),
                            note=f"gpu {exec_s:.0f} c",
                            product="create-studio",
                        )
                except Exception:
                    if os.path.exists(path):
                        os.remove(path)
                    raise
                entry.update(paid=True, path=path, mime=mime)
                _release(entry)
                print(
                    f"create.studio cost: kind={entry['kind']} exec={exec_s:.1f}s delay={delay_s:.1f}s "
                    f"gpu_cost=${exec_s * GPU_COST_PER_SECOND_USD:.4f} charged=${entry['price']:.2f}"
                )
        return _done(job_id, entry)

    if status in ("FAILED", "CANCELLED", "TIMED_OUT"):
        reason = str(data.get("error") or "")[:300]
        _drop(job_id)
        raise HTTPException(
            status_code=502,
            detail="Генерация не удалась. Деньги не списаны." + (f" Причина: {reason}" if reason else ""),
        )

    return {"job_id": job_id, "status": status or "IN_PROGRESS"}


@router.get("/result/{job_id}")
async def get_result(job_id: str, user_id: str = Depends(get_current_user_id)):
    entry = JOBS.get(job_id)
    if entry is None or entry["user_id"] != user_id:
        raise HTTPException(status_code=404, detail="Результат не найден")
    if not entry["paid"]:
        raise HTTPException(status_code=402, detail="Результат ещё не оплачен")
    path = entry.get("path")
    if not path or not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Файл уже удалён (результат хранится 24 часа)")
    return FileResponse(path, media_type=entry["mime"])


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
- Не утверждай, что очередь, пауза, продолжение, повтор только неудачных задач или ZIP-архив уже работают, если база знаний не говорит обратного.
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
    cur = f"Правка фото: ${price_image():.2f}. Видео: " + ", ".join(
        f"{d} с — ${price_video(d):.2f}" for d in VIDEO_DURATIONS
    )
    return (
        f"{ASSISTANT_RULES}\n\n"
        f"ТЕКУЩИЕ ЦЕНЫ:\n{cur}\n\n"
        f"БАЗА ЗНАНИЙ:\n{KB_TEXT}"
    )


def _chat_sync(messages: list) -> str:
    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        raise HTTPException(status_code=503, detail="Помощник временно недоступен")
    try:
        r = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json", "X-Title": "Create Studio"},
            json={"model": ASSISTANT_MODEL, "messages": messages, "temperature": 0.3, "max_tokens": 800},
            timeout=60,
        )
    except requests.exceptions.RequestException:
        raise HTTPException(status_code=502, detail="Помощник не ответил, попробуйте ещё раз")
    if r.status_code == 402:
        raise HTTPException(status_code=503, detail="Помощник временно недоступен")
    if r.status_code >= 400:
        raise HTTPException(status_code=502, detail="Помощник не ответил, попробуйте ещё раз")
    try:
        return r.json()["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, TypeError, ValueError):
        raise HTTPException(status_code=502, detail="Помощник вернул пустой ответ, попробуйте ещё раз")


@router.post("/assistant")
async def assistant(req: AssistantRequest, user_id: str = Depends(get_current_user_id)):
    now = time.time()
    calls = ASSIST_CALLS[user_id]
    while calls and now - calls[0] > 3600:
        calls.popleft()
    if len(calls) >= ASSISTANT_PER_HOUR:
        raise HTTPException(status_code=429, detail="Слишком много вопросов за час. Попробуйте позже.")
    calls.append(now)

    msgs = [
        {"role": m.role, "content": m.content[:2000]}
        for m in req.messages[-12:]
        if m.role in ("user", "assistant") and m.content.strip()
    ]
    if not msgs or msgs[-1]["role"] != "user":
        raise HTTPException(status_code=400, detail="Задайте вопрос")
    answer = await asyncio.to_thread(_chat_sync, [{"role": "system", "content": _system_prompt()}] + msgs)
    return {"answer": answer}
