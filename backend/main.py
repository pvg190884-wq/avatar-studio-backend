"""
Avatar Studio — облачный бэкенд (прокси к RunPod Serverless).
Разворачивается на Railway.
"""
import traceback

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from routers.runpod_avatar import router as runpod_avatar_router
from routers.billing import router as billing_router
from database import init_db


# Необязательные разделы подключаем с защитой.
try:
    from routers.ai import router as ai_router
except Exception as e:
    ai_router = None
    print(f"ВНИМАНИЕ: раздел ИИ (routers/ai.py) не загружен: {e!r}")


try:
    from routers.support import router as support_router
except Exception as e:
    support_router = None
    print(f"ВНИМАНИЕ: раздел поддержки (routers/support.py) не загружен: {e!r}")


# Существующий Create Studio (Qwen/Wan).
try:
    from routers.create_studio import router as create_studio_router
except Exception as e:
    create_studio_router = None
    print(f"ВНИМАНИЕ: раздел Create Studio не загружен: {e!r}")
    traceback.print_exc()


# Отдельный GPT Image — режим «Фотореализм».
# Имя импорта соответствует routers/create_studio_gpt.py.
try:
    from routers.create_studio_gpt import router as create_studio_gpt_router
except Exception as e:
    create_studio_gpt_router = None
    print(f"ВНИМАНИЕ: раздел GPT Image не загружен: {e!r}")
    traceback.print_exc()


app = FastAPI(title="Avatar Studio Backend (Cloud)")


@app.middleware("http")
async def catch_errors(request: Request, call_next):
    try:
        return await call_next(request)
    except Exception as e:
        print(
            f"Необработанная ошибка "
            f"{request.method} {request.url.path}: {e!r}"
        )
        traceback.print_exc()
        return JSONResponse(
            status_code=500,
            content={
                "detail": (
                    f"Внутренняя ошибка сервера "
                    f"({type(e).__name__}). Попробуйте ещё раз."
                )
            },
        )


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# Основные маршруты.
app.include_router(runpod_avatar_router)
app.include_router(billing_router)

if ai_router is not None:
    app.include_router(ai_router)

if support_router is not None:
    app.include_router(support_router)

# Существующий Create Studio (Qwen/Wan) — не заменяется GPT Image.
if create_studio_router is not None:
    app.include_router(create_studio_router)

# Новый маршрут GPT Image подключается отдельно.
if create_studio_gpt_router is not None:
    app.include_router(create_studio_gpt_router)


@app.on_event("startup")
async def on_startup():
    init_db()


@app.get("/health")
async def health():
    return {"status": "ok"}
