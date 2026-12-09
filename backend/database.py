"""
Avatar Studio / Create Studio — подключение к общей базе данных PostgreSQL.

Существующие таблицы Avatar Studio сохранены. Create Studio хранит очередь
RunPod в create_studio_jobs, а независимую очередь GPT Image — в
gpt_image_jobs. Новая таблица создаётся через Base.metadata.create_all().
"""
import os
from datetime import datetime

from sqlalchemy import (
    create_engine,
    Column,
    Integer,
    String,
    Float,
    DateTime,
    Text,
    LargeBinary,
    UniqueConstraint,
)
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./local_dev.db")
# Railway иногда отдаёт URL со схемой postgres:// вместо postgresql://.
if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql://", 1)

engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(String, unique=True, index=True, nullable=False)
    balance_usd = Column(Float, default=0.0)


class Deposit(Base):
    """Единая таблица пополнений: Crypto Pay и ручное подтверждение СБП."""
    __tablename__ = "deposits"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(String, index=True, nullable=False)
    method = Column(String, nullable=False)
    amount = Column(Float, nullable=False)
    amount_usd = Column(Float, nullable=True)
    status = Column(String, default="pending")
    external_id = Column(String, nullable=True)
    note = Column(String, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    confirmed_at = Column(DateTime, nullable=True)


class Charge(Base):
    """Журнал списаний со общего баланса."""
    __tablename__ = "charges"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(String, index=True, nullable=False)
    product = Column(String, nullable=False)
    feature = Column(String, nullable=False)
    amount_usd = Column(Float, nullable=False)
    units = Column(Float, nullable=True)
    note = Column(String, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


class Subscription(Base):
    """Подписки на продукты."""
    __tablename__ = "subscriptions"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(String, index=True, nullable=False)
    product = Column(String, index=True, nullable=False)
    until = Column(DateTime, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)


class CreateStudioJob(Base):
    """Постоянное состояние задания Create Studio и резерв его стоимости."""
    __tablename__ = "create_studio_jobs"

    id = Column(Integer, primary_key=True, index=True)
    job_id = Column(String(64), unique=True, index=True, nullable=False)
    user_id = Column(String, index=True, nullable=False)
    job_type = Column(String(32), nullable=False)
    status = Column(String(32), index=True, nullable=False, default="QUEUED")
    runpod_job_id = Column(String(128), nullable=True, index=True)

    # JSON запроса может временно содержать base64 изображений до передачи в RunPod.
    # Text нужен здесь намеренно: два фото могут занимать значительно больше 255 символов.
    input_data = Column(Text, nullable=True)
    output_path = Column(Text, nullable=True)

    price_usd = Column(Float, nullable=False, default=0.0)
    reserved_usd = Column(Float, nullable=False, default=0.0)
    charged = Column(Integer, nullable=False, default=0)
    error = Column(Text, nullable=True)

    created_at = Column(DateTime, nullable=False, default=datetime.utcnow, index=True)
    updated_at = Column(DateTime, nullable=False, default=datetime.utcnow, onupdate=datetime.utcnow)
    completed_at = Column(DateTime, nullable=True)


class GPTImageJob(Base):
    """Persistent queue for GPT Image 2.6 batch generation jobs."""
    __tablename__ = "gpt_image_jobs"

    id = Column(Integer, primary_key=True, index=True)
    job_id = Column(String(64), unique=True, index=True, nullable=False)
    user_id = Column(String, index=True, nullable=False)
    job_kind = Column(String(32), nullable=False, default="template")
    status = Column(String(32), index=True, nullable=False, default="QUEUED")
    input_data = Column(Text, nullable=True)
    output_path = Column(Text, nullable=True)
    output_mime = Column(String(64), nullable=True)
    output_info = Column(Text, nullable=True)
    price_usd = Column(Float, nullable=False, default=0.0)
    provider_cost_usd = Column(Float, nullable=False, default=0.0)
    reserved_usd = Column(Float, nullable=False, default=0.0)
    charged = Column(Integer, nullable=False, default=0)
    usage_data = Column(Text, nullable=True)
    error = Column(Text, nullable=True)
    created_at = Column(DateTime, nullable=False, default=datetime.utcnow, index=True)
    updated_at = Column(DateTime, nullable=False, default=datetime.utcnow, onupdate=datetime.utcnow)
    started_at = Column(DateTime, nullable=True)
    completed_at = Column(DateTime, nullable=True)


class GPTImageBatch(Base):
    """Tracker for one OpenAI Batch API submission containing several image edits."""
    __tablename__ = "gpt_image_batches"

    id = Column(Integer, primary_key=True, index=True)
    group_id = Column(String(64), unique=True, index=True, nullable=False)
    user_id = Column(String, index=True, nullable=False)
    openai_batch_id = Column(String(128), nullable=True, index=True)
    input_file_id = Column(String(128), nullable=True)
    output_file_id = Column(String(128), nullable=True)
    error_file_id = Column(String(128), nullable=True)
    image_file_ids = Column(Text, nullable=True)
    job_ids = Column(Text, nullable=False)
    input_data = Column(Text, nullable=True)
    status = Column(String(32), index=True, nullable=False, default="PREPARING")
    error = Column(Text, nullable=True)
    created_at = Column(DateTime, nullable=False, default=datetime.utcnow, index=True)
    updated_at = Column(DateTime, nullable=False, default=datetime.utcnow, onupdate=datetime.utcnow)
    completed_at = Column(DateTime, nullable=True)



class GPTContactSheetUpload(Base):
    """Resumable upload session for a free per-character contact sheet."""
    __tablename__ = "gpt_contact_sheet_uploads"

    id = Column(Integer, primary_key=True, index=True)
    upload_id = Column(String(64), unique=True, index=True, nullable=False)
    user_id = Column(String, index=True, nullable=False)
    files_json = Column(Text, nullable=False)
    total_bytes = Column(Integer, nullable=False, default=0)
    status = Column(String(24), index=True, nullable=False, default="UPLOADING")
    progress = Column(Integer, nullable=False, default=0)
    result_data = Column(LargeBinary, nullable=True)
    result_mime = Column(String(64), nullable=True)
    error = Column(Text, nullable=True)
    created_at = Column(DateTime, nullable=False, default=datetime.utcnow, index=True)
    updated_at = Column(DateTime, nullable=False, default=datetime.utcnow, onupdate=datetime.utcnow)


class GPTContactSheetChunk(Base):
    """Temporary DB-backed chunks make large RAW uploads resumable and proxy-safe."""
    __tablename__ = "gpt_contact_sheet_chunks"
    __table_args__ = (
        UniqueConstraint("upload_id", "file_index", "chunk_index", name="uq_gpt_contact_sheet_chunk"),
    )

    id = Column(Integer, primary_key=True, index=True)
    upload_id = Column(String(64), index=True, nullable=False)
    file_index = Column(Integer, nullable=False)
    chunk_index = Column(Integer, nullable=False)
    data = Column(LargeBinary, nullable=False)
    size_bytes = Column(Integer, nullable=False)
    sha256 = Column(String(64), nullable=False)
    created_at = Column(DateTime, nullable=False, default=datetime.utcnow)

def init_db():
    """Создаёт отсутствующие таблицы. Существующие таблицы не пересоздаются."""
    Base.metadata.create_all(bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
