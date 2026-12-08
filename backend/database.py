
"""
Avatar Studio — подключение к базе данных.
PostgreSQL через DATABASE_URL, SQLite для локальной разработки.
"""
import os
from datetime import datetime

from sqlalchemy import (
    create_engine, Column, Integer, String, Float, DateTime, Text,
    Index
)
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./local_dev.db")

if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql://", 1)

engine_options = {}
if DATABASE_URL.startswith("sqlite"):
    engine_options["connect_args"] = {"check_same_thread": False}

engine = create_engine(DATABASE_URL, **engine_options)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(String, unique=True, index=True, nullable=False)
    balance_usd = Column(Float, default=0.0)


class Deposit(Base):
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
    __tablename__ = "subscriptions"
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(String, index=True, nullable=False)
    product = Column(String, index=True, nullable=False)
    until = Column(DateTime, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)


class CreateStudioJob(Base):
    """
    Постоянное хранение заданий Create Studio.
    Позволяет восстановить состояние очереди после перезапуска backend.
    """
    __tablename__ = "create_studio_jobs"

    id = Column(Integer, primary_key=True, index=True)
    job_id = Column(String, unique=True, index=True, nullable=False)
    user_id = Column(String, index=True, nullable=False)

    job_type = Column(String, nullable=False)
    status = Column(String, index=True, nullable=False, default="QUEUED")

    runpod_job_id = Column(String, nullable=True, index=True)
    input_data = Column(Text, nullable=True)
    output_path = Column(Text, nullable=True)

    price_usd = Column(Float, nullable=False, default=0.0)
    reserved_usd = Column(Float, nullable=False, default=0.0)
    charged = Column(Integer, nullable=False, default=0)

    error = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, index=True)
    updated_at = Column(DateTime, default=datetime.utcnow)
    completed_at = Column(DateTime, nullable=True)


Index(
    "ix_create_studio_jobs_user_status",
    CreateStudioJob.user_id,
    CreateStudioJob.status,
)


def init_db():
    Base.metadata.create_all(bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
