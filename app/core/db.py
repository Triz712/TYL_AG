"""SQLAlchemy database models and session management (SQLite)."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Generator

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    create_engine,
)
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    Session,
    mapped_column,
    relationship,
    sessionmaker,
)

from app.core.config import get_settings

logger = logging.getLogger(__name__)


def utcnow() -> datetime:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Base declarative class for SQLAlchemy ORM models."""


class Student(Base):
    """Persisted student profile."""

    __tablename__ = "students"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    email: Mapped[str] = mapped_column(String(180), unique=True, index=True, nullable=False)
    branch: Mapped[str] = mapped_column(String(100), nullable=False)
    cgpa: Mapped[float] = mapped_column(Float, nullable=False)
    skills_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    interests_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    target_company: Mapped[str] = mapped_column(String(100), nullable=False)
    target_role: Mapped[str] = mapped_column(String(120), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )

    sessions: Mapped[list["InterviewSession"]] = relationship(
        back_populates="student", cascade="all, delete-orphan"
    )


class InterviewSession(Base):
    """Persisted mock interview session state and final summary."""

    __tablename__ = "interview_sessions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    student_id: Mapped[int] = mapped_column(ForeignKey("students.id"), index=True, nullable=False)
    company: Mapped[str] = mapped_column(String(100), index=True, nullable=False)
    role: Mapped[str] = mapped_column(String(120), nullable=False)
    status: Mapped[str] = mapped_column(String(30), default="in_progress", nullable=False)

    plan_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    retrieval_context_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")

    current_question_index: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_questions: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    max_followups: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    followups_used_on_current: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    active_question_text: Mapped[str] = mapped_column(Text, default="", nullable=False)
    active_is_followup: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    overall_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    criteria_averages_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    coaching_report_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")

    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    student: Mapped["Student"] = relationship(back_populates="sessions")
    turns: Mapped[list["SessionTurn"]] = relationship(
        back_populates="session",
        cascade="all, delete-orphan",
        order_by="SessionTurn.turn_order",
    )


class SessionTurn(Base):
    """Individual Q&A turn (main question or follow-up) and its evaluation scores."""

    __tablename__ = "session_turns"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[int] = mapped_column(
        ForeignKey("interview_sessions.id"), index=True, nullable=False
    )
    turn_order: Mapped[int] = mapped_column(Integer, nullable=False)
    question_index: Mapped[int] = mapped_column(Integer, nullable=False)
    is_followup: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    round_type: Mapped[str] = mapped_column(String(50), nullable=False)
    topic: Mapped[str] = mapped_column(String(120), nullable=False)
    difficulty: Mapped[str] = mapped_column(String(30), nullable=False)
    source_year: Mapped[int] = mapped_column(Integer, default=2024, nullable=False)

    question_text: Mapped[str] = mapped_column(Text, nullable=False)
    student_answer: Mapped[str] = mapped_column(Text, nullable=False)
    evaluation_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")

    technical_accuracy: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    problem_solving: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    conceptual_understanding: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    communication: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    confidence_clarity: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    overall_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    session: Mapped["InterviewSession"] = relationship(back_populates="turns")


class CompanyAnalyticsRecord(Base):
    """Precomputed company and company+role analytics stored during ingestion."""

    __tablename__ = "company_analytics"
    __table_args__ = (UniqueConstraint("company", "role", name="uq_company_role_analytics"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    company: Mapped[str] = mapped_column(String(100), index=True, nullable=False)
    role: Mapped[str] = mapped_column(String(120), index=True, nullable=False, default="")
    total_records: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    analytics_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )


class DatabaseManager:
    """Encapsulates engine and session factory so tests and runtime stay isolated."""

    def __init__(self, database_url: str | None = None) -> None:
        settings = get_settings()
        self.database_url = database_url or settings.resolved_database_url
        connect_args = {"check_same_thread": False} if self.database_url.startswith("sqlite") else {}
        self.engine = create_engine(self.database_url, connect_args=connect_args, future=True)
        self.SessionLocal = sessionmaker(
            bind=self.engine,
            autocommit=False,
            autoflush=False,
            expire_on_commit=False,
        )

    def create_tables(self) -> None:
        """Create all database tables if they do not exist."""
        Base.metadata.create_all(bind=self.engine)
        logger.info("Database tables ensured at %s", self.database_url)

    def get_session(self) -> Session:
        """Return a new SQLAlchemy session."""
        return self.SessionLocal()


_default_db_manager: DatabaseManager | None = None


def get_db_manager() -> DatabaseManager:
    """Return the singleton DatabaseManager for the application."""
    global _default_db_manager
    if _default_db_manager is None:
        _default_db_manager = DatabaseManager()
        _default_db_manager.create_tables()
    return _default_db_manager


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped SQLAlchemy session."""
    db = get_db_manager().get_session()
    try:
        yield db
    finally:
        db.close()
