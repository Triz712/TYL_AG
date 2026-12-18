"""Pydantic request and response schemas for the FastAPI REST API."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from app.agents.profile import StudentProfileInput, StudentProfileOutput
from app.agents.tracker import ProgressReportOutput


class HealthResponse(BaseModel):
    status: str
    llm_provider: str
    orchestration_engine: str = "crewai"
    crewai_available: bool = True
    vector_store_records: int


class SetEngineRequest(BaseModel):
    engine: str = Field(..., pattern="^(crewai|langchain)$")


class CompaniesResponse(BaseModel):
    companies: dict[str, list[str]]


class StartSessionRequest(BaseModel):
    student_id: int = Field(..., ge=1)
    company: str | None = None
    role: str | None = None
    num_questions: int = Field(default=6, ge=3, le=12)
    max_followups: int = Field(default=1, ge=0, le=2)


class StartSessionResponse(BaseModel):
    session_id: int
    student_id: int
    company: str
    role: str
    status: str
    plan: dict[str, Any]
    key_topics: list[str]
    frequent_patterns: list[str]
    interviewer_message: str
    current_question: dict[str, Any]
    question_number: int
    total_questions: int
    is_followup: bool


class SubmitAnswerRequest(BaseModel):
    answer: str = Field(..., min_length=1, max_length=10000)


class PracticeEvaluateRequest(BaseModel):
    company: str = Field(default="General", min_length=1)
    role: str = Field(default="Software Engineer", min_length=1)
    round_type: str = Field(default="technical", min_length=1)
    topic: str = Field(default="General", min_length=1)
    difficulty: str = Field(default="Medium", min_length=1)
    question: str = Field(..., min_length=5)
    answer: str = Field(..., min_length=1, max_length=10000)


class ChatHistoryItem(BaseModel):
    role: str = Field(..., pattern="^(user|assistant)$")
    content: str = Field(..., min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=3000)
    history: list[ChatHistoryItem] = Field(default_factory=list)
    student_id: int | None = None
    company: str | None = None


class ChatResponse(BaseModel):
    reply: str
    company_context: str | None = None
    sources: list[dict[str, Any]] = Field(default_factory=list)
    provider: str = "gemini"


class SubmitAnswerResponse(BaseModel):
    session_id: int
    evaluation: dict[str, Any] | None
    is_followup: bool
    interview_complete: bool
    interviewer_message: str
    current_question: dict[str, Any] | None
    question_number: int
    total_questions: int


class SessionReportResponse(BaseModel):
    session_id: int
    student_id: int
    company: str
    role: str
    status: str
    started_at: datetime | None = None
    completed_at: datetime | None = None
    overall_score: float
    criteria_averages: dict[str, float]
    questions_answered: int
    total_planned_questions: int
    plan: dict[str, Any]
    turns: list[dict[str, Any]]
    coaching: dict[str, Any]
    progress_snapshot: dict[str, Any]


__all__ = [
    "StudentProfileInput",
    "StudentProfileOutput",
    "ProgressReportOutput",
    "HealthResponse",
    "CompaniesResponse",
    "StartSessionRequest",
    "StartSessionResponse",
    "SubmitAnswerRequest",
    "SubmitAnswerResponse",
    "SessionReportResponse",
]
