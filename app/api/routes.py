"""REST API route definitions for Company-Smart Mock Interview Coach."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from sqlalchemy.orm import Session

from app.agents.evaluator import EvaluationInput, EvaluationOutput
from app.agents.tracker import PerformanceTrackingAgent
from app.api.schemas import (
    ChatRequest,
    ChatResponse,
    CompaniesResponse,
    HealthResponse,
    PracticeEvaluateRequest,
    ProgressReportOutput,
    SessionReportResponse,
    SetEngineRequest,
    StartSessionRequest,
    StartSessionResponse,
    StudentProfileInput,
    StudentProfileOutput,
    SubmitAnswerRequest,
    SubmitAnswerResponse,
)
from app.core.config import get_settings
from app.core.db import get_db
from app.core.llm import LLMUnavailableError
from app.orchestrator import InterviewOrchestrator, get_orchestrator

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["System"])
def health_check(
    orchestrator: InterviewOrchestrator = Depends(get_orchestrator),
) -> HealthResponse:
    """Return service health, configured LLM provider, active orchestration engine, and archive count."""
    settings = get_settings()
    try:
        count = orchestrator.vector_store.count()
    except Exception:
        count = 0
    return HealthResponse(
        status="ok",
        llm_provider=settings.llm_provider,
        orchestration_engine=orchestrator.active_engine,
        crewai_available=orchestrator.crewai_available,
        vector_store_records=count,
    )


@router.post("/api/system/engine", response_model=HealthResponse, tags=["System"])
def set_orchestration_engine(
    payload: SetEngineRequest,
    orchestrator: InterviewOrchestrator = Depends(get_orchestrator),
) -> HealthResponse:
    """Dynamically switch multi-agent orchestration between CrewAI and LangChain at runtime."""
    try:
        orchestrator.set_engine(payload.engine)
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return health_check(orchestrator=orchestrator)


# ------------------------------------------------------------------
# Student Profiles
# ------------------------------------------------------------------
@router.post("/api/profiles", response_model=StudentProfileOutput, tags=["Profiles"])
def create_or_update_profile(
    payload: StudentProfileInput,
    db: Session = Depends(get_db),
    orchestrator: InterviewOrchestrator = Depends(get_orchestrator),
) -> StudentProfileOutput:
    """Create or update a student profile via the Student Profile Agent."""
    return orchestrator.upsert_profile(db, payload)


@router.get("/api/profiles/{student_id}", response_model=StudentProfileOutput, tags=["Profiles"])
def get_profile(
    student_id: int,
    db: Session = Depends(get_db),
    orchestrator: InterviewOrchestrator = Depends(get_orchestrator),
) -> StudentProfileOutput:
    """Fetch a student profile by ID."""
    profile = orchestrator.get_profile(db, student_id)
    if profile is None:
        raise HTTPException(status_code=404, detail=f"Student profile #{student_id} not found.")
    return profile


@router.get(
    "/api/profiles/by-email/{email:path}",
    response_model=StudentProfileOutput,
    tags=["Profiles"],
)
def get_profile_by_email(
    email: str,
    db: Session = Depends(get_db),
    orchestrator: InterviewOrchestrator = Depends(get_orchestrator),
) -> StudentProfileOutput:
    """Look up an existing student profile by email (lightweight login)."""
    profile = orchestrator.get_profile_by_email(db, email)
    if profile is None:
        raise HTTPException(status_code=404, detail=f"No student registered with email '{email}'.")
    return profile


# ------------------------------------------------------------------
# Company Insights
# ------------------------------------------------------------------
@router.get("/api/companies", response_model=CompaniesResponse, tags=["Insights"])
def list_companies(
    db: Session = Depends(get_db),
    orchestrator: InterviewOrchestrator = Depends(get_orchestrator),
) -> CompaniesResponse:
    """List companies and available roles from the ingested archive."""
    return CompaniesResponse(companies=orchestrator.list_companies_and_roles(db))


@router.get("/api/insights", tags=["Insights"])
def get_company_insights(
    company: str = Query(..., min_length=1),
    role: str | None = Query(default=None),
    db: Session = Depends(get_db),
    orchestrator: InterviewOrchestrator = Depends(get_orchestrator),
) -> dict[str, Any]:
    """Return precomputed analytics (topics, round mix, difficulty, feedback themes) for a company/role."""
    insights = orchestrator.get_company_insights(db, company=company, role=role)
    if insights is None:
        raise HTTPException(
            status_code=404,
            detail=f"No archive insights found for company '{company}'. Run `python scripts/ingest.py` first.",
        )
    return insights


@router.get("/api/insights/questions", tags=["Insights"])
def get_company_questions(
    company: str = Query(..., min_length=1),
    role: str | None = Query(default=None),
    orchestrator: InterviewOrchestrator = Depends(get_orchestrator),
) -> dict[str, Any]:
    """Return full historical archive questions for a company (and optional role) for interactive exploration."""
    role_filter = None if not role or role == "All Roles" else role
    raw_records = orchestrator.vector_store.get_by_metadata(
        company=company,
        role=role_filter,
        limit=250,
    )
    items: list[dict[str, Any]] = []
    for rec in raw_records:
        meta = rec.get("metadata") or {}
        if not meta.get("question"):
            continue
        items.append(
            {
                "year": int(meta.get("year") or 2024),
                "company": str(meta.get("company") or company),
                "role": str(meta.get("role") or ""),
                "round_type": str(meta.get("round_type") or "technical"),
                "topic": str(meta.get("topic") or "General"),
                "difficulty": str(meta.get("difficulty") or "Medium"),
                "outcome": str(meta.get("outcome") or "selected"),
                "question": str(meta.get("question") or ""),
                "candidate_feedback": str(meta.get("candidate_feedback") or ""),
            }
        )
    items.sort(key=lambda x: (x["year"], x["difficulty"]), reverse=True)
    return {"company": company, "role": role or "All Roles", "count": len(items), "questions": items}


@router.post("/api/chat", response_model=ChatResponse, tags=["Chatbot"])
def ask_placement_copilot(
    payload: ChatRequest,
    db: Session = Depends(get_db),
    orchestrator: InterviewOrchestrator = Depends(get_orchestrator),
) -> ChatResponse:
    """Answer user questions via the RAG-grounded Placement Copilot chatbot."""
    try:
        res = orchestrator.ask_chatbot(
            db=db,
            message=payload.message,
            history=[item.model_dump() for item in payload.history],
            student_id=payload.student_id,
            company=payload.company,
        )
        return ChatResponse(**res)
    except LLMUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/api/practice/evaluate", response_model=EvaluationOutput, tags=["Practice"])
def evaluate_practice_question(
    payload: PracticeEvaluateRequest,
    orchestrator: InterviewOrchestrator = Depends(get_orchestrator),
) -> EvaluationOutput:
    """Evaluate a standalone practice question answer using the Response Evaluation Agent."""
    try:
        return orchestrator.evaluator_agent.evaluate(
            EvaluationInput(
                company=payload.company,
                role=payload.role,
                round_type=payload.round_type,
                topic=payload.topic,
                difficulty=payload.difficulty,
                question=payload.question,
                student_answer=payload.answer,
            )
        )
    except LLMUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


# ------------------------------------------------------------------
# Mock Interview Sessions
# ------------------------------------------------------------------
@router.post("/api/sessions/start", response_model=StartSessionResponse, tags=["Sessions"])
def start_session(
    payload: StartSessionRequest,
    db: Session = Depends(get_db),
    orchestrator: InterviewOrchestrator = Depends(get_orchestrator),
) -> StartSessionResponse:
    """Start a company-specific mock interview (Retrieval -> Planning -> First Question)."""
    try:
        result = orchestrator.start_session(
            db=db,
            student_id=payload.student_id,
            company=payload.company,
            role=payload.role,
            num_questions=payload.num_questions,
            max_followups=payload.max_followups,
        )
        return StartSessionResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except LLMUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post(
    "/api/sessions/{session_id}/answer",
    response_model=SubmitAnswerResponse,
    tags=["Sessions"],
)
def submit_answer(
    session_id: int,
    payload: SubmitAnswerRequest,
    db: Session = Depends(get_db),
    orchestrator: InterviewOrchestrator = Depends(get_orchestrator),
) -> SubmitAnswerResponse:
    """Evaluate a student's answer and return either a follow-up or the next planned question."""
    try:
        result = orchestrator.submit_answer(db=db, session_id=session_id, student_answer=payload.answer)
        return SubmitAnswerResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except LLMUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post(
    "/api/sessions/{session_id}/end",
    response_model=SessionReportResponse,
    tags=["Sessions"],
)
def end_session(
    session_id: int,
    db: Session = Depends(get_db),
    orchestrator: InterviewOrchestrator = Depends(get_orchestrator),
) -> SessionReportResponse:
    """End a session and generate the archive-grounded Coaching Report & Progress Snapshot."""
    try:
        result = orchestrator.end_session(db=db, session_id=session_id)
        return SessionReportResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except LLMUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get(
    "/api/sessions/{session_id}",
    response_model=SessionReportResponse,
    tags=["Sessions"],
)
def get_session_report(
    session_id: int,
    db: Session = Depends(get_db),
    orchestrator: InterviewOrchestrator = Depends(get_orchestrator),
) -> SessionReportResponse:
    """Retrieve full session transcript, per-question evaluations, and coaching report."""
    try:
        result = orchestrator.get_session_report(db=db, session_id=session_id)
        return SessionReportResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


# ------------------------------------------------------------------
# Student Progress & Downloadable Reports
# ------------------------------------------------------------------
@router.get("/api/progress/{student_id}", response_model=ProgressReportOutput, tags=["Progress"])
def get_student_progress(
    student_id: int,
    db: Session = Depends(get_db),
    orchestrator: InterviewOrchestrator = Depends(get_orchestrator),
) -> ProgressReportOutput:
    """Return longitudinal trends, topic weaknesses, and session history for a student."""
    try:
        return orchestrator.get_student_progress(db=db, student_id=student_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/api/progress/{student_id}/report", tags=["Progress"])
def download_progress_report(
    student_id: int,
    format: str = Query(default="markdown", pattern="^(markdown|pdf)$"),
    db: Session = Depends(get_db),
    orchestrator: InterviewOrchestrator = Depends(get_orchestrator),
) -> Response:
    """Download the student's progress report as Markdown or PDF."""
    try:
        report = orchestrator.get_student_progress(db=db, student_id=student_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    if format == "pdf":
        pdf_bytes = PerformanceTrackingAgent.render_pdf_report(report)
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={
                "Content-Disposition": f'attachment; filename="interview_progress_student_{student_id}.pdf"'
            },
        )

    md_text = PerformanceTrackingAgent.render_markdown_report(report)
    return Response(
        content=md_text,
        media_type="text/markdown; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="interview_progress_student_{student_id}.md"'
        },
    )
