"""Tests for CrewAI multi-agent crews, custom ChromaDB BaseTools, and runtime engine switching."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest

from app.agents.profile import StudentProfileInput
from app.core.config import Settings
from app.core.db import DatabaseManager
from app.core.llm import LLMClient
from app.core.vectorstore import InterviewVectorStore
from app.crew import is_crewai_available
from app.orchestrator import InterviewOrchestrator
from scripts.generate_synthetic_data import generate_synthetic_archive
from scripts.ingest import run_ingestion


def _deterministic_embedder(texts: list[str], dim: int = 32) -> list[list[float]]:
    vectors: list[list[float]] = []
    for text in texts:
        vec = [0.0] * dim
        for token in text.lower().split():
            digest = hashlib.md5(token.encode("utf-8")).digest()
            idx = digest[0] % dim
            sign = 1.0 if (digest[1] % 2 == 0) else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        vectors.append([v / norm for v in vec])
    return vectors


@pytest.mark.skipif(not is_crewai_available(), reason="crewai package not installed")
def test_crewai_end_to_end_crews_and_engine_toggle(tmp_path: Path) -> None:
    from app.crew.tools import ArchiveSearchTool, CompanyFeedbackPatternsTool

    archive_dir = tmp_path / "archive"
    archive_dir.mkdir()
    generate_synthetic_archive(num_rows=60, seed=11, output_path=archive_dir / "archive.csv")

    store = InterviewVectorStore(
        persist_dir=tmp_path / "chroma",
        collection_name="crew_test_archive",
        embedder=_deterministic_embedder,
    )
    dbm = DatabaseManager(f"sqlite:///{(tmp_path / 'crew.db').as_posix()}")

    run_ingestion(
        archive_dir=archive_dir,
        vector_store=store,
        db_manager=dbm,
        analytics_output_path=tmp_path / "analytics.json",
        reset=True,
    )

    # 1. Verify custom CrewAI BaseTools directly
    search_tool = ArchiveSearchTool(vector_store=store)
    search_out = json.loads(search_tool._run(company="Amazon", role="Software Engineer"))
    assert search_out["company"] == "Amazon"
    assert len(search_out["sample_questions"]) > 0

    fb_tool = CompanyFeedbackPatternsTool(vector_store=store)
    fb_out = json.loads(fb_tool._run(company="Amazon"))
    assert len(fb_out["historical_feedback_patterns"]) > 0

    # 2. Verify full CrewAI orchestration lifecycle (SessionPrepCrew -> InterviewTurnCrew -> PostSessionCoachingCrew)
    mock_llm = LLMClient(settings=Settings(llm_provider="mock", orchestration_engine="crewai"))
    orch = InterviewOrchestrator(llm_client=mock_llm, vector_store=store, engine="crewai")
    assert orch.active_engine == "crewai"

    with dbm.get_session() as db:
        student = orch.upsert_profile(
            db,
            StudentProfileInput(
                name="Kavya Iyer",
                email="kavya.iyer@college.edu",
                branch="Computer Science",
                cgpa=8.9,
                skills=["Python", "DSA", "System Design"],
                interests=["Backend Systems"],
                target_company="Amazon",
                target_role="Software Engineer",
            ),
        )

        started = orch.start_session(
            db=db,
            student_id=student.student_id,
            company="Amazon",
            role="Software Engineer",
            num_questions=3,
            max_followups=1,
        )
        session_id = started["session_id"]
        assert started["total_questions"] == 3
        assert started["interviewer_message"]

        # Submit detailed answer via CrewAI InterviewTurnCrew
        turn1 = orch.submit_answer(
            db=db,
            session_id=session_id,
            student_answer=(
                "We can solve this in O(N) time and O(N) space using a hash map storing prefix sums "
                "and handling edge cases like empty inputs, negative numbers, and k == 0."
            ),
        )
        assert turn1["evaluation"]["overall_score"] > 5.0

        # End session via CrewAI PostSessionCoachingCrew
        report = orch.end_session(db=db, session_id=session_id)
        assert report["status"] == "completed"
        assert report["coaching"]["executive_summary"]

    # 3. Verify runtime switching between CrewAI and LangChain
    orch.set_engine("langchain")
    assert orch.active_engine == "langchain"
    orch.set_engine("crewai")
    assert orch.active_engine == "crewai"

    # 4. Verify RAG-grounded Placement Copilot chatbot
    with dbm.get_session() as db:
        chat_res = orch.ask_chatbot(
            db=db,
            message="What topics should I prepare for Amazon interviews?",
            student_id=student.student_id,
        )
        assert chat_res["reply"]
        assert chat_res["company_context"] == "Amazon"
        assert len(chat_res["sources"]) > 0
