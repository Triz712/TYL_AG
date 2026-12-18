"""Tests for archive ingestion, metadata-filtered ChromaDB search, and recency weighting."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

from app.agents.retrieval import QuestionRetrievalAgent, RetrievalInput
from app.core.db import DatabaseManager
from app.core.vectorstore import InterviewVectorStore
from scripts.generate_synthetic_data import generate_synthetic_archive
from scripts.ingest import run_ingestion


def _deterministic_embedder(texts: list[str], dim: int = 32) -> list[list[float]]:
    """Fast, deterministic token-hash embedder for isolated ChromaDB unit tests."""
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


def test_ingestion_and_company_filtered_retrieval(tmp_path: Path) -> None:
    archive_dir = tmp_path / "archive"
    archive_dir.mkdir()
    csv_path = archive_dir / "synthetic_test.csv"
    generate_synthetic_archive(num_rows=90, seed=7, output_path=csv_path)

    store = InterviewVectorStore(
        persist_dir=tmp_path / "chroma",
        collection_name="test_archive",
        embedder=_deterministic_embedder,
    )
    dbm = DatabaseManager(f"sqlite:///{(tmp_path / 'test.db').as_posix()}")

    summary = run_ingestion(
        archive_dir=archive_dir,
        vector_store=store,
        db_manager=dbm,
        analytics_output_path=tmp_path / "analytics.json",
        reset=True,
    )

    assert summary["records_ingested"] == 90
    assert "Amazon" in summary["companies"]
    assert store.count() == 90

    agent = QuestionRetrievalAgent(vector_store=store)
    result = agent.retrieve(
        RetrievalInput(
            company="Amazon",
            role="Software Engineer",
            skills=["Python", "Dynamic Programming", "Graphs"],
            interests=["Distributed Systems"],
            top_k=15,
        )
    )

    assert result.company == "Amazon"
    assert len(result.questions) > 0
    assert all(q.company == "Amazon" for q in result.questions)
    assert len(result.key_topics) > 0
    assert len(result.historical_feedback_patterns) > 0


def test_recency_weighting_prioritizes_recent_years(tmp_path: Path) -> None:
    store = InterviewVectorStore(
        persist_dir=tmp_path / "chroma_recency",
        collection_name="recency_test",
        embedder=_deterministic_embedder,
    )

    shared_question_old = "Design a distributed rate limiter for high traffic APIs (legacy variant)."
    shared_question_new = "Design a distributed rate limiter for high traffic APIs (recent variant)."
    store.upsert_records(
        ids=["old_2015", "new_2025"],
        documents=[
            "Amazon Software Engineer System Design distributed rate limiter",
            "Amazon Software Engineer System Design distributed rate limiter",
        ],
        metadatas=[
            {
                "company": "Amazon",
                "role": "Software Engineer",
                "round_type": "technical",
                "year": 2015,
                "topic": "System Design",
                "difficulty": "Hard",
                "outcome": "selected",
                "question": shared_question_old,
                "candidate_feedback": "Good scalability discussion.",
            },
            {
                "company": "Amazon",
                "role": "Software Engineer",
                "round_type": "technical",
                "year": 2025,
                "topic": "System Design",
                "difficulty": "Hard",
                "outcome": "selected",
                "question": shared_question_new,
                "candidate_feedback": "Strong distributed caching and token bucket analysis.",
            },
        ],
    )

    agent = QuestionRetrievalAgent(vector_store=store)
    result = agent.retrieve(
        RetrievalInput(
            company="Amazon",
            role="Software Engineer",
            skills=["System Design"],
            top_k=5,
            recency_weight=0.4,
        )
    )

    assert len(result.questions) == 2
    assert result.questions[0].year == 2025
    assert result.questions[0].combined_score > result.questions[1].combined_score
