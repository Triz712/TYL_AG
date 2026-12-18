"""Agent 2: Question Retrieval Agent — recency-weighted semantic + metadata search over ChromaDB."""

from __future__ import annotations

import logging
import re
from collections import Counter
from typing import Any

from pydantic import BaseModel, Field

from app.core.vectorstore import InterviewVectorStore, get_vector_store

logger = logging.getLogger(__name__)


class RetrievalInput(BaseModel):
    """Input schema for company/role-specific question and feedback retrieval."""

    company: str = Field(..., min_length=1)
    role: str = Field(..., min_length=1)
    skills: list[str] = Field(default_factory=list)
    interests: list[str] = Field(default_factory=list)
    top_k: int = Field(default=30, ge=5, le=100)
    recency_weight: float = Field(default=0.35, ge=0.0, le=1.0)


class RetrievedQuestion(BaseModel):
    """Single historical interview record scored by semantic relevance + recency."""

    record_id: str
    company: str
    role: str
    round_type: str
    topic: str
    difficulty: str
    year: int
    question: str
    candidate_feedback: str
    outcome: str
    similarity: float
    recency_score: float
    combined_score: float


class RetrievalOutput(BaseModel):
    """Structured output returned by the Question Retrieval Agent."""

    company: str
    role: str
    questions: list[RetrievedQuestion]
    key_topics: list[str]
    frequent_patterns: list[str]
    historical_feedback_patterns: list[str]
    round_distribution: dict[str, int]


class QuestionRetrievalAgent:
    """Retrieves company- and role-grounded interview questions weighted toward recent years."""

    def __init__(self, vector_store: InterviewVectorStore | None = None) -> None:
        self.vector_store = vector_store or get_vector_store()

    @staticmethod
    def compute_recency_score(year: int, min_year: int = 2015, max_year: int = 2025) -> float:
        """Map archive year to [0.0, 1.0] favoring more recent placement seasons."""
        if max_year <= min_year:
            return 1.0
        clamped = max(min_year, min(max_year, int(year)))
        return round((clamped - min_year) / (max_year - min_year), 4)

    @staticmethod
    def _clean_feedback(text: str) -> str:
        return re.sub(r"^\[[^\]]+\]\s*", "", text or "").strip()

    def retrieve(self, request: RetrievalInput) -> RetrievalOutput:
        """Run metadata-filtered semantic search, recency-weight results, and extract patterns."""
        skills_text = ", ".join(request.skills) if request.skills else "core computer science"
        interests_text = ", ".join(request.interests) if request.interests else request.role
        query_text = (
            f"{request.company} {request.role} interview questions covering "
            f"{skills_text}, {interests_text}, technical, programming, aptitude, behavioural, HR"
        )

        # 1. Exact company + role semantic query
        hits = self.vector_store.query(
            query_text=query_text,
            n_results=request.top_k,
            company=request.company,
            role=request.role,
        )

        # 2. Broaden to company-wide if role-specific slice is sparse
        if len(hits) < max(12, request.top_k // 2):
            company_hits = self.vector_store.query(
                query_text=query_text,
                n_results=request.top_k,
                company=request.company,
            )
            seen_ids = {h["id"] for h in hits}
            for ch in company_hits:
                if ch["id"] not in seen_ids:
                    hits.append(ch)
                    seen_ids.add(ch["id"])

        # 3. Last-resort unfiltered semantic fallback if an unknown company is entered
        if not hits:
            logger.warning(
                "No exact archive records for company='%s'; running unfiltered semantic retrieval.",
                request.company,
            )
            hits = self.vector_store.query(query_text=query_text, n_results=request.top_k)

        ranked: list[RetrievedQuestion] = []
        seen_questions: set[str] = set()
        for hit in hits:
            meta: dict[str, Any] = hit.get("metadata") or {}
            q_text = str(meta.get("question") or "").strip()
            if not q_text:
                continue
            q_key = q_text.lower()
            if q_key in seen_questions:
                continue
            seen_questions.add(q_key)

            year = int(meta.get("year") or 2024)
            similarity = float(hit.get("similarity") or 0.5)
            recency = self.compute_recency_score(year)
            role_bonus = 0.08 if str(meta.get("role", "")).lower() == request.role.lower() else 0.0
            combined = round(
                (1.0 - request.recency_weight) * similarity
                + request.recency_weight * recency
                + role_bonus,
                4,
            )

            ranked.append(
                RetrievedQuestion(
                    record_id=str(hit["id"]),
                    company=str(meta.get("company") or request.company),
                    role=str(meta.get("role") or request.role),
                    round_type=str(meta.get("round_type") or "technical"),
                    topic=str(meta.get("topic") or "General"),
                    difficulty=str(meta.get("difficulty") or "Medium"),
                    year=year,
                    question=q_text,
                    candidate_feedback=str(meta.get("candidate_feedback") or ""),
                    outcome=str(meta.get("outcome") or "selected"),
                    similarity=round(similarity, 4),
                    recency_score=recency,
                    combined_score=combined,
                )
            )

        ranked.sort(key=lambda item: (item.combined_score, item.year), reverse=True)

        # Aggregate topics, round mix, and recurring historical feedback patterns
        topic_counts = Counter(q.topic for q in ranked)
        round_counts = Counter(q.round_type for q in ranked)
        feedback_counts = Counter(
            self._clean_feedback(q.candidate_feedback)
            for q in ranked
            if self._clean_feedback(q.candidate_feedback)
        )

        # Also pull additional raw metadata for this company so feedback themes are rich
        company_meta_records = self.vector_store.get_by_metadata(company=request.company, limit=120)
        for item in company_meta_records:
            fb = self._clean_feedback(str((item.get("metadata") or {}).get("candidate_feedback") or ""))
            if fb:
                feedback_counts[fb] += 1

        key_topics = [topic for topic, _ in topic_counts.most_common(8)]
        frequent_patterns = [
            f"{rt.capitalize()} rounds ({cnt} retrieved) frequently test {', '.join(t for t, _ in Counter(q.topic for q in ranked if q.round_type == rt).most_common(2))}"
            for rt, cnt in round_counts.most_common(5)
        ]
        historical_feedback_patterns = [fb for fb, _ in feedback_counts.most_common(8)]

        logger.info(
            "Retrieved %d unique questions for %s (%s); top topics: %s",
            len(ranked),
            request.company,
            request.role,
            key_topics[:4],
        )

        return RetrievalOutput(
            company=request.company,
            role=request.role,
            questions=ranked[: request.top_k],
            key_topics=key_topics,
            frequent_patterns=frequent_patterns,
            historical_feedback_patterns=historical_feedback_patterns,
            round_distribution=dict(round_counts),
        )
