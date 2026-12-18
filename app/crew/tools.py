"""Custom CrewAI BaseTool implementations for querying ChromaDB archive & historical feedback."""

from __future__ import annotations

import json
from typing import Type

from crewai.tools import BaseTool
from pydantic import BaseModel, Field, PrivateAttr

from app.agents.retrieval import QuestionRetrievalAgent, RetrievalInput
from app.core.vectorstore import InterviewVectorStore, get_vector_store


class ArchiveSearchArgs(BaseModel):
    """Arguments for querying the ChromaDB institutional interview archive."""

    company: str = Field(..., description="Target company name, e.g. Amazon, TCS, Zoho")
    role: str = Field(default="Software Engineer", description="Target job role")


class ArchiveSearchTool(BaseTool):
    """CrewAI tool allowing agents to search the 10-year ChromaDB interview archive."""

    name: str = "search_company_interview_archive"
    description: str = (
        "Searches the 10-year institutional ChromaDB archive for company- and role-specific "
        "interview questions, top recurring topics, and round-type distribution."
    )
    args_schema: Type[BaseModel] = ArchiveSearchArgs

    _vector_store: InterviewVectorStore = PrivateAttr()

    def __init__(self, vector_store: InterviewVectorStore | None = None, **kwargs) -> None:
        super().__init__(**kwargs)
        self._vector_store = vector_store or get_vector_store()

    def _run(self, company: str, role: str = "Software Engineer") -> str:
        retriever = QuestionRetrievalAgent(vector_store=self._vector_store)
        out = retriever.retrieve(RetrievalInput(company=company, role=role, top_k=15))
        return json.dumps(
            {
                "company": out.company,
                "role": out.role,
                "key_topics": out.key_topics[:6],
                "round_distribution": out.round_distribution,
                "frequent_patterns": out.frequent_patterns[:4],
                "sample_questions": [q.question for q in out.questions[:5]],
            },
            indent=2,
        )


class FeedbackPatternsArgs(BaseModel):
    """Arguments for fetching historical candidate feedback themes."""

    company: str = Field(..., description="Target company name")


class CompanyFeedbackPatternsTool(BaseTool):
    """CrewAI tool retrieving historical candidate_feedback themes from the 10-year archive."""

    name: str = "fetch_company_feedback_patterns"
    description: str = (
        "Retrieves recurring historical candidate feedback patterns (both offer-winning behaviors "
        "and rejection pitfalls) for a target company from the institutional archive."
    )
    args_schema: Type[BaseModel] = FeedbackPatternsArgs

    _vector_store: InterviewVectorStore = PrivateAttr()

    def __init__(self, vector_store: InterviewVectorStore | None = None, **kwargs) -> None:
        super().__init__(**kwargs)
        self._vector_store = vector_store or get_vector_store()

    def _run(self, company: str) -> str:
        retriever = QuestionRetrievalAgent(vector_store=self._vector_store)
        out = retriever.retrieve(RetrievalInput(company=company, role="Software Engineer", top_k=20))
        return json.dumps(
            {
                "company": company,
                "historical_feedback_patterns": out.historical_feedback_patterns[:8],
            },
            indent=2,
        )
