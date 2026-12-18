"""Agent 6: Feedback & Coaching Agent — personalized post-session coaching grounded in archive feedback."""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any

from pydantic import BaseModel, Field

from app.core.config import load_prompt
from app.core.llm import LLMClient, get_llm_client

logger = logging.getLogger(__name__)


class GroundedFeedbackPoint(BaseModel):
    """A strength or weakness explicitly linked to a historical archive feedback pattern."""

    point: str = Field(..., min_length=5)
    cited_archive_pattern: str = Field(..., min_length=5)


class ImprovementArea(BaseModel):
    """Actionable improvement plan linked to historical company interview patterns."""

    area: str = Field(..., min_length=3)
    action_plan: str = Field(..., min_length=10)
    cited_archive_pattern: str = Field(..., min_length=5)


class LearningResource(BaseModel):
    """Targeted learning recommendation for a weak topic."""

    topic: str
    title: str
    resource_type: str
    url_or_reference: str
    reason: str


class PracticeQuestion(BaseModel):
    """Targeted follow-up practice question for weak topics."""

    topic: str
    difficulty: str
    question: str


class TurnSummaryForCoaching(BaseModel):
    """Compact summary of a single evaluated turn supplied to the Coaching Agent."""

    question_index: int
    is_followup: bool
    round_type: str
    topic: str
    difficulty: str
    question: str
    student_answer: str
    overall_score: float
    technical_accuracy: float
    problem_solving: float
    conceptual_understanding: float
    communication: float
    confidence_clarity: float
    justification: str


class CoachingInput(BaseModel):
    """Input schema for post-session coaching report generation."""

    student_name: str
    company: str
    role: str
    skills: list[str] = Field(default_factory=list)
    overall_score: float
    criteria_averages: dict[str, float]
    turns: list[TurnSummaryForCoaching]
    archive_feedback_patterns: list[str] = Field(default_factory=list)


class CoachingOutput(BaseModel):
    """Structured coaching report grounded in institutional archive candidate_feedback."""

    executive_summary: str = Field(..., min_length=15)
    strengths: list[GroundedFeedbackPoint] = Field(default_factory=list)
    weaknesses: list[GroundedFeedbackPoint] = Field(default_factory=list)
    improvement_areas: list[ImprovementArea] = Field(default_factory=list)
    recommended_resources: list[LearningResource] = Field(default_factory=list)
    practice_questions: list[PracticeQuestion] = Field(default_factory=list)


class FeedbackCoachingAgent:
    """Generates archive-grounded coaching, citing historical company feedback patterns."""

    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self.llm = llm_client or get_llm_client()

    @staticmethod
    def _identify_topic_strengths(turns: list[TurnSummaryForCoaching]) -> tuple[list[str], list[str]]:
        if not turns:
            return [], ["General Fundamentals"]
        scores_by_topic: dict[str, list[float]] = defaultdict(list)
        for turn in turns:
            scores_by_topic[turn.topic].append(turn.overall_score)
        avg_by_topic = sorted(
            ((topic, sum(vals) / len(vals)) for topic, vals in scores_by_topic.items()),
            key=lambda x: x[1],
        )
        # Only genuinely earned strengths (>= 6.5/10); never fabricate a strong topic from low scores
        strong_topics = [t for t, score in reversed(avg_by_topic) if score >= 6.5]
        weak_topics = [t for t, score in avg_by_topic if score < 6.5] or [avg_by_topic[0][0]]
        return strong_topics[:4], weak_topics[:4]

    def generate_coaching(self, request: CoachingInput) -> CoachingOutput:
        """Produce personalized coaching citing historical company candidate_feedback patterns."""
        strong_topics, weak_topics = self._identify_topic_strengths(request.turns)

        patterns = [p.strip() for p in request.archive_feedback_patterns if p and p.strip()]
        if not patterns:
            patterns = [
                f"{request.company} panels emphasize structured reasoning, clear edge-case checks, and concise communication.",
                f"Selected {request.company} {request.role} candidates back answers with concrete project or complexity examples.",
            ]

        turn_lines: list[str] = []
        for idx, t in enumerate(request.turns, start=1):
            label = "Follow-up" if t.is_followup else f"Q{t.question_index + 1}"
            snippet = t.student_answer[:240].replace("\n", " ")
            turn_lines.append(
                f"{idx}. [{label} | {t.round_type} | {t.topic} | {t.difficulty}] "
                f"Score: {t.overall_score:.1f}/10 (Tech {t.technical_accuracy}, PS {t.problem_solving}, "
                f"Concept {t.conceptual_understanding}, Comm {t.communication}, Conf {t.confidence_clarity})\n"
                f"   Question: {t.question}\n"
                f"   Answer snippet: {snippet}\n"
                f"   Evaluator note: {t.justification}"
            )
        turn_summaries_text = "\n".join(turn_lines) if turn_lines else "No answered turns recorded."

        patterns_text = "\n".join(f"- Pattern {i}: \"{p}\"" for i, p in enumerate(patterns[:8], start=1))

        template = load_prompt("coach.txt")
        prompt = template.format(
            student_name=request.student_name,
            company=request.company,
            role=request.role,
            skills=", ".join(request.skills) or "General Computer Science",
            overall_score=round(request.overall_score, 2),
            criteria_averages=", ".join(f"{k}: {v:.1f}/10" for k, v in request.criteria_averages.items()),
            strong_topics=", ".join(strong_topics) if strong_topics else "None (no topic reached >= 6.5/10)",
            weak_topics=", ".join(weak_topics),
            turn_summaries=turn_summaries_text,
            archive_feedback_patterns=patterns_text,
        )

        low_effort_turns = sum(1 for t in request.turns if t.overall_score <= 1.5)
        report = self.llm.invoke_json(
            prompt=prompt,
            response_model=CoachingOutput,
            system_prompt=(
                f"You are a brutally honest, objective career coach specializing in {request.company} {request.role} interviews. "
                "Never flatter or invent strengths when the candidate answered 'idk' or failed questions. "
                "Cite the supplied archive patterns accurately. Output strict JSON only."
            ),
            task_hint="coach",
            context={
                "company": request.company,
                "role": request.role,
                "overall_score": round(request.overall_score, 2),
                "total_turns": len(request.turns),
                "low_effort_turns": low_effort_turns,
                "strong_topics": strong_topics,
                "weak_topics": weak_topics,
                "feedback_patterns": patterns,
            },
        )
        logger.info(
            "Generated coaching report for %s (%s %s): %d strengths, %d weaknesses, %d resources.",
            request.student_name,
            request.company,
            request.role,
            len(report.strengths),
            len(report.weaknesses),
            len(report.recommended_resources),
        )
        return report
