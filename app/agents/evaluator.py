"""Agent 5: Response Evaluation Agent — fixed-rubric 5-criterion scoring with strict Pydantic validation."""

from __future__ import annotations

import logging

from pydantic import BaseModel, Field, model_validator

from app.core.config import load_prompt
from app.core.llm import LLMClient, get_llm_client

logger = logging.getLogger(__name__)


class EvaluationInput(BaseModel):
    """Input schema for grading a candidate's interview answer."""

    company: str
    role: str
    round_type: str
    topic: str
    difficulty: str
    question: str
    student_answer: str


class EvaluationOutput(BaseModel):
    """Structured 0-10 rubric evaluation returned per student answer."""

    technical_accuracy: float = Field(..., ge=0.0, le=10.0)
    problem_solving: float = Field(..., ge=0.0, le=10.0)
    conceptual_understanding: float = Field(..., ge=0.0, le=10.0)
    communication: float = Field(..., ge=0.0, le=10.0)
    confidence_clarity: float = Field(..., ge=0.0, le=10.0)
    overall_score: float = Field(default=0.0, ge=0.0, le=10.0)
    justification: str = Field(..., min_length=5)
    model_answer_hint: str = Field(..., min_length=5)

    @model_validator(mode="after")
    def compute_overall_score(self) -> "EvaluationOutput":
        """Ensure overall_score is always consistently computed as the weighted criterion mean."""
        weighted = (
            self.technical_accuracy * 0.25
            + self.problem_solving * 0.25
            + self.conceptual_understanding * 0.20
            + self.communication * 0.15
            + self.confidence_clarity * 0.15
        )
        self.technical_accuracy = round(self.technical_accuracy, 1)
        self.problem_solving = round(self.problem_solving, 1)
        self.conceptual_understanding = round(self.conceptual_understanding, 1)
        self.communication = round(self.communication, 1)
        self.confidence_clarity = round(self.confidence_clarity, 1)
        self.overall_score = round(weighted, 2)
        return self


NON_ANSWER_PHRASES = {
    "skip",
    "pass",
    "idk",
    "i don't know",
    "i dont know",
    "dont know",
    "don't know",
    "no idea",
    "not sure",
    "unsure",
    "none",
    "nothing",
    "na",
    "n/a",
    "nil",
    "?",
    "...",
    "-",
    "no",
    "next",
}


class ResponseEvaluationAgent:
    """Scores each student answer strictly and honestly on 5 rubric criteria via LLM + JSON repair."""

    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self.llm = llm_client or get_llm_client()

    @staticmethod
    def _is_non_answer(text: str) -> bool:
        normalized = " ".join(text.lower().strip().rstrip(".!?").split())
        if not normalized or normalized in NON_ANSWER_PHRASES:
            return True
        if len(normalized) <= 3:
            return True
        return False

    def evaluate(self, request: EvaluationInput) -> EvaluationOutput:
        """Evaluate an answer and return validated scores, justification, and a model-answer hint."""
        cleaned_answer = (request.student_answer or "").strip()
        if self._is_non_answer(cleaned_answer):
            return EvaluationOutput(
                technical_accuracy=0.0,
                problem_solving=0.0,
                conceptual_understanding=0.0,
                communication=1.0,
                confidence_clarity=0.5,
                justification=(
                    f"Non-answer ('{cleaned_answer[:40]}'). You did not attempt the {request.topic} question at all. "
                    "In a real interview, giving up immediately with 'idk' guarantees a rejection — at minimum, "
                    "restate the problem, identify constraints, and reason toward a brute-force approach."
                ),
                model_answer_hint=(
                    f"Break down the {request.topic} problem step by step: define the core concept or inputs, "
                    "propose a working baseline approach, then analyze edge cases and complexity."
                ),
            )

        template = load_prompt("evaluator.txt")
        prompt = template.format(
            company=request.company,
            role=request.role,
            round_type=request.round_type,
            topic=request.topic,
            difficulty=request.difficulty,
            question=request.question,
            student_answer=cleaned_answer,
        )

        evaluation = self.llm.invoke_json(
            prompt=prompt,
            response_model=EvaluationOutput,
            system_prompt="You are a fair, calibrated technical interview evaluator. Return strict JSON only.",
            task_hint="evaluator",
            context={
                "company": request.company,
                "role": request.role,
                "round_type": request.round_type,
                "topic": request.topic,
                "student_answer": cleaned_answer,
            },
        )
        logger.info(
            "Evaluated %s/%s answer -> overall %.2f/10",
            request.round_type,
            request.topic,
            evaluation.overall_score,
        )
        return evaluation
