"""Tests for scoring schema validation, JSON repair, and Groq -> Gemini fallback."""

from __future__ import annotations

import json
import pytest
from pydantic import ValidationError

from app.agents.evaluator import EvaluationInput, EvaluationOutput, ResponseEvaluationAgent
from app.core.config import Settings
from app.core.llm import (
    LLMClient,
    LLMTextResult,
    LLMUnavailableError,
    extract_json_payload,
    repair_json_locally,
)


def test_evaluation_schema_bounds_and_weighted_score() -> None:
    ev = EvaluationOutput(
        technical_accuracy=8.0,
        problem_solving=7.0,
        conceptual_understanding=9.0,
        communication=6.0,
        confidence_clarity=8.0,
        justification="Clear and technically sound explanation.",
        model_answer_hint="Mention edge cases explicitly.",
    )
    # 8*0.25 + 7*0.25 + 9*0.20 + 6*0.15 + 8*0.15 = 2.0 + 1.75 + 1.8 + 0.9 + 1.2 = 7.65
    assert ev.overall_score == 7.65

    with pytest.raises(ValidationError):
        EvaluationOutput(
            technical_accuracy=11.5,
            problem_solving=7.0,
            conceptual_understanding=7.0,
            communication=7.0,
            confidence_clarity=7.0,
            justification="Out of range score.",
            model_answer_hint="Keep scores <= 10.",
        )


def test_json_extraction_and_local_repair() -> None:
    noisy = """Here is the evaluation:\n```json\n{\n  "technical_accuracy": 8.0,\n  "problem_solving": 7.5,\n}\n```\nHope this helps!"""
    extracted = extract_json_payload(noisy)
    repaired = repair_json_locally(extracted)
    parsed = json.loads(repaired)
    assert parsed["technical_accuracy"] == 8.0
    assert parsed["problem_solving"] == 7.5


def test_invoke_json_retries_and_repairs_malformed_output(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(llm_provider="groq", groq_api_key="test-key", llm_max_retries=2)
    client = LLMClient(settings=settings)

    valid_payload = json.dumps(
        {
            "technical_accuracy": 8.5,
            "problem_solving": 8.0,
            "conceptual_understanding": 7.5,
            "communication": 8.0,
            "confidence_clarity": 8.0,
            "justification": "Solid complexity analysis and clean explanation.",
            "model_answer_hint": "Also mention empty input handling.",
        }
    )
    responses = iter(
        [
            LLMTextResult(content="{broken json without closing brace", provider="groq", model="test"),
            LLMTextResult(content=valid_payload, provider="groq", model="test"),
        ]
    )

    monkeypatch.setattr(client, "invoke_text", lambda **kwargs: next(responses))
    parsed = client.invoke_json(prompt="Evaluate answer", response_model=EvaluationOutput)
    assert parsed.technical_accuracy == 8.5
    assert parsed.overall_score == 8.03


def test_groq_falls_back_to_gemini_then_friendly_error(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(llm_provider="groq", groq_api_key="bad", gemini_api_key="ok")
    client = LLMClient(settings=settings)

    called_providers: list[str] = []

    def fake_single_call(provider: str, **kwargs):
        called_providers.append(provider)
        if provider == "groq":
            raise RuntimeError("429 Too Many Requests: Groq rate limit")
        return LLMTextResult(content="Gemini fallback response", provider="gemini", model="gemini-2.0-flash")

    monkeypatch.setattr(client, "_call_single_provider", fake_single_call)
    res = client.invoke_text(prompt="Hello")
    assert res.provider == "gemini"
    assert called_providers == ["groq", "gemini"]

    # When both fail, raise friendly LLMUnavailableError
    def always_fail(provider: str, **kwargs):
        raise RuntimeError(f"{provider} outage")

    monkeypatch.setattr(client, "_call_single_provider", always_fail)
    with pytest.raises(LLMUnavailableError) as exc_info:
        client.invoke_text(prompt="Hello")
    assert "Groq and Gemini fallback both failed" in str(exc_info.value)


def test_evaluator_handles_blank_and_mock_answers() -> None:
    settings = Settings(llm_provider="mock")
    evaluator = ResponseEvaluationAgent(llm_client=LLMClient(settings=settings))

    blank_eval = evaluator.evaluate(
        EvaluationInput(
            company="Amazon",
            role="Software Engineer",
            round_type="programming",
            topic="Dynamic Programming",
            difficulty="Medium",
            question="Solve Coin Change.",
            student_answer="idk",
        )
    )
    assert blank_eval.overall_score <= 2.0

    detailed_eval = evaluator.evaluate(
        EvaluationInput(
            company="Amazon",
            role="Software Engineer",
            round_type="programming",
            topic="Dynamic Programming",
            difficulty="Medium",
            question="Solve Coin Change.",
            student_answer=(
                "We use bottom-up dynamic programming where dp[a] tracks minimum coins for amount a. "
                "Time complexity is O(amount * len(coins)) and space complexity is O(amount). "
                "We handle edge cases like amount == 0 returning 0 and unreachable states returning -1."
            ),
        )
    )
    assert detailed_eval.overall_score > blank_eval.overall_score
    assert 0.0 <= detailed_eval.technical_accuracy <= 10.0


def test_idk_session_produces_harsh_score_and_no_fake_strengths() -> None:
    from app.agents.coach import CoachingInput, FeedbackCoachingAgent, TurnSummaryForCoaching

    settings = Settings(llm_provider="mock")
    llm = LLMClient(settings=settings)
    evaluator = ResponseEvaluationAgent(llm_client=llm)
    coach = FeedbackCoachingAgent(llm_client=llm)

    ev = evaluator.evaluate(
        EvaluationInput(
            company="Amazon",
            role="Software Engineer",
            round_type="programming",
            topic="Trees & Graphs",
            difficulty="Medium",
            question="Serialize and deserialize a binary tree.",
            student_answer="idk",
        )
    )
    assert ev.technical_accuracy == 0.0
    assert ev.overall_score <= 0.5

    coaching = coach.generate_coaching(
        CoachingInput(
            student_name="Test Student",
            company="Amazon",
            role="Software Engineer",
            skills=["Python"],
            overall_score=ev.overall_score,
            criteria_averages={
                "technical_accuracy": ev.technical_accuracy,
                "problem_solving": ev.problem_solving,
                "conceptual_understanding": ev.conceptual_understanding,
                "communication": ev.communication,
                "confidence_clarity": ev.confidence_clarity,
            },
            turns=[
                TurnSummaryForCoaching(
                    question_index=0,
                    is_followup=False,
                    round_type="programming",
                    topic="Trees & Graphs",
                    difficulty="Medium",
                    question="Serialize and deserialize a binary tree.",
                    student_answer="idk",
                    overall_score=ev.overall_score,
                    technical_accuracy=ev.technical_accuracy,
                    problem_solving=ev.problem_solving,
                    conceptual_understanding=ev.conceptual_understanding,
                    communication=ev.communication,
                    confidence_clarity=ev.confidence_clarity,
                    justification=ev.justification,
                )
            ],
            archive_feedback_patterns=[
                "Solved the core DSA problem but missed time complexity optimization and skipped null/empty edge cases."
            ],
        )
    )
    assert coaching.strengths == []
    assert len(coaching.weaknesses) >= 1
