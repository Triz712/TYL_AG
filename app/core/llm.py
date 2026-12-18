"""Unified LangChain LLM wrapper with Groq primary, Gemini fallback, and JSON repair."""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Any, Type, TypeVar

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ValidationError

from app.core.config import Settings, get_settings, load_prompt

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class LLMUnavailableError(RuntimeError):
    """Raised when all configured LLM providers fail or are unreachable."""


@dataclass
class LLMTextResult:
    """Result from a text LLM invocation."""

    content: str
    provider: str
    model: str


def _extract_message_text(response: Any) -> str:
    """Normalize LangChain AIMessage content across string and multimodal block-list responses."""
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                if block.get("type") == "thinking":
                    continue
                if "text" in block and isinstance(block["text"], str):
                    parts.append(block["text"])
        if parts:
            return "\n".join(parts)
    if hasattr(response, "text") and isinstance(response.text, str):
        return response.text
    return str(content)


def _is_placeholder_key(key: str) -> bool:
    cleaned = (key or "").strip()
    return (
        not cleaned
        or cleaned.startswith("your_")
        or cleaned.lower() in {"changeme", "none", "null", "placeholder"}
    )


def extract_json_payload(raw_text: str) -> str:
    """Extract a JSON object or array from raw LLM text, stripping markdown code fences."""
    text = (raw_text or "").strip()
    if not text:
        return ""

    # Strip fenced code blocks ```json ... ``` or ``` ... ```
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    # Locate the outermost JSON object or array
    obj_start = text.find("{")
    arr_start = text.find("[")
    if obj_start == -1 and arr_start == -1:
        return text

    if obj_start != -1 and (arr_start == -1 or obj_start < arr_start):
        start_idx = obj_start
        open_ch, close_ch = "{", "}"
    else:
        start_idx = arr_start
        open_ch, close_ch = "[", "]"

    depth = 0
    in_string = False
    escape = False
    for idx in range(start_idx, len(text)):
        ch = text[idx]
        if escape:
            escape = False
            continue
        if ch == "\\" and in_string:
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if not in_string:
            if ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
                if depth == 0:
                    return text[start_idx : idx + 1]

    return text[start_idx:]


def repair_json_locally(raw_json: str) -> str:
    """Apply safe heuristic fixes to slightly malformed JSON before LLM repair."""
    fixed = raw_json.strip()
    # Replace smart quotes with ASCII quotes
    fixed = (
        fixed.replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2018", "'")
        .replace("\u2019", "'")
    )
    # Remove trailing commas before closing braces or brackets
    fixed = re.sub(r",\s*([}\]])", r"\1", fixed)
    return fixed


class _DeterministicMockProvider:
    """Context-aware offline mock responder enabled only when LLM_PROVIDER=mock."""

    def invoke(self, task_hint: str, prompt: str, context: dict[str, Any] | None = None) -> str:
        ctx = context or {}
        if task_hint == "evaluator":
            return self._mock_evaluation(ctx)
        if task_hint == "interviewer_opening":
            return self._mock_opening(ctx)
        if task_hint == "interviewer_followup":
            return self._mock_followup(ctx)
        if task_hint == "coach":
            return self._mock_coaching(ctx)
        if task_hint == "planner":
            return self._mock_planner(ctx)
        if task_hint == "chatbot":
            return self._mock_chatbot(ctx)
        return json.dumps({"message": "Mock response generated."})

    def _mock_opening(self, ctx: dict[str, Any]) -> str:
        company = ctx.get("company", "the company")
        role = ctx.get("role", "Software Engineer")
        student_name = ctx.get("student_name", "Candidate")
        question = ctx.get("question", "Tell me about your strongest technical project.")
        round_type = ctx.get("round_type", "technical")
        return (
            f"Welcome {student_name}! I'm conducting your {company} {role} mock interview today. "
            f"We'll mirror {company}'s actual interview style across rounds.\n\n"
            f"Let's start with our first **{round_type}** question:\n{question}"
        )

    def _mock_followup(self, ctx: dict[str, Any]) -> str:
        company = ctx.get("company", "the company")
        topic = ctx.get("topic", "this concept")
        answer = (ctx.get("student_answer") or "").strip()
        allow_followup = bool(ctx.get("allow_followup", False))
        word_count = len(answer.split())

        if allow_followup and word_count < 35:
            payload = {
                "should_followup": True,
                "followup_question": (
                    f"Thanks for that overview. In a {company} interview, interviewers usually dig deeper on {topic}: "
                    f"how would your approach handle edge cases, scaling constraints, or time/space trade-offs?"
                ),
                "interviewer_note": "Answer was concise; probing depth and edge-case reasoning.",
            }
        else:
            payload = {
                "should_followup": False,
                "followup_question": "",
                "interviewer_note": "Solid coverage; moving smoothly to the next planned question.",
            }
        return json.dumps(payload)

    def _mock_evaluation(self, ctx: dict[str, Any]) -> str:
        answer = (ctx.get("student_answer") or "").strip()
        topic = ctx.get("topic", "the topic")
        round_type = ctx.get("round_type", "technical")
        words = answer.split()
        word_count = len(words)

        # Strict offline rubric: short/vague answers get harsh low scores
        if word_count <= 4:
            payload = {
                "technical_accuracy": 0.5,
                "problem_solving": 0.5,
                "conceptual_understanding": 0.5,
                "communication": 1.5,
                "confidence_clarity": 1.0,
                "justification": (
                    f"Extremely brief non-substantive response ({word_count} words) on {topic}. "
                    "No methodology, logic, or concrete explanation was provided."
                ),
                "model_answer_hint": (
                    f"Give a complete answer on {topic}: explain your core approach, walk through an example "
                    "or formula, and cover edge cases and trade-offs."
                ),
            }
            return json.dumps(payload)

        base = 2.5
        if word_count >= 12:
            base += 1.5
        if word_count >= 25:
            base += 1.5
        if word_count >= 45:
            base += 1.0

        lower = answer.lower()
        signal_terms = [
            "o(", "complexity", "edge case", "trade-off", "example", "star", "result",
            "index", "hash", "dp", "tree", "graph", "sql", "normaliz", "thread",
            "memory", "scal", "test", "impact", "metric", "architecture", "api",
        ]
        hits = sum(1 for term in signal_terms if term in lower)
        bonus = min(2.4, hits * 0.5)

        tech = round(min(9.5, max(1.0, base + bonus)), 1)
        ps = round(min(9.5, max(1.0, base + bonus - 0.3)), 1)
        concept = round(min(9.5, max(1.0, base + bonus * 0.8)), 1)
        comm = round(min(9.5, max(1.5, base + (0.6 if word_count >= 20 else -0.4))), 1)
        conf = round(min(9.5, max(1.5, base + (0.5 if word_count >= 25 else -0.5))), 1)

        payload = {
            "technical_accuracy": tech,
            "problem_solving": ps,
            "conceptual_understanding": concept,
            "communication": comm,
            "confidence_clarity": conf,
            "justification": (
                f"Your response on {topic} ({round_type}) had {word_count} words and {hits} concrete technical signals. "
                "Add explicit complexity analysis, edge cases, or quantified examples to meet the hiring bar."
            ),
            "model_answer_hint": (
                f"Structure your {topic} answer clearly: define the core principle, walk through "
                f"an optimal solution or real project example, discuss edge cases/trade-offs, and conclude concisely."
            ),
        }
        return json.dumps(payload)

    def _mock_coaching(self, ctx: dict[str, Any]) -> str:
        company = ctx.get("company", "the target company")
        role = ctx.get("role", "Software Engineer")
        overall = float(ctx.get("overall_score", 0.0))
        total_turns = int(ctx.get("total_turns", 1))
        low_effort = int(ctx.get("low_effort_turns", 0))
        weak_topics = ctx.get("weak_topics") or ["Data Structures", "System Design"]
        strong_topics = ctx.get("strong_topics") or []
        feedback_patterns = ctx.get("feedback_patterns") or [
            "Candidates must explain time/space complexity and edge cases before coding.",
            "Structured STAR storytelling with measurable impact is expected in behavioural rounds.",
        ]
        p1 = feedback_patterns[0]
        p2 = feedback_patterns[1] if len(feedback_patterns) > 1 else feedback_patterns[0]

        # Honest anti-flattery behavior: zero fabricated strengths when session failed
        if overall < 4.5 or not strong_topics:
            strengths = []
            exec_summary = (
                f"You scored {overall:.2f}/10 in this {company} {role} mock interview"
                + (f" ({low_effort} of {total_turns} responses were non-answers or minimal effort)." if low_effort else ".")
                + f" You did not demonstrate interview-ready depth on any tested topic ({', '.join(weak_topics[:3])}). "
                f"At this level, you would not clear {company}'s screening bar — focus on building foundational answers before retaking."
            )
            weaknesses = [
                {
                    "point": (
                        f"Failed to provide substantive answers on {', '.join(weak_topics[:2])} "
                        f"({low_effort}/{total_turns} turns scored <= 1.5/10)."
                    ),
                    "cited_archive_pattern": p1,
                },
                {
                    "point": (
                        "Gave up or answered too superficially instead of breaking down constraints, "
                        "proposing a baseline approach, or giving concrete examples."
                    ),
                    "cited_archive_pattern": p2,
                },
            ]
        else:
            strengths = [
                {
                    "point": f"Demonstrated solid accuracy and structure on {strong_topics[0]} questions.",
                    "cited_archive_pattern": p1,
                },
            ]
            exec_summary = (
                f"You scored {overall:.2f}/10 in this {company} {role} mock interview. "
                f"You performed solidly on {', '.join(strong_topics[:2])}, while clear gaps in "
                f"{', '.join(weak_topics[:2])} currently hold you back from {company}'s selection bar."
            )
            weaknesses = [
                {
                    "point": f"Needed deeper edge-case and optimization discussion on {weak_topics[0]}.",
                    "cited_archive_pattern": p1,
                },
                {
                    "point": "Could anchor explanations with more concrete metrics or complexity bounds.",
                    "cited_archive_pattern": p2,
                },
            ]

        payload = {
            "executive_summary": exec_summary,
            "strengths": strengths,
            "weaknesses": weaknesses,
            "improvement_areas": [
                {
                    "area": f"Build foundational mastery in {weak_topics[0]}",
                    "action_plan": (
                        f"Solve and explain 5 timed {company}-style problems on {weak_topics[0]} aloud, "
                        "starting from brute-force reasoning and verifying edge cases."
                    ),
                    "cited_archive_pattern": p1,
                },
                {
                    "area": f"Eliminate blank/superficial answers under {company} pressure",
                    "action_plan": (
                        "Practice structured problem breakdown (restate constraints -> baseline -> optimize) "
                        "and prepare 4 quantified STAR stories so you never stall with 'idk'."
                    ),
                    "cited_archive_pattern": p2,
                },
            ],
            "recommended_resources": [
                {
                    "topic": weak_topics[0],
                    "title": f"{company} {weak_topics[0]} Pattern Guide & Complexity Checklist",
                    "resource_type": "Article / Practice Sheet",
                    "url_or_reference": "https://neetcode.io/roadmap",
                    "reason": f"Directly addresses your lowest-scoring topic ({weak_topics[0]}).",
                },
                {
                    "topic": weak_topics[-1],
                    "title": f"Core Interview Prep: {role} Fundamentals & Trade-offs",
                    "resource_type": "Interactive Guide",
                    "url_or_reference": "https://roadmap.sh/",
                    "reason": f"Builds structured depth aligned with {company} {role} interviews.",
                },
            ],
            "practice_questions": [
                {
                    "topic": weak_topics[0],
                    "difficulty": "Easy",
                    "question": f"Explain the core concept behind {weak_topics[0]} and solve a concrete starter problem step by step with time and space complexity.",
                },
                {
                    "topic": weak_topics[-1],
                    "difficulty": "Medium",
                    "question": f"Walk through an optimal solution and two boundary edge cases for a {company}-style {weak_topics[-1]} question.",
                },
            ],
        }
        return json.dumps(payload)

    def _mock_planner(self, ctx: dict[str, Any]) -> str:
        return json.dumps(
            {
                "coaching_note": (
                    f"Session tailored to {ctx.get('company', 'the company')}'s historical round mix "
                    f"and ordered Easy -> Medium -> Hard to build momentum."
                )
            }
        )

    def _mock_chatbot(self, ctx: dict[str, Any]) -> str:
        company = ctx.get("company") or "your target company"
        topics = ctx.get("top_topics") or ["DSA", "DBMS & SQL", "System Design"]
        user_msg = ctx.get("user_message", "")
        return (
            f"Based on the 10-year archive for **{company}**, focus most on **{', '.join(topics[:3])}**. "
            f"Regarding your question (*\"{user_msg[:70]}\"*): clarify constraints first, walk through a clean baseline "
            "to optimal approach with Big-O trade-offs, and back behavioural points with quantified STAR examples."
        )


class LLMClient:
    """Single configurable LLM wrapper: Groq (primary) -> Gemini (fallback) -> friendly error."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._clients: dict[str, Any] = {}
        self._mock_provider = _DeterministicMockProvider()

    def _build_provider_order(self) -> list[str]:
        primary = self.settings.llm_provider.strip().lower()
        if primary == "mock":
            return ["mock"]
        if primary == "gemini":
            return ["gemini", "groq"]
        return ["groq", "gemini"]

    def _get_langchain_model(self, provider: str, model_override: str | None = None) -> tuple[Any, str]:
        cache_key = f"{provider}:{model_override or 'default'}"
        if cache_key in self._clients:
            return self._clients[cache_key]

        if provider == "groq":
            if _is_placeholder_key(self.settings.groq_api_key):
                raise RuntimeError("GROQ_API_KEY is not configured in .env.")
            from langchain_groq import ChatGroq

            model_name = model_override or self.settings.groq_model
            client = ChatGroq(
                api_key=self.settings.groq_api_key,
                model=model_name,
                temperature=self.settings.llm_temperature,
                timeout=self.settings.llm_timeout_seconds,
                max_retries=1,
            )
            self._clients[cache_key] = (client, model_name)
            return client, model_name

        if provider == "gemini":
            if _is_placeholder_key(self.settings.gemini_api_key):
                raise RuntimeError("GEMINI_API_KEY is not configured in .env.")
            from langchain_google_genai import ChatGoogleGenerativeAI

            model_name = model_override or self.settings.gemini_model
            client = ChatGoogleGenerativeAI(
                google_api_key=self.settings.gemini_api_key,
                model=model_name,
                temperature=self.settings.llm_temperature,
                timeout=self.settings.llm_timeout_seconds,
                max_retries=1,
            )
            self._clients[cache_key] = (client, model_name)
            return client, model_name

        raise RuntimeError(f"Unsupported LLM provider: {provider}")

    @staticmethod
    def _is_transient_error(exc: Exception) -> bool:
        text = str(exc).lower()
        return any(
            token in text
            for token in ("503", "unavailable", "high demand", "429", "rate limit", "resource_exhausted", "timeout")
        )

    def _gemini_model_candidates(self) -> list[str]:
        candidates = [self.settings.gemini_model.strip()]
        for extra in (self.settings.gemini_fallback_models or "").split(","):
            cleaned = extra.strip()
            if cleaned and cleaned not in candidates:
                candidates.append(cleaned)
        return candidates

    def _call_single_provider(
        self,
        provider: str,
        prompt: str,
        system_prompt: str | None = None,
        task_hint: str = "general",
        context: dict[str, Any] | None = None,
    ) -> LLMTextResult:
        if provider == "mock":
            content = self._mock_provider.invoke(task_hint=task_hint, prompt=prompt, context=context)
            return LLMTextResult(content=content, provider="mock", model="deterministic-mock-v1")

        messages: list[Any] = []
        if system_prompt:
            messages.append(SystemMessage(content=system_prompt))
        messages.append(HumanMessage(content=prompt))

        models_to_try = self._gemini_model_candidates() if provider == "gemini" else [None]
        last_exc: Exception | None = None

        for idx, model_override in enumerate(models_to_try):
            client, model_name = self._get_langchain_model(provider, model_override=model_override)
            # Retry once on transient 503/429 before moving to the next fallback model
            for retry_idx in range(2):
                try:
                    response = client.invoke(messages)
                    content = _extract_message_text(response)
                    return LLMTextResult(content=content, provider=provider, model=model_name)
                except Exception as exc:
                    last_exc = exc
                    if self._is_transient_error(exc) and retry_idx == 0:
                        logger.warning(
                            "Transient error on %s/%s (%s); retrying in 1.5s...",
                            provider,
                            model_name,
                            exc,
                        )
                        time.sleep(1.5)
                        continue
                    logger.warning(
                        "Model %s/%s failed (%s); %s",
                        provider,
                        model_name,
                        exc,
                        "trying next fallback model." if idx + 1 < len(models_to_try) else "no more models for provider.",
                    )
                    break

        assert last_exc is not None
        raise last_exc

    def invoke_text(
        self,
        prompt: str,
        system_prompt: str | None = None,
        task_hint: str = "general",
        context: dict[str, Any] | None = None,
    ) -> LLMTextResult:
        """Invoke the configured primary LLM with graceful automatic fallback."""
        errors: list[str] = []
        for provider in self._build_provider_order():
            try:
                result = self._call_single_provider(
                    provider=provider,
                    prompt=prompt,
                    system_prompt=system_prompt,
                    task_hint=task_hint,
                    context=context,
                )
                logger.debug("LLM call succeeded via %s (%s)", result.provider, result.model)
                return result
            except Exception as exc:
                msg = f"{provider}: {exc}"
                errors.append(msg)
                logger.warning("LLM provider '%s' failed (%s). Attempting fallback if available.", provider, exc)

        joined = " | ".join(errors)
        raise LLMUnavailableError(
            "Unable to reach any configured LLM provider (Groq and Gemini fallback both failed). "
            "Please check GROQ_API_KEY / GEMINI_API_KEY in your .env file, verify API rate limits, "
            "or set LLM_PROVIDER=mock for offline demo mode. "
            f"Details: {joined}"
        )

    def invoke_json(
        self,
        prompt: str,
        response_model: Type[T],
        system_prompt: str | None = None,
        task_hint: str = "general",
        context: dict[str, Any] | None = None,
    ) -> T:
        """Invoke LLM and parse/validate strict JSON against a Pydantic schema with retry + repair."""
        result = self.invoke_text(
            prompt=prompt,
            system_prompt=system_prompt,
            task_hint=task_hint,
            context=context,
        )
        raw_output = result.content
        last_error: Exception | None = None

        for attempt in range(self.settings.llm_max_retries + 1):
            candidate = extract_json_payload(raw_output)
            for variant in (candidate, repair_json_locally(candidate)):
                try:
                    parsed = json.loads(variant, strict=False)
                    return response_model.model_validate(parsed)
                except (json.JSONDecodeError, ValidationError) as exc:
                    last_error = exc

            if attempt >= self.settings.llm_max_retries:
                break

            logger.warning(
                "Malformed JSON/schema on attempt %d for %s (%s). Running repair prompt.",
                attempt + 1,
                response_model.__name__,
                last_error,
            )
            repair_template = load_prompt("json_repair.txt")
            repair_prompt = repair_template.format(
                schema_json=json.dumps(response_model.model_json_schema(), indent=2),
                error_message=str(last_error),
                raw_output=raw_output,
            )
            repair_result = self.invoke_text(
                prompt=repair_prompt,
                system_prompt="You are a strict JSON repair engine. Output ONLY valid JSON.",
                task_hint=task_hint,
                context=context,
            )
            raw_output = repair_result.content

        raise ValueError(
            f"Failed to parse valid {response_model.__name__} JSON after "
            f"{self.settings.llm_max_retries + 1} attempts: {last_error}"
        )


_default_llm_client: LLMClient | None = None


def get_llm_client() -> LLMClient:
    """Return the singleton LLMClient instance."""
    global _default_llm_client
    if _default_llm_client is None:
        _default_llm_client = LLMClient()
    return _default_llm_client
