"""Custom CrewAI BaseLLM bridge routing CrewAI Agent calls through our multi-provider LLMClient."""

from __future__ import annotations

import logging
from typing import Any

from crewai.llms.base_llm import BaseLLM
from pydantic import BaseModel, PrivateAttr

from app.core.llm import LLMClient, get_llm_client

logger = logging.getLogger(__name__)


class CrewAILLMBridge(BaseLLM):
    """Adapts `app.core.llm.LLMClient` (Gemini / Groq / Mock + multi-model fallback) to CrewAI `BaseLLM`."""

    model: str = "company-smart-llm-bridge"
    provider: str = "custom"
    is_litellm: bool = False

    _llm_client: LLMClient = PrivateAttr()
    _task_hint: str = PrivateAttr(default="general")
    _task_context: dict[str, Any] = PrivateAttr(default_factory=dict)

    def __init__(
        self,
        llm_client: LLMClient | None = None,
        task_hint: str = "general",
        task_context: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        client = llm_client or get_llm_client()
        model_label = f"{client.settings.llm_provider}/{client.settings.gemini_model if client.settings.llm_provider == 'gemini' else client.settings.groq_model}"
        super().__init__(
            model=model_label,
            temperature=client.settings.llm_temperature,
            context_window_size=128000,
            **kwargs,
        )
        self._llm_client = client
        self._task_hint = task_hint
        self._task_context = task_context or {}

    def supports_function_calling(self) -> bool:
        """Use CrewAI's universal ReAct text loop so Gemini, Groq, and Mock work identically."""
        return False

    def supports_stop_words(self) -> bool:
        return False

    def get_context_window_size(self) -> int:
        return 128000

    def call(
        self,
        messages: str | list[dict[str, Any]],
        tools: list[Any] | None = None,
        callbacks: list[Any] | None = None,
        available_functions: dict[str, Any] | None = None,
        from_task: Any | None = None,
        from_agent: Any | None = None,
        response_model: type[BaseModel] | None = None,
    ) -> str | Any:
        """Execute a CrewAI Agent LLM turn via our resilient multi-provider LLMClient."""
        system_parts: list[str] = []
        convo_parts: list[str] = []

        if isinstance(messages, str):
            convo_parts.append(messages)
        else:
            for msg in messages:
                role = str(msg.get("role", "user")).lower()
                content = msg.get("content", "")
                text = content if isinstance(content, str) else str(content)
                if role == "system":
                    system_parts.append(text)
                elif role == "assistant":
                    convo_parts.append(f"Assistant:\n{text}")
                else:
                    convo_parts.append(text)

        system_prompt = "\n\n".join(p for p in system_parts if p.strip()) or None
        user_prompt = "\n\n".join(p for p in convo_parts if p.strip())
        combined_text = f"{system_prompt or ''}\n{user_prompt}"

        # Detect whether CrewAI expects ReAct `Final Answer:` framing
        expects_react = "Final Answer:" in combined_text and "Thought:" in combined_text

        # In offline mock mode, support real ReAct @tool execution on first turn if a tool is attached
        if self._llm_client.settings.llm_provider == "mock" and expects_react:
            has_observation = "Observation:" in combined_text
            if not has_observation and "Action:" in combined_text and "Action Input:" in combined_text:
                if "search_company_interview_archive" in combined_text:
                    comp = self._task_context.get("company", "Amazon")
                    role = self._task_context.get("role", "Software Engineer")
                    return (
                        "Thought: I should inspect the company interview archive first.\n"
                        "Action: search_company_interview_archive\n"
                        f'Action Input: {{"company": "{comp}", "role": "{role}"}}'
                    )
                if "fetch_company_feedback_patterns" in combined_text:
                    comp = self._task_context.get("company", "Amazon")
                    return (
                        "Thought: I should retrieve historical candidate feedback patterns for grounding.\n"
                        "Action: fetch_company_feedback_patterns\n"
                        f'Action Input: {{"company": "{comp}"}}'
                    )

        if response_model is not None:
            parsed = self._llm_client.invoke_json(
                prompt=user_prompt,
                response_model=response_model,
                system_prompt=system_prompt,
                task_hint=self._task_hint,
                context=self._task_context,
            )
            return parsed

        result = self._llm_client.invoke_text(
            prompt=user_prompt,
            system_prompt=system_prompt,
            task_hint=self._task_hint,
            context=self._task_context,
        )
        text_out = result.content.strip()

        if expects_react and "Final Answer:" not in text_out and "Action:" not in text_out:
            return f"Thought: I have completed the analysis.\nFinal Answer: {text_out}"
        return text_out
