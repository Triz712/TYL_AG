"""Agent 3: Interview Planning Agent — structures questions by round and Easy->Medium->Hard order."""

from __future__ import annotations

import logging
from collections import defaultdict

from pydantic import BaseModel, Field

from app.agents.profile import StudentProfileOutput
from app.agents.retrieval import RetrievalOutput, RetrievedQuestion
from app.core.config import load_prompt
from app.core.llm import LLMClient, get_llm_client

logger = logging.getLogger(__name__)

ROUND_ORDER = ["aptitude", "technical", "programming", "behavioural", "HR"]
DIFFICULTY_RANK = {"Easy": 0, "Medium": 1, "Hard": 2}


class PlanningInput(BaseModel):
    """Input schema for building a structured interview session plan."""

    profile: StudentProfileOutput
    retrieval: RetrievalOutput
    num_questions: int = Field(default=6, ge=3, le=12)
    include_llm_note: bool = Field(default=True)


class PlannedQuestion(BaseModel):
    """A single ordered question slot inside the session plan."""

    index: int
    round_type: str
    topic: str
    difficulty: str
    source_year: int
    question: str
    reference_feedback: str = ""


class SectionPlan(BaseModel):
    """Per-round section breakdown for transparency in UI and orchestration."""

    round_type: str
    question_count: int
    topics: list[str]


class InterviewPlanOutput(BaseModel):
    """Structured interview plan passed to the Mock Interview Agent."""

    company: str
    role: str
    total_questions: int
    sections: list[SectionPlan]
    questions: list[PlannedQuestion]
    coaching_note: str


class _PlannerNoteSchema(BaseModel):
    coaching_note: str = Field(..., min_length=10)


class InterviewPlanningAgent:
    """Organizes retrieved questions into sections ordered Easy -> Medium -> Hard."""

    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self.llm = llm_client or get_llm_client()

    @staticmethod
    def _skill_affinity(question: RetrievedQuestion, skills: list[str], interests: list[str]) -> float:
        """Compute slight boost if question topic/text overlaps with student skills/interests."""
        tokens = {s.lower() for s in (skills + interests) if len(s.strip()) >= 2}
        if not tokens:
            return 0.0
        haystack = f"{question.topic} {question.question}".lower()
        matches = sum(1 for tok in tokens if tok in haystack)
        return min(0.25, matches * 0.08)

    def create_plan(self, request: PlanningInput) -> InterviewPlanOutput:
        """Allocate questions across sections matching company pattern and sort Easy -> Hard."""
        pool = list(request.retrieval.questions)
        if not pool:
            raise ValueError(
                f"No interview questions available to plan a session for {request.retrieval.company}."
            )

        target_n = min(request.num_questions, len(pool))
        grouped: dict[str, list[RetrievedQuestion]] = defaultdict(list)
        for q in pool:
            grouped[q.round_type].append(q)

        # Rank within each round by combined semantic+recency + student skill affinity
        for rt, items in grouped.items():
            items.sort(
                key=lambda q: q.combined_score
                + self._skill_affinity(q, request.profile.skills, request.profile.interests),
                reverse=True,
            )

        # Compute proportional round quotas respecting company distribution while ensuring variety
        available_rounds = [rt for rt in ROUND_ORDER if grouped.get(rt)]
        total_avail = sum(len(grouped[rt]) for rt in available_rounds)
        quotas: dict[str, int] = {rt: 0 for rt in available_rounds}

        # Give top available rounds at least 1 slot first (up to target_n)
        rounds_by_freq = sorted(available_rounds, key=lambda rt: len(grouped[rt]), reverse=True)
        assigned = 0
        for rt in rounds_by_freq:
            if assigned < target_n and len(grouped[rt]) > 0:
                quotas[rt] = 1
                assigned += 1

        # Distribute remaining slots proportionally to company round frequency
        while assigned < target_n:
            progressed = False
            for rt in rounds_by_freq:
                if assigned >= target_n:
                    break
                if quotas[rt] < len(grouped[rt]):
                    share = len(grouped[rt]) / max(1, total_avail)
                    # Favor higher-weight rounds
                    if share >= 0.15 or all(quotas[r] >= len(grouped[r]) for r in rounds_by_freq if len(grouped[r]) / max(1, total_avail) >= 0.15):
                        quotas[rt] += 1
                        assigned += 1
                        progressed = True
            if not progressed:
                break

        selected: list[RetrievedQuestion] = []
        used_ids: set[str] = set()
        for rt in available_rounds:
            take = quotas[rt]
            if take <= 0:
                continue
            candidates = grouped[rt]
            # Pick a spread of difficulties when taking multiple questions in one round
            by_diff: dict[str, list[RetrievedQuestion]] = defaultdict(list)
            for item in candidates:
                by_diff[item.difficulty].append(item)

            chosen_rt: list[RetrievedQuestion] = []
            for diff in ("Easy", "Medium", "Hard"):
                if len(chosen_rt) < take and by_diff[diff]:
                    pick = by_diff[diff].pop(0)
                    chosen_rt.append(pick)
                    used_ids.add(pick.record_id)
            for item in candidates:
                if len(chosen_rt) >= take:
                    break
                if item.record_id not in used_ids:
                    chosen_rt.append(item)
                    used_ids.add(item.record_id)
            selected.extend(chosen_rt)

        # Order entire session from Easy -> Medium -> Hard, grouped neatly by round progression
        selected.sort(
            key=lambda q: (
                DIFFICULTY_RANK.get(q.difficulty, 1),
                ROUND_ORDER.index(q.round_type) if q.round_type in ROUND_ORDER else 99,
                -q.combined_score,
            )
        )

        planned_questions = [
            PlannedQuestion(
                index=idx,
                round_type=q.round_type,
                topic=q.topic,
                difficulty=q.difficulty,
                source_year=q.year,
                question=q.question,
                reference_feedback=q.candidate_feedback,
            )
            for idx, q in enumerate(selected)
        ]

        sections_map: dict[str, list[PlannedQuestion]] = defaultdict(list)
        for pq in planned_questions:
            sections_map[pq.round_type].append(pq)

        sections = [
            SectionPlan(
                round_type=rt,
                question_count=len(sections_map[rt]),
                topics=sorted({q.topic for q in sections_map[rt]}),
            )
            for rt in ROUND_ORDER
            if sections_map.get(rt)
        ]

        coaching_note = (
            f"Tailored {len(planned_questions)}-question {request.retrieval.company} "
            f"{request.retrieval.role} session ordered Easy -> Medium -> Hard across "
            f"{', '.join(s.round_type for s in sections)} rounds."
        )

        if request.include_llm_note:
            try:
                template = load_prompt("planner.txt")
                prompt = template.format(
                    student_name=request.profile.name,
                    branch=request.profile.branch,
                    cgpa=request.profile.cgpa,
                    skills=", ".join(request.profile.skills) or "General CS",
                    interests=", ".join(request.profile.interests) or request.profile.target_role,
                    company=request.retrieval.company,
                    role=request.retrieval.role,
                    sections_summary="\n".join(
                        f"- {s.round_type}: {s.question_count} question(s) ({', '.join(s.topics)})"
                        for s in sections
                    ),
                    top_topics=", ".join(request.retrieval.key_topics[:6]),
                )
                note_obj = self.llm.invoke_json(
                    prompt=prompt,
                    response_model=_PlannerNoteSchema,
                    task_hint="planner",
                    context={"company": request.retrieval.company, "role": request.retrieval.role},
                )
                coaching_note = note_obj.coaching_note
            except Exception as exc:
                logger.warning("Planner LLM note skipped; using deterministic summary (%s)", exc)

        logger.info(
            "Built interview plan for %s (%s): %d questions across %d sections.",
            request.retrieval.company,
            request.retrieval.role,
            len(planned_questions),
            len(sections),
        )

        return InterviewPlanOutput(
            company=request.retrieval.company,
            role=request.retrieval.role,
            total_questions=len(planned_questions),
            sections=sections,
            questions=planned_questions,
            coaching_note=coaching_note,
        )
