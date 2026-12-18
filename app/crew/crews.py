"""CrewAI sequential multi-agent crews for session preparation, turn evaluation, and post-session coaching."""

from __future__ import annotations

import json
import logging
from typing import Any

from crewai import Agent, Crew, Process, Task

from app.agents.coach import CoachingInput, CoachingOutput, FeedbackCoachingAgent
from app.agents.evaluator import EvaluationInput, EvaluationOutput, ResponseEvaluationAgent
from app.agents.interviewer import (
    FollowupDecisionOutput,
    InterviewOpeningOutput,
    MockInterviewAgent,
)
from app.agents.planner import (
    InterviewPlanOutput,
    InterviewPlanningAgent,
    PlannedQuestion,
    PlanningInput,
    _PlannerNoteSchema,
)
from app.agents.profile import StudentProfileOutput
from app.agents.retrieval import RetrievalOutput
from app.core.config import load_prompt
from app.core.llm import LLMClient, extract_json_payload, get_llm_client, repair_json_locally
from app.core.vectorstore import InterviewVectorStore, get_vector_store
from app.crew.llm_bridge import CrewAILLMBridge
from app.crew.tools import ArchiveSearchTool, CompanyFeedbackPatternsTool

logger = logging.getLogger(__name__)


def _parse_crew_json(raw_text: str, model_cls: type[Any]) -> Any:
    """Parse Pydantic model from CrewAI TaskOutput raw text with local repair fallback."""
    candidate = extract_json_payload(raw_text)
    for variant in (candidate, repair_json_locally(candidate)):
        try:
            data = json.loads(variant, strict=False)
            return model_cls.model_validate(data)
        except Exception:
            continue
    raise ValueError(f"CrewAI output did not match {model_cls.__name__}: {raw_text[:240]}")


class CrewAIInterviewEngine:
    """Coordinates three sequential CrewAI crews across the mock interview lifecycle."""

    def __init__(
        self,
        llm_client: LLMClient | None = None,
        vector_store: InterviewVectorStore | None = None,
    ) -> None:
        self.llm = llm_client or get_llm_client()
        self.vector_store = vector_store or get_vector_store()
        self._planner_helper = InterviewPlanningAgent(llm_client=self.llm)

    # ------------------------------------------------------------------
    # Crew 1: SessionPrepCrew (Planner Agent -> Lead Interviewer Agent)
    # ------------------------------------------------------------------
    def run_prep_crew(
        self,
        profile: StudentProfileOutput,
        retrieval: RetrievalOutput,
        num_questions: int,
    ) -> tuple[InterviewPlanOutput, InterviewOpeningOutput]:
        """Build Easy->Hard plan and run a 2-agent sequential CrewAI crew for strategy & opening."""
        # Deterministic section allocation & Easy->Medium->Hard sorting
        base_plan = self._planner_helper.create_plan(
            PlanningInput(
                profile=profile,
                retrieval=retrieval,
                num_questions=num_questions,
                include_llm_note=False,
            )
        )
        first_q = base_plan.questions[0]
        company = retrieval.company
        role = retrieval.role

        planner_llm = CrewAILLMBridge(
            llm_client=self.llm,
            task_hint="planner",
            task_context={"company": company, "role": role},
        )
        interviewer_llm = CrewAILLMBridge(
            llm_client=self.llm,
            task_hint="interviewer_opening",
            task_context={
                "company": company,
                "role": role,
                "student_name": profile.name,
                "round_type": first_q.round_type,
                "question": first_q.question,
            },
        )

        archive_tool = ArchiveSearchTool(vector_store=self.vector_store)

        planner_agent = Agent(
            role=f"{company} Interview Curriculum Planner",
            goal=f"Synthesize a concise, realistic {company} ({role}) interview strategy note tailored to {profile.name}.",
            backstory=(
                "You are a veteran campus placement strategist who aligns mock interview plans "
                "with 10 years of historical corporate interview distributions."
            ),
            tools=[archive_tool],
            llm=planner_llm,
            verbose=False,
            allow_delegation=False,
            max_iter=2,
        )

        interviewer_agent = Agent(
            role=f"Senior {company} Technical Interviewer",
            goal=f"Welcome {profile.name} in {company}'s authentic interviewer tone and ask Question #1 naturally.",
            backstory=MockInterviewAgent.get_company_style(company),
            tools=[],
            llm=interviewer_llm,
            verbose=False,
            allow_delegation=False,
            max_iter=1,
        )

        planner_prompt = load_prompt("planner.txt").format(
            student_name=profile.name,
            branch=profile.branch,
            cgpa=profile.cgpa,
            skills=", ".join(profile.skills) or "General CS",
            interests=", ".join(profile.interests) or profile.target_role,
            company=company,
            role=role,
            sections_summary="\n".join(
                f"- {s.round_type}: {s.question_count} question(s) ({', '.join(s.topics)})"
                for s in base_plan.sections
            ),
            top_topics=", ".join(retrieval.key_topics[:6]),
        )

        opening_prompt = load_prompt("interviewer_opening.txt").format(
            company=company,
            role=role,
            company_style=MockInterviewAgent.get_company_style(company),
            student_name=profile.name,
            branch=profile.branch,
            skills=", ".join(profile.skills) or "Computer Science fundamentals",
            round_type=first_q.round_type,
            topic=first_q.topic,
            difficulty=first_q.difficulty,
            question=first_q.question,
        )

        plan_task = Task(
            description=(
                f"{planner_prompt}\n\n"
                "(Archive patterns are already summarized above; you do NOT need to call a tool unless needed. "
                "Output strict JSON with `coaching_note`.)"
            ),
            expected_output='Valid JSON object: {"coaching_note": "..."}',
            agent=planner_agent,
        )

        opening_task = Task(
            description=opening_prompt,
            expected_output=f"A concise welcome in {company}'s style followed by the exact first question.",
            agent=interviewer_agent,
            context=[plan_task],
        )

        crew = Crew(
            agents=[planner_agent, interviewer_agent],
            tasks=[plan_task, opening_task],
            process=Process.sequential,
            verbose=False,
        )
        crew.kickoff()

        try:
            note_parsed = _parse_crew_json(plan_task.output.raw if plan_task.output else "", _PlannerNoteSchema)
            base_plan.coaching_note = note_parsed.coaching_note
        except Exception as exc:
            logger.debug("Using fallback planner note after CrewAI kickoff: %s", exc)

        opening_msg = (opening_task.output.raw if opening_task.output else "").strip()
        if not opening_msg:
            opening_msg = f"Welcome {profile.name}! Let's begin your {company} {role} interview:\n\n{first_q.question}"

        logger.info("CrewAI SessionPrepCrew completed for %s (%s).", company, role)
        return base_plan, InterviewOpeningOutput(
            interviewer_message=opening_msg,
            question_text=first_q.question,
        )

    # ------------------------------------------------------------------
    # Crew 2: InterviewTurnCrew (Evaluator Agent -> Follow-up Interviewer Agent)
    # ------------------------------------------------------------------
    def run_turn_crew(
        self,
        company: str,
        role: str,
        current_question: PlannedQuestion,
        asked_question_text: str,
        student_answer: str,
        followups_used: int,
        max_followups: int,
    ) -> tuple[EvaluationOutput, FollowupDecisionOutput]:
        """Run a 2-agent sequential CrewAI crew: Rubric Evaluator -> Adaptive Follow-up Interviewer."""
        cleaned_answer = (student_answer or "").strip()

        # Fast-path strict non-answer ("idk", "skip", etc.) without wasting LLM calls
        if ResponseEvaluationAgent._is_non_answer(cleaned_answer):
            evaluation = ResponseEvaluationAgent(llm_client=self.llm).evaluate(
                EvaluationInput(
                    company=company,
                    role=role,
                    round_type=current_question.round_type,
                    topic=current_question.topic,
                    difficulty=current_question.difficulty,
                    question=asked_question_text,
                    student_answer=cleaned_answer,
                )
            )
            return evaluation, FollowupDecisionOutput(
                should_followup=False,
                followup_question="",
                interviewer_note="Candidate gave a non-answer; advancing to next planned question.",
            )

        allow_followup = followups_used < max_followups

        eval_llm = CrewAILLMBridge(
            llm_client=self.llm,
            task_hint="evaluator",
            task_context={
                "company": company,
                "role": role,
                "round_type": current_question.round_type,
                "topic": current_question.topic,
                "student_answer": cleaned_answer,
            },
        )
        followup_llm = CrewAILLMBridge(
            llm_client=self.llm,
            task_hint="interviewer_followup",
            task_context={
                "company": company,
                "topic": current_question.topic,
                "student_answer": cleaned_answer,
                "allow_followup": allow_followup,
            },
        )

        evaluator_agent = Agent(
            role=f"Strict {company} Bar-Raiser Rubric Evaluator",
            goal="Grade the candidate's answer bluntly and accurately on all 5 rubric dimensions without flattery.",
            backstory=(
                f"You are a calibrated {company} technical assessor known for strict, uninflated "
                "0-10 rubric evaluations and actionable model-answer hints."
            ),
            tools=[],
            llm=eval_llm,
            verbose=False,
            allow_delegation=False,
            max_iter=1,
        )

        interviewer_agent = Agent(
            role=f"Adaptive {company} Follow-up Interviewer",
            goal=(
                f"Inspect the candidate's answer and the Evaluator's scores to decide whether a {company}-style "
                "follow-up probe is warranted."
            ),
            backstory=MockInterviewAgent.get_company_style(company),
            tools=[],
            llm=followup_llm,
            verbose=False,
            allow_delegation=False,
            max_iter=1,
        )

        eval_prompt = load_prompt("evaluator.txt").format(
            company=company,
            role=role,
            round_type=current_question.round_type,
            topic=current_question.topic,
            difficulty=current_question.difficulty,
            question=asked_question_text,
            student_answer=cleaned_answer,
        )

        eval_task = Task(
            description=eval_prompt,
            expected_output="Strict JSON matching EvaluationOutput (5 float scores, justification, model_answer_hint).",
            agent=evaluator_agent,
        )

        if not allow_followup:
            crew = Crew(
                agents=[evaluator_agent],
                tasks=[eval_task],
                process=Process.sequential,
                verbose=False,
            )
            crew.kickoff()
            evaluation = _parse_crew_json(eval_task.output.raw if eval_task.output else "", EvaluationOutput)
            return evaluation, FollowupDecisionOutput(
                should_followup=False,
                followup_question="",
                interviewer_note="Maximum follow-ups reached for this question.",
            )

        followup_prompt = (
            f"You are a senior interviewer conducting a realistic mock interview for {company} ({role}).\n"
            f"Company Style: {MockInterviewAgent.get_company_style(company)}\n"
            f"Round: {current_question.round_type} | Topic: {current_question.topic} | Difficulty: {current_question.difficulty}\n"
            f"Question Asked: {asked_question_text}\n"
            f"Candidate Answer: {cleaned_answer}\n"
            f"Follow-ups used: {followups_used} of max {max_followups} (Follow-up allowed: true)\n\n"
            "Review the Rubric Evaluator's JSON output in your task context. "
            "If the answer already scored >= 8.8 overall with thorough detail, set should_followup=false. "
            "Otherwise, if the answer missed key edge cases, complexity, or STAR metrics, set should_followup=true "
            f"and craft a crisp 1-2 sentence {company}-style follow-up question.\n\n"
            'Return ONLY valid JSON: {"should_followup": true/false, "followup_question": "...", "interviewer_note": "..."}'
        )

        followup_task = Task(
            description=followup_prompt,
            expected_output="Strict JSON matching FollowupDecisionOutput.",
            agent=interviewer_agent,
            context=[eval_task],
        )

        crew = Crew(
            agents=[evaluator_agent, interviewer_agent],
            tasks=[eval_task, followup_task],
            process=Process.sequential,
            verbose=False,
        )
        crew.kickoff()

        evaluation = _parse_crew_json(eval_task.output.raw if eval_task.output else "", EvaluationOutput)
        decision = _parse_crew_json(
            followup_task.output.raw if followup_task.output else "", FollowupDecisionOutput
        )
        if decision.should_followup and not decision.followup_question.strip():
            decision.should_followup = False

        logger.info(
            "CrewAI InterviewTurnCrew completed -> score %.2f/10, followup=%s",
            evaluation.overall_score,
            decision.should_followup,
        )
        return evaluation, decision

    # ------------------------------------------------------------------
    # Crew 3: PostSessionCoachingCrew (Archive-Grounded Career Coach)
    # ------------------------------------------------------------------
    def run_coaching_crew(self, request: CoachingInput) -> CoachingOutput:
        """Run a CrewAI crew with CompanyFeedbackPatternsTool to generate archive-grounded coaching."""
        strong_topics, weak_topics = FeedbackCoachingAgent._identify_topic_strengths(request.turns)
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
        patterns_text = "\n".join(f'- Pattern {i}: "{p}"' for i, p in enumerate(patterns[:8], start=1))
        low_effort_turns = sum(1 for t in request.turns if t.overall_score <= 1.5)

        coach_llm = CrewAILLMBridge(
            llm_client=self.llm,
            task_hint="coach",
            task_context={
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

        feedback_tool = CompanyFeedbackPatternsTool(vector_store=self.vector_store)

        coach_agent = Agent(
            role=f"Candid {request.company} Placement Coach",
            goal=(
                f"Deliver an uncompromising, archive-grounded coaching report for {request.student_name} "
                "with zero fabricated strengths and explicit citations of historical candidate feedback."
            ),
            backstory=(
                "You are a blunt, data-driven career coach who grounds every critique in 10 years "
                "of real institutional placement feedback."
            ),
            tools=[feedback_tool],
            llm=coach_llm,
            verbose=False,
            allow_delegation=False,
            max_iter=2,
        )

        coach_prompt = load_prompt("coach.txt").format(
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

        coach_task = Task(
            description=(
                f"{coach_prompt}\n\n"
                "(Historical archive patterns are already provided above; output ONLY strict JSON matching CoachingOutput.)"
            ),
            expected_output="Strict JSON object matching CoachingOutput.",
            agent=coach_agent,
        )

        crew = Crew(
            agents=[coach_agent],
            tasks=[coach_task],
            process=Process.sequential,
            verbose=False,
        )
        crew.kickoff()

        report = _parse_crew_json(coach_task.output.raw if coach_task.output else "", CoachingOutput)
        logger.info(
            "CrewAI PostSessionCoachingCrew completed for %s (%s): %d strengths, %d weaknesses.",
            request.student_name,
            request.company,
            len(report.strengths),
            len(report.weaknesses),
        )
        return report
