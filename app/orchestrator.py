"""Lightweight multi-agent orchestrator wiring all 7 agents across the interview lifecycle."""

from __future__ import annotations

import json
import logging
from typing import Any

from sqlalchemy.orm import Session

from app.agents.coach import (
    CoachingInput,
    CoachingOutput,
    FeedbackCoachingAgent,
    TurnSummaryForCoaching,
)
from app.agents.evaluator import EvaluationInput, EvaluationOutput, ResponseEvaluationAgent
from app.agents.interviewer import (
    FollowupDecisionInput,
    InterviewOpeningInput,
    MockInterviewAgent,
)
from app.agents.planner import (
    InterviewPlanOutput,
    InterviewPlanningAgent,
    PlannedQuestion,
    PlanningInput,
)
from app.agents.profile import StudentProfileAgent, StudentProfileInput, StudentProfileOutput
from app.agents.retrieval import QuestionRetrievalAgent, RetrievalInput, RetrievalOutput
from app.agents.tracker import (
    PerformanceTrackingAgent,
    ProgressReportOutput,
    TrackingInput,
)
from app.core.config import get_settings, load_prompt
from app.core.db import CompanyAnalyticsRecord, InterviewSession, SessionTurn, utcnow
from app.core.llm import LLMClient, get_llm_client
from app.core.vectorstore import InterviewVectorStore, get_vector_store
from app.crew import is_crewai_available

logger = logging.getLogger(__name__)


class InterviewOrchestrator:
    """Coordinates all 7 agents via CrewAI sequential crews (default) or LangChain direct mode."""

    def __init__(
        self,
        llm_client: LLMClient | None = None,
        vector_store: InterviewVectorStore | None = None,
        engine: str | None = None,
    ) -> None:
        self.llm = llm_client or get_llm_client()
        self.vector_store = vector_store or get_vector_store()

        self.profile_agent = StudentProfileAgent()
        self.retrieval_agent = QuestionRetrievalAgent(vector_store=self.vector_store)
        self.planner_agent = InterviewPlanningAgent(llm_client=self.llm)
        self.interviewer_agent = MockInterviewAgent(llm_client=self.llm)
        self.evaluator_agent = ResponseEvaluationAgent(llm_client=self.llm)
        self.coach_agent = FeedbackCoachingAgent(llm_client=self.llm)
        self.tracker_agent = PerformanceTrackingAgent()

        requested_engine = (engine or get_settings().orchestration_engine or "crewai").strip().lower()
        self._crew_engine: Any = None
        if requested_engine == "crewai" and is_crewai_available():
            self._active_engine = "crewai"
        else:
            self._active_engine = "langchain"

    @property
    def crewai_available(self) -> bool:
        return is_crewai_available()

    @property
    def active_engine(self) -> str:
        return self._active_engine

    def set_engine(self, engine: str) -> None:
        normalized = engine.strip().lower()
        if normalized == "crewai":
            if not self.crewai_available:
                raise RuntimeError("CrewAI package is not installed in the active Python environment.")
            self._active_engine = "crewai"
        elif normalized == "langchain":
            self._active_engine = "langchain"
        else:
            raise RuntimeError(f"Unsupported orchestration engine: {engine}")
        logger.info("Switched active multi-agent orchestration engine to '%s'.", self._active_engine)

    def _get_crew_engine(self) -> Any:
        if self._crew_engine is None:
            from app.crew.crews import CrewAIInterviewEngine

            self._crew_engine = CrewAIInterviewEngine(
                llm_client=self.llm,
                vector_store=self.vector_store,
            )
        return self._crew_engine

    # ------------------------------------------------------------------
    # Stage 1: Student Registration & Profile
    # ------------------------------------------------------------------
    def upsert_profile(self, db: Session, profile_in: StudentProfileInput) -> StudentProfileOutput:
        return self.profile_agent.upsert_profile(db, profile_in)

    def get_profile(self, db: Session, student_id: int) -> StudentProfileOutput | None:
        return self.profile_agent.get_by_id(db, student_id)

    def get_profile_by_email(self, db: Session, email: str) -> StudentProfileOutput | None:
        return self.profile_agent.get_by_email(db, email)

    # ------------------------------------------------------------------
    # Company Insights (Precomputed at Ingestion)
    # ------------------------------------------------------------------
    def list_companies_and_roles(self, db: Session) -> dict[str, list[str]]:
        """Return available companies and their supported roles from SQLite analytics."""
        rows = (
            db.query(CompanyAnalyticsRecord)
            .filter(CompanyAnalyticsRecord.role == "")
            .order_by(CompanyAnalyticsRecord.company.asc())
            .all()
        )
        mapping: dict[str, list[str]] = {}
        for row in rows:
            data = json.loads(row.analytics_json or "{}")
            mapping[row.company] = data.get("roles_available", [])

        if not mapping:
            analytics_file = get_settings().resolved_analytics_path
            if analytics_file.exists():
                raw = json.loads(analytics_file.read_text(encoding="utf-8"))
                for comp, payload in raw.get("data", {}).items():
                    mapping[comp] = payload.get("overall", {}).get("roles_available", [])
        return mapping

    def get_company_insights(
        self,
        db: Session,
        company: str,
        role: str | None = None,
    ) -> dict[str, Any] | None:
        """Fetch precomputed analytics for a company (and optional specific role)."""
        role_key = "" if not role or role == "All Roles" else role
        record = (
            db.query(CompanyAnalyticsRecord)
            .filter(
                CompanyAnalyticsRecord.company == company,
                CompanyAnalyticsRecord.role == role_key,
            )
            .first()
        )
        if record is None and role_key:
            # Graceful fallback to company-wide analytics if exact role slice not found
            record = (
                db.query(CompanyAnalyticsRecord)
                .filter(
                    CompanyAnalyticsRecord.company == company,
                    CompanyAnalyticsRecord.role == "",
                )
                .first()
            )
        if record is not None:
            return json.loads(record.analytics_json or "{}")

        # Fallback to JSON file if DB table wasn't populated yet
        analytics_file = get_settings().resolved_analytics_path
        if analytics_file.exists():
            raw = json.loads(analytics_file.read_text(encoding="utf-8"))
            comp_data = raw.get("data", {}).get(company)
            if comp_data:
                if role_key and role_key in comp_data.get("by_role", {}):
                    return comp_data["by_role"][role_key]
                return comp_data.get("overall")
        return None

    # ------------------------------------------------------------------
    # Stages 2, 3 & 4 (Start): Retrieval -> Planning -> Opening Question
    # ------------------------------------------------------------------
    def start_session(
        self,
        db: Session,
        student_id: int,
        company: str | None = None,
        role: str | None = None,
        num_questions: int = 6,
        max_followups: int = 1,
    ) -> dict[str, Any]:
        """Run Retrieval -> Planning -> Opening Interviewer turn and persist session state."""
        profile = self.profile_agent.get_by_id(db, student_id)
        if profile is None:
            raise ValueError(f"Student profile #{student_id} not found.")

        target_company = (company or profile.target_company).strip()
        target_role = (role or profile.target_role).strip()

        # Stage 2: Question Retrieval Agent
        retrieval = self.retrieval_agent.retrieve(
            RetrievalInput(
                company=target_company,
                role=target_role,
                skills=profile.skills,
                interests=profile.interests,
                top_k=max(25, num_questions * 4),
            )
        )

        # Stages 3 & 4 (Opening): Run via CrewAI SessionPrepCrew or LangChain Direct
        if self._active_engine == "crewai":
            try:
                plan, opening = self._get_crew_engine().run_prep_crew(
                    profile=profile,
                    retrieval=retrieval,
                    num_questions=num_questions,
                )
                first_q = plan.questions[0]
            except Exception as exc:
                logger.warning("CrewAI SessionPrepCrew fallback to LangChain pipeline: %s", exc)
                plan = self.planner_agent.create_plan(
                    PlanningInput(profile=profile, retrieval=retrieval, num_questions=num_questions)
                )
                first_q = plan.questions[0]
                opening = self.interviewer_agent.generate_opening(
                    InterviewOpeningInput(
                        profile=profile,
                        company=target_company,
                        role=target_role,
                        first_question=first_q,
                    )
                )
        else:
            plan = self.planner_agent.create_plan(
                PlanningInput(
                    profile=profile,
                    retrieval=retrieval,
                    num_questions=num_questions,
                )
            )
            first_q = plan.questions[0]
            opening = self.interviewer_agent.generate_opening(
                InterviewOpeningInput(
                    profile=profile,
                    company=target_company,
                    role=target_role,
                    first_question=first_q,
                )
            )

        session_row = InterviewSession(
            student_id=student_id,
            company=target_company,
            role=target_role,
            status="in_progress",
            plan_json=plan.model_dump_json(),
            retrieval_context_json=json.dumps(
                {
                    "key_topics": retrieval.key_topics,
                    "frequent_patterns": retrieval.frequent_patterns,
                    "historical_feedback_patterns": retrieval.historical_feedback_patterns,
                }
            ),
            current_question_index=0,
            total_questions=plan.total_questions,
            max_followups=max(0, min(2, max_followups)),
            followups_used_on_current=0,
            active_question_text=opening.question_text,
            active_is_followup=False,
        )
        db.add(session_row)
        db.commit()
        db.refresh(session_row)

        logger.info(
            "Started session #%d for student #%d (%s / %s, %d questions).",
            session_row.id,
            student_id,
            target_company,
            target_role,
            plan.total_questions,
        )

        return {
            "session_id": session_row.id,
            "student_id": student_id,
            "company": target_company,
            "role": target_role,
            "status": session_row.status,
            "plan": plan.model_dump(),
            "key_topics": retrieval.key_topics,
            "frequent_patterns": retrieval.frequent_patterns,
            "interviewer_message": opening.interviewer_message,
            "current_question": first_q.model_dump(),
            "question_number": 1,
            "total_questions": plan.total_questions,
            "is_followup": False,
        }

    # ------------------------------------------------------------------
    # Stages 4 & 5: Submit Answer -> Evaluate -> Follow-up or Next Question
    # ------------------------------------------------------------------
    def submit_answer(self, db: Session, session_id: int, student_answer: str) -> dict[str, Any]:
        """Evaluate the candidate's answer and return a follow-up or the next planned question."""
        session_row = db.query(InterviewSession).filter(InterviewSession.id == session_id).first()
        if session_row is None:
            raise ValueError(f"Interview session #{session_id} not found.")
        if session_row.status != "in_progress":
            raise ValueError(f"Interview session #{session_id} is already completed.")

        plan = InterviewPlanOutput.model_validate_json(session_row.plan_json)
        if session_row.current_question_index >= len(plan.questions):
            return {
                "session_id": session_id,
                "evaluation": None,
                "is_followup": False,
                "interview_complete": True,
                "interviewer_message": (
                    "We've covered all planned questions for this session! "
                    "Click 'End Session & Generate Coaching Report' to view your detailed evaluation."
                ),
                "current_question": None,
                "question_number": len(plan.questions),
                "total_questions": len(plan.questions),
            }

        current_q: PlannedQuestion = plan.questions[session_row.current_question_index]
        asked_text = session_row.active_question_text or current_q.question

        # Stages 5 & 4 (Follow-up): Run via CrewAI InterviewTurnCrew or LangChain Direct
        if self._active_engine == "crewai":
            try:
                evaluation, decision = self._get_crew_engine().run_turn_crew(
                    company=session_row.company,
                    role=session_row.role,
                    current_question=current_q,
                    asked_question_text=asked_text,
                    student_answer=student_answer,
                    followups_used=session_row.followups_used_on_current,
                    max_followups=session_row.max_followups,
                )
            except Exception as exc:
                logger.warning("CrewAI InterviewTurnCrew fallback to LangChain pipeline: %s", exc)
                evaluation = self.evaluator_agent.evaluate(
                    EvaluationInput(
                        company=session_row.company,
                        role=session_row.role,
                        round_type=current_q.round_type,
                        topic=current_q.topic,
                        difficulty=current_q.difficulty,
                        question=asked_text,
                        student_answer=student_answer,
                    )
                )
                decision = self.interviewer_agent.decide_followup(
                    FollowupDecisionInput(
                        company=session_row.company,
                        role=session_row.role,
                        current_question=current_q,
                        asked_question_text=asked_text,
                        student_answer=student_answer,
                        evaluation=evaluation,
                        followups_used=session_row.followups_used_on_current,
                        max_followups=session_row.max_followups,
                    )
                )
        else:
            evaluation = self.evaluator_agent.evaluate(
                EvaluationInput(
                    company=session_row.company,
                    role=session_row.role,
                    round_type=current_q.round_type,
                    topic=current_q.topic,
                    difficulty=current_q.difficulty,
                    question=asked_text,
                    student_answer=student_answer,
                )
            )
            decision = self.interviewer_agent.decide_followup(
                FollowupDecisionInput(
                    company=session_row.company,
                    role=session_row.role,
                    current_question=current_q,
                    asked_question_text=asked_text,
                    student_answer=student_answer,
                    evaluation=evaluation,
                    followups_used=session_row.followups_used_on_current,
                    max_followups=session_row.max_followups,
                )
            )

        # Persist evaluated turn
        turn_order = len(session_row.turns) + 1
        turn_row = SessionTurn(
            session_id=session_id,
            turn_order=turn_order,
            question_index=current_q.index,
            is_followup=session_row.active_is_followup,
            round_type=current_q.round_type,
            topic=current_q.topic,
            difficulty=current_q.difficulty,
            source_year=current_q.source_year,
            question_text=asked_text,
            student_answer=student_answer.strip(),
            evaluation_json=evaluation.model_dump_json(),
            technical_accuracy=evaluation.technical_accuracy,
            problem_solving=evaluation.problem_solving,
            conceptual_understanding=evaluation.conceptual_understanding,
            communication=evaluation.communication,
            confidence_clarity=evaluation.confidence_clarity,
            overall_score=evaluation.overall_score,
        )
        db.add(turn_row)

        if decision.should_followup and decision.followup_question.strip():
            session_row.followups_used_on_current += 1
            session_row.active_question_text = decision.followup_question.strip()
            session_row.active_is_followup = True
            db.commit()

            return {
                "session_id": session_id,
                "evaluation": evaluation.model_dump(),
                "is_followup": True,
                "interview_complete": False,
                "interviewer_message": f"**Follow-up ({current_q.topic}):** {decision.followup_question.strip()}",
                "current_question": current_q.model_dump(),
                "question_number": session_row.current_question_index + 1,
                "total_questions": len(plan.questions),
            }

        # Advance to next main planned question
        session_row.current_question_index += 1
        session_row.followups_used_on_current = 0
        session_row.active_is_followup = False

        if session_row.current_question_index < len(plan.questions):
            next_q = plan.questions[session_row.current_question_index]
            session_row.active_question_text = next_q.question
            interviewer_msg = self.interviewer_agent.format_transition(
                company=session_row.company,
                next_question=next_q,
                question_number=session_row.current_question_index + 1,
                total_questions=len(plan.questions),
            )
            db.commit()
            return {
                "session_id": session_id,
                "evaluation": evaluation.model_dump(),
                "is_followup": False,
                "interview_complete": False,
                "interviewer_message": interviewer_msg,
                "current_question": next_q.model_dump(),
                "question_number": session_row.current_question_index + 1,
                "total_questions": len(plan.questions),
            }

        # All planned questions completed
        session_row.active_question_text = ""
        db.commit()
        return {
            "session_id": session_id,
            "evaluation": evaluation.model_dump(),
            "is_followup": False,
            "interview_complete": True,
            "interviewer_message": (
                f"That wraps up all {len(plan.questions)} questions in your {session_row.company} "
                f"{session_row.role} mock interview! Generating your personalized coaching report now..."
            ),
            "current_question": None,
            "question_number": len(plan.questions),
            "total_questions": len(plan.questions),
        }

    # ------------------------------------------------------------------
    # Stages 6 & 7: End Session -> Coaching Report -> Performance Tracking
    # ------------------------------------------------------------------
    def end_session(self, db: Session, session_id: int) -> dict[str, Any]:
        """Finalize session, run Feedback & Coaching Agent, and compute longitudinal progress."""
        session_row = db.query(InterviewSession).filter(InterviewSession.id == session_id).first()
        if session_row is None:
            raise ValueError(f"Interview session #{session_id} not found.")

        profile = self.profile_agent.get_by_id(db, session_row.student_id)
        if profile is None:
            raise ValueError(f"Student profile #{session_row.student_id} not found.")

        turns = (
            db.query(SessionTurn)
            .filter(SessionTurn.session_id == session_id)
            .order_by(SessionTurn.turn_order.asc())
            .all()
        )

        # Idempotent return if already completed with coaching report
        if session_row.status == "completed" and session_row.coaching_report_json not in ("", "{}"):
            progress = self.tracker_agent.build_progress_report(db, TrackingInput(student_id=profile.student_id))
            return self._build_session_report_payload(session_row, turns, progress)

        overall_score, criteria_averages = self.tracker_agent.compute_session_aggregates(turns)

        retrieval_ctx = json.loads(session_row.retrieval_context_json or "{}")
        archive_patterns: list[str] = retrieval_ctx.get("historical_feedback_patterns", [])
        if not archive_patterns:
            insights = self.get_company_insights(db, session_row.company, session_row.role)
            if insights:
                archive_patterns = [
                    item["theme"] for item in insights.get("common_feedback_themes", []) if item.get("theme")
                ]

        turn_summaries: list[TurnSummaryForCoaching] = []
        for t in turns:
            eval_data = json.loads(t.evaluation_json or "{}")
            turn_summaries.append(
                TurnSummaryForCoaching(
                    question_index=t.question_index,
                    is_followup=t.is_followup,
                    round_type=t.round_type,
                    topic=t.topic,
                    difficulty=t.difficulty,
                    question=t.question_text,
                    student_answer=t.student_answer,
                    overall_score=t.overall_score,
                    technical_accuracy=t.technical_accuracy,
                    problem_solving=t.problem_solving,
                    conceptual_understanding=t.conceptual_understanding,
                    communication=t.communication,
                    confidence_clarity=t.confidence_clarity,
                    justification=eval_data.get("justification", ""),
                )
            )

        # Stage 6: Feedback & Coaching Agent (via CrewAI PostSessionCoachingCrew or LangChain Direct)
        coaching_input = CoachingInput(
            student_name=profile.name,
            company=session_row.company,
            role=session_row.role,
            skills=profile.skills,
            overall_score=overall_score,
            criteria_averages=criteria_averages,
            turns=turn_summaries,
            archive_feedback_patterns=archive_patterns,
        )
        if self._active_engine == "crewai":
            try:
                coaching = self._get_crew_engine().run_coaching_crew(coaching_input)
            except Exception as exc:
                logger.warning("CrewAI PostSessionCoachingCrew fallback to LangChain pipeline: %s", exc)
                coaching = self.coach_agent.generate_coaching(coaching_input)
        else:
            coaching = self.coach_agent.generate_coaching(coaching_input)

        session_row.status = "completed"
        session_row.overall_score = overall_score
        session_row.criteria_averages_json = json.dumps(criteria_averages)
        session_row.coaching_report_json = coaching.model_dump_json()
        session_row.completed_at = utcnow()
        db.commit()
        db.refresh(session_row)

        # Stage 7: Performance Tracking Agent
        progress = self.tracker_agent.build_progress_report(db, TrackingInput(student_id=profile.student_id))
        logger.info(
            "Completed session #%d for student #%d -> overall %.2f/10.",
            session_id,
            profile.student_id,
            overall_score,
        )
        return self._build_session_report_payload(session_row, turns, progress)

    def get_session_report(self, db: Session, session_id: int) -> dict[str, Any]:
        """Return full details and coaching report for an existing session."""
        session_row = db.query(InterviewSession).filter(InterviewSession.id == session_id).first()
        if session_row is None:
            raise ValueError(f"Interview session #{session_id} not found.")
        turns = (
            db.query(SessionTurn)
            .filter(SessionTurn.session_id == session_id)
            .order_by(SessionTurn.turn_order.asc())
            .all()
        )
        progress = self.tracker_agent.build_progress_report(
            db, TrackingInput(student_id=session_row.student_id)
        )
        return self._build_session_report_payload(session_row, turns, progress)

    def get_student_progress(self, db: Session, student_id: int) -> ProgressReportOutput:
        """Compute longitudinal progress report via the Performance Tracking Agent."""
        return self.tracker_agent.build_progress_report(db, TrackingInput(student_id=student_id))

    # ------------------------------------------------------------------
    # Floating Placement Copilot Chatbot (ChromaDB RAG + Profile Context)
    # ------------------------------------------------------------------
    def ask_chatbot(
        self,
        db: Session,
        message: str,
        history: list[dict[str, str]] | None = None,
        student_id: int | None = None,
        company: str | None = None,
    ) -> dict[str, Any]:
        """Answer a student's question grounded in the ChromaDB archive and company analytics."""
        cleaned_msg = message.strip()
        profile = self.profile_agent.get_by_id(db, student_id) if student_id else None

        # Detect if user explicitly mentioned a known company in their message
        companies_map = self.list_companies_and_roles(db)
        mentioned_company: str | None = None
        lower_msg = cleaned_msg.lower()
        for cname in companies_map:
            if cname.lower() in lower_msg:
                mentioned_company = cname
                break

        effective_company = mentioned_company or company or (profile.target_company if profile else None)

        if profile:
            student_ctx = (
                f"Name: {profile.name} | Branch: {profile.branch} | CGPA: {profile.cgpa} | "
                f"Skills: {', '.join(profile.skills) or 'Core CS'} | "
                f"Target: {profile.target_company} ({profile.target_role})"
            )
        else:
            student_ctx = "Guest student (not signed in yet)."

        company_snapshot = "No specific company selected."
        top_topics: list[str] = []
        if effective_company:
            insights = self.get_company_insights(db, company=effective_company)
            if insights:
                top_topics = [t["topic"] for t in insights.get("top_topics", [])[:5]]
                rounds_str = ", ".join(
                    f"{k} ({v['percentage']}%)"
                    for k, v in insights.get("round_distribution", {}).items()
                )
                company_snapshot = (
                    f"Company: {effective_company} | Selection Rate: {insights.get('selection_rate', 0)}% | "
                    f"Rounds: {rounds_str} | Top Topics: {', '.join(top_topics)}"
                )

        # Query ChromaDB for top relevant historical questions & feedback
        hits = self.vector_store.query(
            query_text=f"{effective_company or ''} {cleaned_msg}".strip(),
            n_results=4,
            company=mentioned_company,
        )
        if not hits and mentioned_company:
            hits = self.vector_store.query(query_text=cleaned_msg, n_results=4)

        rag_lines: list[str] = []
        sources: list[dict[str, Any]] = []
        for h in hits[:4]:
            meta = h.get("metadata") or {}
            comp = str(meta.get("company") or "")
            yr = int(meta.get("year") or 2024)
            topic = str(meta.get("topic") or "General")
            rt = str(meta.get("round_type") or "technical")
            q_txt = str(meta.get("question") or "")
            fb_txt = str(meta.get("candidate_feedback") or "")
            rag_lines.append(
                f"- [{yr} {comp} | {rt} | {topic}] Q: {q_txt}\n  Feedback: {fb_txt}"
            )
            sources.append(
                {
                    "company": comp,
                    "year": yr,
                    "round_type": rt,
                    "topic": topic,
                    "question": q_txt,
                }
            )

        history_lines: list[str] = []
        for turn in (history or [])[-6:]:
            r_label = "Student" if turn.get("role") == "user" else "Copilot"
            history_lines.append(f"{r_label}: {turn.get('content', '')[:300]}")

        prompt = load_prompt("chatbot.txt").format(
            student_context=student_ctx,
            company_snapshot=company_snapshot,
            rag_context="\n".join(rag_lines) if rag_lines else "No direct archive matches needed.",
            chat_history="\n".join(history_lines) if history_lines else "Start of conversation.",
            user_message=cleaned_msg,
        )

        llm_res = self.llm.invoke_text(
            prompt=prompt,
            system_prompt="You are a concise, accurate, archive-grounded placement interview copilot.",
            task_hint="chatbot",
            context={
                "company": effective_company,
                "top_topics": top_topics,
                "user_message": cleaned_msg,
            },
        )
        return {
            "reply": llm_res.content.strip(),
            "company_context": effective_company,
            "sources": sources,
            "provider": llm_res.provider,
        }

    @staticmethod
    def _build_session_report_payload(
        session_row: InterviewSession,
        turns: list[SessionTurn],
        progress: ProgressReportOutput,
    ) -> dict[str, Any]:
        criteria_averages = json.loads(session_row.criteria_averages_json or "{}")
        coaching = json.loads(session_row.coaching_report_json or "{}")
        plan = json.loads(session_row.plan_json or "{}")

        serialized_turns = []
        for t in turns:
            eval_data = json.loads(t.evaluation_json or "{}")
            serialized_turns.append(
                {
                    "turn_order": t.turn_order,
                    "question_index": t.question_index,
                    "is_followup": t.is_followup,
                    "round_type": t.round_type,
                    "topic": t.topic,
                    "difficulty": t.difficulty,
                    "source_year": t.source_year,
                    "question_text": t.question_text,
                    "student_answer": t.student_answer,
                    "technical_accuracy": t.technical_accuracy,
                    "problem_solving": t.problem_solving,
                    "conceptual_understanding": t.conceptual_understanding,
                    "communication": t.communication,
                    "confidence_clarity": t.confidence_clarity,
                    "overall_score": t.overall_score,
                    "justification": eval_data.get("justification", ""),
                    "model_answer_hint": eval_data.get("model_answer_hint", ""),
                }
            )

        return {
            "session_id": session_row.id,
            "student_id": session_row.student_id,
            "company": session_row.company,
            "role": session_row.role,
            "status": session_row.status,
            "started_at": session_row.started_at,
            "completed_at": session_row.completed_at,
            "overall_score": session_row.overall_score or 0.0,
            "criteria_averages": criteria_averages,
            "questions_answered": len(serialized_turns),
            "total_planned_questions": session_row.total_questions,
            "plan": plan,
            "turns": serialized_turns,
            "coaching": coaching,
            "progress_snapshot": {
                "total_sessions": progress.total_sessions,
                "score_delta_vs_previous": progress.score_delta_vs_previous,
                "improvement_trend": progress.improvement_trend,
                "narrative_summary": progress.narrative_summary,
            },
        }


_default_orchestrator: InterviewOrchestrator | None = None


def get_orchestrator() -> InterviewOrchestrator:
    """Return the singleton InterviewOrchestrator."""
    global _default_orchestrator
    if _default_orchestrator is None:
        _default_orchestrator = InterviewOrchestrator()
    return _default_orchestrator
