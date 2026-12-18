"""Agent 4: Mock Interview Agent — conducts company-style interactive Q&A with adaptive follow-ups."""

from __future__ import annotations

import logging

from pydantic import BaseModel, Field

from app.agents.evaluator import EvaluationOutput
from app.agents.planner import PlannedQuestion
from app.agents.profile import StudentProfileOutput
from app.core.config import load_prompt
from app.core.llm import LLMClient, get_llm_client

logger = logging.getLogger(__name__)

COMPANY_INTERVIEWER_STYLES: dict[str, str] = {
    "Amazon": (
        "Direct, analytical, and Bar-Raiser oriented. Probes deeply on time/space complexity, "
        "edge cases, and Amazon Leadership Principles using STAR follow-ups ('What did YOU specifically own?')."
    ),
    "Microsoft": (
        "Collaborative, structured, and engineering-focused. Values clean modular reasoning, "
        "debugging clarity, OS/design trade-offs, and iterative refinement."
    ),
    "Zoho": (
        "Hands-on, logic-heavy, and pragmatic. Probes from-scratch algorithmic implementation, "
        "manual dry runs, boundary conditions, and clean OOP structure without relying on built-in shortcuts."
    ),
    "TCS": (
        "Warm, structured, and fundamentals-driven. Focuses on core CS basics (DBMS, OOP, aptitude), "
        "clear walkthroughs of academic projects, and professional HR readiness."
    ),
    "Infosys": (
        "Encouraging yet methodical. Evaluates pseudocode clarity, DBMS/SQL fundamentals, "
        "adaptability, and structured spoken communication."
    ),
    "Wipro": (
        "Approachable and communication-conscious. Checks core programming logic, CS fundamentals, "
        "and crisp, confident project explanations."
    ),
    "Accenture": (
        "Consultative and client-focused. Emphasizes structured business communication, Agile/cloud awareness, "
        "and practical situational problem solving."
    ),
    "Cognizant": (
        "Balanced and practical. Focuses on SQL/DBMS accuracy, core Java/Python fundamentals, "
        "exception handling, and clear resume project discussions."
    ),
    "Flipkart": (
        "Fast-paced and architecture-minded. Emphasizes extensible low-level design, machine-coding clarity, "
        "high-traffic scale trade-offs, and ownership."
    ),
}

DEFAULT_STYLE = (
    "Professional, fair, and structured technical interviewer focused on clear fundamentals, "
    "trade-off analysis, and concise communication."
)


class InterviewOpeningInput(BaseModel):
    """Input schema for generating the opening message and first question."""

    profile: StudentProfileOutput
    company: str
    role: str
    first_question: PlannedQuestion


class InterviewOpeningOutput(BaseModel):
    """Output schema for the interviewer's opening turn."""

    interviewer_message: str
    question_text: str


class FollowupDecisionInput(BaseModel):
    """Input schema for deciding whether to ask a follow-up or advance."""

    company: str
    role: str
    current_question: PlannedQuestion
    asked_question_text: str
    student_answer: str
    evaluation: EvaluationOutput
    followups_used: int = Field(ge=0)
    max_followups: int = Field(ge=0, le=2)


class FollowupDecisionOutput(BaseModel):
    """Structured output for adaptive follow-up generation."""

    should_followup: bool
    followup_question: str = ""
    interviewer_note: str = ""


class MockInterviewAgent:
    """Conducts a realistic company-specific interview one question at a time."""

    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self.llm = llm_client or get_llm_client()

    @staticmethod
    def get_company_style(company: str) -> str:
        return COMPANY_INTERVIEWER_STYLES.get(company, DEFAULT_STYLE)

    def generate_opening(self, request: InterviewOpeningInput) -> InterviewOpeningOutput:
        """Welcome the student in the target company's style and pose question #1."""
        template = load_prompt("interviewer_opening.txt")
        prompt = template.format(
            company=request.company,
            role=request.role,
            company_style=self.get_company_style(request.company),
            student_name=request.profile.name,
            branch=request.profile.branch,
            skills=", ".join(request.profile.skills) or "Computer Science fundamentals",
            round_type=request.first_question.round_type,
            topic=request.first_question.topic,
            difficulty=request.first_question.difficulty,
            question=request.first_question.question,
        )
        result = self.llm.invoke_text(
            prompt=prompt,
            system_prompt=f"You are an experienced {request.company} technical interviewer.",
            task_hint="interviewer_opening",
            context={
                "company": request.company,
                "role": request.role,
                "student_name": request.profile.name,
                "round_type": request.first_question.round_type,
                "question": request.first_question.question,
            },
        )
        return InterviewOpeningOutput(
            interviewer_message=result.content.strip(),
            question_text=request.first_question.question,
        )

    def decide_followup(self, request: FollowupDecisionInput) -> FollowupDecisionOutput:
        """Decide whether to ask an adaptive follow-up (max 1-2 per main question)."""
        allow_followup = request.followups_used < request.max_followups
        if not allow_followup:
            return FollowupDecisionOutput(
                should_followup=False,
                followup_question="",
                interviewer_note="Maximum follow-ups reached for this question.",
            )

        # If the candidate already gave a near-perfect thorough answer, move forward cleanly
        if request.evaluation.overall_score >= 8.8 and len(request.student_answer.split()) >= 45:
            return FollowupDecisionOutput(
                should_followup=False,
                followup_question="",
                interviewer_note="Comprehensive high-scoring answer; advancing to next question.",
            )

        template = load_prompt("interviewer_followup.txt")
        prompt = template.format(
            company=request.company,
            role=request.role,
            company_style=self.get_company_style(request.company),
            round_type=request.current_question.round_type,
            topic=request.current_question.topic,
            difficulty=request.current_question.difficulty,
            question=request.asked_question_text,
            student_answer=request.student_answer,
            followups_used=request.followups_used,
            max_followups=request.max_followups,
            allow_followup=str(allow_followup).lower(),
            overall_score=request.evaluation.overall_score,
            technical_accuracy=request.evaluation.technical_accuracy,
            problem_solving=request.evaluation.problem_solving,
        )

        decision = self.llm.invoke_json(
            prompt=prompt,
            response_model=FollowupDecisionOutput,
            system_prompt=f"You are a {request.company} interviewer returning strict JSON.",
            task_hint="interviewer_followup",
            context={
                "company": request.company,
                "topic": request.current_question.topic,
                "student_answer": request.student_answer,
                "allow_followup": allow_followup,
            },
        )

        if decision.should_followup and not decision.followup_question.strip():
            decision.should_followup = False
        return decision

    def format_transition(
        self,
        company: str,
        next_question: PlannedQuestion,
        question_number: int,
        total_questions: int,
    ) -> str:
        """Format a crisp interviewer transition to the next planned question."""
        return (
            f"Thank you for your answer. Let's move to Question {question_number} of {total_questions} "
            f"(**{next_question.round_type.capitalize()}** — *{next_question.topic}*, {next_question.difficulty}):\n\n"
            f"{next_question.question}"
        )
