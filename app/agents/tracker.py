"""Agent 7: Performance Tracking Agent — SQLite history, trends, deltas, and Markdown/PDF reports."""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from datetime import datetime
from typing import Any

from fpdf import FPDF
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.core.db import InterviewSession, SessionTurn, Student

logger = logging.getLogger(__name__)

CRITERIA_KEYS = [
    "technical_accuracy",
    "problem_solving",
    "conceptual_understanding",
    "communication",
    "confidence_clarity",
]


class TrackingInput(BaseModel):
    """Input schema for generating a student's progress report."""

    student_id: int


class SessionHistoryEntry(BaseModel):
    """Summary of one completed interview session for trend charts and tables."""

    session_id: int
    company: str
    role: str
    completed_at: datetime | None
    overall_score: float
    questions_answered: int
    criteria_averages: dict[str, float]


class TopicScoreEntry(BaseModel):
    """Aggregated performance metrics for one interview topic across sessions."""

    topic: str
    average_score: float
    attempts: int
    latest_score: float
    status: str  # "Needs Focus" | "Developing" | "Strong"


class TopicSessionCell(BaseModel):
    """Single cell for the topic-by-session weakness heatmap."""

    session_id: int
    session_label: str
    topic: str
    average_score: float


class ProgressReportOutput(BaseModel):
    """Full longitudinal progress analytics returned by the Performance Tracking Agent."""

    student_id: int
    student_name: str
    target_company: str
    target_role: str
    total_sessions: int
    latest_overall_score: float | None = None
    best_overall_score: float | None = None
    average_overall_score: float | None = None
    score_delta_vs_previous: float | None = None
    improvement_trend: str  # "Improving" | "Steady" | "Declining" | "Baseline" | "No Data"
    criteria_deltas_vs_previous: dict[str, float] = Field(default_factory=dict)
    criteria_overall_averages: dict[str, float] = Field(default_factory=dict)
    session_history: list[SessionHistoryEntry] = Field(default_factory=list)
    topic_performance: list[TopicScoreEntry] = Field(default_factory=list)
    topic_heatmap_cells: list[TopicSessionCell] = Field(default_factory=list)
    narrative_summary: str = ""


class PerformanceTrackingAgent:
    """Computes longitudinal interview metrics, deltas, trends, and exportable reports."""

    @staticmethod
    def compute_session_aggregates(turns: list[SessionTurn]) -> tuple[float, dict[str, float]]:
        """Compute session overall score and 5-criterion averages from persisted turns."""
        if not turns:
            return 0.0, {k: 0.0 for k in CRITERIA_KEYS}

        criteria_avgs: dict[str, float] = {}
        for key in CRITERIA_KEYS:
            vals = [float(getattr(t, key, 0.0)) for t in turns]
            criteria_avgs[key] = round(sum(vals) / len(vals), 2)

        overall = round(sum(float(t.overall_score) for t in turns) / len(turns), 2)
        return overall, criteria_avgs

    def build_progress_report(self, db: Session, request: TrackingInput) -> ProgressReportOutput:
        """Aggregate all completed sessions for a student and compute deltas and trends."""
        student = db.query(Student).filter(Student.id == request.student_id).first()
        if student is None:
            raise ValueError(f"Student with id={request.student_id} not found.")

        completed_sessions = (
            db.query(InterviewSession)
            .filter(
                InterviewSession.student_id == request.student_id,
                InterviewSession.status == "completed",
            )
            .order_by(InterviewSession.completed_at.asc(), InterviewSession.id.asc())
            .all()
        )

        if not completed_sessions:
            return ProgressReportOutput(
                student_id=student.id,
                student_name=student.name,
                target_company=student.target_company,
                target_role=student.target_role,
                total_sessions=0,
                improvement_trend="No Data",
                narrative_summary="Complete your first mock interview session to unlock performance trends and heatmaps.",
            )

        history: list[SessionHistoryEntry] = []
        criteria_series: dict[str, list[float]] = defaultdict(list)
        topic_scores: dict[str, list[float]] = defaultdict(list)
        heatmap_cells: list[TopicSessionCell] = []

        for idx, sess in enumerate(completed_sessions, start=1):
            turns = sess.turns
            if sess.criteria_averages_json and sess.criteria_averages_json != "{}":
                crit_avgs = json.loads(sess.criteria_averages_json)
            else:
                _, crit_avgs = self.compute_session_aggregates(turns)

            overall = (
                float(sess.overall_score)
                if sess.overall_score is not None
                else self.compute_session_aggregates(turns)[0]
            )

            history.append(
                SessionHistoryEntry(
                    session_id=sess.id,
                    company=sess.company,
                    role=sess.role,
                    completed_at=sess.completed_at or sess.started_at,
                    overall_score=round(overall, 2),
                    questions_answered=len(turns),
                    criteria_averages={k: round(float(crit_avgs.get(k, 0.0)), 2) for k in CRITERIA_KEYS},
                )
            )
            for key in CRITERIA_KEYS:
                criteria_series[key].append(float(crit_avgs.get(key, 0.0)))

            # Per-session topic averages for heatmap
            sess_topics: dict[str, list[float]] = defaultdict(list)
            for turn in turns:
                sess_topics[turn.topic].append(float(turn.overall_score))
                topic_scores[turn.topic].append(float(turn.overall_score))

            session_label = f"S{idx}: {sess.company} (#{sess.id})"
            for topic, vals in sess_topics.items():
                heatmap_cells.append(
                    TopicSessionCell(
                        session_id=sess.id,
                        session_label=session_label,
                        topic=topic,
                        average_score=round(sum(vals) / len(vals), 2),
                    )
                )

        overall_scores = [h.overall_score for h in history]
        latest = overall_scores[-1]
        best = max(overall_scores)
        avg_all = round(sum(overall_scores) / len(overall_scores), 2)

        score_delta: float | None = None
        criteria_deltas: dict[str, float] = {}
        if len(history) >= 2:
            prev = history[-2]
            curr = history[-1]
            score_delta = round(curr.overall_score - prev.overall_score, 2)
            for key in CRITERIA_KEYS:
                criteria_deltas[key] = round(
                    curr.criteria_averages.get(key, 0.0) - prev.criteria_averages.get(key, 0.0), 2
                )

            # Determine trend across up to last 3 sessions
            first_ref = overall_scores[max(0, len(overall_scores) - 3)]
            net_change = latest - first_ref
            if net_change >= 0.35:
                trend = "Improving"
            elif net_change <= -0.35:
                trend = "Declining"
            else:
                trend = "Steady"
        else:
            trend = "Baseline"

        criteria_overall_avgs = {
            key: round(sum(vals) / len(vals), 2) for key, vals in criteria_series.items()
        }

        topic_perf: list[TopicScoreEntry] = []
        for topic, vals in topic_scores.items():
            t_avg = round(sum(vals) / len(vals), 2)
            status = "Strong" if t_avg >= 7.5 else ("Developing" if t_avg >= 5.5 else "Needs Focus")
            topic_perf.append(
                TopicScoreEntry(
                    topic=topic,
                    average_score=t_avg,
                    attempts=len(vals),
                    latest_score=round(vals[-1], 2),
                    status=status,
                )
            )
        topic_perf.sort(key=lambda t: t.average_score)

        weakest = topic_perf[0].topic if topic_perf else "N/A"
        strongest = topic_perf[-1].topic if topic_perf else "N/A"
        delta_text = (
            f" ({score_delta:+.2f} vs previous session)" if score_delta is not None else " (baseline session)"
        )
        narrative = (
            f"{student.name} has completed {len(history)} mock interview session(s) with an average score "
            f"of {avg_all:.2f}/10 and a latest score of {latest:.2f}/10{delta_text}. "
            f"Overall trend: {trend}. Strongest topic: {strongest}; top priority to strengthen: {weakest}."
        )

        logger.info("Built progress report for student #%d (%d sessions, trend=%s).", student.id, len(history), trend)

        return ProgressReportOutput(
            student_id=student.id,
            student_name=student.name,
            target_company=student.target_company,
            target_role=student.target_role,
            total_sessions=len(history),
            latest_overall_score=latest,
            best_overall_score=best,
            average_overall_score=avg_all,
            score_delta_vs_previous=score_delta,
            improvement_trend=trend,
            criteria_deltas_vs_previous=criteria_deltas,
            criteria_overall_averages=criteria_overall_avgs,
            session_history=history,
            topic_performance=topic_perf,
            topic_heatmap_cells=heatmap_cells,
            narrative_summary=narrative,
        )

    @staticmethod
    def render_markdown_report(report: ProgressReportOutput) -> str:
        """Render a clean downloadable Markdown progress report."""
        lines = [
            f"# Interview Progress Report — {report.student_name}",
            "",
            f"- **Target Company:** {report.target_company}",
            f"- **Target Role:** {report.target_role}",
            f"- **Completed Sessions:** {report.total_sessions}",
            f"- **Latest Score:** {report.latest_overall_score if report.latest_overall_score is not None else 'N/A'}/10",
            f"- **Average Score:** {report.average_overall_score if report.average_overall_score is not None else 'N/A'}/10",
            f"- **Best Score:** {report.best_overall_score if report.best_overall_score is not None else 'N/A'}/10",
            f"- **Improvement Trend:** {report.improvement_trend}",
            "",
            "## Summary",
            report.narrative_summary,
            "",
            "## Criterion Averages (Across Sessions)",
            "| Criterion | Average (/10) | Delta vs Previous |",
            "| --- | ---: | ---: |",
        ]
        for key in CRITERIA_KEYS:
            label = key.replace("_", " ").title()
            avg = report.criteria_overall_averages.get(key, 0.0)
            delta = report.criteria_deltas_vs_previous.get(key)
            delta_str = f"{delta:+.2f}" if delta is not None else "—"
            lines.append(f"| {label} | {avg:.2f} | {delta_str} |")

        lines.extend(
            [
                "",
                "## Topic Performance (Weakest First)",
                "| Topic | Avg Score (/10) | Latest (/10) | Attempts | Status |",
                "| --- | ---: | ---: | ---: | --- |",
            ]
        )
        for item in report.topic_performance:
            lines.append(
                f"| {item.topic} | {item.average_score:.2f} | {item.latest_score:.2f} | "
                f"{item.attempts} | {item.status} |"
            )

        lines.extend(
            [
                "",
                "## Session History",
                "| Session ID | Company | Role | Score (/10) | Answers | Completed At |",
                "| ---: | --- | --- | ---: | ---: | --- |",
            ]
        )
        for sess in report.session_history:
            ts = sess.completed_at.strftime("%Y-%m-%d %H:%M UTC") if sess.completed_at else "N/A"
            lines.append(
                f"| #{sess.session_id} | {sess.company} | {sess.role} | "
                f"{sess.overall_score:.2f} | {sess.questions_answered} | {ts} |"
            )

        return "\n".join(lines) + "\n"

    @staticmethod
    def _ascii_safe(text: str) -> str:
        return (
            text.replace("\u2014", "-")
            .replace("\u2013", "-")
            .replace("\u2018", "'")
            .replace("\u2019", "'")
            .replace("\u201c", '"')
            .replace("\u201d", '"')
            .encode("latin-1", "replace")
            .decode("latin-1")
        )

    @classmethod
    def render_pdf_report(cls, report: ProgressReportOutput) -> bytes:
        """Render a clean downloadable PDF progress report via fpdf2."""
        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()

        pdf.set_font("Helvetica", "B", 16)
        pdf.cell(
            0,
            10,
            cls._ascii_safe(f"Interview Progress Report - {report.student_name}"),
            new_x="LMARGIN",
            new_y="NEXT",
        )

        pdf.set_font("Helvetica", "", 11)
        pdf.cell(
            0,
            7,
            cls._ascii_safe(
                f"Target: {report.target_company} ({report.target_role}) | "
                f"Sessions: {report.total_sessions} | Trend: {report.improvement_trend}"
            ),
            new_x="LMARGIN",
            new_y="NEXT",
        )
        if report.latest_overall_score is not None:
            pdf.cell(
                0,
                7,
                cls._ascii_safe(
                    f"Latest: {report.latest_overall_score:.2f}/10 | "
                    f"Average: {report.average_overall_score:.2f}/10 | "
                    f"Best: {report.best_overall_score:.2f}/10"
                ),
                new_x="LMARGIN",
                new_y="NEXT",
            )

        pdf.ln(3)
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, "Summary", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 10)
        pdf.multi_cell(0, 6, cls._ascii_safe(report.narrative_summary))

        pdf.ln(3)
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, "Criterion Averages", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 10)
        for key in CRITERIA_KEYS:
            label = key.replace("_", " ").title()
            avg = report.criteria_overall_averages.get(key, 0.0)
            delta = report.criteria_deltas_vs_previous.get(key)
            delta_str = f" ({delta:+.2f} vs prev)" if delta is not None else ""
            pdf.cell(
                0,
                6,
                cls._ascii_safe(f"- {label}: {avg:.2f}/10{delta_str}"),
                new_x="LMARGIN",
                new_y="NEXT",
            )

        pdf.ln(3)
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, "Topic Performance (Weakest First)", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 10)
        for item in report.topic_performance[:12]:
            pdf.cell(
                0,
                6,
                cls._ascii_safe(
                    f"- {item.topic}: avg {item.average_score:.2f}/10 "
                    f"(latest {item.latest_score:.2f}, {item.attempts} attempts) [{item.status}]"
                ),
                new_x="LMARGIN",
                new_y="NEXT",
            )

        pdf.ln(3)
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, "Session History", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 10)
        for sess in report.session_history:
            ts = sess.completed_at.strftime("%Y-%m-%d %H:%M UTC") if sess.completed_at else "N/A"
            pdf.cell(
                0,
                6,
                cls._ascii_safe(
                    f"- Session #{sess.session_id}: {sess.company} ({sess.role}) - "
                    f"{sess.overall_score:.2f}/10 ({sess.questions_answered} answers) on {ts}"
                ),
                new_x="LMARGIN",
                new_y="NEXT",
            )

        raw_pdf = pdf.output()
        return bytes(raw_pdf) if isinstance(raw_pdf, (bytes, bytearray)) else raw_pdf.encode("latin-1")
