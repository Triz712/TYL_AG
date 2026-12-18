"""Tests for Performance Tracking Agent: persistence, deltas, trends, and PDF/MD exports."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from app.agents.profile import StudentProfileAgent, StudentProfileInput
from app.agents.tracker import PerformanceTrackingAgent, TrackingInput
from app.core.db import DatabaseManager, InterviewSession, SessionTurn


def _seed_completed_session(
    db,
    student_id: int,
    company: str,
    role: str,
    completed_at: datetime,
    turn_specs: list[tuple[str, float, float, float, float, float]],
) -> InterviewSession:
    session_row = InterviewSession(
        student_id=student_id,
        company=company,
        role=role,
        status="completed",
        total_questions=len(turn_specs),
        started_at=completed_at - timedelta(minutes=20),
        completed_at=completed_at,
    )
    db.add(session_row)
    db.flush()

    turns: list[SessionTurn] = []
    for idx, (topic, tech, ps, concept, comm, conf) in enumerate(turn_specs, start=1):
        overall = round(tech * 0.25 + ps * 0.25 + concept * 0.20 + comm * 0.15 + conf * 0.15, 2)
        turn = SessionTurn(
            session_id=session_row.id,
            turn_order=idx,
            question_index=idx - 1,
            is_followup=False,
            round_type="technical",
            topic=topic,
            difficulty="Medium",
            source_year=2024,
            question_text=f"Sample question on {topic}",
            student_answer=f"Sample answer on {topic}",
            evaluation_json=json.dumps({"justification": "Solid.", "model_answer_hint": "Add edge cases."}),
            technical_accuracy=tech,
            problem_solving=ps,
            conceptual_understanding=concept,
            communication=comm,
            confidence_clarity=conf,
            overall_score=overall,
        )
        db.add(turn)
        turns.append(turn)

    overall_avg, crit_avgs = PerformanceTrackingAgent.compute_session_aggregates(turns)
    session_row.overall_score = overall_avg
    session_row.criteria_averages_json = json.dumps(crit_avgs)
    db.commit()
    return session_row


def test_progress_tracking_deltas_trends_and_exports(tmp_path: Path) -> None:
    dbm = DatabaseManager(f"sqlite:///{(tmp_path / 'tracker.db').as_posix()}")
    dbm.create_tables()

    profile_agent = StudentProfileAgent()
    tracker = PerformanceTrackingAgent()

    with dbm.get_session() as db:
        student = profile_agent.upsert_profile(
            db,
            StudentProfileInput(
                name="Priya Nair",
                email="priya.nair@college.edu",
                branch="Computer Science",
                cgpa=8.7,
                skills=["Python", "SQL", "DSA"],
                interests=["Backend"],
                target_company="Amazon",
                target_role="Software Engineer",
            ),
        )

        now = datetime.now(timezone.utc)
        _seed_completed_session(
            db,
            student_id=student.student_id,
            company="Amazon",
            role="Software Engineer",
            completed_at=now - timedelta(days=3),
            turn_specs=[
                ("Dynamic Programming", 5.0, 5.0, 5.5, 6.0, 6.0),
                ("DBMS & SQL", 6.5, 6.0, 6.5, 7.0, 6.5),
            ],
        )
        _seed_completed_session(
            db,
            student_id=student.student_id,
            company="Amazon",
            role="Software Engineer",
            completed_at=now,
            turn_specs=[
                ("Dynamic Programming", 7.5, 7.5, 7.5, 8.0, 7.5),
                ("DBMS & SQL", 8.5, 8.0, 8.5, 8.5, 8.5),
            ],
        )

        report = tracker.build_progress_report(db, TrackingInput(student_id=student.student_id))

    assert report.total_sessions == 2
    assert report.improvement_trend == "Improving"
    assert report.score_delta_vs_previous is not None and report.score_delta_vs_previous > 1.5
    assert report.best_overall_score == report.latest_overall_score
    assert report.criteria_deltas_vs_previous["technical_accuracy"] > 0

    # Weakest topic should be ordered first
    assert len(report.topic_performance) == 2
    assert report.topic_performance[0].topic == "Dynamic Programming"
    assert report.topic_performance[0].average_score < report.topic_performance[1].average_score
    assert len(report.topic_heatmap_cells) == 4

    # Verify Markdown and PDF generation
    md = PerformanceTrackingAgent.render_markdown_report(report)
    assert "# Interview Progress Report" in md
    assert "Priya Nair" in md
    assert "Dynamic Programming" in md

    pdf_bytes = PerformanceTrackingAgent.render_pdf_report(report)
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 500
