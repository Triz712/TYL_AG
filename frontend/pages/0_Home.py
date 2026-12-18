"""Page 0: Placement Readiness Launchpad & Interactive Multi-Agent Onboarding."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

FRONTEND_DIR = Path(__file__).resolve().parents[1]
if str(FRONTEND_DIR) not in sys.path:
    sys.path.insert(0, str(FRONTEND_DIR))

from api_client import (
    APIClientError,
    get_company_questions,
    get_profile_by_email,
    get_student_progress,
    list_companies,
    upsert_profile,
)
from ui_theme import open_edit_profile_dialog, open_practice_drill_dialog, render_hero

profile = st.session_state.get("student_profile")
nav_pages = st.session_state.get("_nav_pages", {})

AGENT_SPECS = {
    "1. Profile Agent": (
        "Validates & persists student academic profile, CGPA, skills, and target company/role in SQLite.",
        "StudentProfileInput -> StudentProfileOutput",
    ),
    "2. Retrieval Agent": (
        "Semantic + metadata search over 500 ChromaDB archive records (`all-MiniLM-L6-v2`) with 2015–2025 recency weighting.",
        "RetrievalInput -> RetrievalOutput",
    ),
    "3. Planning Agent": (
        "Allocates rounds matching the target company's real interview distribution, ordered Easy -> Medium -> Hard.",
        "PlanningInput -> InterviewPlanOutput",
    ),
    "4. Mock Interviewer": (
        "Adopts the authentic persona of the selected company (e.g., Amazon Bar-Raiser, Zoho logic probe) with max 1–2 adaptive follow-ups.",
        "FollowupDecisionInput -> FollowupDecisionOutput",
    ),
    "5. Response Evaluator": (
        "Grades every turn 0–10 across 5 strict rubric criteria with candid critique, JSON repair, and model-answer blueprint.",
        "EvaluationInput -> EvaluationOutput",
    ),
    "6. Coaching Agent": (
        "Synthesizes post-session strengths, blunt weaknesses, and resources explicitly citing historical archive feedback patterns.",
        "CoachingInput -> CoachingOutput",
    ),
    "7. Progress Tracker": (
        "Tracks longitudinal criterion & topic trends across sessions in SQLite and renders Markdown & PDF reports.",
        "TrackingInput -> ProgressReportOutput",
    ),
}

MERMAID_PIPELINE = """
flowchart LR
    P["1. Profile Agent (SQLite)"] --> C1
    subgraph C1["CrewAI Crew 1: SessionPrepCrew"]
        R["2. Retrieval Agent (@tool ChromaDB)"] --> PL["3. Planning Agent (Easy -> Hard)"]
        PL --> MI1["4. Lead Interviewer (Opening)"]
    end
    C1 --> C2
    subgraph C2["CrewAI Crew 2: InterviewTurnCrew"]
        EV["5. Rubric Evaluator (5-Axis)"] -->|"Task Context"| MI2["4. Follow-up Interviewer"]
    end
    C2 --> C3
    subgraph C3["CrewAI Crew 3: PostSessionCoachingCrew"]
        CO["6. Coaching Agent (@tool Archive Patterns)"] --> TR["7. Progress Tracker (SQLite + PDF)"]
    end
"""

COMMON_SKILLS = [
    "Python",
    "Java",
    "C++",
    "DSA",
    "SQL",
    "DBMS",
    "System Design",
    "Operating Systems",
    "Computer Networks",
    "OOP",
    "React",
    "FastAPI",
    "Cloud & Docker",
    "Statistics",
]

COMMON_INTERESTS = [
    "Backend Systems",
    "Distributed Systems",
    "Full Stack Web",
    "Data Analytics",
    "Cloud & DevOps",
    "Machine Learning",
    "Low-Level Design",
]

render_hero(
    title="Company-Smart Mock Interview Coach",
    eyebrow="Multi-Agent Placement Preparation Platform",
    subtitle=(
        "Practice realistic, company-calibrated interviews powered by <b>7 specialized AI agents</b> "
        "and grounded in a <b>10-year institutional archive</b> of real corporate interview patterns and candidate feedback."
    ),
)

with st.container(horizontal=True, gap="small"):
    st.badge("CrewAI + LangChain Dual Engine", icon=":material/groups:", color="primary")
    st.badge("7 Pydantic AI Agents", icon=":material/hub:", color="blue")
    st.badge("10-Year Archive RAG (ChromaDB)", icon=":material/database:", color="violet")
    st.badge("Strict 5-Axis Rubric", icon=":material/gavel:", color="orange")

st.write("")

# ==============================================================================
# AUTHENTICATED VIEW: Personalized Placement Readiness Launchpad
# ==============================================================================
if profile:
    try:
        progress = get_student_progress(profile["student_id"])
    except APIClientError:
        progress = {"total_sessions": 0, "session_history": [], "topic_performance": []}

    history = progress.get("session_history", [])
    score_series = [float(h["overall_score"]) for h in history] if history else [0.0]
    total_sessions = int(progress.get("total_sessions", 0))
    latest_score = progress.get("latest_overall_score")
    best_score = progress.get("best_overall_score")
    delta = progress.get("score_delta_vs_previous")
    trend = progress.get("improvement_trend", "Baseline")

    # Sparkline Metric Cards
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Target Track",
        profile["target_company"],
        profile["target_role"],
        delta_color="off",
        icon=":material/flag:",
        border=True,
    )
    m2.metric(
        "Completed Sessions",
        str(total_sessions),
        f"Trend: {trend}",
        delta_color="off",
        icon=":material/history:",
        border=True,
        chart_data=score_series if len(score_series) >= 2 else None,
        chart_type="bar",
    )
    m3.metric(
        "Latest Rubric Score",
        f"{latest_score:.2f} / 10" if latest_score is not None else "— / 10",
        f"{delta:+.2f} vs prev" if delta is not None else ("Ready to baseline" if total_sessions == 0 else "First session"),
        icon=":material/speed:",
        border=True,
        chart_data=score_series if len(score_series) >= 2 else None,
        chart_type="area",
    )
    m4.metric(
        "Personal Best",
        f"{best_score:.2f} / 10" if best_score is not None else "— / 10",
        "Target bar: 7.50 / 10",
        delta_color="off",
        icon=":material/emoji_events:",
        border=True,
    )

    st.write("")

    # Quick Action Studio Cards
    ac1, ac2 = st.columns([1.35, 1.0])
    with ac1:
        with st.container(border=True):
            st.subheader(f":material/mic: Ready for {profile['target_company']}?")
            st.caption(
                f"Launch a full adaptive mock interview tailored to **{profile['target_company']}**'s "
                f"**{profile['target_role']}** round mix and your skills ({', '.join(profile.get('skills', [])[:4]) or 'Core CS'})."
            )
            b_col1, b_col2, b_col3 = st.columns(3)
            with b_col1:
                if st.button(
                    f"Start {profile['target_company']} Interview",
                    type="primary",
                    icon=":material/play_arrow:",
                    width="stretch",
                ):
                    if "interview" in nav_pages:
                        st.switch_page(nav_pages["interview"])
            with b_col2:
                if st.button(
                    "Company Insights",
                    icon=":material/analytics:",
                    width="stretch",
                ):
                    if "insights" in nav_pages:
                        st.switch_page(nav_pages["insights"])
            with b_col3:
                if st.button(
                    "Edit My Skills",
                    icon=":material/tune:",
                    width="stretch",
                ):
                    open_edit_profile_dialog()

    with ac2:
        with st.container(border=True):
            topic_perf = progress.get("topic_performance", [])
            if topic_perf:
                weakest = topic_perf[0]
                st.subheader(":material/ads_click: Priority Focus Drill")
                st.caption(
                    f"Lowest-scoring topic across sessions: **{weakest['topic']}** "
                    f"(avg **{weakest['average_score']:.2f}/10** · `{weakest['status']}`)."
                )
                if st.button(
                    f"Quick AI Drill: {weakest['topic']}",
                    icon=":material/bolt:",
                    width="stretch",
                ):
                    try:
                        qs = get_company_questions(profile["target_company"], "All Roles")
                        match = next((q for q in qs if q["topic"] == weakest["topic"]), qs[0] if qs else None)
                        if match:
                            open_practice_drill_dialog(match)
                    except APIClientError as exc:
                        st.error(str(exc))
            else:
                st.subheader(":material/bolt: Instant 1-Question Warmup")
                st.caption(
                    f"Short on time? Sample a real archived **{profile['target_company']}** question and get instant AI rubric grading."
                )
                if st.button(
                    f"Try 1 {profile['target_company']} Question Now",
                    icon=":material/psychology:",
                    width="stretch",
                ):
                    try:
                        qs = get_company_questions(profile["target_company"], profile["target_role"])
                        if not qs:
                            qs = get_company_questions(profile["target_company"], "All Roles")
                        if qs:
                            open_practice_drill_dialog(qs[0])
                    except APIClientError as exc:
                        st.error(str(exc))

# ==============================================================================
# UNAUTHENTICATED VIEW: Segmented Onboarding + 1-Click Demo + Pill Selectors
# ==============================================================================
else:
    try:
        companies_map = list_companies()
    except APIClientError as exc:
        st.error(str(exc))
        companies_map = {}

    default_companies = sorted(companies_map.keys()) or [
        "Amazon",
        "Microsoft",
        "Zoho",
        "TCS",
        "Infosys",
        "Wipro",
        "Accenture",
        "Cognizant",
        "Flipkart",
    ]

    auth_mode = st.segmented_control(
        "Onboarding Mode",
        options=["Create Placement Profile", "Returning Student Sign In"],
        default="Create Placement Profile",
        label_visibility="collapsed",
    )

    if auth_mode == "Returning Student Sign In":
        left_c, right_c = st.columns([1.3, 1.0])
        with left_c:
            with st.container(border=True):
                st.subheader(":material/login: Sign In with Registered Email")
                with st.form("login_form"):
                    login_email = st.text_input("College / Personal Email", placeholder="student@college.edu")
                    submitted_login = st.form_submit_button(
                        "Unlock Interview Studio",
                        type="primary",
                        icon=":material/lock_open:",
                        width="stretch",
                    )
                    if submitted_login:
                        if not login_email.strip():
                            st.warning("Please enter your registered email address.")
                        else:
                            with st.spinner("Fetching student profile..."):
                                try:
                                    found = get_profile_by_email(login_email.strip())
                                    st.session_state["student_profile"] = found
                                    st.toast(f"Welcome back, {found['name']}!", icon=":material/waving_hand:")
                                    st.rerun()
                                except APIClientError as exc:
                                    st.error(str(exc))

        with right_c:
            with st.container(border=True):
                st.subheader(":material/bolt: Instant Demo Access")
                st.caption(
                    "Evaluating the platform? Jump straight in with the pre-configured demo student profile "
                    "(includes completed session history, radar report, and trends)."
                )
                if st.button(
                    "One-Click Demo Sign In (Rohan Verma)",
                    icon=":material/rocket_launch:",
                    width="stretch",
                ):
                    try:
                        demo = get_profile_by_email("rohan.verma.e2e@college.edu")
                        st.session_state["student_profile"] = demo
                        st.rerun()
                    except APIClientError:
                        saved = upsert_profile(
                            {
                                "name": "Rohan Verma",
                                "email": "rohan.verma.e2e@college.edu",
                                "branch": "Computer Science & Engineering",
                                "cgpa": 8.6,
                                "skills": ["Python", "DSA", "SQL", "System Design"],
                                "interests": ["Backend Systems", "Distributed Systems"],
                                "target_company": "Amazon",
                                "target_role": "Software Engineer",
                            }
                        )
                        st.session_state["student_profile"] = saved
                        st.rerun()
    else:
        with st.container(border=True):
            st.subheader(":material/person_add: Build Your Placement Profile")
            col1, col2 = st.columns(2)
            with col1:
                name = st.text_input("Full Name *", placeholder="Aarav Mehta")
                email = st.text_input("Email Address *", placeholder="aarav.mehta@college.edu")
                branch = st.selectbox(
                    "Branch / Department *",
                    options=[
                        "Computer Science & Engineering",
                        "Information Technology",
                        "Data Science & AI",
                        "Electronics & Communication",
                        "Electrical Engineering",
                        "Mechanical Engineering",
                        "Other",
                    ],
                )
                cgpa = st.slider("Current CGPA *", min_value=5.0, max_value=10.0, value=8.4, step=0.1)

            with col2:
                target_company = st.selectbox("Target Company *", options=default_companies, index=0)
                roles_for_comp = companies_map.get(target_company) or [
                    "Software Engineer",
                    "Backend Developer",
                    "Full Stack Developer",
                    "Data Analyst",
                    "Systems Engineer",
                ]
                target_role = st.selectbox("Target Role *", options=roles_for_comp, index=0)
                picked_skills = st.pills(
                    "Select Your Core Technical Skills",
                    options=COMMON_SKILLS,
                    selection_mode="multi",
                    default=["Python", "DSA", "SQL", "OOP"],
                )
                extra_skills = st.text_input(
                    "Additional Skills (optional, comma-separated)",
                    placeholder="Kubernetes, GraphQL, PyTorch...",
                )

            picked_interests = st.pills(
                "Areas of Interest",
                options=COMMON_INTERESTS,
                selection_mode="multi",
                default=["Backend Systems", "Distributed Systems"],
            )

            if st.button(
                "Save Profile & Unlock Interview Studio",
                type="primary",
                icon=":material/rocket_launch:",
                width="stretch",
            ):
                merged_skills = list(picked_skills or []) + [
                    s.strip() for s in extra_skills.split(",") if s.strip()
                ]
                payload = {
                    "name": name,
                    "email": email,
                    "branch": branch,
                    "cgpa": float(cgpa),
                    "skills": merged_skills,
                    "interests": list(picked_interests or []),
                    "target_company": target_company,
                    "target_role": target_role,
                }
                with st.status("Running Student Profile Agent...", expanded=True) as status:
                    st.write("Validating academic metadata, skills, and persisting profile to SQLite...")
                    try:
                        saved = upsert_profile(payload)
                        st.session_state["student_profile"] = saved
                        st.session_state[f"sidebar_target_company_{saved['student_id']}"] = saved["target_company"]
                        st.session_state[f"sidebar_target_role_{saved['student_id']}"] = saved["target_role"]
                        status.update(label="Profile created! Unlocking Studio...", state="complete", expanded=False)
                        st.rerun()
                    except APIClientError as exc:
                        status.update(label="Validation failed", state="error")
                        st.error(f"Could not save profile: {exc}")

st.write("")

# ==============================================================================
# INTERACTIVE MULTI-AGENT ARCHITECTURE EXPLORER (Mermaid + Agent Inspector Pills)
# ==============================================================================
with st.expander(
    "Interactive 7-Agent Architecture & Dataflow Inspector",
    expanded=not bool(profile),
    icon=":material/account_tree:",
):
    st.mermaid_chart(MERMAID_PIPELINE)
    selected_agent = st.pills(
        "Inspect Agent Contract",
        options=list(AGENT_SPECS.keys()),
        selection_mode="single",
        default="1. Profile Agent",
    )
    if selected_agent and selected_agent in AGENT_SPECS:
        desc, schema_sig = AGENT_SPECS[selected_agent]
        with st.container(border=True):
            with st.container(horizontal=True, vertical_alignment="center"):
                st.markdown(f"**{selected_agent}**")
                st.badge(schema_sig, color="violet", icon=":material/schema:")
            st.caption(desc)
