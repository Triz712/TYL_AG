"""Shared visual design system and reusable @st.dialog modals for Streamlit 1.68."""

from __future__ import annotations

import html
from typing import Any

import plotly.graph_objects as go
import streamlit as st

from api_client import (
    APIClientError,
    ask_chatbot,
    evaluate_practice_answer,
    list_companies,
    upsert_profile,
)


def inject_global_styles() -> None:
    """Inject refined modern styling complementing `.streamlit/config.toml`."""
    st.markdown(
        """
        <style>
        /* Clean container spacing & subtle card polish */
        .block-container {
            padding-top: 1.6rem !important;
            padding-bottom: 2.5rem !important;
            max-width: 1320px;
        }
        div[data-testid="stMetric"] {
            background: linear-gradient(180deg, rgba(30, 41, 59, 0.55) 0%, rgba(15, 23, 42, 0.65) 100%);
            transition: transform 0.16s ease, border-color 0.16s ease;
        }
        div[data-testid="stMetric"]:hover {
            border-color: rgba(99, 102, 241, 0.55) !important;
            transform: translateY(-1px);
        }
        .studio-hero {
            background: radial-gradient(circle at top right, rgba(99, 102, 241, 0.24), transparent 52%),
                        linear-gradient(135deg, rgba(19, 27, 46, 0.96) 0%, rgba(15, 23, 42, 0.92) 100%);
            border: 1px solid rgba(99, 102, 241, 0.28);
            border-radius: 18px;
            padding: 1.5rem 1.75rem;
            margin-bottom: 1.15rem;
            box-shadow: 0 10px 30px -12px rgba(0, 0, 0, 0.45);
        }
        .studio-hero h1 {
            font-size: 1.9rem !important;
            font-weight: 800 !important;
            margin: 0.25rem 0 0.45rem 0 !important;
            letter-spacing: -0.02em;
        }
        .studio-hero p {
            margin: 0 !important;
            color: rgba(226, 232, 240, 0.84);
            font-size: 0.98rem;
            line-height: 1.55;
        }
        .q-card {
            background: linear-gradient(180deg, rgba(30, 41, 59, 0.48) 0%, rgba(15, 23, 42, 0.55) 100%);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-left: 4px solid #6366f1;
            border-radius: 14px;
            padding: 1rem 1.2rem;
            margin-bottom: 0.55rem;
        }
        .fb-card-pos {
            background: linear-gradient(135deg, rgba(16, 185, 129, 0.11) 0%, rgba(15, 23, 42, 0.5) 100%);
            border: 1px solid rgba(16, 185, 129, 0.30);
            border-radius: 14px;
            padding: 0.95rem 1.15rem;
            margin-bottom: 0.7rem;
        }
        .fb-card-neg {
            background: linear-gradient(135deg, rgba(245, 158, 11, 0.11) 0%, rgba(15, 23, 42, 0.5) 100%);
            border: 1px solid rgba(245, 158, 11, 0.30);
            border-radius: 14px;
            padding: 0.95rem 1.15rem;
            margin-bottom: 0.7rem;
        }
        .cite-box {
            background: rgba(99, 102, 241, 0.09);
            border-left: 3px solid #6366f1;
            padding: 0.45rem 0.75rem;
            border-radius: 0 8px 8px 0;
            font-size: 0.82rem;
            color: rgba(203, 213, 225, 0.88);
            margin-top: 0.45rem;
        }
        /* Ensure floating dock in stMain paints above stSidebar in the root stacking context */
        section[data-testid="stSidebar"] {
            z-index: 100 !important;
        }
        section[data-testid="stMain"],
        section[data-testid="stMain"] > div,
        div[data-testid="stMainBlockContainer"] {
            z-index: auto !important;
            transform: none !important;
            contain: none !important;
        }
        div[data-baseweb="popover"] {
            z-index: 1000050 !important;
        }
        /* Floating Bottom-Left AI Coach Popup Button */
        .st-key-floating_chatbot_dock {
            position: fixed !important;
            bottom: 20px !important;
            left: 20px !important;
            z-index: 999995 !important;
            width: fit-content !important;
            max-width: 240px !important;
            margin: 0 !important;
            padding: 0 !important;
        }
        .st-key-floating_chatbot_dock button,
        .st-key-floating_chatbot_dock [data-testid="stPopoverButton"] {
            background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%) !important;
            color: #ffffff !important;
            border: 1px solid rgba(255, 255, 255, 0.32) !important;
            border-radius: 999px !important;
            padding: 0.6rem 1.2rem !important;
            font-weight: 700 !important;
            box-shadow: 0 10px 28px -3px rgba(99, 102, 241, 0.72) !important;
            transition: transform 0.16s ease, box-shadow 0.16s ease !important;
        }
        .st-key-floating_chatbot_dock button:hover,
        .st-key-floating_chatbot_dock [data-testid="stPopoverButton"]:hover {
            transform: translateY(-2px) scale(1.03) !important;
            box-shadow: 0 14px 34px -3px rgba(139, 92, 246, 0.88) !important;
        }
        div[data-testid="stPopoverBody"] {
            min-width: 375px !important;
            max-width: 440px !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero(title: str, subtitle: str, eyebrow: str = "") -> None:
    """Render a consistent glassmorphic hero header banner."""
    eyebrow_html = (
        f'<div style="font-size:0.76rem; font-weight:700; text-transform:uppercase; '
        f'letter-spacing:0.09em; color:#818cf8;">{html.escape(eyebrow)}</div>'
        if eyebrow
        else ""
    )
    st.markdown(
        f"""
        <div class="studio-hero">
            {eyebrow_html}
            <h1>{html.escape(title)}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly(fig: go.Figure, height: int = 360) -> go.Figure:
    """Apply unified dark-canvas Plotly styling."""
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=12, r=18, t=26, b=16),
        font=dict(size=12, color="#e2e8f0"),
        hoverlabel=dict(bgcolor="#1e293b", font_size=12, font_color="#f8fafc"),
    )
    fig.update_xaxes(gridcolor="rgba(148, 163, 184, 0.13)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(148, 163, 184, 0.13)", zeroline=False)
    return fig


def difficulty_badge_color(difficulty: str) -> str:
    return {"Easy": "green", "Medium": "orange", "Hard": "red"}.get(difficulty, "blue")


def round_badge_color(round_type: str) -> str:
    return {
        "programming": "blue",
        "technical": "violet",
        "aptitude": "primary",
        "behavioural": "orange",
        "HR": "green",
    }.get(round_type, "gray")


@st.dialog("Interactive AI Question Drill", width="large", icon=":material/psychology:")
def open_practice_drill_dialog(q_item: dict[str, Any]) -> None:
    """Modal flashcard drill: answer any archive/practice question and get instant Gemini rubric grading."""
    company = q_item.get("company", "Target Company")
    role = q_item.get("role", "Software Engineer")
    round_type = q_item.get("round_type", "technical")
    topic = q_item.get("topic", "Core Concept")
    difficulty = q_item.get("difficulty", "Medium")
    question = q_item.get("question", "")

    with st.container(horizontal=True, gap="small"):
        st.badge(company, icon=":material/apartment:", color="primary")
        st.badge(round_type.capitalize(), color=round_badge_color(round_type))
        st.badge(topic, color="violet")
        st.badge(difficulty, color=difficulty_badge_color(difficulty))

    st.markdown(f"#### {question}")
    if q_item.get("candidate_feedback"):
        with st.expander("View Historical Candidate Feedback Hint", expanded=False, icon=":material/history_edu:"):
            st.caption(q_item["candidate_feedback"])

    drill_key = f"drill_ans_{ abs(hash(question)) % 100000 }"
    result_key = f"drill_res_{ abs(hash(question)) % 100000 }"

    answer = st.text_area(
        "Your Answer",
        key=drill_key,
        height=150,
        placeholder="Explain your approach clearly — cover logic, complexity/trade-offs, and edge cases...",
    )

    c1, c2 = st.columns([1.4, 1.0])
    with c1:
        grade_clicked = st.button(
            "Grade Answer with AI Rubric",
            type="primary",
            icon=":material/fact_check:",
            width="stretch",
        )
    with c2:
        if st.button("Clear", icon=":material/refresh:", width="stretch"):
            st.session_state.pop(result_key, None)

    if grade_clicked:
        if not answer.strip():
            st.warning("Write an answer above before grading.")
        else:
            with st.status("Running Response Evaluation Agent...", expanded=True) as status:
                st.write(f"Applying 5-criterion `{company}` rubric to your `{topic}` response...")
                try:
                    ev = evaluate_practice_answer(
                        company=company,
                        role=role,
                        round_type=round_type,
                        topic=topic,
                        difficulty=difficulty,
                        question=question,
                        answer=answer.strip(),
                    )
                    st.session_state[result_key] = ev
                    status.update(label=f"Evaluation Complete — {ev['overall_score']:.2f} / 10", state="complete", expanded=False)
                except APIClientError as exc:
                    status.update(label="Evaluation failed", state="error")
                    st.error(str(exc))

    ev_res = st.session_state.get(result_key)
    if ev_res:
        score = float(ev_res["overall_score"])
        verdict_color = "green" if score >= 7.0 else ("orange" if score >= 4.5 else "red")
        verdict_text = "Strong Pass" if score >= 7.0 else ("Developing" if score >= 4.5 else "Below Bar")
        st.divider()
        with st.container(horizontal=True, vertical_alignment="center"):
            st.badge(f"Overall: {score:.2f} / 10 — {verdict_text}", color=verdict_color, icon=":material/military_tech:")

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Technical", f"{ev_res['technical_accuracy']}/10", border=True)
        m2.metric("Problem Solving", f"{ev_res['problem_solving']}/10", border=True)
        m3.metric("Concepts", f"{ev_res['conceptual_understanding']}/10", border=True)
        m4.metric("Communication", f"{ev_res['communication']}/10", border=True)
        m5.metric("Confidence", f"{ev_res['confidence_clarity']}/10", border=True)

        st.info(f"**Evaluator Critique:** {ev_res['justification']}", icon=":material/gavel:")
        st.success(f"**Model Answer Blueprint:** {ev_res['model_answer_hint']}", icon=":material/lightbulb:")


@st.dialog("Edit Placement Profile", width="large", icon=":material/manage_accounts:")
def open_edit_profile_dialog() -> None:
    """Modal editor allowing students to update skills, CGPA, branch, or target from anywhere."""
    profile = st.session_state.get("student_profile") or {}
    try:
        companies_map = list_companies()
    except APIClientError:
        companies_map = {}

    companies = sorted(companies_map.keys()) or ["Amazon", "Microsoft", "Zoho", "TCS", "Infosys", "Accenture"]
    branches = [
        "Computer Science & Engineering",
        "Information Technology",
        "Data Science & AI",
        "Electronics & Communication",
        "Electrical Engineering",
        "Mechanical Engineering",
        "Other",
    ]
    curr_branch = profile.get("branch", branches[0])
    b_idx = branches.index(curr_branch) if curr_branch in branches else 0

    c1, c2 = st.columns(2)
    with c1:
        name = st.text_input("Full Name", value=profile.get("name", ""))
        email = st.text_input("Email", value=profile.get("email", ""), disabled=bool(profile.get("email")))
        branch = st.selectbox("Branch", options=branches, index=b_idx)
        cgpa = st.number_input("CGPA", min_value=0.0, max_value=10.0, value=float(profile.get("cgpa", 8.2)), step=0.1)
    with c2:
        curr_comp = profile.get("target_company", companies[0])
        comp = st.selectbox("Target Company", options=companies, index=companies.index(curr_comp) if curr_comp in companies else 0)
        roles = companies_map.get(comp) or ["Software Engineer", "Backend Developer", "Data Analyst", "Full Stack Developer"]
        curr_role = profile.get("target_role", roles[0])
        role = st.selectbox("Target Role", options=roles, index=roles.index(curr_role) if curr_role in roles else 0)
        skills_raw = st.text_input("Skills (comma-separated)", value=", ".join(profile.get("skills", [])))
        interests_raw = st.text_input("Interests (comma-separated)", value=", ".join(profile.get("interests", [])))

    if st.button("Save Changes", type="primary", icon=":material/check:", width="stretch"):
        payload = {
            "name": name,
            "email": email,
            "branch": branch,
            "cgpa": float(cgpa),
            "skills": [s.strip() for s in skills_raw.split(",") if s.strip()],
            "interests": [i.strip() for i in interests_raw.split(",") if i.strip()],
            "target_company": comp,
            "target_role": role,
        }
        try:
            saved = upsert_profile(payload)
            st.session_state["student_profile"] = saved
            st.session_state[f"sidebar_target_company_{saved['student_id']}"] = saved["target_company"]
            st.session_state[f"sidebar_target_role_{saved['student_id']}"] = saved["target_role"]
            st.toast("Profile updated!", icon=":material/check_circle:")
            st.rerun()
        except APIClientError as exc:
            st.error(str(exc))


@st.fragment
def render_floating_chatbot() -> None:
    """Floating bottom-left RAG-grounded Placement Copilot popup rendered across all pages."""
    profile = st.session_state.get("student_profile")
    target_comp = profile["target_company"] if profile else None

    if "copilot_messages" not in st.session_state:
        welcome_target = f" (currently grounded on **{target_comp}**)" if target_comp else ""
        st.session_state["copilot_messages"] = [
            {
                "role": "assistant",
                "content": (
                    f"Hi! I'm your **Placement AI Copilot**{welcome_target}. "
                    "Ask me about company interview patterns, DSA/SQL/System Design concepts, or how to frame STAR answers!"
                ),
                "sources": [],
            }
        ]

    with st.container(key="floating_chatbot_dock"):
        with st.popover("Ask AI Coach", icon=":material/smart_toy:"):
            hdr_l, hdr_r = st.columns([2.6, 1.0], vertical_alignment="center")
            with hdr_l:
                st.markdown("**Placement AI Copilot**")
                if target_comp:
                    st.badge(f"{target_comp} RAG", color="primary", icon=":material/database:")
                else:
                    st.badge("10-Yr Archive RAG", color="violet", icon=":material/database:")
            with hdr_r:
                if st.button("Clear", key="copilot_clear_btn", icon=":material/delete_sweep:", width="stretch"):
                    st.session_state.pop("copilot_messages", None)
                    st.rerun(scope="fragment")

            starter_options = [
                f"Top topics for {target_comp or 'Amazon'}?",
                "How to structure STAR answers?",
                "Compare Zoho vs TCS interviews",
            ]
            picked_starter = st.pills(
                "Quick Prompts",
                options=starter_options,
                selection_mode="single",
                default=None,
                key="copilot_starter_pill",
                label_visibility="collapsed",
            )

            chat_box = st.container(height=300, border=True)
            with chat_box:
                for msg in st.session_state["copilot_messages"]:
                    av = ":material/smart_toy:" if msg["role"] == "assistant" else ":material/person:"
                    with st.chat_message(msg["role"], avatar=av):
                        st.markdown(msg["content"])
                        srcs = msg.get("sources") or []
                        if srcs:
                            with st.expander(f"{len(srcs)} Archive Match(es)", expanded=False):
                                for s in srcs[:3]:
                                    st.caption(f"• **{s['company']} ({s['year']})** · `{s['topic']}`: {s['question'][:90]}…")

            typed_msg = st.chat_input(
                "Ask a question...",
                key="floating_copilot_chat_input",
            )

            outgoing = typed_msg or picked_starter
            if outgoing:
                # Prevent duplicate fire on the same starter pill selection
                if picked_starter and st.session_state.get("_last_copilot_starter") == picked_starter and not typed_msg:
                    outgoing = None
                elif picked_starter and not typed_msg:
                    st.session_state["_last_copilot_starter"] = picked_starter

            if outgoing:
                prior_history = [
                    {"role": m["role"], "content": m["content"]}
                    for m in st.session_state["copilot_messages"][-6:]
                ]
                st.session_state["copilot_messages"].append(
                    {"role": "user", "content": outgoing, "sources": []}
                )
                with chat_box:
                    with st.chat_message("user", avatar=":material/person:"):
                        st.markdown(outgoing)
                    with st.chat_message("assistant", avatar=":material/smart_toy:"):
                        with st.spinner("Searching archive & thinking..."):
                            try:
                                res = ask_chatbot(
                                    message=outgoing,
                                    history=prior_history,
                                    student_id=profile["student_id"] if profile else None,
                                    company=target_comp,
                                )
                                reply_txt = res.get("reply", "")
                                reply_srcs = res.get("sources", [])
                            except APIClientError as exc:
                                reply_txt = f"⚠️ Could not reach AI Copilot: {exc}"
                                reply_srcs = []
                        st.markdown(reply_txt)

                st.session_state["copilot_messages"].append(
                    {"role": "assistant", "content": reply_txt, "sources": reply_srcs}
                )
                st.rerun(scope="fragment")
