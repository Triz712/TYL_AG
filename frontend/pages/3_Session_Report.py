"""Page 3: Executive Session Report with Hiring-Bar Radar Overlay, ProgressColumn Matrix, and Live AI Drills."""

from __future__ import annotations

import html
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

FRONTEND_DIR = Path(__file__).resolve().parents[1]
if str(FRONTEND_DIR) not in sys.path:
    sys.path.insert(0, str(FRONTEND_DIR))

from api_client import (
    APIClientError,
    get_session_report,
    get_student_progress,
)
from ui_theme import (
    difficulty_badge_color,
    open_practice_drill_dialog,
    render_hero,
    round_badge_color,
    style_plotly,
)

profile = st.session_state.get("student_profile")
nav_pages = st.session_state.get("_nav_pages", {})

if not profile:
    st.warning("Please sign in on the **Home** page first.")
    st.stop()

try:
    progress = get_student_progress(profile["student_id"])
except APIClientError as exc:
    st.error(str(exc))
    st.stop()

history = progress.get("session_history", [])
if not history:
    render_hero(
        title="Mock Interview Session Report",
        eyebrow="Post-Session Rubric & Archive Coaching",
        subtitle="Complete your first mock interview session to unlock 5-axis radar analytics and archive-grounded coaching.",
    )
    if st.button("Go to Mock Interview Studio", type="primary", icon=":material/mic:"):
        if "interview" in nav_pages:
            st.switch_page(nav_pages["interview"])
    st.stop()

session_options = {
    f"Session #{h['session_id']} · {h['company']} ({h['role']}) — {h['overall_score']:.2f}/10": h["session_id"]
    for h in reversed(history)
}
labels = list(session_options.keys())
latest_id = st.session_state.get("latest_session_id")
default_idx = 0
if latest_id:
    for idx, lbl in enumerate(labels):
        if session_options[lbl] == latest_id:
            default_idx = idx
            break

top_bar1, top_bar2 = st.columns([3.0, 1.1], vertical_alignment="bottom")
with top_bar1:
    selected_label = st.selectbox("Inspect Completed Session", options=labels, index=default_idx)
selected_session_id = session_options[selected_label]
with top_bar2:
    if st.button("New Mock Interview", type="primary", icon=":material/add_circle:", width="stretch"):
        if "interview" in nav_pages:
            st.switch_page(nav_pages["interview"])

try:
    report = get_session_report(selected_session_id)
except APIClientError as exc:
    st.error(str(exc))
    st.stop()

overall = float(report.get("overall_score", 0.0))
turns = report.get("turns", [])
turn_scores = [float(t["overall_score"]) for t in turns] if turns else None
snap = report.get("progress_snapshot", {})
delta_val = snap.get("score_delta_vs_previous")
coaching = report.get("coaching", {})
criteria = report.get("criteria_averages", {})

if overall >= 7.5:
    verdict_label, verdict_color, verdict_icon = "Clears Hiring Bar (Strong)", "green", ":material/verified:"
    celebrated_key = f"_celebrated_session_{selected_session_id}"
    if not st.session_state.get(celebrated_key):
        st.balloons()
        st.session_state[celebrated_key] = True
elif overall >= 5.0:
    verdict_label, verdict_color, verdict_icon = "Developing (Borderline)", "orange", ":material/trending_up:"
else:
    verdict_label, verdict_color, verdict_icon = "Below Hiring Bar (Needs Prep)", "red", ":material/priority_high:"

render_hero(
    title=f"{report['company']} · {report['role']} — Session #{report['session_id']}",
    eyebrow="Archive-Grounded Evaluation & Coaching Report",
    subtitle=html.escape(coaching.get("executive_summary", "Session evaluation completed.")),
)

with st.container(horizontal=True, gap="small"):
    st.badge(verdict_label, color=verdict_color, icon=verdict_icon)
    st.badge(f"{report.get('questions_answered', 0)} Evaluated Turns", color="blue", icon=":material/forum:")
    st.badge(f"Trend: {snap.get('improvement_trend', 'Baseline')}", color="violet", icon=":material/insights:")

st.write("")

# Sparkline KPI Cards
k1, k2, k3, k4 = st.columns(4)
k1.metric(
    "Overall Rubric Score",
    f"{overall:.2f} / 10",
    f"{delta_val:+.2f} vs prev session" if delta_val is not None else "Baseline session",
    icon=":material/military_tech:",
    border=True,
    chart_data=turn_scores if turn_scores and len(turn_scores) >= 2 else None,
    chart_type="bar",
)
k2.metric(
    "Target Hiring Bar",
    "7.50 / 10",
    f"{overall - 7.5:+.2f} gap to bar",
    icon=":material/flag:",
    border=True,
)
best_turn = max(turn_scores) if turn_scores else 0.0
low_turn = min(turn_scores) if turn_scores else 0.0
k3.metric(
    "Peak Turn Score",
    f"{best_turn:.2f} / 10",
    f"Lowest turn: {low_turn:.2f} / 10",
    delta_color="off",
    icon=":material/north_east:",
    border=True,
)
k4.metric(
    "Longitudinal Trend",
    snap.get("improvement_trend", "Baseline"),
    f"{snap.get('total_sessions', 1)} total session(s)",
    delta_color="off",
    icon=":material/timeline:",
    border=True,
)

st.write("")

# Dual Visual Analytics: 5-Criterion Radar (with 7.5 Hiring Bar Overlay) + Per-Turn Trajectory
col_radar, col_traj = st.columns([1.1, 1.15])

radar_labels = [
    "Technical Accuracy",
    "Problem Solving",
    "Conceptual Depth",
    "Communication",
    "Confidence & Clarity",
]
radar_keys = [
    "technical_accuracy",
    "problem_solving",
    "conceptual_understanding",
    "communication",
    "confidence_clarity",
]
values = [float(criteria.get(k, 0.0)) for k in radar_keys]
bar_benchmark = [7.5] * len(radar_keys)

with col_radar:
    with st.container(border=True):
        st.subheader(":material/radar: 5-Axis Rubric vs 7.5 Hiring Bar")
        fig_radar = go.Figure()
        fig_radar.add_trace(
            go.Scatterpolar(
                r=bar_benchmark + [bar_benchmark[0]],
                theta=radar_labels + [radar_labels[0]],
                name=f"{report['company']} Bar (7.5)",
                line=dict(color="#10b981", width=2, dash="dash"),
                fill="none",
            )
        )
        fig_radar.add_trace(
            go.Scatterpolar(
                r=values + [values[0]],
                theta=radar_labels + [radar_labels[0]],
                fill="toself",
                name="Your Session",
                line=dict(color="#6366f1", width=3),
                fillcolor="rgba(99, 102, 241, 0.28)",
            )
        )
        fig_radar.update_layout(
            polar=dict(
                bgcolor="rgba(0,0,0,0)",
                radialaxis=dict(visible=True, range=[0, 10], gridcolor="rgba(148,163,184,0.2)"),
                angularaxis=dict(gridcolor="rgba(148,163,184,0.2)"),
            ),
            legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5),
            height=370,
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e2e8f0"),
            margin=dict(l=35, r=35, t=25, b=40),
        )
        st.plotly_chart(fig_radar, width="stretch")

with col_traj:
    with st.container(border=True):
        st.subheader(":material/stacked_bar_chart: Turn-by-Turn Score Trajectory")
        if turns:
            t_labels = [
                f"T{t['turn_order']} ({'F/U' if t.get('is_followup') else 'Q' + str(t['question_index'] + 1)})"
                for t in turns
            ]
            t_vals = [float(t["overall_score"]) for t in turns]
            t_colors = ["#10b981" if v >= 7.0 else ("#f59e0b" if v >= 4.5 else "#ef4444") for v in t_vals]
            t_topics = [f"{t['round_type'].capitalize()} · {t['topic']} ({t['difficulty']})" for t in turns]

            fig_traj = go.Figure(
                go.Bar(
                    x=t_labels,
                    y=t_vals,
                    marker_color=t_colors,
                    text=[f"{v:.1f}" for v in t_vals],
                    textposition="outside",
                    customdata=t_topics,
                    hovertemplate="<b>%{x}</b><br>%{customdata}<br>Score: %{y:.2f}/10<extra></extra>",
                )
            )
            fig_traj.add_hline(
                y=7.5,
                line_dash="dash",
                line_color="#10b981",
                annotation_text="7.5 Hiring Bar",
                annotation_position="top right",
            )
            fig_traj.update_layout(yaxis=dict(range=[0, 10.8], title="Score (/10)"))
            style_plotly(fig_traj, height=370)
            st.plotly_chart(fig_traj, width="stretch")
        else:
            st.info("No evaluated turns recorded in this session.")

st.write("")


@st.fragment
def _render_report_tabs() -> None:
    section = st.segmented_control(
        "Report Section",
        options=[
            "🎯 Archive-Grounded Coaching",
            "⚡ Recommended Drills & Resources",
            f"📋 Turn Matrix & Transcript ({len(turns)})",
        ],
        default="🎯 Archive-Grounded Coaching",
        label_visibility="collapsed",
    )

    # ------------------------------------------------------------------
    # SECTION 1: Strengths, Weaknesses & Action Plan (with Archive Citations)
    # ------------------------------------------------------------------
    if section == "🎯 Archive-Grounded Coaching":
        sw_c1, sw_c2 = st.columns(2)
        with sw_c1:
            st.markdown("#### :material/thumb_up: Demonstrated Strengths")
            strengths_list = coaching.get("strengths", [])
            if strengths_list:
                for item in strengths_list:
                    with st.container(border=True):
                        st.markdown(f"**+ {item['point']}**")
                        st.markdown(
                            f'<div class="cite-box"><b>{html.escape(report["company"])} Archive Pattern Cited:</b> '
                            f'"{html.escape(item["cited_archive_pattern"])}"</div>',
                            unsafe_allow_html=True,
                        )
            else:
                st.warning(
                    "No demonstrated strengths recorded in this session (no topic reached >= 6.5/10). "
                    "Focus directly on the weaknesses and action plan.",
                    icon=":material/gavel:",
                )

        with sw_c2:
            st.markdown("#### :material/report_problem: Candid Weaknesses")
            for item in coaching.get("weaknesses", []):
                with st.container(border=True):
                    st.markdown(f"**− {item['point']}**")
                    st.markdown(
                        f'<div class="cite-box"><b>{html.escape(report["company"])} Archive Pattern Cited:</b> '
                        f'"{html.escape(item["cited_archive_pattern"])}"</div>',
                        unsafe_allow_html=True,
                    )

        st.markdown("#### :material/checklist: Targeted Improvement Action Plan")
        for area in coaching.get("improvement_areas", []):
            with st.container(border=True):
                st.markdown(f"**{area['area']}**")
                st.write(area["action_plan"])
                st.markdown(
                    f'<div class="cite-box"><b>Grounded in {html.escape(report["company"])} Archive:</b> '
                    f'"{html.escape(area["cited_archive_pattern"])}"</div>',
                    unsafe_allow_html=True,
                )

    # ------------------------------------------------------------------
    # SECTION 2: Interactive Practice Drills & Learning Resources
    # ------------------------------------------------------------------
    elif section == "⚡ Recommended Drills & Resources":
        pq_col, res_col = st.columns([1.15, 1.0])
        with pq_col:
            st.markdown("#### :material/psychology: Targeted Practice Drills *(Click to Answer & Grade)*")
            for idx, pq in enumerate(coaching.get("practice_questions", [])):
                with st.container(border=True):
                    hdr1, hdr2 = st.columns([3.0, 1.3], vertical_alignment="center")
                    with hdr1:
                        with st.container(horizontal=True, gap="small"):
                            st.badge(pq["difficulty"], color=difficulty_badge_color(pq["difficulty"]))
                            st.badge(pq["topic"], color="violet")
                    with hdr2:
                        if st.button(
                            "Practice Now",
                            key=f"rep_pq_drill_{report['session_id']}_{idx}",
                            type="primary",
                            icon=":material/bolt:",
                            width="stretch",
                        ):
                            open_practice_drill_dialog(
                                {
                                    "company": report["company"],
                                    "role": report["role"],
                                    "round_type": "technical",
                                    "topic": pq["topic"],
                                    "difficulty": pq["difficulty"],
                                    "question": pq["question"],
                                }
                            )
                    st.write(pq["question"])

        with res_col:
            st.markdown("#### :material/menu_book: Curated Learning Resources")
            for res in coaching.get("recommended_resources", []):
                with st.container(border=True):
                    with st.container(horizontal=True, gap="small"):
                        st.badge(res["topic"], color="blue")
                        st.badge(res["resource_type"], color="gray")
                    st.markdown(f"**{res['title']}**")
                    st.caption(res["reason"])
                    ref = str(res.get("url_or_reference", "")).strip()
                    if ref.startswith("http://") or ref.startswith("https://"):
                        st.link_button("Open Resource", url=ref, icon=":material/open_in_new:")
                    else:
                        st.caption(f"Reference: `{ref}`")

    # ------------------------------------------------------------------
    # SECTION 3: Turn-by-Turn ProgressColumn Matrix & Transcript
    # ------------------------------------------------------------------
    else:
        if turns:
            df_turns = pd.DataFrame(
                [
                    {
                        "Turn": f"T{t['turn_order']} ({'Follow-up' if t.get('is_followup') else 'Q' + str(t['question_index'] + 1)})",
                        "Round": t["round_type"].capitalize(),
                        "Topic": t["topic"],
                        "Difficulty": t["difficulty"],
                        "Overall": float(t["overall_score"]),
                        "Technical": float(t["technical_accuracy"]),
                        "Problem Solving": float(t["problem_solving"]),
                        "Concepts": float(t["conceptual_understanding"]),
                        "Communication": float(t["communication"]),
                        "Confidence": float(t["confidence_clarity"]),
                    }
                    for t in turns
                ]
            )
            st.dataframe(
                df_turns,
                width="stretch",
                hide_index=True,
                column_config={
                    "Overall": st.column_config.ProgressColumn("Overall", min_value=0, max_value=10, format="%.2f"),
                    "Technical": st.column_config.ProgressColumn("Technical", min_value=0, max_value=10, format="%.1f"),
                    "Problem Solving": st.column_config.ProgressColumn("Prob. Solving", min_value=0, max_value=10, format="%.1f"),
                    "Concepts": st.column_config.ProgressColumn("Concepts", min_value=0, max_value=10, format="%.1f"),
                    "Communication": st.column_config.ProgressColumn("Comm.", min_value=0, max_value=10, format="%.1f"),
                    "Confidence": st.column_config.ProgressColumn("Confidence", min_value=0, max_value=10, format="%.1f"),
                },
            )

            st.write("")
            for turn in turns:
                tag = "Follow-up" if turn.get("is_followup") else f"Q{turn['question_index'] + 1}"
                header = (
                    f"{tag} · {turn['round_type'].capitalize()} · {turn['topic']} "
                    f"({turn['difficulty']}) — {turn['overall_score']:.2f} / 10"
                )
                with st.expander(header, expanded=False, icon=":material/chat:"):
                    with st.container(horizontal=True, gap="small"):
                        st.badge(turn["difficulty"], color=difficulty_badge_color(turn["difficulty"]))
                        st.badge(turn["round_type"].capitalize(), color=round_badge_color(turn["round_type"]))
                        st.badge(f"Archive Year: {turn.get('source_year', 2024)}", color="gray")
                    st.markdown(f"**Question:** {turn['question_text']}")
                    st.markdown(f"**Your Answer:** {turn['student_answer']}")
                    st.info(f"**Evaluator Critique:** {turn['justification']}", icon=":material/gavel:")
                    st.success(f"**Model Answer Blueprint:** {turn['model_answer_hint']}", icon=":material/lightbulb:")


_render_report_tabs()
