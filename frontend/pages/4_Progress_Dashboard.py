"""Page 4: Longitudinal Progress Dashboard with Sparkline KPIs, ProgressColumn Grids, Heatmap, and Modal Report Preview."""

from __future__ import annotations

import html
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

FRONTEND_DIR = Path(__file__).resolve().parents[1]
if str(FRONTEND_DIR) not in sys.path:
    sys.path.insert(0, str(FRONTEND_DIR))

from api_client import (
    APIClientError,
    download_progress_report,
    get_company_questions,
    get_student_progress,
)
from ui_theme import (
    open_practice_drill_dialog,
    render_hero,
    style_plotly,
)

profile = st.session_state.get("student_profile")
nav_pages = st.session_state.get("_nav_pages", {})

if not profile:
    st.warning("Please sign in on the **Home** page to view your Progress Dashboard.")
    st.stop()


@st.dialog("Formatted Progress Report Preview", width="large", icon=":material/description:")
def _open_report_preview_dialog(md_text: str, pdf_bytes: bytes, student_id: int) -> None:
    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            "Download Markdown (.md)",
            data=md_text.encode("utf-8"),
            file_name=f"interview_progress_{student_id}.md",
            mime="text/markdown",
            icon=":material/download:",
            width="stretch",
        )
    with c2:
        st.download_button(
            "Download PDF (.pdf)",
            data=pdf_bytes,
            file_name=f"interview_progress_{student_id}.pdf",
            mime="application/pdf",
            type="primary",
            icon=":material/picture_as_pdf:",
            width="stretch",
        )
    st.divider()
    with st.container(height=450, border=True):
        st.markdown(md_text)


try:
    progress = get_student_progress(profile["student_id"])
except APIClientError as exc:
    st.error(str(exc))
    st.stop()

if progress.get("total_sessions", 0) == 0:
    render_hero(
        title="Longitudinal Progress Dashboard",
        eyebrow="Multi-Session Trends & Topic Weakness Analytics",
        subtitle=html.escape(
            progress.get("narrative_summary", "Complete your first mock interview session to unlock analytics.")
        ),
    )
    if st.button("Start Your First Mock Interview", type="primary", icon=":material/mic:"):
        if "interview" in nav_pages:
            st.switch_page(nav_pages["interview"])
    st.stop()

history = progress.get("session_history", [])
overall_series = [float(h["overall_score"]) for h in history]
spark = overall_series if len(overall_series) >= 2 else None
delta = progress.get("score_delta_vs_previous")
trend = progress.get("improvement_trend", "Baseline")

render_hero(
    title=f"{profile['name']} — Placement Readiness Analytics",
    eyebrow=f"Target: {profile['target_company']} · {profile['target_role']}",
    subtitle=html.escape(progress.get("narrative_summary", "")),
)

# Export & Preview Toolbar
tb1, tb2, tb3, tb4 = st.columns([1.15, 1.15, 1.15, 1.15])
try:
    md_bytes = download_progress_report(profile["student_id"], fmt="markdown")
    pdf_bytes = download_progress_report(profile["student_id"], fmt="pdf")
    md_text = md_bytes.decode("utf-8", errors="replace")
except APIClientError as exc:
    st.error(str(exc))
    md_bytes, pdf_bytes, md_text = b"", b"", ""

with tb1:
    if st.button("Preview Full Report", icon=":material/visibility:", width="stretch"):
        _open_report_preview_dialog(md_text, pdf_bytes, profile["student_id"])
with tb2:
    st.download_button(
        label="Export PDF (.pdf)",
        data=pdf_bytes,
        file_name=f"interview_progress_{profile['student_id']}.pdf",
        mime="application/pdf",
        type="primary",
        icon=":material/picture_as_pdf:",
        width="stretch",
    )
with tb3:
    st.download_button(
        label="Export Markdown (.md)",
        data=md_bytes,
        file_name=f"interview_progress_{profile['student_id']}.md",
        mime="text/markdown",
        icon=":material/markdown:",
        width="stretch",
    )
with tb4:
    if st.button("Run Another Session", icon=":material/mic:", width="stretch"):
        if "interview" in nav_pages:
            st.switch_page(nav_pages["interview"])

st.write("")

# Sparkline KPI Strip
k1, k2, k3, k4 = st.columns(4)
k1.metric(
    "Latest Session Score",
    f"{progress['latest_overall_score']:.2f} / 10",
    f"{delta:+.2f} vs previous" if delta is not None else "Baseline session",
    icon=":material/speed:",
    border=True,
    chart_data=spark,
    chart_type="area",
)
k2.metric(
    "Average Across Sessions",
    f"{progress['average_overall_score']:.2f} / 10",
    f"{progress['total_sessions']} completed session(s)",
    delta_color="off",
    icon=":material/functions:",
    border=True,
    chart_data=spark,
    chart_type="line",
)
k3.metric(
    "Personal Best",
    f"{progress['best_overall_score']:.2f} / 10",
    f"{progress['best_overall_score'] - 7.5:+.2f} vs 7.5 bar",
    icon=":material/emoji_events:",
    border=True,
)
k4.metric(
    "Momentum Trend",
    trend,
    "Last 3 sessions trajectory",
    delta_color="off",
    icon=":material/trending_up:",
    border=True,
)

st.write("")

df_hist = pd.DataFrame(
    [
        {
            "Session": f"S{i} (#{h['session_id']} {h['company']})",
            "Session ID": h["session_id"],
            "Company": h["company"],
            "Role": h["role"],
            "Overall Score": float(h["overall_score"]),
            "Turns": int(h["questions_answered"]),
            "Completed At": (h.get("completed_at") or "")[:19].replace("T", " "),
            "Technical Accuracy": float(h["criteria_averages"].get("technical_accuracy", 0.0)),
            "Problem Solving": float(h["criteria_averages"].get("problem_solving", 0.0)),
            "Conceptual Understanding": float(h["criteria_averages"].get("conceptual_understanding", 0.0)),
            "Communication": float(h["criteria_averages"].get("communication", 0.0)),
            "Confidence & Clarity": float(h["criteria_averages"].get("confidence_clarity", 0.0)),
        }
        for i, h in enumerate(history, start=1)
    ]
)

c_line1, c_line2 = st.columns(2)
with c_line1:
    with st.container(border=True):
        st.subheader(":material/show_chart: Overall Score Trajectory")
        fig_overall = px.area(
            df_hist,
            x="Session",
            y="Overall Score",
            markers=True,
            range_y=[0, 10.5],
            hover_data=["Company", "Role", "Turns"],
        )
        fig_overall.update_traces(
            line=dict(width=3, color="#6366f1"),
            fillcolor="rgba(99, 102, 241, 0.20)",
            marker=dict(size=9, color="#6366f1", line=dict(width=2, color="#ffffff")),
        )
        fig_overall.add_hline(
            y=7.5,
            line_dash="dash",
            line_color="#10b981",
            annotation_text="7.5 Hiring Bar",
            annotation_position="top right",
        )
        style_plotly(fig_overall, height=340)
        st.plotly_chart(fig_overall, width="stretch")

with c_line2:
    with st.container(border=True):
        st.subheader(":material/multiline_chart: 5-Criterion Evolution")
        crit_cols = [
            "Technical Accuracy",
            "Problem Solving",
            "Conceptual Understanding",
            "Communication",
            "Confidence & Clarity",
        ]
        df_melt = df_hist.melt(
            id_vars=["Session"], value_vars=crit_cols, var_name="Criterion", value_name="Score"
        )
        fig_crit = px.line(
            df_melt,
            x="Session",
            y="Score",
            color="Criterion",
            markers=True,
            range_y=[0, 10.5],
            color_discrete_sequence=["#6366f1", "#10b981", "#f59e0b", "#38bdf8", "#ec4899"],
        )
        fig_crit.update_layout(legend=dict(orientation="h", yanchor="bottom", y=-0.32, x=0))
        style_plotly(fig_crit, height=340)
        st.plotly_chart(fig_crit, width="stretch")

st.write("")

# Topic Weakness Heatmap + ProgressColumn Mastery Table & 1-Click Drill
hm_col, tbl_col = st.columns([1.25, 1.05])

with hm_col:
    with st.container(border=True):
        st.subheader(":material/grid_on: Topic-by-Session Weakness Heatmap")
        cells = progress.get("topic_heatmap_cells", [])
        if cells:
            df_cells = pd.DataFrame(cells)
            pivot = df_cells.pivot_table(
                index="topic",
                columns="session_label",
                values="average_score",
                aggfunc="mean",
            )
            fig_hm = px.imshow(
                pivot,
                text_auto=".1f",
                aspect="auto",
                zmin=0,
                zmax=10,
                color_continuous_scale="RdYlGn",
                labels=dict(x="Session", y="Topic", color="Score"),
            )
            style_plotly(fig_hm, height=390)
            st.plotly_chart(fig_hm, width="stretch")
        else:
            st.info("Topic heatmap will populate once questions are evaluated.")

with tbl_col:
    with st.container(border=True):
        st.subheader(":material/crisis_alert: Topic Mastery *(Weakest First)*")
        topic_perf = progress.get("topic_performance", [])
        if topic_perf:
            st.dataframe(
                pd.DataFrame(topic_perf),
                width="stretch",
                hide_index=True,
                height=315,
                column_config={
                    "topic": st.column_config.TextColumn("Topic"),
                    "average_score": st.column_config.ProgressColumn(
                        "Avg Score", min_value=0, max_value=10, format="%.2f"
                    ),
                    "latest_score": st.column_config.ProgressColumn(
                        "Latest", min_value=0, max_value=10, format="%.2f"
                    ),
                    "attempts": st.column_config.NumberColumn("Tries", format="%d"),
                    "status": st.column_config.TextColumn("Status"),
                },
            )
            weakest_topic = topic_perf[0]["topic"]
            if st.button(
                f"Drill Weakest Topic Now: {weakest_topic}",
                type="primary",
                icon=":material/psychology:",
                width="stretch",
            ):
                try:
                    qs = get_company_questions(profile["target_company"], "All Roles")
                    match = next((q for q in qs if q["topic"] == weakest_topic), qs[0] if qs else None)
                    if match:
                        open_practice_drill_dialog(match)
                except APIClientError as exc:
                    st.error(str(exc))

st.write("")

# Session History Data Grid + Quick Jump to Any Session Report
with st.container(border=True):
    sh1, sh2 = st.columns([2.4, 1.2], vertical_alignment="center")
    with sh1:
        st.subheader(":material/history: Completed Session Ledger")
    with sh2:
        jump_id = st.selectbox(
            "Open Session in Report View",
            options=[h["session_id"] for h in reversed(history)],
            format_func=lambda sid: f"Jump to Session #{sid}",
            label_visibility="collapsed",
        )
        if st.button("Inspect Selected Session", icon=":material/open_in_new:", width="stretch"):
            st.session_state["latest_session_id"] = jump_id
            if "report" in nav_pages:
                st.switch_page(nav_pages["report"])

    st.dataframe(
        df_hist[
            [
                "Session ID",
                "Company",
                "Role",
                "Overall Score",
                "Technical Accuracy",
                "Problem Solving",
                "Conceptual Understanding",
                "Communication",
                "Confidence & Clarity",
                "Turns",
                "Completed At",
            ]
        ],
        width="stretch",
        hide_index=True,
        column_config={
            "Session ID": st.column_config.NumberColumn("ID", format="#%d"),
            "Overall Score": st.column_config.ProgressColumn("Overall", min_value=0, max_value=10, format="%.2f"),
            "Technical Accuracy": st.column_config.ProgressColumn("Technical", min_value=0, max_value=10, format="%.1f"),
            "Problem Solving": st.column_config.ProgressColumn("Prob. Solving", min_value=0, max_value=10, format="%.1f"),
            "Conceptual Understanding": st.column_config.ProgressColumn("Concepts", min_value=0, max_value=10, format="%.1f"),
            "Communication": st.column_config.ProgressColumn("Comm.", min_value=0, max_value=10, format="%.1f"),
            "Confidence & Clarity": st.column_config.ProgressColumn("Confidence", min_value=0, max_value=10, format="%.1f"),
        },
    )
