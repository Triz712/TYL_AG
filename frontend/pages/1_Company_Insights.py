"""Page 1: Dynamic Company Insights with @st.fragment, st.pills, sparklines, and live AI Drills."""

from __future__ import annotations

import html
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

FRONTEND_DIR = Path(__file__).resolve().parents[1]
if str(FRONTEND_DIR) not in sys.path:
    sys.path.insert(0, str(FRONTEND_DIR))

from api_client import (
    APIClientError,
    get_company_insights,
    get_company_questions,
    list_companies,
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

COMPANY_ARCHETYPES: dict[str, tuple[str, str]] = {
    "Amazon": ("DSA + Leadership Principles", "#f59e0b"),
    "Microsoft": ("Clean Code + OS & Design Depth", "#3b82f6"),
    "Zoho": ("Heavy From-Scratch Programming", "#ef4444"),
    "TCS": ("Aptitude + Core CS + HR Clarity", "#06b6d4"),
    "Infosys": ("Aptitude + SQL/OOP + Communication", "#6366f1"),
    "Wipro": ("Fundamentals + Verbal Clarity", "#14b8a6"),
    "Accenture": ("Cognitive + Cloud/Agile + Behavioural", "#a855f7"),
    "Cognizant": ("DBMS/SQL + Core Programming + HR", "#0ea5e9"),
    "Flipkart": ("Machine Coding + High-Scale Design", "#eab308"),
}

DIFF_COLORS = {
    "Easy": "#10b981",
    "Medium": "#f59e0b",
    "Hard": "#ef4444",
}

ROUND_COLORS = {
    "programming": "#3b82f6",
    "technical": "#8b5cf6",
    "aptitude": "#06b6d4",
    "behavioural": "#f59e0b",
    "HR": "#10b981",
}


@st.cache_data(ttl=120, show_spinner=False)
def _cached_insights(company: str, role: str) -> dict[str, Any]:
    return get_company_insights(company, role)


@st.cache_data(ttl=120, show_spinner=False)
def _cached_questions(company: str, role: str) -> list[dict[str, Any]]:
    return get_company_questions(company, role)


try:
    companies_map = list_companies()
except APIClientError as exc:
    st.error(str(exc))
    st.stop()

if not companies_map:
    st.warning("No company analytics found. Run `python scripts/ingest.py` to ingest the archive.")
    st.stop()

company_names = sorted(companies_map.keys())
default_company = (
    profile["target_company"]
    if profile and profile.get("target_company") in company_names
    else company_names[0]
)

# Top Company & Role Selector Strip
with st.container(border=True):
    sel_c1, sel_c2, sel_c3 = st.columns([1.4, 1.4, 1.0], vertical_alignment="bottom")
    with sel_c1:
        selected_company = st.selectbox(
            "Explore Company",
            options=company_names,
            index=company_names.index(default_company),
        )

    role_options = ["All Roles"] + companies_map.get(selected_company, [])
    default_role = (
        profile["target_role"]
        if profile and profile.get("target_role") in role_options
        else "All Roles"
    )
    with sel_c2:
        selected_role = st.selectbox(
            "Filter by Role",
            options=role_options,
            index=role_options.index(default_role),
        )

    with sel_c3:
        if profile:
            if st.button(
                f"Mock Interview: {selected_company}",
                type="primary",
                icon=":material/mic:",
                width="stretch",
            ):
                st.session_state["prefill_interview_company"] = selected_company
                if selected_role != "All Roles":
                    st.session_state["prefill_interview_role"] = selected_role
                if "interview" in nav_pages:
                    st.switch_page(nav_pages["interview"])
        else:
            if st.button(
                "Sign In to Practice",
                type="primary",
                icon=":material/login:",
                width="stretch",
            ):
                if "home" in nav_pages:
                    st.switch_page(nav_pages["home"])

try:
    insights = _cached_insights(selected_company, selected_role)
    all_questions = _cached_questions(selected_company, selected_role)
except APIClientError as exc:
    st.error(str(exc))
    st.stop()

archetype, accent_color = COMPANY_ARCHETYPES.get(
    selected_company, ("Balanced Technical & Behavioural", "#6366f1")
)
year_range = insights.get("year_range", [2015, 2025])
round_dist = insights.get("round_distribution", {})
diff_mix = insights.get("difficulty_mix", {})
top_topics = insights.get("top_topics", [])
yearly = insights.get("yearly_volume", {})
yearly_series = [int(yearly[k]) for k in sorted(yearly.keys())] if yearly else None

top_round_name = next(iter(round_dist.keys()), "technical")
top_round_pct = round_dist.get(top_round_name, {}).get("percentage", 0)
top_topic_name = top_topics[0]["topic"] if top_topics else "Core CS"
top_topic_pct = top_topics[0]["percentage"] if top_topics else 0
sel_rate = float(insights.get("selection_rate", 0))
hard_pct = diff_mix.get("Hard", {}).get("percentage", 0)
easy_pct = diff_mix.get("Easy", {}).get("percentage", 0)
diff_posture = (
    "High Rigor" if hard_pct >= 28 else ("Fundamentals-First" if easy_pct >= 42 else "Balanced Mix")
)

render_hero(
    title=f"{selected_company} Interview Intelligence",
    eyebrow=f"{archetype} · {year_range[0]}–{year_range[1]} Archive",
    subtitle=(
        f"Across <b>{insights.get('total_records', 0)}</b> archived placement rounds for <b>{html.escape(selected_role)}</b>, "
        f"<b>{html.escape(selected_company)}</b> emphasizes <b>{html.escape(top_round_name.capitalize())}</b> ({top_round_pct}%) "
        f"and <b>{html.escape(top_topic_name)}</b> ({top_topic_pct}%), with an observed selection rate of <b>{sel_rate:.1f}%</b>."
    ),
)

with st.container(horizontal=True, gap="small"):
    st.badge(archetype, icon=":material/auto_awesome:", color="primary")
    st.badge(selected_role, icon=":material/badge:", color="blue")
    st.badge(diff_posture, icon=":material/fitness_center:", color="red" if hard_pct >= 28 else "green")
    st.badge("Synthetic 10-Yr Archive", icon=":material/inventory_2:", color="violet")

st.write("")

# Sparkline & Bordered KPI Cards (Streamlit 1.68 native)
k1, k2, k3, k4 = st.columns(4)
k1.metric(
    "Archived Rounds",
    str(insights.get("total_records", 0)),
    f"{year_range[0]}–{year_range[1]} volume",
    delta_color="off",
    icon=":material/folder_special:",
    border=True,
    chart_data=yearly_series,
    chart_type="area",
)
k2.metric(
    "Historical Selection Rate",
    f"{sel_rate:.1f}%",
    "High selectivity" if sel_rate < 42 else "Moderate selectivity",
    delta_color="off",
    icon=":material/how_to_reg:",
    border=True,
)
k3.metric(
    "Dominant Round",
    top_round_name.capitalize(),
    f"{top_round_pct}% of all interviews",
    delta_color="off",
    icon=":material/layers:",
    border=True,
)
k4.metric(
    "#1 Tested Topic",
    top_topic_name if len(top_topic_name) <= 22 else top_topic_name[:21] + "…",
    f"{top_topic_pct}% share · Hard: {hard_pct}%",
    delta_color="off",
    icon=":material/local_fire_department:",
    border=True,
)

st.write("")


@st.fragment
def _render_insights_workspace() -> None:
    """Partial-rerun interactive analytics & question drill workspace."""
    active_view = st.segmented_control(
        "Insights View",
        options=[
            "🧭 Blueprint & Trends",
            "💡 Candidate Feedback Signals",
            f"🔍 Question Bank & AI Drill ({len(all_questions)})",
            "⚔️ Head-to-Head Benchmark",
        ],
        default="🧭 Blueprint & Trends",
        label_visibility="collapsed",
    )

    # ------------------------------------------------------------------
    # VIEW 1: Blueprint & Trends
    # ------------------------------------------------------------------
    if active_view == "🧭 Blueprint & Trends":
        row1_l, row1_r = st.columns([1.35, 1.0])
        with row1_l:
            with st.container(border=True):
                st.subheader(":material/bar_chart: Top Recurring Topics")
                if top_topics:
                    df_topics = pd.DataFrame(top_topics[:10]).sort_values("count", ascending=True)
                    fig_topics = px.bar(
                        df_topics,
                        x="count",
                        y="topic",
                        orientation="h",
                        text=df_topics.apply(lambda r: f"{r['count']} ({r['percentage']}%)", axis=1),
                        color="percentage",
                        color_continuous_scale=["#38bdf8", "#6366f1", "#a855f7"],
                        labels={"count": "Archived Questions", "topic": ""},
                    )
                    fig_topics.update_traces(
                        textposition="outside",
                        marker_line_width=0,
                        hovertemplate="<b>%{y}</b><br>Questions: %{x}<br>Share: %{marker.color:.1f}%<extra></extra>",
                    )
                    fig_topics.update_layout(coloraxis_showscale=False)
                    style_plotly(fig_topics, height=370)
                    st.plotly_chart(fig_topics, width="stretch")
                else:
                    st.info("No topic breakdown available.")

        with row1_r:
            with st.container(border=True):
                st.subheader(":material/donut_large: Round-Type Distribution")
                if round_dist:
                    df_rounds = pd.DataFrame(
                        [
                            {
                                "Round": k.capitalize(),
                                "Raw": k,
                                "Count": v["count"],
                                "Percentage": v["percentage"],
                            }
                            for k, v in round_dist.items()
                        ]
                    )
                    fig_rounds = px.pie(
                        df_rounds,
                        names="Round",
                        values="Count",
                        hole=0.6,
                        color="Raw",
                        color_discrete_map=ROUND_COLORS,
                    )
                    fig_rounds.update_traces(
                        textinfo="percent+label",
                        textposition="outside",
                        pull=[0.04] + [0.0] * (len(df_rounds) - 1),
                        hovertemplate="<b>%{label}</b><br>Count: %{value}<br>Share: %{percent}<extra></extra>",
                    )
                    fig_rounds.update_layout(
                        showlegend=False,
                        annotations=[
                            dict(
                                text=f"<b>{insights.get('total_records', 0)}</b><br>Rounds",
                                x=0.5,
                                y=0.5,
                                font_size=15,
                                font_color="#f8fafc",
                                showarrow=False,
                            )
                        ],
                    )
                    style_plotly(fig_rounds, height=370)
                    st.plotly_chart(fig_rounds, width="stretch")

        row2_l, row2_r = st.columns(2)
        with row2_l:
            with st.container(border=True):
                st.subheader(":material/equalizer: Difficulty Distribution")
                if diff_mix:
                    df_diff = pd.DataFrame(
                        [
                            {
                                "Difficulty": d,
                                "Count": diff_mix.get(d, {}).get("count", 0),
                                "Percentage": diff_mix.get(d, {}).get("percentage", 0.0),
                            }
                            for d in ["Easy", "Medium", "Hard"]
                        ]
                    )
                    fig_diff = px.bar(
                        df_diff,
                        x="Difficulty",
                        y="Percentage",
                        text=df_diff.apply(lambda r: f"{r['Percentage']:.1f}% ({r['Count']})", axis=1),
                        color="Difficulty",
                        color_discrete_map=DIFF_COLORS,
                        labels={"Percentage": "Share (%)"},
                    )
                    fig_diff.update_traces(textposition="outside", width=0.52)
                    fig_diff.update_layout(
                        showlegend=False,
                        yaxis=dict(range=[0, max(65, df_diff["Percentage"].max() + 14)]),
                    )
                    style_plotly(fig_diff, height=310)
                    st.plotly_chart(fig_diff, width="stretch")

        with row2_r:
            with st.container(border=True):
                st.subheader(":material/timeline: 10-Year Archive Trend (2015–2025)")
                if yearly:
                    df_years = pd.DataFrame(
                        [{"Year": int(yr), "Records": cnt} for yr, cnt in yearly.items()]
                    ).sort_values("Year")
                    fig_years = go.Figure(
                        go.Scatter(
                            x=df_years["Year"],
                            y=df_years["Records"],
                            mode="lines+markers",
                            line=dict(color=accent_color, width=3, shape="spline"),
                            marker=dict(size=8, color=accent_color, line=dict(width=2, color="#ffffff")),
                            fill="tozeroy",
                            fillcolor="rgba(99, 102, 241, 0.18)",
                            hovertemplate="<b>%{x}</b><br>Archived Records: %{y}<extra></extra>",
                        )
                    )
                    fig_years.update_layout(xaxis=dict(dtick=1), yaxis_title="Records")
                    style_plotly(fig_years, height=310)
                    st.plotly_chart(fig_years, width="stretch")

    # ------------------------------------------------------------------
    # VIEW 2: Candidate Feedback Signals
    # ------------------------------------------------------------------
    elif active_view == "💡 Candidate Feedback Signals":
        themes = insights.get("common_feedback_themes", [])
        if not themes:
            st.info("No historical candidate feedback themes available for this slice.")
        else:
            fb_filter = st.pills(
                "Filter Feedback Polarity",
                options=["Side-by-Side", "Selected Strengths", "Rejection Pitfalls"],
                selection_mode="single",
                default="Side-by-Side",
                label_visibility="collapsed",
            )
            pos_themes = [t for t in themes if t.get("outcome_bias") == "selected"]
            neg_themes = [t for t in themes if t.get("outcome_bias") != "selected"]

            def _render_theme_cards(items: list[dict[str, Any]], css_cls: str, bar_color: str) -> None:
                for item in items:
                    pct = float(item.get("percentage", 0))
                    cnt = int(item.get("count", 0))
                    bar_w = min(100, max(8, pct * 2.3))
                    st.markdown(
                        f"""
                        <div class="{css_cls}">
                            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.35rem;">
                                <span style="font-weight:700; font-size:0.84rem; color:{bar_color};">{cnt} archived reports</span>
                                <span style="font-weight:600; font-size:0.82rem; opacity:0.85;">{pct:.1f}% frequency</span>
                            </div>
                            <div style="font-size:0.94rem; line-height:1.48; margin-bottom:0.55rem;">{html.escape(item['theme'])}</div>
                            <div style="height:6px; border-radius:999px; background:rgba(148,163,184,0.18); overflow:hidden;">
                                <div style="width:{bar_w:.1f}%; height:100%; background:{bar_color}; border-radius:999px;"></div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            if fb_filter == "Selected Strengths":
                _render_theme_cards(pos_themes, "fb-card-pos", "#10b981")
            elif fb_filter == "Rejection Pitfalls":
                _render_theme_cards(neg_themes, "fb-card-neg", "#f59e0b")
            else:
                fc1, fc2 = st.columns(2)
                with fc1:
                    st.markdown("#### :material/check_circle: What Won Offers")
                    _render_theme_cards(pos_themes, "fb-card-pos", "#10b981")
                with fc2:
                    st.markdown("#### :material/warning: What Triggered Rejections")
                    _render_theme_cards(neg_themes, "fb-card-neg", "#f59e0b")

    # ------------------------------------------------------------------
    # VIEW 3: Question Bank & Interactive AI Drill
    # ------------------------------------------------------------------
    elif active_view.startswith("🔍 Question Bank"):
        if not all_questions:
            st.info("No archived questions found for this company/role slice.")
        else:
            available_rounds = sorted({q["round_type"] for q in all_questions})
            available_diffs = [
                d for d in ["Easy", "Medium", "Hard"] if any(q["difficulty"] == d for q in all_questions)
            ]
            min_yr = min(q["year"] for q in all_questions)
            max_yr = max(q["year"] for q in all_questions)

            with st.container(border=True):
                f1, f2 = st.columns([1.5, 1.0])
                with f1:
                    search_kw = st.text_input(
                        "Search Questions, Topics, or Feedback",
                        placeholder="Type SQL, sliding window, STAR, deadlock, B-Tree...",
                    )
                with f2:
                    view_mode = st.segmented_control(
                        "Layout",
                        options=["Interactive Cards + AI Drill", "Data Grid"],
                        default="Interactive Cards + AI Drill",
                    )

                p1, p2, p3 = st.columns([1.3, 1.0, 1.2])
                with p1:
                    chosen_rounds = st.pills(
                        "Rounds",
                        options=available_rounds,
                        selection_mode="multi",
                        default=available_rounds,
                    )
                with p2:
                    chosen_diffs = st.pills(
                        "Difficulty",
                        options=available_diffs,
                        selection_mode="multi",
                        default=available_diffs,
                    )
                with p3:
                    if min_yr < max_yr:
                        yr_range = st.slider(
                            "Year Window",
                            min_value=min_yr,
                            max_value=max_yr,
                            value=(min_yr, max_yr),
                        )
                    else:
                        yr_range = (min_yr, max_yr)

            kw = search_kw.strip().lower()
            rounds_set = set(chosen_rounds or available_rounds)
            diffs_set = set(chosen_diffs or available_diffs)
            filtered = [
                q
                for q in all_questions
                if q["round_type"] in rounds_set
                and q["difficulty"] in diffs_set
                and yr_range[0] <= q["year"] <= yr_range[1]
                and (
                    not kw
                    or kw in q["question"].lower()
                    or kw in q["topic"].lower()
                    or kw in q["role"].lower()
                    or kw in q["candidate_feedback"].lower()
                )
            ]

            st.caption(
                f"Showing **{len(filtered)}** of **{len(all_questions)}** archived questions — "
                "click **Practice with AI** on any card to answer and get graded immediately."
            )

            if not filtered:
                st.warning("No questions match your active filters.")
            elif view_mode == "Data Grid":
                df_q = pd.DataFrame(filtered)[
                    ["year", "role", "round_type", "topic", "difficulty", "outcome", "question"]
                ]
                st.dataframe(
                    df_q,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "year": st.column_config.NumberColumn("Year", format="%d", width="small"),
                        "role": st.column_config.TextColumn("Role", width="medium"),
                        "round_type": st.column_config.TextColumn("Round", width="small"),
                        "topic": st.column_config.TextColumn("Topic", width="medium"),
                        "difficulty": st.column_config.TextColumn("Difficulty", width="small"),
                        "outcome": st.column_config.TextColumn("Archive Outcome", width="small"),
                        "question": st.column_config.TextColumn("Question", width="large"),
                    },
                )
            else:
                for idx, q in enumerate(filtered[:20]):
                    with st.container(border=True):
                        top_row = st.columns([4.2, 1.2], vertical_alignment="center")
                        with top_row[0]:
                            with st.container(horizontal=True, gap="small"):
                                st.badge(q["difficulty"], color=difficulty_badge_color(q["difficulty"]))
                                st.badge(q["round_type"].capitalize(), color=round_badge_color(q["round_type"]))
                                st.badge(q["topic"], color="violet")
                                st.badge(f"{q['year']} · {q['role']}", color="gray")
                        with top_row[1]:
                            if st.button(
                                "Practice with AI",
                                key=f"drill_btn_{selected_company}_{idx}_{q['year']}",
                                icon=":material/psychology:",
                                width="stretch",
                            ):
                                open_practice_drill_dialog(q)

                        st.markdown(f"**{q['question']}**")
                        if q.get("candidate_feedback"):
                            st.caption(f":material/format_quote: *{q['candidate_feedback']}*")

                if len(filtered) > 20:
                    st.caption(
                        f"Showing top 20 of {len(filtered)} matching cards. Switch to **Data Grid** or refine filters to browse all."
                    )

    # ------------------------------------------------------------------
    # VIEW 4: Head-to-Head Benchmark
    # ------------------------------------------------------------------
    else:
        default_compare = [selected_company]
        for candidate in ("Amazon", "TCS", "Zoho", "Microsoft"):
            if candidate in company_names and candidate not in default_compare and len(default_compare) < 3:
                default_compare.append(candidate)

        compare_companies = st.pills(
            "Select 2 to 4 Companies to Benchmark",
            options=company_names,
            selection_mode="multi",
            default=default_compare,
        )

        if not compare_companies or len(compare_companies) < 2:
            st.info("Pick at least 2 company pills above to compare their interview patterns side by side.")
        else:
            chosen = list(compare_companies)[:4]
            comp_stats: dict[str, dict[str, Any]] = {}
            for cname in chosen:
                try:
                    comp_stats[cname] = _cached_insights(cname, "All Roles")
                except APIClientError:
                    pass

            round_rows = []
            diff_rows = []
            summary_rows = []
            for cname, st_data in comp_stats.items():
                rdist = st_data.get("round_distribution", {})
                dmix = st_data.get("difficulty_mix", {})
                tt = st_data.get("top_topics", [])
                for rt in ["programming", "technical", "aptitude", "behavioural", "HR"]:
                    round_rows.append(
                        {
                            "Company": cname,
                            "Round": rt.capitalize(),
                            "Share (%)": rdist.get(rt, {}).get("percentage", 0.0),
                        }
                    )
                for d in ["Easy", "Medium", "Hard"]:
                    diff_rows.append(
                        {
                            "Company": cname,
                            "Difficulty": d,
                            "Share (%)": dmix.get(d, {}).get("percentage", 0.0),
                        }
                    )
                summary_rows.append(
                    {
                        "Company": cname,
                        "Records": st_data.get("total_records", 0),
                        "Selection Rate": st_data.get("selection_rate", 0.0),
                        "Primary Round": next(iter(rdist.keys()), "N/A").capitalize(),
                        "#1 Topic": tt[0]["topic"] if tt else "N/A",
                        "Hard Share": dmix.get("Hard", {}).get("percentage", 0.0),
                    }
                )

            cc1, cc2 = st.columns(2)
            with cc1:
                with st.container(border=True):
                    st.subheader(":material/pie_chart: Round Focus Comparison (%)")
                    fig_cmp_r = px.bar(
                        pd.DataFrame(round_rows),
                        x="Round",
                        y="Share (%)",
                        color="Company",
                        barmode="group",
                        color_discrete_sequence=["#6366f1", "#10b981", "#f59e0b", "#ec4899"],
                    )
                    style_plotly(fig_cmp_r, height=330)
                    st.plotly_chart(fig_cmp_r, width="stretch")

            with cc2:
                with st.container(border=True):
                    st.subheader(":material/whatshot: Difficulty Rigor Comparison (%)")
                    fig_cmp_d = px.bar(
                        pd.DataFrame(diff_rows),
                        x="Difficulty",
                        y="Share (%)",
                        color="Company",
                        barmode="group",
                        color_discrete_sequence=["#6366f1", "#10b981", "#f59e0b", "#ec4899"],
                    )
                    style_plotly(fig_cmp_d, height=330)
                    st.plotly_chart(fig_cmp_d, width="stretch")

            st.dataframe(
                pd.DataFrame(summary_rows),
                width="stretch",
                hide_index=True,
                column_config={
                    "Selection Rate": st.column_config.ProgressColumn(
                        "Selection Rate (%)", min_value=0, max_value=100, format="%.1f%%"
                    ),
                    "Hard Share": st.column_config.ProgressColumn(
                        "Hard Questions (%)", min_value=0, max_value=100, format="%.1f%%"
                    ),
                },
            )


_render_insights_workspace()
