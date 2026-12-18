"""Page 2: Studio-Grade Mock Interview with @st.fragment(run_every='1s') clock, st.popover tools, st.status, and st.write_stream."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Generator

import streamlit as st

FRONTEND_DIR = Path(__file__).resolve().parents[1]
if str(FRONTEND_DIR) not in sys.path:
    sys.path.insert(0, str(FRONTEND_DIR))

from api_client import (
    APIClientError,
    end_session,
    list_companies,
    start_session,
    submit_answer,
)
from ui_theme import (
    difficulty_badge_color,
    render_hero,
    round_badge_color,
)

profile = st.session_state.get("student_profile")
nav_pages = st.session_state.get("_nav_pages", {})

if not profile:
    st.warning("Please sign in on the **Home** page before entering the Mock Interview Studio.")
    st.stop()

try:
    companies_map = list_companies()
except APIClientError as exc:
    st.error(str(exc))
    st.stop()

company_names = sorted(companies_map.keys()) or [profile["target_company"]]

ROUND_FRAMEWORKS: dict[str, list[str]] = {
    "programming": [
        "1. Restate input constraints, data types, and expected output.",
        "2. State a quick brute-force baseline & why it's suboptimal.",
        "3. Walk through your optimal data structure / algorithm step by step.",
        "4. State exact Time Complexity and Space Complexity (Big-O).",
        "5. Trace 2–3 edge cases (empty input, duplicates, negatives, skew).",
    ],
    "technical": [
        "1. Define the core concept accurately in 1–2 crisp sentences.",
        "2. Explain the internal mechanism ('how & why it works under the hood').",
        "3. Compare trade-offs (e.g. latency vs throughput, read vs write cost).",
        "4. Anchor with a concrete real-world system or SQL/code example.",
    ],
    "aptitude": [
        "1. Write down the known quantities and target variable clearly.",
        "2. State the governing formula or logical invariant.",
        "3. Show intermediate calculation steps cleanly so reasoning is auditable.",
        "4. Sanity-check units and boundary values before stating the final answer.",
    ],
    "behavioural": [
        "1. Situation: Set context in 1–2 sentences (team, project, stakes).",
        "2. Task: Clarify YOUR specific responsibility or challenge.",
        "3. Action: Detail 2–3 concrete decisions YOU drove (say 'I', not 'we').",
        "4. Result: Quantify the outcome (metrics, latency drop, delivery impact) + lesson learned.",
    ],
    "HR": [
        "1. Answer directly and positively in the first sentence.",
        "2. Connect your background/projects to this specific company & role.",
        "3. Back claims with a brief, genuine example rather than generic clichés.",
    ],
}

for state_key, default_val in (
    ("active_session", None),
    ("chat_messages", []),
    ("interview_start_ts", None),
    ("question_start_ts", None),
    ("studio_scratchpad", ""),
):
    if state_key not in st.session_state:
        st.session_state[state_key] = default_val


def _stream_words(text: str) -> Generator[str, None, None]:
    """Yield chunks smoothly for `st.write_stream` typewriter presentation."""
    tokens = text.split(" ")
    for i, tok in enumerate(tokens):
        yield tok + (" " if i + 1 < len(tokens) else "")
        time.sleep(0.012)


def _finalize_current_session(session_id: int) -> None:
    with st.status("Finalizing Interview & Running Post-Session Agents...", expanded=True) as status:
        st.write(":material/analytics: **Feedback & Coaching Agent** analyzing transcript against 10-year archive patterns...")
        st.write(":material/trending_up: **Performance Tracking Agent** computing longitudinal deltas & topic heatmap...")
        try:
            report = end_session(session_id)
            st.session_state["latest_session_id"] = session_id
            st.session_state["latest_session_report"] = report
            st.session_state["active_session"] = None
            status.update(label="Coaching Report Ready!", state="complete", expanded=False)
            st.toast("Coaching report generated!", icon=":material/celebration:")
            if "report" in nav_pages:
                st.switch_page(nav_pages["report"])
        except APIClientError as exc:
            status.update(label="Could not finalize session", state="error")
            st.error(f"Could not finalize session: {exc}")


@st.fragment(run_every="1s")
def _live_clock_fragment(enable_timer: bool, session_id: int) -> None:
    """True 1-second live interview clock updating independently without page flicker."""
    if not enable_timer or not st.session_state.get("interview_start_ts"):
        st.metric("Session ID", f"#{session_id}", "Untimed mode", delta_color="off", icon=":material/tag:", border=True)
        return
    now = time.time()
    total_sec = max(0, int(now - st.session_state["interview_start_ts"]))
    q_sec = max(0, int(now - (st.session_state.get("question_start_ts") or now)))
    pace = "Good pace" if q_sec < 150 else ("Wrap up soon" if q_sec < 240 else "Over 4m target")
    d_color = "normal" if q_sec < 150 else ("off" if q_sec < 240 else "inverse")
    st.metric(
        "Live Studio Clock",
        f"{total_sec // 60:02d}:{total_sec % 60:02d}",
        f"This Q: {q_sec // 60:02d}:{q_sec % 60:02d} · {pace}",
        delta_color=d_color,
        icon=":material/timer:",
        border=True,
    )


active = st.session_state.get("active_session")

# ==============================================================================
# PRE-SESSION STUDIO CONFIGURATOR
# ==============================================================================
if active is None:
    render_hero(
        title="Mock Interview Studio",
        eyebrow="Adaptive Company-Calibrated Simulation",
        subtitle=(
            "Configure your target company, interview depth, and follow-up rigor. "
            "Our Retrieval, Planning, Mock Interviewer, and Rubric Evaluation agents run a realistic Easy → Hard loop."
        ),
    )

    with st.container(border=True):
        st.subheader(":material/tune: Session Configuration")
        c1, c2 = st.columns(2)
        with c1:
            prefill_comp = st.session_state.get("prefill_interview_company") or profile["target_company"]
            default_comp = prefill_comp if prefill_comp in company_names else company_names[0]
            chosen_company = st.selectbox(
                "Target Company",
                options=company_names,
                index=company_names.index(default_comp),
            )
            roles_list = companies_map.get(chosen_company) or [profile["target_role"]]
            prefill_role = st.session_state.get("prefill_interview_role") or profile["target_role"]
            default_role = prefill_role if prefill_role in roles_list else roles_list[0]
            chosen_role = st.selectbox("Target Role", options=roles_list, index=roles_list.index(default_role))

        with c2:
            preset = st.segmented_control(
                "Interview Length Preset",
                options=["⚡ Sprint (3 Qs)", "🎯 Standard (5 Qs)", "🏛️ Full Loop (8 Qs)"],
                default="🎯 Standard (5 Qs)",
            )
            num_questions = {"⚡ Sprint (3 Qs)": 3, "🎯 Standard (5 Qs)": 5, "🏛️ Full Loop (8 Qs)": 8}.get(
                preset or "🎯 Standard (5 Qs)", 5
            )

            rigor = st.segmented_control(
                "Adaptive Follow-up Probes",
                options=["0 · None", "1 · Standard Probe", "2 · Deep Bar-Raiser"],
                default="1 · Standard Probe",
            )
            max_followups = int((rigor or "1")[0])

        t1, t2 = st.columns(2)
        with t1:
            enable_timer = st.toggle("Live Second-by-Second Studio Clock", value=True)
        with t2:
            show_live_score = st.toggle("Show Instant 5-Axis Rubric Score After Each Turn", value=True)

        st.write("")
        if st.button(
            f"Launch {chosen_company} ({chosen_role}) Interview",
            type="primary",
            icon=":material/rocket_launch:",
            width="stretch",
        ):
            with st.status(f"Orchestrating {chosen_company} Interview Pipeline...", expanded=True) as status:
                st.write(
                    f":material/manage_search: **Question Retrieval Agent** searching 10-year `{chosen_company}` archive in ChromaDB..."
                )
                st.write(
                    ":material/format_list_numbered: **Interview Planning Agent** structuring Easy → Medium → Hard rounds..."
                )
                st.write(
                    f":material/record_voice_over: **Mock Interview Agent** adopting `{chosen_company}` interviewer persona..."
                )
                try:
                    started = start_session(
                        student_id=profile["student_id"],
                        company=chosen_company,
                        role=chosen_role,
                        num_questions=num_questions,
                        max_followups=max_followups,
                    )
                    started["enable_timer"] = enable_timer
                    started["show_live_score"] = show_live_score
                    started["interview_complete"] = False
                    st.session_state["active_session"] = started
                    st.session_state["studio_scratchpad"] = ""
                    st.session_state["chat_messages"] = [
                        {
                            "role": "assistant",
                            "content": started["interviewer_message"],
                            "unstreamed": True,
                        }
                    ]
                    now = time.time()
                    st.session_state["interview_start_ts"] = now
                    st.session_state["question_start_ts"] = now
                    status.update(label="Studio Ready!", state="complete", expanded=False)
                    st.rerun()
                except APIClientError as exc:
                    status.update(label="Launch failed", state="error")
                    st.error(f"Unable to start session: {exc}")

    if st.session_state.get("latest_session_id"):
        with st.container(border=True):
            lc1, lc2 = st.columns([3, 1], vertical_alignment="center")
            with lc1:
                st.markdown(
                    f":material/assignment_turned_in: **Last Completed Session:** `#{st.session_state['latest_session_id']}` — "
                    "your radar breakdown and archive-grounded coaching report are saved."
                )
            with lc2:
                if st.button("Open Latest Report", icon=":material/assessment:", width="stretch"):
                    if "report" in nav_pages:
                        st.switch_page(nav_pages["report"])
    st.stop()

# ==============================================================================
# ACTIVE INTERVIEW STUDIO
# ==============================================================================
q_num = active.get("question_number", 1)
total_q = max(1, active.get("total_questions", 1))
is_followup = active.get("is_followup", False)
interview_done = active.get("interview_complete", False)
curr_q = active.get("current_question") or {}
plan = active.get("plan") or {}
progress_ratio = 1.0 if interview_done else min(1.0, (q_num - 1) / total_q)

# Studio Header KPI & Live Timer Strip
h1, h2, h3 = st.columns([1.8, 1.0, 1.1], vertical_alignment="center")
with h1:
    with st.container(border=True):
        st.markdown(f"#### :material/apartment: {active['company']} · {active['role']}")
        with st.container(horizontal=True, gap="small"):
            if interview_done:
                st.badge("All Questions Complete", color="green", icon=":material/check_circle:")
            else:
                if is_followup:
                    st.badge("Adaptive Follow-up Probe", color="orange", icon=":material/psychology_alt:")
                else:
                    st.badge(f"Question {q_num} of {total_q}", color="primary", icon=":material/help:")
                if curr_q:
                    st.badge(
                        curr_q.get("round_type", "technical").capitalize(),
                        color=round_badge_color(curr_q.get("round_type", "technical")),
                    )
                    st.badge(curr_q.get("topic", "General"), color="violet")
                    st.badge(
                        curr_q.get("difficulty", "Medium"),
                        color=difficulty_badge_color(curr_q.get("difficulty", "Medium")),
                    )

with h2:
    st.metric(
        "Progress",
        f"{min(q_num, total_q)} / {total_q}",
        f"{int(progress_ratio * 100)}% completed",
        delta_color="off",
        icon=":material/donut_large:",
        border=True,
    )

with h3:
    _live_clock_fragment(bool(active.get("enable_timer")), int(active["session_id"]))

st.progress(progress_ratio)

# Floating Studio Toolkit Bar (Popovers + End Session CTA)
tb1, tb2, tb3, tb4 = st.columns([1.1, 1.1, 1.1, 1.1])
with tb1:
    with st.popover("Scratchpad & Code Draft", icon=":material/edit_note:", width="stretch"):
        st.markdown("**Working Scratchpad** *(persists across turns — not graded until pasted)*")
        st.text_area(
            "Draft pseudocode, SQL, complexity notes, or STAR bullets",
            key="studio_scratchpad",
            height=200,
            placeholder="e.g. Time: O(N), Space: O(N)\nEdge cases: empty array, k=0, negatives...",
        )

with tb2:
    with st.popover("Session Roadmap", icon=":material/route:", width="stretch"):
        if plan.get("coaching_note"):
            st.info(plan["coaching_note"], icon=":material/auto_awesome:")
        for pq in plan.get("questions", []):
            idx = pq["index"] + 1
            if interview_done or idx < q_num:
                icon_str = "✅"
            elif idx == q_num:
                icon_str = "🔵"
            else:
                icon_str = "⚪"
            st.markdown(
                f"{icon_str} **Q{idx}** · `{pq['round_type'].capitalize()}` · *{pq['topic']}* (**{pq['difficulty']}**)"
            )

with tb3:
    with st.popover("Answer Framework", icon=":material/lightbulb:", width="stretch"):
        rt = curr_q.get("round_type", "technical")
        st.markdown(f"**Recommended Structure for `{rt.capitalize()}` Rounds**")
        for step_line in ROUND_FRAMEWORKS.get(rt, ROUND_FRAMEWORKS["technical"]):
            st.caption(step_line)

with tb4:
    if st.button(
        "End & Generate Report",
        type="primary" if interview_done else "secondary",
        icon=":material/flag:",
        width="stretch",
    ):
        _finalize_current_session(active["session_id"])

st.divider()

# Chat Transcript Window
for idx, msg in enumerate(st.session_state["chat_messages"]):
    avatar_icon = ":material/record_voice_over:" if msg["role"] == "assistant" else ":material/person:"
    with st.chat_message(msg["role"], avatar=avatar_icon):
        if msg["role"] == "assistant" and msg.get("unstreamed"):
            st.write_stream(_stream_words(msg["content"]))
            msg["unstreamed"] = False
        else:
            st.markdown(msg["content"])

        if msg.get("evaluation") and active.get("show_live_score"):
            ev = msg["evaluation"]
            score = float(ev["overall_score"])
            b_color = "green" if score >= 7.0 else ("orange" if score >= 4.5 else "red")
            with st.expander(
                f"Turn Rubric Breakdown — {score:.2f} / 10",
                expanded=False,
                icon=":material/fact_check:",
            ):
                with st.container(horizontal=True, vertical_alignment="center"):
                    st.badge(f"Overall: {score:.2f} / 10", color=b_color, icon=":material/grade:")
                    st.caption("Rate how helpful this evaluation felt:")
                    st.feedback("thumbs", key=f"turn_fb_{active['session_id']}_{idx}")

                sc1, sc2, sc3, sc4, sc5 = st.columns(5)
                sc1.metric("Technical", f"{ev['technical_accuracy']}/10", border=True)
                sc2.metric("Problem Solving", f"{ev['problem_solving']}/10", border=True)
                sc3.metric("Concepts", f"{ev['conceptual_understanding']}/10", border=True)
                sc4.metric("Communication", f"{ev['communication']}/10", border=True)
                sc5.metric("Confidence", f"{ev['confidence_clarity']}/10", border=True)
                st.info(f"**Evaluator Critique:** {ev['justification']}", icon=":material/gavel:")
                st.success(f"**Model Answer Blueprint:** {ev['model_answer_hint']}", icon=":material/lightbulb:")

if interview_done:
    st.success("All planned interview questions have been completed!", icon=":material/celebration:")
    if st.button(
        "Generate Archive-Grounded Coaching Report Now",
        type="primary",
        icon=":material/auto_awesome:",
        width="stretch",
    ):
        _finalize_current_session(active["session_id"])
else:
    user_answer = st.chat_input(
        "Type your answer clearly (walk through approach, complexity/trade-offs, or STAR actions & metrics)..."
    )
    if user_answer:
        st.session_state["chat_messages"].append({"role": "user", "content": user_answer})
        with st.chat_message("user", avatar=":material/person:"):
            st.markdown(user_answer)

        with st.status("Evaluating Answer & Deciding Next Interviewer Turn...", expanded=True) as status:
            st.write(":material/gavel: **Response Evaluation Agent** scoring 5 rubric dimensions...")
            st.write(f":material/psychology_alt: **Mock Interview Agent** checking `{active['company']}` follow-up depth...")
            try:
                resp = submit_answer(active["session_id"], user_answer)
                status.update(label="Turn evaluated!", state="complete", expanded=False)
            except APIClientError as exc:
                status.update(label="Submission failed", state="error")
                st.error(f"Error submitting answer: {exc}")
                st.stop()

        if resp.get("evaluation"):
            st.session_state["chat_messages"][-1]["evaluation"] = resp["evaluation"]

        st.session_state["chat_messages"].append(
            {
                "role": "assistant",
                "content": resp["interviewer_message"],
                "unstreamed": True,
            }
        )
        active["is_followup"] = resp.get("is_followup", False)
        active["interview_complete"] = resp.get("interview_complete", False)
        active["current_question"] = resp.get("current_question")
        active["question_number"] = resp.get("question_number", q_num)
        st.session_state["question_start_ts"] = time.time()

        if active["interview_complete"]:
            _finalize_current_session(active["session_id"])
            if st.session_state.get("active_session") is not None:
                st.rerun()
        else:
            st.rerun()
