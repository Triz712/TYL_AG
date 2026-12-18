"""HTTP client wrapper and modern Streamlit 1.68 sidebar controller."""

from __future__ import annotations

import os
from typing import Any

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")


class APIClientError(RuntimeError):
    """Raised when the FastAPI backend returns an error or cannot be reached."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def _request(
    method: str,
    path: str,
    json_body: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
    timeout: int = 90,
) -> Any:
    url = f"{API_BASE_URL}{path}"
    try:
        resp = requests.request(
            method=method,
            url=url,
            json=json_body,
            params=params,
            timeout=timeout,
        )
    except requests.RequestException as exc:
        raise APIClientError(
            f"Could not connect to FastAPI backend at {API_BASE_URL}. "
            f"Make sure the backend server is running. ({exc})"
        ) from exc

    if resp.status_code >= 400:
        detail = resp.text
        try:
            payload = resp.json()
            if isinstance(payload, dict) and "detail" in payload:
                detail = str(payload["detail"])
        except Exception:
            pass
        raise APIClientError(detail, status_code=resp.status_code)

    if resp.headers.get("content-type", "").startswith("application/json"):
        return resp.json()
    return resp.content


def get_health() -> dict[str, Any]:
    return _request("GET", "/health", timeout=10)


def set_orchestration_engine(engine: str) -> dict[str, Any]:
    return _request("POST", "/api/system/engine", json_body={"engine": engine}, timeout=10)


def list_companies() -> dict[str, list[str]]:
    data = _request("GET", "/api/companies", timeout=15)
    return data.get("companies", {})


def upsert_profile(payload: dict[str, Any]) -> dict[str, Any]:
    return _request("POST", "/api/profiles", json_body=payload)


def get_profile_by_email(email: str) -> dict[str, Any]:
    return _request("GET", f"/api/profiles/by-email/{email}")


def get_profile(student_id: int) -> dict[str, Any]:
    return _request("GET", f"/api/profiles/{student_id}")


def get_company_insights(company: str, role: str | None = None) -> dict[str, Any]:
    params: dict[str, Any] = {"company": company}
    if role and role != "All Roles":
        params["role"] = role
    return _request("GET", "/api/insights", params=params)


def get_company_questions(company: str, role: str | None = None) -> list[dict[str, Any]]:
    params: dict[str, Any] = {"company": company}
    if role and role != "All Roles":
        params["role"] = role
    data = _request("GET", "/api/insights/questions", params=params)
    return data.get("questions", [])


def evaluate_practice_answer(
    company: str,
    role: str,
    round_type: str,
    topic: str,
    difficulty: str,
    question: str,
    answer: str,
) -> dict[str, Any]:
    return _request(
        "POST",
        "/api/practice/evaluate",
        json_body={
            "company": company,
            "role": role,
            "round_type": round_type,
            "topic": topic,
            "difficulty": difficulty,
            "question": question,
            "answer": answer,
        },
        timeout=90,
    )


def ask_chatbot(
    message: str,
    history: list[dict[str, str]] | None = None,
    student_id: int | None = None,
    company: str | None = None,
) -> dict[str, Any]:
    return _request(
        "POST",
        "/api/chat",
        json_body={
            "message": message,
            "history": history or [],
            "student_id": student_id,
            "company": company,
        },
        timeout=90,
    )


def start_session(
    student_id: int,
    company: str | None = None,
    role: str | None = None,
    num_questions: int = 6,
    max_followups: int = 1,
) -> dict[str, Any]:
    return _request(
        "POST",
        "/api/sessions/start",
        json_body={
            "student_id": student_id,
            "company": company,
            "role": role,
            "num_questions": num_questions,
            "max_followups": max_followups,
        },
        timeout=120,
    )


def submit_answer(session_id: int, answer: str) -> dict[str, Any]:
    return _request(
        "POST",
        f"/api/sessions/{session_id}/answer",
        json_body={"answer": answer},
        timeout=120,
    )


def end_session(session_id: int) -> dict[str, Any]:
    return _request("POST", f"/api/sessions/{session_id}/end", timeout=120)


def get_session_report(session_id: int) -> dict[str, Any]:
    return _request("GET", f"/api/sessions/{session_id}")


def get_student_progress(student_id: int) -> dict[str, Any]:
    return _request("GET", f"/api/progress/{student_id}")


def download_progress_report(student_id: int, fmt: str = "markdown") -> bytes:
    return _request("GET", f"/api/progress/{student_id}/report", params={"format": fmt})


@st.cache_data(ttl=120, show_spinner=False)
def _cached_companies_map() -> dict[str, list[str]]:
    return list_companies()


def render_sidebar_profile() -> dict[str, Any] | None:
    """Render polished sidebar profile card, live Target switcher, modal edit button, and AI status popover."""
    with st.sidebar:
        st.markdown("### :material/school: Company-Smart Coach")
        profile = st.session_state.get("student_profile")
        if profile:
            with st.container(border=True):
                st.markdown(f"**{profile['name']}**")
                st.caption(profile["email"])
                with st.container(horizontal=True, gap="small"):
                    st.badge(f"CGPA {profile['cgpa']}", color="green", icon=":material/grade:")
                    for sk in (profile.get("skills") or [])[:3]:
                        st.badge(sk, color="blue")

            try:
                companies_map = _cached_companies_map()
            except APIClientError:
                companies_map = {}

            company_options = sorted(companies_map.keys()) if companies_map else [profile["target_company"]]
            if profile["target_company"] not in company_options:
                company_options.insert(0, profile["target_company"])

            comp_key = f"sidebar_target_company_{profile['student_id']}"
            role_key = f"sidebar_target_role_{profile['student_id']}"

            def _sync_target_change(changed: str) -> None:
                curr = st.session_state.get("student_profile")
                if not curr:
                    return
                new_company = st.session_state.get(comp_key, curr["target_company"])
                valid_roles = list(companies_map.get(new_company) or [curr["target_role"]])
                if changed == "company":
                    new_role = curr["target_role"] if curr["target_role"] in valid_roles else valid_roles[0]
                    st.session_state[role_key] = new_role
                else:
                    new_role = st.session_state.get(role_key, valid_roles[0])

                updated_payload = {
                    "name": curr["name"],
                    "email": curr["email"],
                    "branch": curr["branch"],
                    "cgpa": float(curr["cgpa"]),
                    "skills": curr.get("skills", []),
                    "interests": curr.get("interests", []),
                    "target_company": new_company,
                    "target_role": new_role,
                }
                try:
                    saved = upsert_profile(updated_payload)
                    st.session_state["student_profile"] = saved
                    st.session_state["prefill_interview_company"] = new_company
                    st.session_state["prefill_interview_role"] = new_role
                    st.toast(f"Target updated to {new_company} · {new_role}", icon=":material/sync:")
                except APIClientError as exc:
                    st.session_state["sidebar_target_error"] = str(exc)

            if comp_key not in st.session_state or st.session_state[comp_key] not in company_options:
                st.session_state[comp_key] = profile["target_company"]

            st.selectbox(
                "Target Company",
                options=company_options,
                key=comp_key,
                on_change=_sync_target_change,
                args=("company",),
            )

            active_company = st.session_state[comp_key]
            role_options = list(companies_map.get(active_company) or [profile["target_role"]])
            if role_key not in st.session_state or st.session_state[role_key] not in role_options:
                st.session_state[role_key] = (
                    profile["target_role"] if profile["target_role"] in role_options else role_options[0]
                )

            st.selectbox(
                "Target Role",
                options=role_options,
                key=role_key,
                on_change=_sync_target_change,
                args=("role",),
            )

            if st.session_state.get("sidebar_target_error"):
                st.error(st.session_state.pop("sidebar_target_error"))

            profile = st.session_state.get("student_profile", profile)

            b1, b2 = st.columns(2)
            with b1:
                if st.button("Edit", icon=":material/edit:", width="stretch", help="Edit full profile"):
                    from ui_theme import open_edit_profile_dialog

                    open_edit_profile_dialog()
            with b2:
                if st.button("Sign Out", icon=":material/logout:", width="stretch"):
                    for key in (
                        "student_profile",
                        "active_session",
                        "chat_messages",
                        "latest_session_id",
                        "prefill_interview_company",
                        "prefill_interview_role",
                        comp_key,
                        role_key,
                    ):
                        st.session_state.pop(key, None)
                    st.rerun()
        else:
            st.info("Sign in on **Home** to unlock Mock Interview, Session Report, and Progress analytics.", icon=":material/lock_open:")

        st.divider()
        try:
            health = get_health()
            provider = health.get("llm_provider", "unknown")
            engine = health.get("orchestration_engine", "crewai")
            crew_ok = bool(health.get("crewai_available", False))
            records = health.get("vector_store_records", 0)
            with st.container(horizontal=True, gap="small"):
                st.badge(
                    "CrewAI" if engine == "crewai" else "LangChain",
                    color="primary" if engine == "crewai" else "blue",
                    icon=":material/groups:" if engine == "crewai" else ":material/link:",
                )
                if provider == "mock":
                    st.badge("Mock LLM", color="orange", icon=":material/science:")
                else:
                    st.badge(provider.upper(), color="green", icon=":material/bolt:")
                st.badge(f"{records}", color="violet", icon=":material/database:")

            with st.popover("Engine & RAG Telemetry", icon=":material/memory:", width="stretch"):
                st.markdown("**Multi-Agent Runtime Switcher**")
                chosen_engine = st.segmented_control(
                    "Active Orchestrator",
                    options=["crewai", "langchain"] if crew_ok else ["langchain"],
                    default=engine if (engine != "crewai" or crew_ok) else "langchain",
                    format_func=lambda e: "CrewAI Crews" if e == "crewai" else "LangChain Direct",
                    key="sidebar_engine_toggle",
                )
                if chosen_engine and chosen_engine != engine:
                    try:
                        set_orchestration_engine(chosen_engine)
                        st.toast(f"Switched orchestrator to {chosen_engine.upper()}!", icon=":material/swap_horiz:")
                        st.rerun()
                    except APIClientError as exc:
                        st.error(str(exc))

                st.caption(f"- **Active Crew Engine:** `{engine.upper()}`")
                st.caption(f"- **Active LLM Provider:** `{provider}`")
                st.caption(f"- **ChromaDB Archive:** `{records}` records (`all-MiniLM-L6-v2`)")
                st.caption("- **Persistence:** SQLite (`SQLAlchemy 2.x`)")
        except APIClientError:
            st.badge("Backend Offline", color="red", icon=":material/cloud_off:")

        # Bottom clearance so the floating bottom-left AI Coach popup never overlaps sidebar controls
        st.markdown("<div style='height: 3.6rem;'></div>", unsafe_allow_html=True)
    return st.session_state.get("student_profile")
