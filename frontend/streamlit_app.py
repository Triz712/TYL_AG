"""Main Streamlit 1.68 router with auth-gated dynamic navigation and Material icons."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

FRONTEND_DIR = Path(__file__).resolve().parent
if str(FRONTEND_DIR) not in sys.path:
    sys.path.insert(0, str(FRONTEND_DIR))

from api_client import render_sidebar_profile
from ui_theme import inject_global_styles, render_floating_chatbot

st.set_page_config(
    page_title="Company-Smart Mock Interview Coach",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_global_styles()

is_signed_in = bool(st.session_state.get("student_profile"))

home_page = st.Page(
    str(FRONTEND_DIR / "pages" / "0_Home.py"),
    title="Launchpad" if is_signed_in else "Home & Sign In",
    icon=":material/rocket_launch:" if is_signed_in else ":material/home:",
    default=True,
)
insights_page = st.Page(
    str(FRONTEND_DIR / "pages" / "1_Company_Insights.py"),
    title="Company Insights",
    icon=":material/analytics:",
)
interview_page = st.Page(
    str(FRONTEND_DIR / "pages" / "2_Mock_Interview.py"),
    title="Mock Interview Studio",
    icon=":material/mic:",
)
report_page = st.Page(
    str(FRONTEND_DIR / "pages" / "3_Session_Report.py"),
    title="Session Report",
    icon=":material/assessment:",
)
progress_page = st.Page(
    str(FRONTEND_DIR / "pages" / "4_Progress_Dashboard.py"),
    title="Progress Dashboard",
    icon=":material/trending_up:",
)

st.session_state["_nav_pages"] = {
    "home": home_page,
    "insights": insights_page,
    "interview": interview_page,
    "report": report_page,
    "progress": progress_page,
}

if is_signed_in:
    pg = st.navigation(
        {
            "Explore": [home_page, insights_page],
            "Interview Studio": [interview_page, report_page, progress_page],
        }
    )
else:
    pg = st.navigation(
        {
            "Get Started": [home_page, insights_page],
        }
    )

render_sidebar_profile()
render_floating_chatbot()
pg.run()
