"""CrewAI multi-agent orchestration package for Company-Smart Mock Interview Coach."""

from __future__ import annotations

import os
from pathlib import Path

from app.core.config import PROJECT_ROOT

# Disable CrewAI anonymous telemetry & cloud tracing so local runs stay quiet and private
os.environ.setdefault("CREWAI_TELEMETRY_OPT_OUT", "true")
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")


def _ensure_writable_crewai_storage() -> None:
    """Ensure CrewAI's local storage directory is writable in restricted/CI/sandbox environments."""
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        probe = Path(local_app) / "crewai" / "credentials"
        test_file = probe / ".probe"
        try:
            probe.mkdir(parents=True, exist_ok=True)
            test_file.write_text("ok", encoding="utf-8")
            test_file.unlink(missing_ok=True)
            return
        except OSError:
            pass

    fallback_root = PROJECT_ROOT / "data" / "crewai_runtime"
    fallback_root.mkdir(parents=True, exist_ok=True)
    os.environ["LOCALAPPDATA"] = str(fallback_root)
    os.environ.setdefault("CREWAI_STORAGE_DIR", str(fallback_root))


def is_crewai_available() -> bool:
    """Return True if the `crewai` package is installed and importable."""
    try:
        _ensure_writable_crewai_storage()
        import crewai  # noqa: F401

        return True
    except Exception:
        return False
