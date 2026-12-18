"""Ingest historical interview CSV/JSON files into ChromaDB and compute company analytics."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import configure_logging, get_settings
from app.core.db import CompanyAnalyticsRecord, DatabaseManager, get_db_manager
from app.core.vectorstore import InterviewVectorStore

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = {
    "year",
    "company",
    "role",
    "round_type",
    "question",
    "topic",
    "difficulty",
    "candidate_feedback",
    "outcome",
}

VALID_ROUND_TYPES = {
    "technical": "technical",
    "aptitude": "aptitude",
    "programming": "programming",
    "coding": "programming",
    "hr": "HR",
    "behavioural": "behavioural",
    "behavioral": "behavioural",
}

VALID_DIFFICULTIES = {
    "easy": "Easy",
    "medium": "Medium",
    "hard": "Hard",
}


def normalize_record(raw: dict[str, Any], source_file: str, row_num: int) -> dict[str, Any] | None:
    """Validate and normalize a single interview archive record."""
    lowered = {str(k).strip().lower(): v for k, v in raw.items() if k is not None}
    missing = REQUIRED_COLUMNS - set(lowered.keys())
    if missing:
        raise ValueError(f"{source_file} row {row_num} missing required columns: {sorted(missing)}")

    question = str(lowered.get("question") or "").strip()
    company = str(lowered.get("company") or "").strip()
    role = str(lowered.get("role") or "").strip()
    if not question or not company or not role:
        logger.warning("Skipping incomplete row %d in %s", row_num, source_file)
        return None

    try:
        year = int(str(lowered["year"]).strip())
    except ValueError:
        logger.warning("Invalid year at row %d in %s; defaulting to 2024", row_num, source_file)
        year = 2024

    rt_raw = str(lowered.get("round_type") or "technical").strip().lower()
    round_type = VALID_ROUND_TYPES.get(rt_raw, "technical")

    diff_raw = str(lowered.get("difficulty") or "Medium").strip().lower()
    difficulty = VALID_DIFFICULTIES.get(diff_raw, "Medium")

    outcome_raw = str(lowered.get("outcome") or "selected").strip().lower()
    outcome = "selected" if "select" in outcome_raw else "rejected"

    topic = str(lowered.get("topic") or "General").strip()
    feedback = str(lowered.get("candidate_feedback") or "").strip()

    stable_key = f"{source_file}|{row_num}|{year}|{company}|{role}|{round_type}|{question[:80]}"
    record_id = hashlib.sha1(stable_key.encode("utf-8")).hexdigest()[:16]

    return {
        "id": f"rec_{record_id}",
        "year": year,
        "company": company,
        "role": role,
        "round_type": round_type,
        "question": question,
        "topic": topic,
        "difficulty": difficulty,
        "candidate_feedback": feedback,
        "outcome": outcome,
        "source_file": source_file,
    }


def load_archive_records(archive_dir: Path) -> list[dict[str, Any]]:
    """Load and normalize all CSV and JSON archive files from `archive_dir`."""
    if not archive_dir.exists():
        raise FileNotFoundError(f"Archive directory does not exist: {archive_dir}")

    records: list[dict[str, Any]] = []
    files = sorted(
        p for p in archive_dir.iterdir() if p.is_file() and p.suffix.lower() in {".csv", ".json"}
    )
    if not files:
        logger.warning("No CSV or JSON archive files found in %s", archive_dir)
        return []

    for path in files:
        logger.info("Reading archive file: %s", path.name)
        if path.suffix.lower() == ".csv":
            with path.open("r", encoding="utf-8-sig", newline="") as fh:
                reader = csv.DictReader(fh)
                for idx, row in enumerate(reader, start=1):
                    rec = normalize_record(row, path.name, idx)
                    if rec:
                        records.append(rec)
        else:
            with path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
                if isinstance(data, dict) and "records" in data:
                    data = data["records"]
                if not isinstance(data, list):
                    raise ValueError(f"JSON archive {path.name} must contain a list of objects.")
                for idx, row in enumerate(data, start=1):
                    rec = normalize_record(row, path.name, idx)
                    if rec:
                        records.append(rec)

    logger.info("Loaded %d valid archive records from %d file(s).", len(records), len(files))
    return records


def _clean_feedback_theme(feedback: str) -> str:
    """Strip leading `[year role | topic]` prefix so recurring feedback patterns aggregate cleanly."""
    return re.sub(r"^\[[^\]]+\]\s*", "", feedback or "").strip()


def compute_group_analytics(records: list[dict[str, Any]], company: str, role: str = "") -> dict[str, Any]:
    """Compute company- or company+role-level interview analytics."""
    total = len(records)
    if total == 0:
        return {}

    topic_counts = Counter(r["topic"] for r in records)
    round_counts = Counter(r["round_type"] for r in records)
    diff_counts = Counter(r["difficulty"] for r in records)
    outcome_counts = Counter(r["outcome"] for r in records)
    year_counts = Counter(r["year"] for r in records)
    roles_available = sorted({r["role"] for r in records})

    theme_counter: Counter[tuple[str, str]] = Counter()
    for r in records:
        cleaned = _clean_feedback_theme(r["candidate_feedback"])
        if cleaned:
            theme_counter[(cleaned, r["outcome"])] += 1

    feedback_themes = [
        {
            "theme": theme,
            "outcome_bias": outcome_bias,
            "count": count,
            "percentage": round((count / total) * 100, 1),
        }
        for (theme, outcome_bias), count in theme_counter.most_common(10)
    ]

    # Representative frequent questions (most recent first per top topic)
    recent_sorted = sorted(records, key=lambda r: r["year"], reverse=True)
    seen_q: set[str] = set()
    sample_questions: list[dict[str, Any]] = []
    for r in recent_sorted:
        if r["question"] not in seen_q:
            seen_q.add(r["question"])
            sample_questions.append(
                {
                    "year": r["year"],
                    "role": r["role"],
                    "round_type": r["round_type"],
                    "topic": r["topic"],
                    "difficulty": r["difficulty"],
                    "question": r["question"],
                }
            )
        if len(sample_questions) >= 12:
            break

    return {
        "company": company,
        "role": role or "All Roles",
        "total_records": total,
        "year_range": [min(year_counts), max(year_counts)],
        "selection_rate": round((outcome_counts.get("selected", 0) / total) * 100, 1),
        "roles_available": roles_available,
        "top_topics": [
            {
                "topic": topic,
                "count": count,
                "percentage": round((count / total) * 100, 1),
            }
            for topic, count in topic_counts.most_common(12)
        ],
        "round_distribution": {
            rt: {"count": cnt, "percentage": round((cnt / total) * 100, 1)}
            for rt, cnt in round_counts.most_common()
        },
        "difficulty_mix": {
            diff: {"count": diff_counts.get(diff, 0), "percentage": round((diff_counts.get(diff, 0) / total) * 100, 1)}
            for diff in ["Easy", "Medium", "Hard"]
        },
        "yearly_volume": {str(yr): year_counts[yr] for yr in sorted(year_counts)},
        "common_feedback_themes": feedback_themes,
        "sample_questions": sample_questions,
    }


def compute_all_analytics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute company-wide and per-(company, role) analytics dictionaries."""
    by_company: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_company_role: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

    for rec in records:
        by_company[rec["company"]].append(rec)
        by_company_role[(rec["company"], rec["role"])].append(rec)

    companies_summary: dict[str, Any] = {}
    for company, comp_records in sorted(by_company.items()):
        overall = compute_group_analytics(comp_records, company=company, role="")
        roles_map: dict[str, Any] = {}
        for role in overall["roles_available"]:
            role_records = by_company_role[(company, role)]
            roles_map[role] = compute_group_analytics(role_records, company=company, role=role)
        companies_summary[company] = {
            "overall": overall,
            "by_role": roles_map,
        }

    return {
        "total_records": len(records),
        "companies": sorted(by_company.keys()),
        "data": companies_summary,
    }


def persist_analytics_to_db(analytics: dict[str, Any], db_manager: DatabaseManager) -> int:
    """Save computed company and company+role analytics to SQLite."""
    saved = 0
    with db_manager.get_session() as db:
        db.query(CompanyAnalyticsRecord).delete()
        for company, payload in analytics["data"].items():
            overall = payload["overall"]
            db.add(
                CompanyAnalyticsRecord(
                    company=company,
                    role="",
                    total_records=overall["total_records"],
                    analytics_json=json.dumps(overall),
                )
            )
            saved += 1
            for role, role_stats in payload["by_role"].items():
                db.add(
                    CompanyAnalyticsRecord(
                        company=company,
                        role=role,
                        total_records=role_stats["total_records"],
                        analytics_json=json.dumps(role_stats),
                    )
                )
                saved += 1
        db.commit()
    logger.info("Persisted %d analytics rows to SQLite.", saved)
    return saved


def build_embedding_document(rec: dict[str, Any]) -> str:
    """Construct rich semantic text combining question, topic, company, role, and feedback."""
    return (
        f"Company: {rec['company']} | Role: {rec['role']} | Round: {rec['round_type']} | "
        f"Topic: {rec['topic']} | Difficulty: {rec['difficulty']} | Year: {rec['year']}\n"
        f"Question: {rec['question']}\n"
        f"Candidate Feedback ({rec['outcome']}): {rec['candidate_feedback']}"
    )


def run_ingestion(
    archive_dir: Path | None = None,
    vector_store: InterviewVectorStore | None = None,
    db_manager: DatabaseManager | None = None,
    analytics_output_path: Path | None = None,
    reset: bool = True,
) -> dict[str, Any]:
    """Execute end-to-end ingestion: load files -> embed to ChromaDB -> compute/save analytics."""
    settings = get_settings()
    archive_path = archive_dir or settings.resolved_archive_dir
    analytics_file = analytics_output_path or settings.resolved_analytics_path
    store = vector_store or InterviewVectorStore()
    dbm = db_manager or get_db_manager()
    dbm.create_tables()

    records = load_archive_records(archive_path)
    if not records:
        raise RuntimeError(
            f"No archive records found in {archive_path}. "
            "Run `python scripts/generate_synthetic_data.py` first or place CSV/JSON files there."
        )

    if reset:
        store.reset_collection()

    ids = [r["id"] for r in records]
    documents = [build_embedding_document(r) for r in records]
    metadatas = [
        {
            "company": r["company"],
            "role": r["role"],
            "round_type": r["round_type"],
            "year": int(r["year"]),
            "topic": r["topic"],
            "difficulty": r["difficulty"],
            "outcome": r["outcome"],
            "question": r["question"],
            "candidate_feedback": r["candidate_feedback"],
        }
        for r in records
    ]

    embedded_count = store.upsert_records(ids=ids, documents=documents, metadatas=metadatas)

    analytics = compute_all_analytics(records)
    analytics_file.parent.mkdir(parents=True, exist_ok=True)
    analytics_file.write_text(json.dumps(analytics, indent=2), encoding="utf-8")
    logger.info("Saved company analytics JSON -> %s", analytics_file)

    db_rows = persist_analytics_to_db(analytics, dbm)

    summary = {
        "records_ingested": embedded_count,
        "companies_count": len(analytics["companies"]),
        "companies": analytics["companies"],
        "analytics_db_rows": db_rows,
        "analytics_file": str(analytics_file),
    }
    logger.info("Ingestion complete: %s", summary)
    return summary


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description="Ingest interview archive into ChromaDB and SQLite analytics.")
    parser.add_argument("--archive-dir", type=Path, default=None, help="Directory with CSV/JSON archive files.")
    parser.add_argument("--no-reset", action="store_true", help="Append/upsert without resetting Chroma collection.")
    args = parser.parse_args()

    result = run_ingestion(archive_dir=args.archive_dir, reset=not args.no_reset)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
