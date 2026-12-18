"""Agent 1: Student Profile Agent — collects, validates, and persists student profiles."""

from __future__ import annotations

import json
import logging
from datetime import datetime

from pydantic import BaseModel, Field, field_validator
from sqlalchemy.orm import Session

from app.core.db import Student

logger = logging.getLogger(__name__)


class StudentProfileInput(BaseModel):
    """Input schema for creating or updating a student profile."""

    name: str = Field(..., min_length=2, max_length=120)
    email: str = Field(..., min_length=5, max_length=180)
    branch: str = Field(..., min_length=2, max_length=100)
    cgpa: float = Field(..., ge=0.0, le=10.0)
    skills: list[str] = Field(default_factory=list)
    interests: list[str] = Field(default_factory=list)
    target_company: str = Field(..., min_length=2, max_length=100)
    target_role: str = Field(..., min_length=2, max_length=120)

    @field_validator("name", "branch", "target_company", "target_role")
    @classmethod
    def strip_required_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field cannot be empty or whitespace.")
        return cleaned

    @field_validator("email")
    @classmethod
    def validate_email(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if "@" not in cleaned or "." not in cleaned.split("@")[-1]:
            raise ValueError("Please provide a valid email address.")
        return cleaned

    @field_validator("skills", "interests")
    @classmethod
    def clean_list_items(cls, values: list[str]) -> list[str]:
        seen: set[str] = set()
        cleaned: list[str] = []
        for item in values:
            val = item.strip()
            if val and val.lower() not in seen:
                seen.add(val.lower())
                cleaned.append(val)
        return cleaned


class StudentProfileOutput(BaseModel):
    """Output schema representing a persisted student profile."""

    student_id: int
    name: str
    email: str
    branch: str
    cgpa: float
    skills: list[str]
    interests: list[str]
    target_company: str
    target_role: str
    created_at: datetime
    updated_at: datetime


class StudentProfileAgent:
    """Validates and stores student placement profiles in SQLite."""

    def upsert_profile(self, db: Session, profile_in: StudentProfileInput) -> StudentProfileOutput:
        """Create a new student profile or update an existing one matched by email."""
        student = db.query(Student).filter(Student.email == profile_in.email).first()
        if student is None:
            student = Student(
                name=profile_in.name,
                email=profile_in.email,
                branch=profile_in.branch,
                cgpa=round(profile_in.cgpa, 2),
                skills_json=json.dumps(profile_in.skills),
                interests_json=json.dumps(profile_in.interests),
                target_company=profile_in.target_company,
                target_role=profile_in.target_role,
            )
            db.add(student)
            logger.info("Created new student profile for %s (%s)", profile_in.name, profile_in.email)
        else:
            student.name = profile_in.name
            student.branch = profile_in.branch
            student.cgpa = round(profile_in.cgpa, 2)
            student.skills_json = json.dumps(profile_in.skills)
            student.interests_json = json.dumps(profile_in.interests)
            student.target_company = profile_in.target_company
            student.target_role = profile_in.target_role
            logger.info("Updated student profile #%d (%s)", student.id, profile_in.email)

        db.commit()
        db.refresh(student)
        return self._to_output(student)

    def get_by_id(self, db: Session, student_id: int) -> StudentProfileOutput | None:
        """Fetch a student profile by primary key."""
        student = db.query(Student).filter(Student.id == student_id).first()
        return self._to_output(student) if student else None

    def get_by_email(self, db: Session, email: str) -> StudentProfileOutput | None:
        """Fetch a student profile by email (case-insensitive)."""
        student = db.query(Student).filter(Student.email == email.strip().lower()).first()
        return self._to_output(student) if student else None

    @staticmethod
    def _to_output(student: Student) -> StudentProfileOutput:
        return StudentProfileOutput(
            student_id=student.id,
            name=student.name,
            email=student.email,
            branch=student.branch,
            cgpa=student.cgpa,
            skills=json.loads(student.skills_json or "[]"),
            interests=json.loads(student.interests_json or "[]"),
            target_company=student.target_company,
            target_role=student.target_role,
            created_at=student.created_at,
            updated_at=student.updated_at,
        )
