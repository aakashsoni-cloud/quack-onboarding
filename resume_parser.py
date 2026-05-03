from __future__ import annotations

import json
import os
import re
from io import BytesIO
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from pypdf import PdfReader

from github_tool import fetch_public_repositories


KNOWN_SKILLS = [
    "Python",
    "JavaScript",
    "TypeScript",
    "React",
    "Node.js",
    "FastAPI",
    "Django",
    "Flask",
    "LangGraph",
    "LangChain",
    "SQL",
    "PostgreSQL",
    "MongoDB",
    "AWS",
    "Docker",
    "Kubernetes",
    "Machine Learning",
    "LLM",
]


def _build_llm():
    if os.getenv("GROQ_API_KEY"):
        return ChatGroq(model=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"), temperature=0)
    if os.getenv("OPENAI_API_KEY"):
        return ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"), temperature=0)
    return None


def extract_pdf_text(file_bytes: bytes) -> str:
    reader = PdfReader(BytesIO(file_bytes))
    pages = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    text = "\n".join(pages).strip()
    if not text:
        raise ValueError("No readable text found in this PDF. Try a text-based resume PDF.")
    return text


def _json_from_text(text: str) -> dict[str, Any]:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("Model did not return JSON")
    return json.loads(text[start : end + 1])


def _fallback_parse(text: str) -> dict[str, Any]:
    email = re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", text)
    phone = re.search(r"(?:\+?\d[\d\s().-]{8,}\d)", text)
    github = re.search(r"(?:https?://)?(?:www\.)?github\.com/[A-Za-z0-9-]+", text, re.I)
    linkedin = re.search(r"(?:https?://)?(?:www\.)?linkedin\.com/in/[A-Za-z0-9-_%]+", text, re.I)
    years = re.search(r"(\d+(?:\.\d+)?)\+?\s*(?:years|yrs)", text, re.I)

    first_lines = [line.strip() for line in text.splitlines() if line.strip()]
    skills = [skill for skill in KNOWN_SKILLS if re.search(rf"\b{re.escape(skill)}\b", text, re.I)]

    experience_years = float(years.group(1)) if years else 0
    return {
        "name": first_lines[0] if first_lines else None,
        "email": email.group(0) if email else None,
        "phone": phone.group(0).strip() if phone else None,
        "linkedin_profile": linkedin.group(0) if linkedin else None,
        "github_profile": github.group(0) if github else None,
        "skills": skills,
        "experience_years": experience_years,
        "experience_level": "Fresher" if experience_years == 0 else "Experienced",
        "latest_role": None,
        "projects": [],
        "education": [],
        "certifications": [],
        "resume_confidence_notes": [
            "Parsed with local regex fallback because no LLM key was configured.",
            "Role, project ownership, seniority, and job preferences should be confirmed in chat.",
        ],
        "uncertain_fields": [
            "latest_role",
            "target_role",
            "seniority_preference",
            "project_depth",
            "domain_preference",
        ],
        "raw_resume_text": text[:6000],
    }


def _llm_parse(text: str) -> dict[str, Any]:
    llm = _build_llm()
    if llm is None:
        return _fallback_parse(text)

    response = llm.invoke(
        [
            SystemMessage(
                content=(
                    "Extract structured candidate information from this resume for HR job matching. "
                    "Return only valid JSON. Collect as much as possible, but do not invent data. "
                    "If a field is doubtful, include its field name in uncertain_fields and explain why "
                    "in resume_confidence_notes. Include fields: name, email, phone, current_location, "
                    "linkedin_profile, github_profile, skills, experience_years, latest_role, target_role, "
                    "seniority_preference, core_strengths, domain_preference, project_depth, "
                    "work_mode_location, availability, compensation_expectation, education, projects, "
                    "certifications, uncertain_fields, resume_confidence_notes."
                )
            ),
            HumanMessage(content=text[:18000]),
        ]
    )
    parsed = _json_from_text(str(response.content))
    parsed["raw_resume_text"] = text[:6000]
    parsed.setdefault("uncertain_fields", [])
    parsed.setdefault("resume_confidence_notes", [])
    return parsed


def _github_username(profile: str) -> str | None:
    clean_profile = profile.strip()
    match = re.search(r"github\.com/([A-Za-z0-9-]+)", clean_profile, re.I)
    if match:
        return match.group(1)
    if re.fullmatch(r"@?[A-Za-z0-9-]+", clean_profile):
        return clean_profile.lstrip("@")
    return None


def enrich_github_profile(resume_data: dict[str, Any]) -> dict[str, Any]:
    profile = resume_data.get("github_profile")
    if not profile:
        return resume_data

    username = _github_username(str(profile))
    if not username:
        return resume_data

    resume_data["github_profile"] = f"https://github.com/{username}"
    try:
        resume_data["public_repositories"] = fetch_public_repositories(username)
    except ValueError as error:
        notes = list(resume_data.get("resume_confidence_notes", []))
        notes.append(str(error))
        resume_data["resume_confidence_notes"] = notes
    return resume_data


def normalize_resume_data(resume_data: dict[str, Any]) -> dict[str, Any]:
    experience = resume_data.get("experience_years")
    if experience in (None, "", "Not available"):
        resume_data["experience_years"] = 0
        resume_data["experience_level"] = "Fresher"
    else:
        try:
            resume_data["experience_years"] = float(experience)
            resume_data["experience_level"] = "Fresher" if resume_data["experience_years"] == 0 else "Experienced"
        except (TypeError, ValueError):
            resume_data["experience_years"] = 0
            resume_data["experience_level"] = "Fresher"
    return resume_data


def parse_resume_pdf(file_bytes: bytes, filename: str) -> dict[str, Any]:
    if not filename.lower().endswith(".pdf"):
        raise ValueError("Upload a PDF resume.")

    text = extract_pdf_text(file_bytes)
    parsed = _llm_parse(text)
    return enrich_github_profile(normalize_resume_data(parsed))
