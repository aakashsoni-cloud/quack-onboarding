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

from datetime import datetime

def _fallback_parse(text: str) -> dict[str, Any]:
    email = re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", text)
    phone = re.search(r"(?:\+?\d[\d\s().-]{8,}\d)", text)
    github = re.search(r"(?:https?://)?(?:www\.)?github\.com/[A-Za-z0-9-]+", text, re.I)
    linkedin = re.search(r"(?:https?://)?(?:www\.)?linkedin\.com/in/[A-Za-z0-9-_%]+", text, re.I)
    
    # Try to find explicit years
    years_match = re.search(r"(\d+(?:\.\d+)?)\+?\s*(?:years|yrs)", text, re.I)
    experience_years = float(years_match.group(1)) if years_match else 0.0

    # Extract dynamic work experience from date ranges (e.g. Jan 2020 - Present)
    work_experience = []
    date_pattern = r"((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4}|\b20\d{2}\b)\s*(?:-|–|—|−|to)\s*(Present|Current|Now|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4}|\b20\d{2}\b)"
    
    # Let's find lines with date ranges
    lines = text.splitlines()
    for i, line in enumerate(lines):
        match = re.search(date_pattern, line, re.IGNORECASE)
        if match:
            # The company/role might be on this line or the previous line
            company_role = line.strip()
            if len(company_role) < 15 and i > 0:
                company_role = lines[i-1].strip() + " " + company_role
                
            company_role = company_role[:80]
            
            # Attempt to separate role and company using common separators
            parts = re.split(r"\s*(?:-|—|–|\|)\s*", company_role, maxsplit=1)
            if len(parts) == 2:
                role_val = parts[0].strip()
                company_val = parts[1].strip()
            else:
                role_val = "Role"
                company_val = company_role

            work_experience.append({
                "company": company_val,
                "role": role_val,
                "duration": match.group(0),
                "description": ""
            })
            
            # Simple heuristic to estimate years from the date string if explicit years weren't found
            if experience_years == 0:
                start_str, end_str = match.group(1), match.group(2)
                try:
                    start_year = int(re.search(r"\d{4}", start_str).group())
                    if end_str.lower() in ("present", "current", "now"):
                        end_year = datetime.now().year
                    else:
                        end_year = int(re.search(r"\d{4}", end_str).group())
                    
                    diff = end_year - start_year
                    if diff > 0:
                        experience_years += diff
                except Exception:
                    pass

    first_lines = [line.strip() for line in lines if line.strip()]
    skills = [skill for skill in KNOWN_SKILLS if re.search(rf"\b{re.escape(skill)}\b", text, re.I)]

    return {
        "name": first_lines[0] if first_lines else None,
        "email": email.group(0) if email else None,
        "phone": phone.group(0).strip() if phone else None,
        "linkedin_profile": linkedin.group(0) if linkedin else None,
        "github_profile": github.group(0) if github else None,
        "skills": skills,
        "experience_years": experience_years,
        "experience_level": "Fresher" if experience_years == 0 and not work_experience else "Experienced",
        "latest_role": None,
        "work_experience": work_experience,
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
                    "work_experience (array of objects with company, role, duration, description), "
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


def _extract_years(value: Any) -> float:
    """Extract a numeric year value from various LLM output formats."""
    if value is None:
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().lower()
    if text in ("", "none", "not available", "n/a", "fresher", "0"):
        return 0.0
    # Match patterns like "3", "3.5", "3+", "3 years", "3-5 years", "~2 years"
    match = re.search(r"(\d+(?:\.\d+)?)", text)
    if match:
        return float(match.group(1))
    return 0.0


def normalize_resume_data(resume_data: dict[str, Any]) -> dict[str, Any]:
    years = _extract_years(resume_data.get("experience_years"))
    resume_data["experience_years"] = years
    resume_data["experience_level"] = "Fresher" if years == 0 else "Experienced"
    return resume_data


def detect_experience_level(resume_data: dict[str, Any]) -> dict[str, Any]:
    """Classify the candidate as Fresher or Experienced using LLM analysis
    with a smart regex/heuristic fallback. Enriches resume_data with
    experience_level, experience_category, and experience_analysis."""

    llm = _build_llm()

    if llm is not None:
        prompt_payload = {
            "experience_years": resume_data.get("experience_years"),
            "latest_role": resume_data.get("latest_role"),
            "work_experience": resume_data.get("work_experience"),
            "skills": resume_data.get("skills"),
            "projects": resume_data.get("projects"),
            "education": resume_data.get("education"),
            "certifications": resume_data.get("certifications"),
            "raw_resume_text_snippet": (resume_data.get("raw_resume_text") or "")[:3000],
        }

        try:
            response = llm.invoke(
                [
                    SystemMessage(
                        content=(
                            "You are an HR screening tool. Analyse the candidate data and classify "
                            "them as either Fresher or Experienced.\n\n"
                            "Rules:\n"
                            "- IMPORTANT: Do not rely solely on 'experience_years' (it may be missing or 0). Look deeply at the 'work_experience' array and 'latest_role'.\n"
                            "- Fresher: 0 years of professional work experience, recent graduate, "
                            "only academic/personal/internship projects, no full-time roles.\n"
                            "- Experienced: Any verifiable full-time professional work experience "
                            "(even < 1 year counts as experienced). If they have roles at a company that are not marked as internships, they are Experienced.\n\n"
                            "Return ONLY valid JSON with these fields:\n"
                            '  "experience_level": "Fresher" or "Experienced",\n'
                            '  "experience_category": one of "fresher", "junior" (0-2 yrs), '
                            '"mid" (2-5 yrs), "senior" (5-10 yrs), "staff" (10+ yrs),\n'
                            '  "experience_analysis": a 1-2 sentence explanation of the classification, explicitly naming the companies they worked at and the duration (if experienced).\n'
                            "Do not include anything outside the JSON object."
                        )
                    ),
                    HumanMessage(content=json.dumps(prompt_payload, default=str)),
                ]
            )
            result = _json_from_text(str(response.content))
            resume_data["experience_level"] = result.get("experience_level", resume_data.get("experience_level", "Fresher"))
            resume_data["experience_category"] = result.get("experience_category", "fresher")
            resume_data["experience_analysis"] = result.get("experience_analysis", "")
            return resume_data
        except Exception:
            pass  # Fall through to heuristic

    # ── Heuristic / regex fallback ──────────────────────────────────────
    years = _extract_years(resume_data.get("experience_years"))
    raw_text = (resume_data.get("raw_resume_text") or "").lower()
    work_exp_list = resume_data.get("work_experience") or []

    if years == 0:
        years_match = re.search(r"\b([1-9]|1[0-9])\+?\s*(?:years?|yrs?)(?:\s+of)?\s+(?:work\s+)?experience\b", raw_text)
        if years_match:
            years = float(years_match.group(1))

    has_role = bool(resume_data.get("latest_role"))
    
    # Decide level based on stronger signals
    has_exp_section = bool(re.search(r"\b(experience|work experience|professional experience|employment history|work history)\b", raw_text))
    has_company_kws = any(kw in raw_text for kw in ["pvt", "ltd", "private", "limited", "inc", "llc", "technologies", "technology", "solutions", "corporation", "corp", "worked as", "full-time", "full time"])
    fresher_keywords = any(kw in raw_text for kw in [
        "fresher", "fresh graduate", "recent graduate", "seeking first",
        "entry level", "entry-level", "looking for first opportunity"
    ])

    # Filter out internships to see if there is genuine full-time experience
    non_intern_exp = [
        exp for exp in work_exp_list 
        if "intern" not in str(exp.get("role", "")).lower() and "intern" not in str(exp.get("company", "")).lower()
    ]

    if years > 0:
        level = "Experienced"
    elif len(non_intern_exp) > 0:
        level = "Experienced"
        years = max(years, 1)  # Inferred from finding full-time work entries
    elif has_role and not fresher_keywords:
        level = "Experienced"
    elif has_exp_section and has_company_kws and not fresher_keywords:
        level = "Experienced"
        years = max(years, 1)  # Base assumption if we found strong sections but no explicit years
    else:
        level = "Fresher"

    if years == 0:
        category = "fresher"
    elif years <= 2:
        category = "junior"
    elif years <= 5:
        category = "mid"
    elif years <= 10:
        category = "senior"
    else:
        category = "staff"

    reasons = []
    if years > 0:
        reasons.append(f"{years} years of experience found")
    if has_role:
        reasons.append(f"latest role: {resume_data.get('latest_role')}")
    if has_exp_section and has_company_kws:
        reasons.append("found work experience section and company indicators")
    if fresher_keywords:
        reasons.append("fresher keywords found in resume")
    if not reasons:
        reasons.append("no professional experience indicators found")

    resume_data["experience_level"] = level
    resume_data["experience_category"] = category
    resume_data["experience_analysis"] = f"Classified as {level} ({category}). {'; '.join(reasons)}."
    resume_data["experience_years"] = years # Update the years if we found or inferred them
    return resume_data


def parse_resume_pdf(file_bytes: bytes, filename: str) -> dict[str, Any]:
    if not filename.lower().endswith(".pdf"):
        raise ValueError("Upload a PDF resume.")

    text = extract_pdf_text(file_bytes)
    parsed = _llm_parse(text)
    normalized = normalize_resume_data(parsed)
    classified = detect_experience_level(normalized)
    return enrich_github_profile(classified)

