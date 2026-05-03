from __future__ import annotations

import json
import os
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from resume_parser import enrich_github_profile


QUESTION_AREAS: dict[str, dict[str, str]] = {
    "github_profile": {
        "label": "GitHub profile",
        "purpose": "Collect the candidate's GitHub profile when it is missing so public work can support job matching.",
        "fallback_question": "I could not find your GitHub profile in the resume. Do you have a GitHub username or profile URL I should review?",
    },
    "target_role": {
        "label": "Target role",
        "purpose": "Understand the job titles and responsibilities the candidate is actively targeting.",
        "fallback_question": "What kind of role are you targeting next, and what responsibilities do you want most in that role?",
    },
    "seniority_preference": {
        "label": "Seniority preference",
        "purpose": "Map the candidate to junior, mid-level, senior, lead, or manager roles.",
        "fallback_question": "What level of role feels right for you now: junior, mid-level, senior, lead, or manager?",
    },
    "core_strengths": {
        "label": "Core strengths",
        "purpose": "Identify the strongest skills to use while matching jobs.",
        "fallback_question": "Which 2 or 3 skills from your experience do you feel strongest in for your next job?",
    },
    "domain_preference": {
        "label": "Domain preference",
        "purpose": "Find industries or product areas where the candidate is most interested or already strong.",
        "fallback_question": "Are there any domains or industries you prefer, such as fintech, healthcare, SaaS, ecommerce, AI, or enterprise tools?",
    },
    "project_depth": {
        "label": "Project depth",
        "purpose": "Understand the candidate's real project ownership and impact beyond resume keywords.",
        "fallback_question": "Tell me about one project you owned end to end that best shows the kind of work you want to do next.",
    },
    "job_search_priority": {
        "label": "Job search priority",
        "purpose": "Learn what matters most in the next role, such as salary, learning, stability, brand, remote work, or growth.",
        "fallback_question": "What matters most in your next job: compensation, learning, stability, company brand, remote work, or career growth?",
    },
    "work_mode_location": {
        "label": "Work mode and location",
        "purpose": "Match jobs by remote, hybrid, onsite, city, relocation, and timezone fit.",
        "fallback_question": "Which work setup and location would suit you best: remote, hybrid, onsite, relocation, or a specific city?",
    },
    "availability": {
        "label": "Availability",
        "purpose": "Match roles by joining timeline and interview availability.",
        "fallback_question": "When could you realistically join a new role, and are there any interview timing constraints?",
    },
    "compensation_expectation": {
        "label": "Compensation expectation",
        "purpose": "Avoid mismatches by understanding expected compensation range.",
        "fallback_question": "What compensation range are you expecting for your next role?",
    },
}

REQUIRED_FIELDS: dict[str, str] = {
    field: config["fallback_question"] for field, config in QUESTION_AREAS.items()
}


class OnboardingState(TypedDict):
    resume_data: dict[str, Any]
    collected_info: dict[str, str]
    current_field: str | None
    messages: Annotated[list[BaseMessage], add_messages]
    is_complete: bool


def missing_fields(state: OnboardingState) -> list[str]:
    resume_data = state.get("resume_data", {})
    collected_info = state.get("collected_info", {})
    uncertain_fields = set(resume_data.get("uncertain_fields", []))

    missing = []
    for field in REQUIRED_FIELDS:
        if field == "github_profile" and str(resume_data.get("github_profile", "")).lower() in {"", "none", "not available", "n/a"}:
            missing.append(field)
            continue
        is_missing = not resume_data.get(field) and not collected_info.get(field)
        needs_confirmation = field in uncertain_fields and not collected_info.get(field)
        if is_missing or needs_confirmation:
            missing.append(field)
    return missing


def _last_human_message(state: OnboardingState) -> str | None:
    for message in reversed(state.get("messages", [])):
        if isinstance(message, HumanMessage):
            return str(message.content)
    return None


def _build_llm():
    if os.getenv("GROQ_API_KEY"):
        return ChatGroq(model=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"), temperature=0.35)
    if os.getenv("OPENAI_API_KEY"):
        return ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"), temperature=0.35)
    return None


def store_answer(state: OnboardingState) -> dict[str, Any]:
    current_field = state.get("current_field")
    answer = _last_human_message(state)

    if not current_field or not answer:
        return {}

    collected_info = dict(state.get("collected_info", {}))
    collected_info[current_field] = answer.strip()
    updates: dict[str, Any] = {"collected_info": collected_info, "current_field": None}

    if current_field == "github_profile":
        resume_data = dict(state.get("resume_data", {}))
        resume_data["github_profile"] = answer.strip()
        updates["resume_data"] = enrich_github_profile(resume_data)

    return updates


def _contextual_question(state: OnboardingState, field: str) -> str:
    llm = _build_llm()
    if llm is None:
        return QUESTION_AREAS[field]["fallback_question"]

    resume_data = state.get("resume_data", {})
    question_area = QUESTION_AREAS[field]
    prompt_payload = {
        "field_to_ask": field,
        "question_area": question_area,
        "candidate_name": resume_data.get("name", "the candidate"),
        "experience_level": resume_data.get("experience_level", "Unknown"),
        "experience_years": resume_data.get("experience_years", 0),
        "experience_category": resume_data.get("experience_category", "unknown"),
        "latest_role": resume_data.get("latest_role"),
        "skills": resume_data.get("skills"),
        "projects": resume_data.get("projects"),
        "already_collected": state.get("collected_info", {}),
        "uncertain_fields": resume_data.get("uncertain_fields", []),
        "confidence_notes": resume_data.get("resume_confidence_notes", []),
    }

    try:
        response = llm.invoke(
            [
                SystemMessage(
                    content=(
                        "You are a practical HR recruiter named Quack. You are having a 1-on-1 "
                        "conversation with a candidate to collect job-matching information.\n\n"
                        "IMPORTANT RULES:\n"
                        "- Ask exactly ONE conversational question.\n"
                        "- Personalise the question using the candidate's actual resume data "
                        "(name, skills, role, experience level, projects).\n"
                        "- For freshers, use encouraging language and ask about aspirations.\n"
                        "- For experienced candidates, ask about specific past work and preferences.\n"
                        "- Reference specific skills or roles from their resume when relevant.\n"
                        "- If the field was marked uncertain, ask for confirmation naturally.\n"
                        "- Keep it under 40 words. Be warm but professional.\n"
                        "- Do NOT ask multiple questions. Do NOT repeat already collected info."
                    )
                ),
                HumanMessage(content=json.dumps(prompt_payload, indent=2, default=str)),
            ]
        )
        question = str(response.content).strip()
        return question or question_area["fallback_question"]
    except Exception:
        return question_area["fallback_question"]


def generate_dynamic_suggestions(state: OnboardingState, field: str | None) -> list[str]:
    """Generate suggestion chips derived entirely from the candidate's resume data."""
    if not field or field not in QUESTION_AREAS:
        return []

    resume_data = state.get("resume_data", {})
    skills = resume_data.get("skills") or []
    if isinstance(skills, str):
        skills = [s.strip() for s in skills.split(",") if s.strip()]
    experience_level = resume_data.get("experience_level", "Fresher")
    experience_years = resume_data.get("experience_years", 0)
    try:
        experience_years = float(experience_years)
    except (TypeError, ValueError):
        experience_years = 0
    latest_role = resume_data.get("latest_role") or ""
    projects = resume_data.get("projects") or []
    education = resume_data.get("education") or []
    location = resume_data.get("current_location") or ""
    domain_preference = resume_data.get("domain_preference") or ""
    github_from_resume = resume_data.get("github_profile") or ""
    compensation = resume_data.get("compensation_expectation") or ""
    availability_from_resume = resume_data.get("availability") or ""
    work_mode = resume_data.get("work_mode_location") or ""

    # Try LLM-based suggestions derived from resume
    llm = _build_llm()
    if llm is not None:
        try:
            response = llm.invoke(
                [
                    SystemMessage(
                        content=(
                            "You must generate 3-4 short reply chip suggestions for an HR "
                            "onboarding question. The chips MUST be derived ONLY from the "
                            "candidate's actual resume data provided below.\n\n"
                            "STRICT RULES:\n"
                            "- Use ONLY information present in the resume data.\n"
                            "- For GitHub: use the actual profile URL from resume if available.\n"
                            "- For target role: use variations of their actual latest role / skills.\n"
                            "- For skills: group their actual listed skills.\n"
                            "- For projects: reference their actual project names.\n"
                            "- NEVER invent data not in the resume.\n"
                            "- Each chip must be under 6 words.\n"
                            "- Return ONLY a JSON array of strings."
                        )
                    ),
                    HumanMessage(
                        content=json.dumps(
                            {
                                "field_being_asked": field,
                                "question_purpose": QUESTION_AREAS[field]["purpose"],
                                "resume_data": {
                                    "skills": skills[:10],
                                    "experience_level": experience_level,
                                    "experience_years": experience_years,
                                    "latest_role": latest_role,
                                    "projects": projects[:5] if isinstance(projects, list) else projects,
                                    "education": education[:3] if isinstance(education, list) else education,
                                    "current_location": location,
                                    "github_profile": github_from_resume,
                                    "domain_preference": domain_preference,
                                    "compensation_expectation": compensation,
                                    "availability": availability_from_resume,
                                    "work_mode_location": work_mode,
                                },
                            },
                            default=str,
                        )
                    ),
                ]
            )
            text = str(response.content).strip()
            start = text.find("[")
            end = text.rfind("]")
            if start != -1 and end > start:
                suggestions = json.loads(text[start : end + 1])
                if isinstance(suggestions, list) and len(suggestions) >= 2:
                    return [str(s) for s in suggestions[:4]]
        except Exception:
            pass

    # ── Resume-informed heuristic fallback ────────────────────────────────
    if field == "github_profile":
        chips = []
        if github_from_resume and github_from_resume.lower() not in ("", "none", "not available", "n/a"):
            chips.append(str(github_from_resume))
        chips.append("github.com/myusername")
        chips.append("I don't have GitHub")
        chips.append("I'll share it later")
        return chips

    if field == "target_role":
        chips = []
        if latest_role:
            chips.append(latest_role)
        skill_lower = [s.lower() for s in skills]
        if any(s in skill_lower for s in ["python", "django", "fastapi", "flask", "node.js"]):
            if latest_role.lower() != "backend developer":
                chips.append("Backend Developer")
        if any(s in skill_lower for s in ["react", "javascript", "typescript"]):
            if latest_role.lower() != "frontend developer":
                chips.append("Frontend Developer")
        if any(s in skill_lower for s in ["langchain", "llm", "machine learning", "ml"]):
            chips.append("ML / AI Engineer")
        if any(s in skill_lower for s in ["aws", "docker", "kubernetes"]):
            chips.append("DevOps Engineer")
        return chips[:4] if chips else ["Software Developer"]

    if field == "seniority_preference":
        if experience_level == "Fresher":
            return ["Junior / Entry-level", "Internship"]
        elif experience_years <= 2:
            return ["Junior", "Mid-level"]
        elif experience_years <= 5:
            return ["Mid-level", "Senior"]
        else:
            return ["Senior", "Lead"]

    if field == "core_strengths":
        if skills:
            chunks = []
            for i in range(0, min(len(skills), 9), 3):
                chunks.append(", ".join(skills[i : i + 3]))
            return chunks[:3]
        return ["Will describe in chat"]

    if field == "domain_preference":
        chips = []
        if domain_preference:
            chips.append(str(domain_preference))
        if isinstance(projects, list):
            for proj in projects[:3]:
                proj_str = str(proj.get("name", "") if isinstance(proj, dict) else proj)
                if proj_str:
                    chips.append(proj_str[:30])
        if not chips:
            # Infer from skills
            skill_lower = [s.lower() for s in skills]
            if any(s in skill_lower for s in ["langchain", "llm", "machine learning", "ml"]):
                chips.append("AI / ML products")
            if any(s in skill_lower for s in ["react", "javascript", "typescript", "node.js"]):
                chips.append("Web / SaaS products")
            if any(s in skill_lower for s in ["sql", "postgresql", "mongodb"]):
                chips.append("Data-driven products")
        chips.append("Open to any domain")
        return chips[:4]

    if field == "project_depth":
        chips = []
        if isinstance(projects, list):
            for proj in projects[:3]:
                name = proj.get("name", "") if isinstance(proj, dict) else str(proj)
                if name:
                    chips.append(str(name)[:35])
        if not chips:
            chips.append("I'll describe one now")
        return chips

    if field == "job_search_priority":
        if experience_level == "Fresher":
            return ["Learning opportunity", "Good mentorship", "First job stability"]
        return ["Career growth", "Better compensation", "Remote flexibility"]

    if field == "work_mode_location":
        chips = []
        if work_mode:
            chips.append(str(work_mode))
        if location:
            chips.append(f"Based in {location}")
        if not chips:
            chips.extend(["Remote", "Hybrid", "On-site"])
        return chips[:4]

    if field == "availability":
        chips = []
        if availability_from_resume:
            chips.append(str(availability_from_resume))
        else:
            chips.extend(["Immediate", "15 days", "30 days"])
        return chips

    if field == "compensation_expectation":
        chips = []
        if compensation:
            chips.append(str(compensation))
        else:
            if experience_level == "Fresher":
                chips.extend(["As per standards", "Open to discuss"])
            elif experience_years <= 3:
                chips.extend(["Market standard", "Open to discuss"])
            else:
                chips.extend(["Based on experience", "Open to discuss"])
        return chips

    return []


def ask_next_question(state: OnboardingState) -> dict[str, Any]:
    fields_to_collect = missing_fields(state)
    if not fields_to_collect:
        return {"is_complete": True}

    next_field = fields_to_collect[0]
    question = _contextual_question(state, next_field)
    return {
        "current_field": next_field,
        "messages": [
            AIMessage(
                content=question
            )
        ],
    }


def _local_summary(state: OnboardingState) -> str:
    resume_data = state.get("resume_data", {})
    collected_info = state.get("collected_info", {})
    lines = [
        "Onboarding details collected.",
        "",
        f"Candidate: {resume_data.get('name', 'Unknown')}",
        f"Email: {resume_data.get('email', 'Not provided')}",
        f"Latest role: {resume_data.get('latest_role', 'Not provided')}",
        f"Experience: {resume_data.get('experience_years', 'Not provided')} years",
        "",
        "Job matching information:",
    ]
    for field in REQUIRED_FIELDS:
        label = QUESTION_AREAS[field]["label"]
        lines.append(f"- {label}: {collected_info.get(field, resume_data.get(field, 'Not provided'))}")
    lines.extend(
        [
            "",
            "Suggested matching direction:",
            "Use the collected role target, strengths, domain preference, constraints, availability, and compensation to shortlist relevant jobs.",
        ]
    )
    return "\n".join(lines)


def generate_summary(state: OnboardingState) -> dict[str, Any]:
    llm = _build_llm()

    if llm is None:
        return {"messages": [AIMessage(content=_local_summary(state))], "is_complete": True}

    response = llm.invoke(
        [
            SystemMessage(
                content=(
                    "You are an HR recruiter preparing a candidate for job matching. "
                    "Use the resume JSON and collected answers to create a concise candidate "
                    "onboarding summary. Include best-fit job direction, strongest matching "
                    "signals, constraints, and any remaining risks or gaps. Be practical."
                )
            ),
            HumanMessage(
                content=json.dumps(
                    {
                        "resume_data": state.get("resume_data", {}),
                        "collected_info": state.get("collected_info", {}),
                    },
                    indent=2,
                )
            ),
        ]
    )
    return {"messages": [AIMessage(content=str(response.content))], "is_complete": True}


def route_after_store(state: OnboardingState) -> str:
    return "summary" if not missing_fields(state) else "ask_question"


def route_after_question(state: OnboardingState) -> str:
    return "summary" if state.get("is_complete") else END


def build_graph():
    graph = StateGraph(OnboardingState)
    graph.add_node("store_answer", store_answer)
    graph.add_node("ask_question", ask_next_question)
    graph.add_node("summary", generate_summary)

    graph.add_edge(START, "store_answer")
    graph.add_conditional_edges(
        "store_answer",
        route_after_store,
        {"ask_question": "ask_question", "summary": "summary"},
    )
    graph.add_conditional_edges(
        "ask_question",
        route_after_question,
        {"summary": "summary", END: END},
    )
    graph.add_edge("summary", END)
    return graph.compile()


def start_conversation(resume_data: dict[str, Any]) -> OnboardingState:
    return build_graph().invoke(
        {
            "resume_data": resume_data,
            "collected_info": {},
            "current_field": None,
            "messages": [],
            "is_complete": False,
        }
    )


def continue_conversation(previous_state: OnboardingState, user_answer: str) -> OnboardingState:
    return build_graph().invoke(
        {
            **previous_state,
            "messages": [HumanMessage(content=user_answer)],
            "is_complete": False,
        }
    )
