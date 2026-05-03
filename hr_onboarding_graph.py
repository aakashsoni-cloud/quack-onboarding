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

    question_area = QUESTION_AREAS[field]
    prompt_payload = {
        "question_area": question_area,
        "resume_data": state.get("resume_data", {}),
        "already_collected": state.get("collected_info", {}),
        "uncertain_fields": state.get("resume_data", {}).get("uncertain_fields", []),
        "confidence_notes": state.get("resume_data", {}).get("resume_confidence_notes", []),
    }

    try:
        response = llm.invoke(
            [
                SystemMessage(
                    content=(
                        "You are a practical HR recruiter trying to find the best matching jobs "
                        "for a candidate. Ask exactly one conversational question. The question "
                        "must be directly useful for job matching, based on the candidate resume "
                        "and what is missing or doubtful. If the field was marked uncertain, ask "
                        "for confirmation naturally. Do not ask random personal questions. Do not "
                        "ask multiple questions in one message. Keep it under 35 words."
                    )
                ),
                HumanMessage(content=json.dumps(prompt_payload, indent=2)),
            ]
        )
        question = str(response.content).strip()
        return question or question_area["fallback_question"]
    except Exception:
        return question_area["fallback_question"]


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
