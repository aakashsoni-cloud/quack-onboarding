# HR Onboarding LangGraph Demo

Minimal LangGraph project where an HR onboarding assistant reads a PDF resume,
parses structured candidate data, identifies missing or doubtful details, and
asks one relevant question at a time.
The flow is designed for job matching, so questions focus on target role,
seniority, strengths, domain preference, project ownership, work constraints,
availability, and compensation.

## Setup

```powershell
cd "$env:USERPROFILE\Desktop\hr-onboarding-langgraph"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Optional, only needed for the final AI-generated candidate onboarding summary.
Groq is used first when `GROQ_API_KEY` is available:

```powershell
$env:GROQ_API_KEY="your_groq_api_key_here"
$env:GROQ_MODEL="llama-3.1-8b-instant"
```

OpenAI is still supported as a fallback if Groq is not configured:

```powershell
$env:OPENAI_API_KEY="your_api_key_here"
$env:OPENAI_MODEL="gpt-4.1-mini"
```

## Run

```powershell
python app.py
```

Open:

```text
http://localhost:8000
```

The demo works without an LLM key, but Groq/OpenAI makes the HR questions more
natural and resume-aware. If no Groq or OpenAI key is set, the app uses
deterministic fallback questions and a local summary.

## HR Matching Logic

- `resume_parser.py` extracts resume text from PDF and turns it into structured
  candidate data.
- `QUESTION_AREAS` defines the missing job-matching information.
- The graph asks exactly one question per turn.
- Candidate answers are appended into `hr_onboarding_data`.
- If a GitHub profile is present in the resume, the app fetches public
  repositories automatically.
- If a GitHub profile is missing, Quack asks for it inside the onboarding chat.
- If parsed resume fields are doubtful, Quack asks for confirmation.
- The final summary highlights best-fit job direction, strengths, constraints,
  and remaining gaps.

## GitHub Repository Tool

The GitHub tool runs automatically when the parser finds a GitHub profile in
the resume, or after the candidate shares GitHub during onboarding. It appends
these fields into the candidate profile:

- `github_profile`
- `public_repositories`
