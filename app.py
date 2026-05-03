from __future__ import annotations

import json
import mimetypes
import uuid
from base64 import b64decode
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from github_tool import fetch_public_repositories
from hr_onboarding_graph import continue_conversation, generate_dynamic_suggestions, missing_fields, start_conversation
from resume_parser import parse_resume_pdf


HOST = "127.0.0.1"
PORT = 8000
ROOT = Path(__file__).parent
STATIC_DIR = ROOT / "static"
SESSIONS: dict[str, dict[str, Any]] = {}


def _hr_onboarding_data(state: dict[str, Any]) -> dict[str, Any]:
    resume_data = state.get("resume_data", {})
    collected_info = state.get("collected_info", {})
    return {
        "candidate_profile": resume_data,
        "hr_onboarding_data": collected_info,
    }


def _message_text(state: dict[str, Any]) -> str:
    return str(state["messages"][-1].content) if state.get("messages") else ""


def _json_response(handler: BaseHTTPRequestHandler, status: int, payload: dict[str, Any]) -> None:
    body = json.dumps(payload).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def _read_json(handler: BaseHTTPRequestHandler) -> dict[str, Any]:
    length = int(handler.headers.get("Content-Length", "0"))
    if length == 0:
        return {}
    return json.loads(handler.rfile.read(length).decode("utf-8"))


class AppHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        path = "index.html" if self.path == "/" else self.path.lstrip("/")
        file_path = (STATIC_DIR / path).resolve()

        if not str(file_path).startswith(str(STATIC_DIR.resolve())) or not file_path.exists():
            self.send_error(404)
            return

        content = file_path.read_bytes()
        mime_type = mimetypes.guess_type(file_path.name)[0] or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", mime_type)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_POST(self) -> None:
        try:
            if self.path == "/api/start":
                self._start()
                return
            if self.path == "/api/message":
                self._message()
                return
            if self.path == "/api/github/repos":
                self._github_repos()
                return
            if self.path == "/api/resume/parse":
                self._parse_resume()
                return
            self.send_error(404)
        except Exception as error:
            _json_response(self, 500, {"error": str(error)})

    def _start(self) -> None:
        payload = _read_json(self)
        resume_data = payload.get("resume_data", {})
        if not isinstance(resume_data, dict):
            _json_response(self, 400, {"error": "resume_data must be a JSON object"})
            return

        session_id = str(uuid.uuid4())
        state = start_conversation(resume_data)
        SESSIONS[session_id] = state

        _json_response(
            self,
            200,
            {
                "session_id": session_id,
                "message": _message_text(state),
                "is_complete": state.get("is_complete", False),
                "current_field": state.get("current_field"),
                "missing_fields": missing_fields(state),
                "collected_info": state.get("collected_info", {}),
                "onboarding_data": _hr_onboarding_data(state),
                "suggested_replies": generate_dynamic_suggestions(state, state.get("current_field")),
            },
        )

    def _github_repos(self) -> None:
        payload = _read_json(self)
        username = str(payload.get("username", "")).strip()
        repos = fetch_public_repositories(username)
        _json_response(
            self,
            200,
            {
                "username": username.lstrip("@"),
                "repositories": repos,
            },
        )

    def _parse_resume(self) -> None:
        payload = _read_json(self)
        filename = str(payload.get("filename", "resume.pdf"))
        file_base64 = str(payload.get("file_base64", ""))
        if not file_base64:
            _json_response(self, 400, {"error": "file_base64 is required"})
            return

        resume_data = parse_resume_pdf(b64decode(file_base64), filename)
        _json_response(
            self,
            200,
            {
                "resume_data": resume_data,
                "message": "Resume parsed successfully.",
            },
        )

    def _message(self) -> None:
        payload = _read_json(self)
        session_id = payload.get("session_id")
        answer = payload.get("answer", "")

        if session_id not in SESSIONS:
            _json_response(self, 404, {"error": "Unknown session_id"})
            return
        if not str(answer).strip():
            _json_response(self, 400, {"error": "answer is required"})
            return

        state = continue_conversation(SESSIONS[session_id], str(answer))
        SESSIONS[session_id] = state

        _json_response(
            self,
            200,
            {
                "session_id": session_id,
                "message": _message_text(state),
                "is_complete": state.get("is_complete", False),
                "current_field": state.get("current_field"),
                "missing_fields": missing_fields(state),
                "collected_info": state.get("collected_info", {}),
                "onboarding_data": _hr_onboarding_data(state),
                "suggested_replies": generate_dynamic_suggestions(state, state.get("current_field")),
            },
        )


if __name__ == "__main__":
    server = ThreadingHTTPServer((HOST, PORT), AppHandler)
    print(f"HR onboarding demo running at http://{HOST}:{PORT}")
    server.serve_forever()
