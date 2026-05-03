from __future__ import annotations

import json
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen


def fetch_public_repositories(username: str, limit: int = 10) -> list[dict[str, Any]]:
    clean_username = username.strip().lstrip("@")
    if not clean_username:
        raise ValueError("GitHub username is required")

    url = (
        f"https://api.github.com/users/{quote(clean_username)}/repos"
        "?sort=updated&direction=desc&per_page=100"
    )
    request = Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": "hr-onboarding-langgraph-demo",
        },
    )

    try:
        with urlopen(request, timeout=15) as response:
            repos = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        if error.code == 404:
            raise ValueError("GitHub profile was not found") from error
        if error.code == 403:
            raise ValueError("GitHub API rate limit reached. Try again later.") from error
        raise ValueError(f"GitHub API error: {error.code}") from error
    except URLError as error:
        raise ValueError(f"Could not reach GitHub: {error.reason}") from error

    public_repositories = []
    for repo in repos[:limit]:
        public_repositories.append(
            {
                "name": repo.get("name"),
                "description": repo.get("description"),
                "url": repo.get("html_url"),
                "language": repo.get("language"),
                "stars": repo.get("stargazers_count", 0),
                "forks": repo.get("forks_count", 0),
                "updated_at": repo.get("updated_at"),
            }
        )

    return public_repositories
