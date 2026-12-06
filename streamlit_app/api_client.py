"""Small requests wrapper shared by the Streamlit interface."""

from dataclasses import dataclass

import requests

from .config import API_URL


@dataclass(frozen=True)
class APIRequestFailure:
    """Safe network-failure value that remains status-code compatible."""

    category: str
    write_may_have_succeeded: bool = False
    status_code: None = None

    def json(self):
        return {}


def build_recruiter_assistant_payload(question: str, selected_application_ids, history: list[dict]) -> dict:
    """Build Q&A input while keeping prior-question context within the API limit."""
    payload = {
        "question": question,
        "context_questions": [
            prior.strip()
            for item in history[-5:]
            if isinstance(item, dict)
            and isinstance((prior := item.get("question")), str)
            and 0 < len(prior.strip()) <= 500
        ],
    }
    if selected_application_ids:
        payload["application_ids"] = [int(application_id) for application_id in selected_application_ids]
    return payload


def api_request(method: str, path: str, *, token: str | None = None, timeout: int = 10, **kwargs):
    headers = dict(kwargs.pop("headers", {}))
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        return requests.request(
            method,
            f"{API_URL}{path}",
            headers=headers,
            timeout=timeout,
            **kwargs,
        )
    except requests.exceptions.Timeout:
        is_write = method.upper() not in {"GET", "HEAD", "OPTIONS"}
        return APIRequestFailure("timeout", write_may_have_succeeded=is_write)
    except requests.exceptions.ConnectionError:
        return APIRequestFailure("connection")
    except requests.exceptions.RequestException:
        return APIRequestFailure("request")
