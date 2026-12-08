"""Local Ollama transport. No API key or cloud service is used."""

from __future__ import annotations

import json
import os
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

DEFAULT_MODEL = "qwen3:0.6b"


class OllamaError(RuntimeError):
    pass


def model_name() -> str:
    return os.environ.get("KIVARO_LOCAL_MODEL", DEFAULT_MODEL)


def base_url() -> str:
    host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
    return host if "://" in host else "http://" + host


def models() -> list[str]:
    try:
        with urlopen(base_url() + "/api/tags", timeout=0.5) as response:
            payload = json.load(response)
        return sorted(row["name"] for row in payload.get("models", []) if row.get("name") and not row.get("remote_model"))
    except (OSError, ValueError, KeyError, TypeError):
        return []


def chat(
    messages: list[dict], tools: list[dict], *, model: str | None = None, deadline: float | None = None, response_schema: dict | None = None
) -> dict:
    remaining = deadline - time.monotonic() if deadline is not None else 90
    if remaining <= 0:
        raise OllamaError("The local model reached the investigation time limit.")
    body = {
        "model": model or model_name(),
        "messages": messages,
        "tools": tools,
        "stream": False,
        "think": False,
        "keep_alive": "15m",
        "options": {"temperature": 0, "num_ctx": 8192, "num_predict": 768},
    }
    if response_schema:
        body["format"] = response_schema
    request = Request(
        base_url() + "/api/chat",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=min(remaining, 90)) as response:
            payload = json.load(response)
    except HTTPError as error:
        raise OllamaError(f"Ollama returned HTTP {error.code}. Check that the selected model is installed and supports tools.") from error
    except (TimeoutError, URLError, OSError, ValueError) as error:
        raise OllamaError("Could not get an answer from the local Ollama model.") from error
    if not isinstance(payload, dict) or payload.get("error"):
        raise OllamaError("Ollama returned an invalid response.")
    return payload
