"""Gemini API client and usage accounting."""

import json
import os
import time
import tomllib
from pathlib import Path
from typing import TypeVar
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from pydantic import BaseModel

MODEL = os.environ.get("MEMORYMESH_MODEL", "gemini-3.5-flash-lite")
USAGE_LOG: list[dict] = []
_disabled_reason: str | None = None
T = TypeVar("T", bound=BaseModel)
LOCAL_SECRETS = Path(__file__).resolve().parents[1] / ".streamlit" / "secrets.toml"


class GeminiError(RuntimeError):
    pass


def _api_key() -> str:
    if _disabled_reason or os.environ.get("MEMORYMESH_OFFLINE") == "1":
        return ""
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        try:
            with LOCAL_SECRETS.open("rb") as handle:
                secrets = tomllib.load(handle)
            key = secrets.get("GEMINI_API_KEY") or secrets.get("GOOGLE_API_KEY")
        except (OSError, ValueError):
            return ""
    return key.strip() if isinstance(key, str) else ""


def available() -> bool:
    return bool(_api_key())


def disable(reason: str) -> None:
    global _disabled_reason
    _disabled_reason = reason


def status() -> str:
    return f"Gemini ({MODEL})" if available() else "offline rules"


def generate(body: dict, *, deadline: float | None = None) -> dict:
    key = _api_key()
    if not key:
        raise GeminiError("Gemini requires a configured API key.")
    request = Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{quote(MODEL, safe='')}:generateContent",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": key},
        method="POST",
    )
    for attempt in range(2):
        remaining = deadline - time.monotonic() if deadline is not None else 20
        if remaining <= 0:
            raise GeminiError("Gemini reached the investigation time limit.")
        try:
            with urlopen(request, timeout=min(remaining, 20)) as response:
                payload = json.load(response)
            break
        except HTTPError as error:
            if attempt or error.code not in (502, 503, 504):
                raise GeminiError(f"Gemini API returned HTTP {error.code}.") from error
        except (TimeoutError, URLError) as error:
            if attempt or not isinstance(getattr(error, "reason", error), TimeoutError):
                raise GeminiError("Could not reach Gemini.") from error
        except (OSError, ValueError) as error:
            raise GeminiError("Could not read a response from Gemini.") from error
        delay = min(0.75, max(0, deadline - time.monotonic())) if deadline is not None else 0.75
        time.sleep(delay)
    if not isinstance(payload, dict):
        raise GeminiError("Gemini returned an invalid response.")
    return payload


def response_text(parts: list[dict]) -> str:
    return "".join(part.get("text", "") for part in parts if not part.get("thought")).strip()


def token_counts(payload: dict) -> tuple[int, int]:
    usage = payload.get("usageMetadata", {})
    return usage.get("promptTokenCount", 0), usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0)


def parse(task: str, system: str, user: str, schema: type[T]) -> T | None:
    if not available():
        return None
    start = time.perf_counter()
    try:
        payload = generate(
            {
                "systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": {
                    "responseMimeType": "application/json",
                    "responseJsonSchema": schema.model_json_schema(),
                    "maxOutputTokens": 4096,
                },
            }
        )
        choices = payload.get("candidates") or []
        if not choices or choices[0].get("finishReason") != "STOP":
            return None
        parsed = schema.model_validate_json(response_text(choices[0]["content"]["parts"]))
    except (GeminiError, TypeError, ValueError, KeyError) as error:
        USAGE_LOG.append(
            {"task": task, "model": MODEL, "error": type(error).__name__, "latency_ms": round((time.perf_counter() - start) * 1000)}
        )
        return None
    input_tokens, output_tokens = token_counts(payload)
    USAGE_LOG.append(
        {
            "task": task,
            "model": MODEL,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "latency_ms": round((time.perf_counter() - start) * 1000),
        }
    )
    return parsed
