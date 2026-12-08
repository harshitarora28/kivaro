import json
import time
from io import BytesIO
from pathlib import Path

import pytest

from memorymesh import ollama, scenario
from memorymesh.agent import _run_ollama, investigate


def payload(*, calls=None, text=""):
    return {
        "message": {"role": "assistant", "content": text, **({"tool_calls": calls} if calls else {})},
        "done": True,
        "prompt_eval_count": 120,
        "eval_count": 30,
    }


def call(name, args):
    return {"function": {"name": name, "arguments": args}}


def test_local_llm_uses_real_memory_tools_and_keeps_native_tool_history():
    memory = scenario.load("checkout-python").memory()
    scope = {"service": "checkout", "fact": "python_version", "environment": "prod", "time": "10:05"}
    replies = iter(
        [
            payload(calls=[call("value_at", scope), call("knowable_at", json.dumps(scope))]),
            payload(calls=[call("get_evidence", {"ids": ["E1"]})]),
            payload(text="Checkout was on Python 3.10 at 10:05 [E1]."),
        ]
    )
    requests = []

    def model(messages, tools):
        requests.append((messages, tools))
        return next(replies)

    answer = _run_ollama(memory, "What was active at 10:05?", client=model)
    assert not answer.error and answer.provider.startswith("Local LLM")
    assert answer.cited == ["E1"] and not answer.unknown_citations
    assert [step.tool for step in answer.steps] == ["list_facts", "value_at", "knowable_at", "get_evidence"]
    assert json.loads(answer.steps[1].output)["value"] == "3.10"
    assert answer.usage["calls"] == 3 and answer.usage["input_tokens"] == 360 and answer.usage["output_tokens"] == 90
    assert requests[-1][0][-1]["tool_name"] == "get_evidence"
    assert requests[0][1][0]["function"]["parameters"]["additionalProperties"] is False


def test_local_llm_tool_errors_do_not_execute_unknown_actions():
    replies = iter([payload(calls=[call("delete_case", {})]), payload(text="I could not check those records.")])
    answer = _run_ollama(scenario.load("checkout-python").memory(), "q", client=lambda messages, tools: next(replies))
    assert answer.steps[1].error and "Unknown tool" in answer.steps[1].output
    assert answer.error and "grounded" in answer.error


def test_local_llm_failure_is_explicit_when_falling_back(monkeypatch):
    def unavailable(*args, **kwargs):
        raise ollama.OllamaError("Ollama is not running.")

    monkeypatch.setattr(ollama, "chat", unavailable)
    answer = investigate(scenario.load("checkout-python").memory(), "What was active at 10:05?", provider="ollama")
    assert answer.provider == "Rules (no LLM)" and "record-based answer" in answer.notice
    assert "3.10" in answer.answer


def test_catalog_only_does_not_support_a_no_evidence_model_answer():
    replies = iter([payload(calls=[call("list_facts", {})]), payload(text="No evidence exists.")])
    answer = _run_ollama(scenario.load("checkout-python").memory(), "q", client=lambda messages, tools: next(replies))
    assert answer.error and "grounded" in answer.error


def test_compact_model_routes_the_question_and_engine_renders_both_verified_values(monkeypatch):
    from memorymesh.review import read_evidence

    monkeypatch.setattr(ollama, "chat", lambda *args, **kwargs: payload(text=json.dumps({"operation": "compare"})))
    memory = read_evidence((Path(__file__).resolve().parents[1] / "examples/refunds-incident.csv").read_bytes())
    answer = _run_ollama(memory, "What could the refunds team have known at 2026-12-08 14:05?", model="qwen3:0.6b")
    assert not answer.error and "query planning" in answer.provider
    assert "feature: off" in answer.answer and "feature was on" in answer.answer
    assert answer.cited == ["RF1", "RF6"] and answer.usage["calls"] == 1
    assert [step.tool for step in answer.steps] == ["list_facts", "plan_query", "knowable_at", "value_at", "get_evidence"]


def test_compact_model_cannot_request_an_unsupported_query(monkeypatch):
    monkeypatch.setattr(ollama, "chat", lambda *args, **kwargs: payload(text=json.dumps({"operation": "delete_case"})))
    answer = _run_ollama(scenario.load("checkout-python").memory(), "q", model="qwen3:0.6b")
    assert answer.error and answer.stop == "model_error"
    assert [step.tool for step in answer.steps] == ["list_facts"]


def test_local_transport_records_native_token_counts_and_never_sends_a_key(monkeypatch):
    captured = []

    def respond(request, *, timeout):
        captured.append(request)
        return BytesIO(json.dumps(payload(text="ok")).encode())

    monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:11434")
    monkeypatch.setattr(ollama, "urlopen", respond)
    response = ollama.chat([{"role": "user", "content": "hello"}], [], model="qwen3:4b")
    request = captured[0]
    assert request.full_url == "http://127.0.0.1:11434/api/chat"
    body = json.loads(request.data)
    assert body["stream"] is False and body["think"] is False and body["model"] == "qwen3:4b"
    assert not any("key" in key.lower() or "authorization" in key.lower() for key in request.headers)
    assert response["prompt_eval_count"] == 120
    with pytest.raises(ollama.OllamaError, match="time limit"):
        ollama.chat([], [], deadline=time.monotonic() - 1)
    assert len(captured) == 1


@pytest.mark.parametrize("installed,enabled", [([], False), (["qwen3:4b"], True)])
def test_use_agent_control_stays_visible_without_a_cloud_key(monkeypatch, installed, enabled):
    from streamlit.testing.v1 import AppTest

    from memorymesh import investigate_ui, llm

    monkeypatch.setattr(investigate_ui, "_local_models", lambda: installed)
    monkeypatch.setattr(llm, "available", lambda: False)
    app = AppTest.from_string(
        "from memorymesh.scenario import load\n"
        "from memorymesh.investigate_ui import show_investigator\n"
        "show_investigator(load('checkout-python').memory(), 'test', 'What was active at 10:05?')"
    ).run()
    assert not app.exception
    control = next(box for box in app.checkbox if box.label == "Use agent")
    assert control.disabled is not enabled
    assert app.selectbox(key="agent_provider_test").value == "Local LLM (Ollama)"
