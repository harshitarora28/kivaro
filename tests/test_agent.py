"""The investigator loop, tested offline with a scripted stand-in for the model.

The scripted client returns the tool calls a model would make; the loop, the
tools and the grounding checks are the real code.
"""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError

import pytest

from memorymesh import llm, scenario
from memorymesh.agent import TOOLS, MemoryTools, investigate


def tool_use(i, name, **args):
    return {"functionCall": {"id": f"tu_{i}", "name": name, "args": args}, "thoughtSignature": f"sig-{i}"}


def text(t):
    return {"text": t}


class ScriptedClient:
    def __init__(self, turns):
        self.turns = list(turns)
        self.requests = []

    def __call__(self, request):
        self.requests.append(request)
        content, stop = self.turns.pop(0)
        reason = "SAFETY" if stop == "refusal" else "STOP"
        return {
            "candidates": [{"content": {"parts": content}, "finishReason": reason}],
            "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 20},
        }


def checkout_memory():
    sc = scenario.load("checkout-python")
    return sc.memory()


def test_investigation_loop_runs_real_tools_and_checks_citations():
    mem = checkout_memory()
    client = ScriptedClient(
        [
            ([tool_use(1, "list_facts")], "tool_use"),
            (
                [
                    tool_use(2, "value_at", service="checkout", fact="python_version", environment="prod", time="10:05"),
                    tool_use(3, "knowable_at", service="checkout", fact="python_version", environment="prod", time="10:05"),
                    tool_use(4, "history", service="checkout", fact="python_version", environment="prod"),
                ],
                "tool_use",
            ),
            ([tool_use(5, "get_evidence", ids=["E10", "E3"])], "tool_use"),
            ([text("No. Production ran Python 3.10 at 10:05 [E1]; the upgrade to 3.12 took effect at 10:08 [E10]. [E99]")], "end_turn"),
        ]
    )
    r = investigate(mem, "Did the Python upgrade cause the 10:05 checkout failure?", client=client)

    assert [s.tool for s in r.steps] == ["list_facts", "value_at", "knowable_at", "history", "get_evidence"]
    outputs = {s.tool: json.loads(s.output) for s in r.steps}
    assert outputs["value_at"]["value"] == "3.10" and outputs["knowable_at"]["value"] == "3.10"
    assert [h["value"] for h in outputs["history"]][-2:] == ["3.10", "3.12"]
    assert outputs["get_evidence"][0]["id"] == "E10" and outputs["get_evidence"][1]["original_source"] == "E3"
    assert r.cited == ["E1", "E10", "E99"] and r.unknown_citations == ["E99"]  # a hallucinated citation is caught
    assert r.usage["calls"] == 4 and r.error is None

    # Every follow-up request carries the assistant turn and matching tool results.
    last = client.requests[-1]["contents"]
    assert last[-1]["role"] == "user" and last[-1]["parts"][0]["functionResponse"]["id"] == "tu_5"
    assert last[-2]["parts"][0]["thoughtSignature"] == "sig-5"
    assert all(req["systemInstruction"] and req["tools"] == [{"functionDeclarations": TOOLS}] for req in client.requests)


def test_tool_errors_are_reported_to_the_model_not_raised():
    mem = checkout_memory()
    client = ScriptedClient(
        [
            ([tool_use(1, "value_at", service="checkout", fact="node_version", environment="prod", time="10:05")], "tool_use"),
            ([text("The memory has no Node.js facts for checkout.")], "end_turn"),
        ]
    )
    r = investigate(mem, "What Node.js version ran checkout?", client=client)
    assert r.steps[0].error and "list_facts" in r.steps[0].output
    assert "error" in client.requests[1]["contents"][-1]["parts"][0]["functionResponse"]["response"]


def test_step_limit_and_refusal_are_handled():
    mem = checkout_memory()
    looping = ScriptedClient([([tool_use(i, "list_facts")], "tool_use") for i in range(3)])
    r = investigate(mem, "q", client=looping, max_steps=3)
    assert r.stop == "step_limit" and r.error
    refused = ScriptedClient([([], "refusal")])
    assert investigate(mem, "q", client=refused).stop == "safety"


def test_tools_work_for_flags():
    sc = scenario.load("checkout-flag")
    t = MemoryTools(sc.memory())
    assert (
        json.loads(t.run("value_at", {"service": "checkout", "fact": "flag:new_checkout", "environment": "prod", "time": "14:00"}))["value"]
        == "on"
    )
    facts = json.loads(t.run("list_facts", {}))["facts"]
    assert facts[0]["label"] == "new_checkout flag"


def test_tool_schemas_require_all_declared_arguments():
    for tool in TOOLS:
        schema = tool["parametersJsonSchema"]
        assert schema["additionalProperties"] is False and set(schema["required"]) == set(schema["properties"])


def test_local_agent_compares_both_clocks_in_an_import():
    from memorymesh.review import read_evidence

    sample = Path(__file__).resolve().parents[1] / "examples" / "payments.csv"
    result = investigate(read_evidence(sample.read_bytes()), "Compare payments prod Python at 2026-12-09 00:05.")
    assert result.provider == "Local investigator"
    assert result.cited == ["P1", "P4"]
    assert "3.11.9" in result.answer and "3.12.7" in result.answer
    assert [step.tool for step in result.steps] == ["list_facts", "knowable_at", "value_at", "conflicts", "get_evidence"]


def test_cloud_error_falls_back_without_disabling_other_sessions(monkeypatch):
    monkeypatch.delenv("MEMORYMESH_OFFLINE", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")

    def unavailable(_):
        raise llm.GeminiError("HTTP 429")

    monkeypatch.setattr(llm, "generate", unavailable)
    result = investigate(checkout_memory(), "What was running at 10:05?", use_cloud=True)
    assert result.provider == "Local investigator"
    assert result.notice and "local investigation" in result.notice
    assert llm.available()


@pytest.mark.parametrize("status, attempts", [(503, 2), (429, 1)])
def test_http_retry_respects_quota_errors(monkeypatch, status, attempts):
    monkeypatch.delenv("MEMORYMESH_OFFLINE", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    monkeypatch.setattr(llm.time, "sleep", lambda _: None)
    calls = []

    def respond(request, *, timeout):
        calls.append(request)
        if len(calls) == 1:
            raise HTTPError(request.full_url, status, "", {}, None)
        return BytesIO(b'{"candidates":[]}')

    monkeypatch.setattr(llm, "urlopen", respond)
    if status == 429:
        with pytest.raises(llm.GeminiError, match="429"):
            llm.generate({})
    else:
        assert llm.generate({}) == {"candidates": []}
    assert len(calls) == attempts


def test_step_summaries_render_every_tool_output():
    from memorymesh.investigate_ui import _summary

    mem = checkout_memory()
    calls = [
        ("list_facts", {}),
        ("current_state", {"service": "checkout", "fact": "python_version", "environment": "prod"}),
        ("value_at", {"service": "checkout", "fact": "python_version", "environment": "prod", "time": "10:05"}),
        ("knowable_at", {"service": "checkout", "fact": "python_version", "environment": "prod", "time": "10:05"}),
        ("history", {"service": "checkout", "fact": "python_version", "environment": "prod"}),
        ("conflicts", {"service": "checkout", "fact": "python_version", "environment": "prod", "time": "09:55"}),
        ("get_evidence", {"ids": ["E7", "E404"]}),
    ]
    client = ScriptedClient([([tool_use(i, n, **a) for i, (n, a) in enumerate(calls)], "tool_use"), ([text("done")], "end_turn")])
    r = investigate(mem, "q", client=client)
    lines = [_summary(s) for s in r.steps]
    assert len(lines) == 7 and all(lines)
    assert "3.10" in lines[2] and "3.9 → 3.10 → 3.12" in lines[4] and "not found" in lines[6]
