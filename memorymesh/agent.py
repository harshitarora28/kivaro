"""Run the investigator's read-only memory tools and check cited record IDs."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime

from . import llm, ollama
from .ask import STATUS_TEXT, rule_plan, select_fact
from .engine import Answer, Memory
from .resolve import display_component, display_environment, display_fact

MAX_STEPS = 8

SYSTEM = """You are Kivaro's incident investigator. You answer an on-call engineer's question about a production incident
using ONLY the memory tools provided. The memory holds evidence (deploy records, flag-service records, chat messages, plans)
and resolves conflicts itself.

Rules:
- Every version, flag state, time and source you state must come from a tool result in this conversation. Never guess.
- Start with list_facts unless the question already names the service, fact and environment exactly as the memory stores them.
- Once scope is clear, request value_at and knowable_at together for an incident time. Report both when they differ.
- Request independent lookups together. Use history for change chronology and conflicts for disagreements.
- Cite evidence IDs in square brackets, e.g. [E10], for every claim. Use get_evidence when you need an exact quote.
- If the memory does not contain the answer, say so plainly.
- Write for an incident lead who may not be a programmer. Say production or testing, and feature switch rather than flag.
- Replace underscores with spaces in names. Keep internal fact keys and function names out of the final answer.
- Final answer: at most 150 words, plain prose, conclusion first, no headings."""


def _fact_param(desc: str = "Fact key exactly as returned by list_facts, e.g. 'python_version' or 'flag:new_checkout'.") -> dict:
    return {"type": "string", "description": desc}


_SVC = {"type": "string", "description": "Service name exactly as returned by list_facts."}
_ENV = {"type": "string", "description": "Environment, e.g. 'prod' or 'staging'."}
_TIME = {"type": "string", "description": "Time as 'HH:MM' (same day as the latest evidence) or 'YYYY-MM-DD HH:MM'."}


def _tool(name: str, description: str, props: dict) -> dict:
    return {
        "name": name,
        "description": description,
        "parametersJsonSchema": {"type": "object", "properties": props, "required": list(props), "additionalProperties": False},
    }


TOOLS = [
    _tool(
        "list_facts",
        "List every service, tracked fact (component version or feature flag) and environment in memory, with the evidence time range.",
        {},
    ),
    _tool(
        "current_state",
        "The resolved current value of a fact, with status, confidence, supporting and conflicting evidence IDs.",
        {"service": _SVC, "fact": _fact_param(), "environment": _ENV},
    ),
    _tool(
        "value_at",
        "What was actually in effect at a time, using ALL evidence received so far (retrospective).",
        {"service": _SVC, "fact": _fact_param(), "environment": _ENV, "time": _TIME},
    ),
    _tool(
        "knowable_at",
        "What could have been concluded at a time, using ONLY evidence received by that time.",
        {"service": _SVC, "fact": _fact_param(), "environment": _ENV, "time": _TIME},
    ),
    _tool(
        "history",
        "Machine-confirmed validity intervals of a fact, each with its evidence IDs.",
        {"service": _SVC, "fact": _fact_param(), "environment": _ENV},
    ),
    _tool(
        "conflicts",
        "Evidence that disagrees with the resolved value at a time, grouped by value with independent-source counts.",
        {"service": _SVC, "fact": _fact_param(), "environment": _ENV, "time": _TIME},
    ),
    _tool(
        "get_evidence",
        "Read evidence records: text, author, kind, received time, the record it copies and its original source.",
        {"ids": {"type": "array", "items": {"type": "string"}, "description": "Evidence IDs, e.g. ['E1', 'E10']."}},
    ),
]
TOOL_PARAMETERS = {tool["name"]: tool["parametersJsonSchema"]["properties"] for tool in TOOLS}
FULL_TIME = re.compile(r"\b\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}\b")


@dataclass
class Step:
    tool: str
    input: dict
    output: str
    error: bool = False


@dataclass
class AgentResult:
    answer: str
    steps: list[Step] = field(default_factory=list)
    cited: list[str] = field(default_factory=list)
    unknown_citations: list[str] = field(default_factory=list)
    stop: str = ""
    usage: dict = field(default_factory=dict)
    error: str | None = None
    provider: str = "Rules (no LLM)"
    notice: str | None = None


class MemoryTools:
    """Deterministic tool implementations over a Memory."""

    def __init__(self, mem: Memory):
        self.mem = mem
        arrivals = [ev.arrival for ev in mem.evidence.values()]
        self.latest = max(arrivals) if arrivals else datetime.now()

    def _time(self, s: str) -> datetime:
        s = s.strip()
        if re.fullmatch(r"\d{1,2}:\d{2}", s):
            h, m = s.split(":")
            return self.latest.replace(hour=int(h), minute=int(m), second=0, microsecond=0)
        return datetime.strptime(s, "%Y-%m-%d %H:%M")

    def _key(self, service: str, fact: str) -> tuple[str, str]:
        keys = self.mem.entities()
        if (service, fact) in keys:
            return service, fact
        if (service, f"{fact}_version") in keys:
            return service, f"{fact}_version"
        raise ValueError(f"No fact '{fact}' for service '{service}'. Call list_facts for the exact keys.")

    @staticmethod
    def _answer(a: Answer) -> dict:
        return {
            "value": a.value,
            "status": a.status,
            "confidence": a.confidence,
            "supporting_evidence": [c.evidence_id for c in a.support],
            "conflicts": [
                {"value": c["value"], "independent_sources": c["independent_sources"], "evidence": c["evidence"]} for c in a.conflicts
            ],
            "explanation": a.explanation,
        }

    def run(self, name: str, args: dict) -> str:
        properties = TOOL_PARAMETERS.get(name)
        if properties is None:
            raise ValueError(f"Unknown tool {name}")
        if not isinstance(args, dict) or args.keys() != properties.keys():
            raise ValueError(f"Expected arguments: {', '.join(properties) or 'none'}")
        for key, schema in properties.items():
            value = args[key]
            if schema["type"] == "string" and not isinstance(value, str):
                raise ValueError(f"{key} must be a string.")
            if schema["type"] == "array" and (
                not isinstance(value, list) or len(value) > 20 or not all(isinstance(item, str) for item in value)
            ):
                raise ValueError(f"{key} must contain at most 20 strings.")
        m = self.mem
        if name == "list_facts":
            facts = []
            for svc, attr in m.entities():
                envs = sorted({c.env for c in m.claims_for(svc, attr) if c.env})
                facts.append({"service": svc, "fact": attr, "label": display_component(attr), "environments": envs})
            times = sorted(ev.arrival for ev in m.evidence.values())
            span = {"first_received": f"{times[0]:%Y-%m-%d %H:%M}", "last_received": f"{times[-1]:%Y-%m-%d %H:%M}"} if times else {}
            return json.dumps({"facts": facts, "evidence_count": len(m.evidence), **span})
        if name == "get_evidence":
            out = []
            for eid in args["ids"]:
                ev = m.evidence.get(eid)
                if ev is None:
                    out.append({"id": eid, "error": "not found"})
                    continue
                out.append(
                    {
                        "id": ev.id,
                        "author": ev.source,
                        "kind": ev.kind,
                        "received": f"{ev.arrival:%Y-%m-%d %H:%M}",
                        "text": ev.text,
                        "copies": ev.forwarded_from,
                        "original_source": m.origin(ev.id),
                    }
                )
            return json.dumps(out)
        svc, attr = self._key(args["service"], args["fact"])
        env = args["environment"]
        if name == "current_state":
            return json.dumps(self._answer(m.value_at(svc, attr, env, at=self.latest)))
        if name == "value_at":
            return json.dumps(self._answer(m.value_at(svc, attr, env, at=self._time(args["time"]))))
        if name == "knowable_at":
            t = self._time(args["time"])
            return json.dumps(self._answer(m.value_at(svc, attr, env, at=t, known_at=t)))
        if name == "history":
            return json.dumps(
                [
                    {
                        "value": h["value"],
                        "from": f"{h['valid_from']:%Y-%m-%d %H:%M}",
                        "until": f"{h['valid_to']:%Y-%m-%d %H:%M}" if h["valid_to"] else None,
                        "evidence": h["evidence"],
                    }
                    for h in m.history(svc, attr, env)
                ]
            )
        if name == "conflicts":
            a = m.value_at(svc, attr, env, at=self._time(args["time"]))
            return json.dumps({"resolved_value": a.value, "status": a.status, "conflicts": self._answer(a)["conflicts"]})
        raise ValueError(f"Unknown tool {name}")


def _run_gemini(
    memory: Memory,
    question: str,
    generate: Callable[[dict], dict],
    max_steps: int,
) -> AgentResult:
    tools = MemoryTools(memory)
    contents = [{"role": "user", "parts": [{"text": question}]}]
    start = time.perf_counter()
    result = AgentResult("", provider=f"Gemini ({llm.MODEL})", usage={"calls": 0, "input_tokens": 0, "output_tokens": 0})
    try:
        for _ in range(max_steps):
            payload = generate(
                {
                    "systemInstruction": {"parts": [{"text": SYSTEM}]},
                    "contents": contents.copy(),
                    "tools": [{"functionDeclarations": TOOLS}],
                    "generationConfig": {"maxOutputTokens": 2048},
                }
            )
            result.usage["calls"] += 1
            input_tokens, output_tokens = llm.token_counts(payload)
            result.usage["input_tokens"] += input_tokens
            result.usage["output_tokens"] += output_tokens
            candidates = payload.get("candidates") or []
            if not candidates:
                result.stop = "blocked"
                result.error = "Gemini returned no answer."
                return result
            candidate = candidates[0]
            reason = candidate.get("finishReason", "STOP")
            if reason != "STOP":
                result.stop = reason.lower()
                result.error = f"Gemini stopped early ({result.stop})."
                return result
            content = candidate.get("content", {})
            parts = content.get("parts", [])
            calls = [part["functionCall"] for part in parts if "functionCall" in part]
            if not calls:
                result.answer = llm.response_text(parts)
                result.stop = "stop"
                if not result.answer or not result.steps:
                    result.error = "Gemini returned no investigation grounded in the memory tools."
                    return result
                result.cited = list(dict.fromkeys(re.findall(r"\[([\w.-]+)\](?!\()", result.answer)))
                result.unknown_citations = [eid for eid in result.cited if eid not in memory.evidence]
                return result

            # Keep the model's parts intact, including the thought signatures on tool calls.
            contents.append({"role": "model", "parts": parts})
            tool_results = []
            for call in calls:
                name, args = call["name"], call.get("args", {})
                try:
                    output = tools.run(name, args)
                    response = {"result": json.loads(output)}
                except (KeyError, ValueError, TypeError) as error:
                    output = str(error)
                    response = {"error": output}
                result.steps.append(Step(name, args if isinstance(args, dict) else {}, output, "error" in response))
                function_response = {"name": name, "response": response}
                if call.get("id"):
                    function_response["id"] = call["id"]
                tool_results.append({"functionResponse": function_response})
            contents.append({"role": "user", "parts": tool_results})
        result.stop = "step_limit"
        result.error = f"No answer within {max_steps} model calls."
        return result
    except (llm.GeminiError, TypeError, ValueError, KeyError):
        result.stop = "api_error"
        result.error = "Gemini could not complete the investigation."
        return result
    finally:
        result.usage["latency_ms"] = round((time.perf_counter() - start) * 1000)
        llm.USAGE_LOG.append({"task": "investigate", "model": llm.MODEL, **result.usage})


def _run_ollama(
    memory: Memory,
    question: str,
    *,
    model: str | None = None,
    max_steps: int = MAX_STEPS,
    deadline: float | None = None,
    client: Callable[[list[dict], list[dict]], dict] | None = None,
) -> AgentResult:
    model = model or ollama.model_name()
    if model == "qwen3:0.6b" and client is None:
        return _run_compact_model(memory, question, model=model, deadline=deadline)
    tools = MemoryTools(memory)
    schemas = [
        {
            "type": "function",
            "function": {"name": tool["name"], "description": tool["description"], "parameters": tool["parametersJsonSchema"]},
        }
        for tool in TOOLS
    ]
    result = AgentResult("", provider=f"Local LLM · {model} (Ollama)", usage={"calls": 0, "input_tokens": 0, "output_tokens": 0})
    catalog = tools.run("list_facts", {})
    result.steps.append(Step("list_facts", {}, catalog))
    instructions = (
        SYSTEM
        + "\nThe application has already read this catalog from the case. Use its EXACT service, fact and environment keys. "
        + "Do not infer service names from display labels. list_facts takes NO arguments. "
        + "Call value_at and knowable_at to answer a question about a time.\nAvailable case catalog: "
        + catalog
    )
    messages = [{"role": "system", "content": instructions}, {"role": "user", "content": question}]
    start = time.perf_counter()
    try:
        for _ in range(max_steps):
            payload = client(messages.copy(), schemas) if client else ollama.chat(messages, schemas, model=model, deadline=deadline)
            result.usage["calls"] += 1
            result.usage["input_tokens"] += payload.get("prompt_eval_count", 0)
            result.usage["output_tokens"] += payload.get("eval_count", 0)
            if payload.get("done_reason") == "length":
                raise ollama.OllamaError("The local model reached its answer length limit.")
            message = payload.get("message", {})
            if not isinstance(message, dict):
                raise ollama.OllamaError("The local model returned an invalid message.")
            calls = message.get("tool_calls") or []
            if not calls:
                result.answer = (message.get("content") or "").strip()
                result.stop = "stop"
                if not result.answer or not any(not step.error and step.tool != "list_facts" for step in result.steps):
                    result.error = "The local model did not produce an investigation grounded in the records."
                    return result
                result.cited = list(dict.fromkeys(re.findall(r"\[([\w.-]+)\](?!\()", result.answer)))
                result.unknown_citations = [eid for eid in result.cited if eid not in memory.evidence]
                if memory.evidence and (not result.cited or result.unknown_citations):
                    result.error = "The local model did not cite valid supporting records."
                return result
            messages.append(message)
            for call in calls:
                function = call.get("function", {})
                name = function.get("name", "")
                args = function.get("arguments", {})
                try:
                    if isinstance(args, str):
                        args = json.loads(args)
                    output = tools.run(name, args)
                    failed = False
                except (KeyError, ValueError, TypeError) as error:
                    output = json.dumps({"error": str(error)})
                    failed = True
                result.steps.append(Step(name, args if isinstance(args, dict) else {}, output, failed))
                messages.append({"role": "tool", "tool_name": name, "content": output})
        result.stop = "step_limit"
        result.error = f"The local model did not finish within {max_steps} model turns."
    except (ollama.OllamaError, TypeError, ValueError, KeyError) as error:
        result.stop = "api_error"
        result.error = str(error)
    finally:
        result.usage["latency_ms"] = round((time.perf_counter() - start) * 1000)
    return result


def _run_compact_model(memory: Memory, question: str, *, model: str, deadline: float | None) -> AgentResult:
    tools = MemoryTools(memory)
    result = AgentResult("", provider=f"Local LLM · {model} (query planning)", usage={"calls": 0, "input_tokens": 0, "output_tokens": 0})
    start = time.perf_counter()

    def run(name, **args):
        output = tools.run(name, args)
        result.steps.append(Step(name, args, output))
        return json.loads(output)

    def generate(system, data, schema):
        payload = ollama.chat(
            [{"role": "system", "content": system}, {"role": "user", "content": json.dumps(data)}],
            [],
            model=model,
            deadline=deadline,
            response_schema=schema,
        )
        result.usage["calls"] += 1
        result.usage["input_tokens"] += payload.get("prompt_eval_count", 0)
        result.usage["output_tokens"] += payload.get("eval_count", 0)
        return json.loads(payload["message"]["content"])

    try:
        catalog = run("list_facts")
        if not catalog["facts"]:
            raise ollama.OllamaError("No supported changes were found in these records.")
        requested = rule_plan(question)
        service, fact = select_fact(memory, question, requested)
        scope = {"service": service, "fact": fact, "environment": requested.environment}
        schema = {
            "type": "object",
            "properties": {
                "operation": {"type": "string", "enum": ["compare", "current", "history", "conflicts"]},
            },
            "required": ["operation"],
            "additionalProperties": False,
        }
        plan = generate(
            "Choose compare for a question about what happened or what was known at a time; current for latest status; history for a timeline; "
            "conflicts for disagreements. The application supplies the case scope. Return only the JSON operation.",
            {"question": question, "case_scope": scope},
            schema,
        )
        if plan.get("operation") not in schema["properties"]["operation"]["enum"]:
            raise ollama.OllamaError("The local model could not match the question to the case.")
        result.steps.append(Step("plan_query", {"question": question}, json.dumps({**plan, "scope_from_case": scope})))
        full_time = FULL_TIME.search(question)
        timestamp = full_time[0].replace("T", " ") if full_time else rule_plan(question).time
        timestamp = tools._time(timestamp).strftime("%Y-%m-%d %H:%M") if timestamp else tools.latest.strftime("%Y-%m-%d %H:%M")
        known = run("knowable_at", **scope, time=timestamp)
        actual = run("value_at", **scope, time=timestamp)
        checked = {"time": timestamp, "target": scope, "what_the_team_knew": known, "what_later_records_revealed": actual}
        if plan["operation"] in ("history", "conflicts"):
            args = scope if plan["operation"] == "history" else {**scope, "time": timestamp}
            checked[plan["operation"]] = run(plan["operation"], **args)
        ids = list(dict.fromkeys([*known["supporting_evidence"], *actual["supporting_evidence"]]))
        if not ids:
            raise ollama.OllamaError("The selected question has no supporting records.")
        sources = run("get_evidence", ids=ids[:20])
        result.cited = ids
        known_refs = " ".join(f"[{eid}]" for eid in known["supporting_evidence"])
        actual_refs = " ".join(f"[{eid}]" for eid in actual["supporting_evidence"])
        name = display_fact(fact)
        result.answer = (
            f"At {timestamp}, the records available to the team showed **{name}: {known['value'] or 'unknown'}**. {known_refs}\n\n"
            f"Using all supporting records, **{name} was {actual['value'] or 'unknown'} at that same time**. {actual_refs}"
        )
        if known["value"] == actual["value"]:
            result.answer += "\n\nThe two views agree."
        else:
            latest_source = max(source["received"] for source in sources)
            result.answer += f"\n\nThe later supporting record was received at {latest_source} UTC."
        if plan["operation"] == "history":
            for row in checked["history"]:
                result.answer += f"\n- From {row['from']}: {row['value']} [{row['evidence']}]"
        elif plan["operation"] == "conflicts":
            groups = checked["conflicts"]["conflicts"]
            result.answer += f"\n\n{len(groups)} conflicting value(s) at this time."
        result.stop = "stop"
    except (ollama.OllamaError, ValueError, TypeError, KeyError) as error:
        result.error = str(error)
        result.stop = "model_error"
    finally:
        result.usage["latency_ms"] = round((time.perf_counter() - start) * 1000)
    return result


def _run_local(memory: Memory, question: str) -> AgentResult:
    tools = MemoryTools(memory)
    result = AgentResult("", stop="stop")

    def run(name: str, **args):
        output = tools.run(name, args)
        result.steps.append(Step(name, args, output))
        return json.loads(output)

    known_facts = run("list_facts")["facts"]
    if not known_facts:
        result.answer = "Add evidence that names a component version or feature flag before investigating."
        return result
    plan = rule_plan(question)
    service, fact = select_fact(memory, question, plan)
    if plan.component and fact != f"{plan.component}_version" and not fact.startswith("flag:"):
        result.answer = f"No {plan.component} version is tracked for {service}."
        return result
    scope = {"service": service, "fact": fact, "environment": plan.environment}
    full_time = FULL_TIME.search(question)
    timestamp = full_time[0].replace("T", " ") if full_time else plan.time
    if timestamp:
        try:
            at = tools._time(timestamp)
        except ValueError:
            result.answer = "Use a valid time such as 10:05 or 2026-12-08 10:05."
            return result
        timestamp = at.strftime("%Y-%m-%d %H:%M")

    def refs(ids: list[str]) -> str:
        for eid in ids:
            if eid not in result.cited:
                result.cited.append(eid)
        return " " + " ".join(f"[{eid}]" for eid in ids) if ids else ""

    def summarize(label: str, answer: dict) -> str:
        record_ids = answer["supporting_evidence"] or [eid for conflict in answer["conflicts"] for eid in conflict["evidence"]]
        description = STATUS_TEXT.get(answer["status"], answer["status"])
        return f"**{label}** · {answer['value'] or 'Unknown'} ({description.lower()}).{refs(record_ids)}"

    name = display_fact(fact)
    lines = [f"**{service} · {name} · {display_environment(plan.environment)}**"]
    if plan.tool == "history" and not timestamp:
        history = run("history", **scope)
        lines += [f"- From {row['from']} · {row['value']}{refs(row['evidence'].split(', '))}" for row in history[-10:]]
        if not history:
            lines.append("There are no machine records for this service and environment.")
    elif timestamp:
        known = run("knowable_at", **scope, time=timestamp)
        actual = run("value_at", **scope, time=timestamp)
        lines.extend([summarize(f"What the team knew at {timestamp}", known), summarize("What later records revealed", actual)])
    else:
        lines.append(summarize("Latest assessment", run("current_state", **scope)))

    if plan.tool == "conflicts" or timestamp:
        conflicts = run("conflicts", **scope, time=timestamp or tools.latest.strftime("%Y-%m-%d %H:%M"))["conflicts"]
        for conflict in conflicts:
            lines.append(
                f"- Disagreeing value **{conflict['value']}** · {conflict['independent_sources']} independent sources.{refs(conflict['evidence'])}"
            )
        if plan.tool == "conflicts" and not conflicts:
            lines.append("No open conflicts for this fact at the selected time.")
    if result.cited:
        run("get_evidence", ids=result.cited[:20])
    result.answer = "\n\n".join(lines)
    return result


def investigate(
    mem: Memory,
    question: str,
    *,
    use_cloud: bool = False,
    client: Callable[[dict], dict] | None = None,
    max_steps: int = MAX_STEPS,
    deadline: float | None = None,
    provider: str | None = None,
    model: str | None = None,
) -> AgentResult:
    if provider == "ollama":
        response = _run_ollama(mem, question, model=model, deadline=deadline, max_steps=max_steps)
        if not response.error:
            return response
        local = _run_local(mem, question)
        local.notice = f"{response.error} Showing the record-based answer."
        return local
    if client is not None:
        return _run_gemini(mem, question, client, max_steps)
    if use_cloud and llm.available():
        generate = llm.generate if deadline is None else lambda body: llm.generate(body, deadline=deadline)
        cloud = _run_gemini(mem, question, generate, max_steps)
        if not cloud.error:
            return cloud
        local = _run_local(mem, question)
        local.notice = f"{cloud.error} Showing a local investigation."
        return local
    return _run_local(mem, question)
