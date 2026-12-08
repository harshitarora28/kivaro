"""Route a question to one memory query and format the result."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from . import llm
from .engine import Answer, Memory
from .resolve import FLAG_PREFIX, VOCAB, attribute_for, component_of, display_component, is_flag, normalize_component, normalize_env


class QueryPlan(BaseModel):
    tool: Literal["value_at", "knowable_at", "current", "history", "conflicts"] = Field(
        description=(
            "value_at: what was actually running at a time (using everything known now). "
            "knowable_at: what an engineer could have known at that time (only evidence that had arrived). "
            "current: what is running now. history: full timeline. conflicts: disagreeing evidence."
        )
    )
    service: str | None = Field(default=None, description="Service named in the question, or null.")
    component: str | None = Field(default=None, description="Component named in the question (e.g. python, node, postgres), or null.")
    environment: str = Field(default="prod", description="Environment named in the question; 'prod' if none.")
    time: str | None = Field(default=None, description="'HH:MM' if the question names a time, else null.")


SYSTEM = """You route an on-call engineer's question to exactly one memory operation.
Pick 'knowable_at' when the question is about what someone knew / could have known / was told at a time.
Pick 'value_at' when it asks what was actually running at a specific time.
Pick 'history' for timelines or 'before/after' questions without a specific time; 'conflicts' for disagreements.
Otherwise 'current'. Copy service and component names as written; use null if absent."""

STATUS_TEXT = {
    "verified": "Confirmed by a machine record",
    "verified_disputed": "Confirmed by a machine record; later reports disagree",
    "reported": "Reported by independent sources; not yet confirmed by a machine record",
    "disputed": "Disputed",
    "insufficient": "Insufficient evidence",
}


def _n(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


TIME_RE = re.compile(r"\b(\d{1,2}):(\d{2})\b")


def rule_plan(q: str) -> QueryPlan:
    ql = q.lower()
    env_m = VOCAB.env_pattern().search(q)
    tm = TIME_RE.search(q)
    if re.search(r"\b(know|knew|known|told|aware|could have)\b", ql) and tm:
        tool = "knowable_at"
    elif re.search(r"\b(conflict|conflicting|disagree|dispute|rumou?r)", ql):
        tool = "conflicts"
    elif tm:
        tool = "value_at"
    elif re.search(r"\b(history|timeline|before|after|changed)\b", ql):
        tool = "history"
    else:
        tool = "current"
    comp = next((c for c in (normalize_component(w) for w in re.findall(r"[A-Za-z.]+", q)) if c), None)
    return QueryPlan(
        tool=tool,
        service=None,
        component=comp,
        environment=normalize_env(env_m.group(1)) if env_m else "prod",
        time=f"{tm.group(1)}:{tm.group(2)}" if tm else None,
    )


def select_fact(mem: Memory, question: str, plan: QueryPlan) -> tuple[str | None, str | None]:
    """Choose (service, attribute) among those present in memory."""
    keys = mem.entities()
    if not keys:
        return None, None
    services = sorted({e for e, _ in keys})
    weight = Counter(c.entity for c in mem.claims)
    svc = None
    if plan.service:
        svc = next((s for s in services if s == plan.service.strip().lower()), None)
    if svc is None:
        mentioned = [s for s in services if re.search(r"(?<![\w-])" + re.escape(s) + r"(?![\w-])", question, re.I)]
        svc = mentioned[0] if mentioned else max(services, key=lambda s: weight[s])
    attrs = sorted({a for e, a in keys if e == svc})
    flagged = [a for a in attrs if is_flag(a) and re.search(re.escape(a[len(FLAG_PREFIX) :]).replace("_", "[ _-]"), question, re.I)]
    if flagged:
        return svc, flagged[0]
    comp = normalize_component(plan.component) if plan.component else None
    if comp and attribute_for(comp) in attrs:
        return svc, attribute_for(comp)
    aweight = Counter(c.attribute for c in mem.claims if c.entity == svc)
    return svc, max(attrs, key=lambda a: aweight[a])


@dataclass
class Response:
    plan: QueryPlan
    planner: str
    text: str
    answer: Answer | None = None


def ask(mem: Memory, question: str, now: datetime, use_llm: bool = True) -> Response:
    plan, planner = None, "rules"
    if use_llm and llm.available():
        plan = llm.parse("plan_query", SYSTEM, question, QueryPlan)
        planner = f"Gemini ({llm.MODEL})" if plan else "rules (Gemini call failed)"
    if plan is None:
        plan = rule_plan(question)

    svc, attr = select_fact(mem, question, plan)
    if svc is None:
        return Response(plan, planner, "The memory is empty.")
    plan.service, plan.component = svc, component_of(attr)
    name = display_component(attr)
    env = normalize_env(plan.environment) or "prod"
    plan.environment = env
    at = now
    if plan.time:
        try:
            h, m = plan.time.split(":")
            at = now.replace(hour=int(h), minute=int(m), second=0, microsecond=0)
        except ValueError:
            return Response(plan, planner, "Enter a time between 00:00 and 23:59.")

    if plan.tool in ("value_at", "knowable_at", "current"):
        known = at if plan.tool == "knowable_at" else None
        a = mem.value_at(svc, attr, env, at=at, known_at=known)
        if plan.tool == "knowable_at":
            head = f"At {at:%H:%M}, the evidence available showed {env} {svc} with {name} {a.value or 'unknown'}."
        elif plan.tool == "value_at":
            head = f"Using everything known now, {env} {svc} had {name} {a.value or 'unknown'} at {at:%H:%M}."
        else:
            head = f"{env.capitalize()} {svc} currently has {name} {a.value or 'unknown'}."
        text = f"{head}\n\n{STATUS_TEXT.get(a.status, a.status)} (confidence: {a.confidence}).\n\n{a.explanation}"
        if plan.tool == "knowable_at":
            actual = mem.value_at(svc, attr, env, at=at)
            if actual.value != a.value:
                text += f"\n\nNote: evidence that arrived later shows it was actually {name} {actual.value} at {at:%H:%M}."
        return Response(plan, planner, text, a)

    if plan.tool == "history":
        h = mem.history(svc, attr, env)
        if not h:
            return Response(plan, planner, f"No verified {name} history for {env} {svc}.")
        lines = [
            f"- {name} {x['value']}: {x['valid_from']:%b %d %H:%M} → {x['valid_to']:%b %d %H:%M}"
            if x["valid_to"]
            else f"- {name} {x['value']}: {x['valid_from']:%b %d %H:%M} → now"
            for x in h
        ]
        plans = [c for c in mem.planned(svc, attr) if c.env == env]
        if plans:
            pl = plans[-1]
            state = "already done, confirmed by a deploy record" if pl.value == h[-1]["value"] else "not yet confirmed"
            lines.append(f'- Planned change to {name} {pl.value} ({state}): "{pl.quote}"')
        return Response(plan, planner, f"Verified {name} timeline for {env} {svc}:\n" + "\n".join(lines))

    a = mem.value_at(svc, attr, env, at=at)
    if not a.conflicts:
        return Response(plan, planner, f"No open conflicts for {name} in {env} {svc}. {a.explanation}", a)
    lines = [
        f"- {name} {c['value']}: {_n(c['messages'], 'message')} from {_n(c['independent_sources'], 'independent source')}"
        for c in a.conflicts
    ]
    head = f"Current answer: {name} {a.value or 'unknown'} ({STATUS_TEXT.get(a.status, a.status).lower()})."
    return Response(plan, planner, f"{head} Disagreeing evidence:\n" + "\n".join(lines), a)
