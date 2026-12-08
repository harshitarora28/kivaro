"""Evidence entered in the workspace and the queries that display it."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime

from .engine import Answer, Claim, Evidence, Memory, Policy
from .extract import extract, learn
from .resolve import display_component, normalize_flag


@dataclass
class Sandbox:
    rows: list[Evidence] = field(default_factory=list)
    methods: dict[str, str] = field(default_factory=dict)
    _cache: dict[tuple, tuple[list[Claim], str]] = field(default_factory=dict)  # avoids repeated model calls on rerun

    def next_id(self) -> str:
        return f"M{len(self.rows) + 1}"

    def add(self, ev: Evidence) -> None:
        if ev.forwarded_from:
            original = next((r for r in self.rows if r.id == ev.forwarded_from), None)
            if original is None:
                raise ValueError(f"{ev.forwarded_from} does not exist.")
            if ev.arrival < original.arrival:
                raise ValueError("A copy cannot arrive before its original.")
        if any(r.id == ev.id for r in self.rows):
            raise ValueError(f"{ev.id} already exists.")
        self.rows.append(ev)

    def build(self, policy: Policy | None = None, until: datetime | None = None, use_llm: bool = True) -> Memory:
        """Re-extract and re-ingest every row in arrival order; services are learned from machine records."""
        m = Memory(policy)
        known: list[str] = []
        flags: list[tuple[str, str]] = []
        for ev in sorted(self.rows, key=lambda r: r.arrival):
            if until is not None and ev.arrival > until:
                continue
            key = (ev.id, ev.text, ev.kind, ev.arrival, tuple(known), tuple(flags), use_llm)
            if key not in self._cache:
                self._cache[key] = extract(ev, use_llm=use_llm, known_services=tuple(known), known_flags=tuple(flags))
            cached, method = self._cache[key]
            claims = [replace(claim) for claim in cached]
            self.methods[ev.id] = method
            learn(ev, claims, known, flags)
            m.add(replace(ev), claims)
        return m


def board(m: Memory, at: datetime, known_at: datetime | None = None) -> list[dict]:
    """Current belief for every (service, component, environment) the memory has heard about."""
    rows = []
    for entity, attr in m.entities():
        envs = sorted({c.env for c in m.claims_for(entity, attr) if c.env}, key=lambda e: (e != "prod", e))
        for env in envs:
            a: Answer = m.value_at(entity, attr, env, at=at, known_at=known_at)
            disagree = sum(c["independent_sources"] for c in a.conflicts if c["value"] != a.value)
            rows.append(
                {
                    "Service": entity,
                    "Component": display_component(attr),
                    "Environment": env,
                    "Believed version": a.value or "unknown",
                    "Status": a.status.replace("_", " "),
                    "Confidence": a.confidence,
                    "Disagreeing sources": disagree,
                    "Why": a.explanation,
                }
            )
    return rows


def claims_of(m: Memory, evidence_id: str) -> list[Claim]:
    return [c for c in m.claims if c.evidence_id == evidence_id]


def machine_record(kind: str, service: str, env: str, component: str, version: str, event_time: str) -> str:
    head = "DEPLOY OK" if kind == "deploy_log" else "RUNTIME OBSERVED"
    field_ = f"runtime={component}{version}" if component in ("python", "node", "java", "ruby") else f"{component}={version}"
    return f"{head} service={service.strip()} env={env} {field_} at={event_time}"


def flag_record(service: str, env: str, flag: str, state: str, event_time: str) -> str:
    return f"FLAG SET service={service.strip()} env={env} flag={normalize_flag(flag)} state={state} at={event_time}"
