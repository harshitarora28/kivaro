"""Load scenario evidence and replay it against a reference timeline."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from .engine import Claim, Evidence, Memory, Policy
from .extract import extract, learn
from .resolve import attribute_for, display_component

SCENARIO_DIR = Path(__file__).with_name("scenarios")


@dataclass
class Step:
    time: str
    evidence: list[str]
    title: str
    narration: str
    at_incident: bool = False
    expect: dict = field(default_factory=dict)  # {"memorymesh": "correct"|"wrong", "naive": ...}


@dataclass
class Scenario:
    id: str
    title: str
    intro: str
    question: str
    date: datetime
    service: str
    component: str
    environment: str
    incident: datetime
    truth: list[tuple[datetime, str]]
    evidence: list[dict]
    steps: list[Step]
    summary: str = ""
    counterfactual: dict | None = None

    def time(self, s: str) -> datetime:
        s = s.strip()
        if re.fullmatch(r"\d{1,2}:\d{2}", s):
            h, m = s.split(":")
            return self.date.replace(hour=int(h), minute=int(m))
        return datetime.strptime(s, "%Y-%m-%d %H:%M")

    @property
    def attribute(self) -> str:
        return attribute_for(self.component)

    @property
    def component_name(self) -> str:
        return display_component(self.attribute)

    def truth_at(self, at: datetime) -> str | None:
        value = None
        for start, v in self.truth:
            if start <= at:
                value = v
        return value

    def stream(self, event_time_overrides: dict[str, str] | None = None, use_llm: bool = False) -> list[tuple[Evidence, list[Claim]]]:
        """Evidence in arrival order with extracted claims. Overrides change the ``at=`` of a machine record."""
        overrides = event_time_overrides or {}
        known: list[str] = [self.service]
        flags: list[tuple[str, str]] = []
        out = []
        for row in sorted(self.evidence, key=lambda r: self.time(r["arrival"])):
            text = row["text"]
            if row["id"] in overrides:
                text = re.sub(r"\bat=\S+(?: \d{2}:\d{2})?", f"at={overrides[row['id']]}", text, count=1)
            ev = Evidence(row["id"], text, row["source"], row["kind"], self.time(row["arrival"]), row.get("forwarded_from"))
            claims, _ = extract(ev, use_llm=use_llm, known_services=tuple(known), known_flags=tuple(flags))
            learn(ev, claims, known, flags)
            out.append((ev, claims))
        return out

    def memory(self, until: datetime | None = None, policy: Policy | None = None, **kw) -> Memory:
        m = Memory(policy)
        for ev, claims in self.stream(**kw):
            if until is None or ev.arrival <= until:
                m.add(ev, claims)
        return m

    def naive_answer(self, until: datetime, **kw) -> tuple[str | None, Evidence | None]:
        """Baseline: the latest message about this environment (or with none) received by ``until``, taken at face value."""
        best = None
        for ev, claims in self.stream(**kw):
            if ev.arrival > until:
                continue
            for c in claims:
                if (
                    c.entity == self.service
                    and c.attribute == self.attribute
                    and c.modality == "completed"
                    and c.env in (self.environment, None)
                    and (best is None or ev.arrival >= best[0].arrival)
                ):
                    best = (ev, c)
        return (best[1].value, best[0]) if best else (None, None)


def load(path_or_id: str | Path) -> Scenario:
    path = Path(path_or_id)
    if not path.suffix:
        path = SCENARIO_DIR / f"{path_or_id}.json"
    d = json.loads(path.read_text(encoding="utf-8"))
    date = datetime.strptime(d["date"], "%Y-%m-%d")
    sc = Scenario(
        id=d["id"],
        title=d["title"],
        intro=d["intro"],
        question=d.get("question", ""),
        date=date,
        service=d["service"],
        component=d["component"],
        environment=d.get("environment", "prod"),
        incident=date,
        truth=[],
        evidence=d["evidence"],
        steps=[Step(**s) for s in d.get("steps", [])],
        summary=d.get("summary", ""),
        counterfactual=d.get("counterfactual"),
    )
    sc.incident = sc.time(d["incident"])
    sc.truth = sorted((sc.time(t), v) for t, v in d["truth"])
    return sc


def available() -> list[Scenario]:
    return [load(p) for p in sorted(SCENARIO_DIR.glob("*.json"))]
