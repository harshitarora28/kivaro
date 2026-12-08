"""Generate deployment timelines and their observable evidence."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from memorymesh import Claim, Evidence
from memorymesh.resolve import attribute_for

# Components and their version ladders. Python is the vocabulary's default component,
# so Python messages may omit the word "python"; other components are always named.
COMPONENTS = {
    "python": ["3.8", "3.9", "3.10", "3.11", "3.12", "3.13"],
    "node": ["16.20", "18.19", "20.11", "21.7", "22.1", "23.3"],
    "postgres": ["13.14", "14.11", "15.6", "16.2", "17.0", "17.2"],
}
COMPONENT_WEIGHTS = {"python": 0.5, "node": 0.25, "postgres": 0.25}
VERSIONS = COMPONENTS["python"]
# Half the services are absent from the vocabulary; they must be learned from machine records.
SERVICES = ["checkout", "payments", "search", "inventory", "orders", "ledger", "auth", "notifications"]
RECORD_FIELD = {"python": "runtime=python{v}", "node": "runtime=node{v}", "postgres": "postgres={v}"}
RENDER = {
    "dev": {"python": ["{v}", "python {v}"], "node": ["node {v}"], "postgres": ["postgres {v}"]},
    "test": {"python": ["py{v}", "Python {v}", "{v}"], "node": ["Node.js {v}", "nodejs {v}"], "postgres": ["PostgreSQL {v}", "pg {v}"]},
}
PEOPLE = ["priya", "arjun", "meera", "dev", "sam", "lee", "nisha", "omar", "kai", "zoe", "ravi", "ana"]
DAY = datetime(2026, 12, 7)

# Message wording: dev and test pools are disjoint so the test split checks extraction on unseen phrasing.
TEMPLATES = {
    "dev": {
        "announce": ["{svc} upgraded to {rt}", "{svc} now on {rt}"],
        "forward_plain": ["fyi {svc} is on {rt} now", "{svc} on {rt}"],
        "forward_prod": ["prod {svc} is on {rt} now", "heads up: production {svc} runs {rt}"],
        "rumor": ["pretty sure prod {svc} is on {rt}", "prod {svc} runs {rt} I think"],
        "report": ["just upgraded prod {svc} to {rt}", "prod {svc} is now on {rt}, deploy went fine"],
        "plan": ["Plan: prod {svc} will move to {rt} next week"],
        "ambiguous": ["{svc} running {rt} now"],
    },
    "test": {
        "announce": ["{svc} bumped to {rt} 🎉", "rolled {svc} onto {rt}"],
        "forward_plain": ["Fwd: {svc} is running {rt}", "sharing: {svc} moved to {rt}"],
        "forward_prod": ["looks like {svc} in prod is {rt} now", "live {svc} on {rt}!"],
        "rumor": ["I heard production {svc} already runs {rt}", "prod {svc} should already be on {rt}, I believe"],
        "report": ["upgraded {svc} in production to {rt} just now", "done: live {svc} moved to {rt}"],
        "plan": ["{svc} prod migration to {rt} is scheduled for Friday"],
        "ambiguous": ["{svc} is on {rt} as of now"],
    },
}


@dataclass
class Story:
    """A group of evidence that tells one story (e.g. a rumour and all its forwards)."""

    kind: str  # genuine_update | rumor | staging_leak | plan | backfill | ambiguous
    evidence: list[str]
    value: str
    check_at: datetime | None = None  # for genuine updates: when the update should be accepted


@dataclass
class Incident:
    id: str
    service: str
    attribute: str
    stream: list[tuple[Evidence, list[Claim]]]
    prod_timeline: list[tuple[datetime, str]]  # (from, value), sorted
    stories: list[Story] = field(default_factory=list)
    questions: list[datetime] = field(default_factory=list)
    end: datetime = DAY.replace(hour=13)

    def truth(self, at: datetime) -> str | None:
        v = None
        for start, val in self.prod_timeline:
            if start <= at:
                v = val
        return v


def _mins(rng, a, b):
    return timedelta(minutes=rng.randint(a, b))


def generate(seed: int, split: str = "test", force: dict | None = None) -> Incident:
    rng = random.Random(seed)
    tpl = TEMPLATES[split]
    force = force or {}
    svc = rng.choice(SERVICES)
    comp = force.get("component") or rng.choices(list(COMPONENT_WEIGHTS), list(COMPONENT_WEIGHTS.values()))[0]
    attr = attribute_for(comp)
    ladder = COMPONENTS[comp]
    i0 = rng.randint(1, len(ladder) - 3)
    v_old, v0, v1 = ladder[i0 - 1], ladder[i0], ladder[i0 + rng.randint(1, 2)]
    wrong = rng.choice([v for v in ladder if v not in (v0, v1)])

    stream: list[tuple[Evidence, list[Claim]]] = []
    stories: list[Story] = []
    n = [0]

    def ev(text, source, kind, arrival, claim=None, fwd=None):
        n[0] += 1
        eid = f"E{n[0]}"
        e = Evidence(eid, text, source, kind, arrival, forwarded_from=fwd)
        cl = []
        if claim:
            cl = [Claim(id=f"{eid}.c0", evidence_id=eid, entity=svc, attribute=attr, quote=text, **claim)]
        stream.append((e, cl))
        return eid

    def log(env, v, at, arrival):
        return ev(
            f"DEPLOY OK service={svc} env={env} {RECORD_FIELD[comp].format(v=v)} at={at:%Y-%m-%d %H:%M}",
            "ci-bot",
            "deploy_log",
            arrival,
            dict(value=v, env=env, event_time=at),
        )

    def say(key, v, **kw):
        rt = rng.choice(RENDER[split][comp]).format(v=v)
        return rng.choice(tpl[key]).format(svc=svc, rt=rt, **kw)

    people = PEOPLE[:]
    rng.shuffle(people)

    # True timeline
    t0 = DAY.replace(hour=8)
    timeline = [(t0, v0)]
    log("prod", v0, t0, t0 + _mins(rng, 0, 2))

    has_up = force.get("upgrade", rng.random() < 0.75)
    t_up = DAY.replace(hour=9) + _mins(rng, 0, 90)
    if has_up:
        timeline.append((t_up, v1))
        mode = force.get("mode") or rng.choices(["on_time", "late", "reports_only"], [0.45, 0.35, 0.2])[0]
        if mode == "on_time":
            eid = log("prod", v1, t_up, t_up + _mins(rng, 0, 2))
            stories.append(Story("genuine_update", [eid], v1, stream[-1][0].arrival))
        elif mode == "late":
            eid = log("prod", v1, t_up, t_up + _mins(rng, 15, 60))
            stories.append(Story("genuine_update", [eid], v1, stream[-1][0].arrival))
        else:  # two independent engineers report it; the log arrives much later
            a = ev(say("report", v1), f"{people.pop()} (slack)", "chat", t_up + _mins(rng, 1, 5), dict(value=v1, env="prod"))
            b = ev(say("report", v1), f"{people.pop()} (slack)", "chat", t_up + _mins(rng, 6, 12), dict(value=v1, env="prod"))
            stories.append(Story("genuine_update", [a, b], v1, stream[-1][0].arrival))
            log("prod", v1, t_up, t_up + _mins(rng, 150, 200))

    # Staging change announced in chat and forwarded
    if force.get("staging", rng.random() < 0.7):
        t_s = (t_up if has_up else DAY.replace(hour=10)) - _mins(rng, 10, 40)
        s_log = log("staging", v1, t_s, t_s + _mins(rng, 0, 1))
        ann_by = people.pop()
        ann = ev(say("announce", v1), f"{ann_by} (slack)", "chat", t_s + _mins(rng, 1, 3), dict(value=v1, env=None), fwd=s_log)
        ids = [ann]
        k = force.get("staging_forwards", rng.randint(0, 6))
        for j in range(k):
            distorted = rng.random() < 0.4
            text = say("forward_prod" if distorted else "forward_plain", v1)
            ids.append(
                ev(
                    text,
                    f"{people[j % len(people)]} (slack)",
                    "chat",
                    t_s + timedelta(minutes=4 + 2 * j),
                    dict(value=v1, env="prod" if distorted else None),
                    fwd=ann,
                )
            )
        stories.append(Story("staging_leak", ids, v1))

    # Wrong rumour about prod, forwarded k times
    if force.get("rumor", rng.random() < 0.5):
        k = force.get("rumor_forwards", rng.randint(0, 6))
        t_r = DAY.replace(hour=9) + _mins(rng, 0, 150)
        r = ev(say("rumor", wrong), f"{people.pop()} (slack)", "chat", t_r, dict(value=wrong, env="prod"))
        ids = [r]
        for j in range(k):
            ids.append(
                ev(
                    "Fwd: " + say("forward_prod", wrong),
                    f"{people[j % len(people)]} (slack)",
                    "chat",
                    t_r + timedelta(minutes=1 + j),
                    dict(value=wrong, env="prod"),
                    fwd=r,
                )
            )
        stories.append(Story("rumor", ids, wrong))

    # Plan for a future change
    if force.get("plan", rng.random() < 0.5):
        pv = rng.choice([v1, wrong])
        eid = ev(
            say("plan", pv),
            "platform-team (confluence)",
            "plan",
            DAY.replace(hour=8) + _mins(rng, 30, 200),
            dict(value=pv, env="prod", modality="planned"),
        )
        stories.append(Story("plan", [eid], pv))

    # Backfilled old record
    if force.get("backfill", rng.random() < 0.4):
        old_at = DAY - timedelta(days=rng.randint(10, 40))
        eid = log("prod", v_old, old_at, DAY.replace(hour=9) + _mins(rng, 30, 220))
        stories.append(Story("backfill", [eid], v_old))
        timeline.insert(0, (old_at, v_old))  # the old record is TRUE history: prod ran v_old before 08:00

    # Message with no environment
    if force.get("ambiguous", rng.random() < 0.3):
        eid = ev(
            say("ambiguous", v1), f"{people.pop()} (slack)", "chat", DAY.replace(hour=9) + _mins(rng, 0, 200), dict(value=v1, env=None)
        )
        stories.append(Story("ambiguous", [eid], v1))

    # Hard cases: realistic situations that break memorymesh's assumptions
    # (a) two people independently repeat the same wrong value (e.g. both read a stale dashboard)
    if force.get("independent_wrong", rng.random() < 0.15):
        t_w = DAY.replace(hour=9) + _mins(rng, 0, 150)
        a = ev(say("rumor", wrong), f"{people.pop()} (slack)", "chat", t_w, dict(value=wrong, env="prod"))
        b = ev(say("rumor", wrong), f"{people.pop()} (slack)", "chat", t_w + _mins(rng, 2, 15), dict(value=wrong, env="prod"))
        stories.append(Story("hard_independent_wrong", [a, b], wrong))
    # (b) a rumour copy-pasted by hand: no forward link, so provenance cannot see it is one source
    if force.get("unlinked_copies", rng.random() < 0.15):
        t_c = DAY.replace(hour=9) + _mins(rng, 0, 150)
        text = say("rumor", wrong)
        ids = [
            ev(text, f"{people[j % len(people)]} (slack)", "chat", t_c + timedelta(minutes=2 * j), dict(value=wrong, env="prod"))
            for j in range(rng.randint(2, 5))
        ]
        stories.append(Story("hard_unlinked_copies", ids, wrong))
    # (c) a real rollback that only one engineer mentions; no deploy log is ever written
    if has_up and force.get("rollback", rng.random() < 0.15):
        last_up = max(stream[i][0].arrival for i in range(len(stream)) if stream[i][0].kind == "deploy_log")
        t_rb = max(t_up, last_up) + _mins(rng, 20, 60)
        timeline.append((t_rb, v0))
        eid = ev(
            say("report", v0).replace("upgraded", "rolled back"),
            f"{people.pop()} (slack)",
            "chat",
            t_rb + _mins(rng, 1, 5),
            dict(value=v0, env="prod"),
        )
        stories.append(Story("hard_genuine_rollback", [eid], v0, stream[-1][0].arrival))
        qs_extra = [t_rb + timedelta(minutes=10)]
    else:
        qs_extra = []

    stream.sort(key=lambda x: (x[0].arrival, int(x[0].id[1:])))
    qs = [t0 - timedelta(minutes=30), DAY.replace(hour=12, minute=30)]
    if has_up:
        qs += [t_up - timedelta(minutes=5), t_up + timedelta(minutes=5)]
    else:
        qs += [DAY.replace(hour=10)]
    qs += qs_extra
    timeline.sort()
    return Incident(f"{split}-{seed}", svc, attr, stream, timeline, stories, sorted(qs))


def dataset(split: str, n: int) -> list[Incident]:
    base = 0 if split == "dev" else 10_000
    return [generate(base + i, split) for i in range(n)]
