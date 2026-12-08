"""Checkout evidence fixture for the CLI and regression tests."""

from __future__ import annotations

from datetime import datetime, timedelta

from .engine import Claim, Evidence, Memory, Policy

DAY = datetime(2026, 12, 7)


def t(hhmm: str, day: datetime = DAY) -> datetime:
    h, m = hhmm.split(":")
    return day.replace(hour=int(h), minute=int(m))


INCIDENT_TIME = t("10:05")


def incident_stream(prod_upgrade_time: datetime | None = None) -> list[tuple[Evidence, list[Claim]]]:
    """Evidence in arrival order, each with its gold extracted claims."""
    up = prod_upgrade_time or t("09:58")
    S = []

    def add(eid, text, source, kind, arrival, claims, fwd=None):
        ev = Evidence(eid, text, source, kind, arrival, forwarded_from=fwd)
        S.append((ev, [Claim(id=f"{eid}.c{i}", evidence_id=eid, **c) for i, c in enumerate(claims)]))

    py = dict(entity="checkout", attribute="python_version")
    add(
        "E1",
        "DEPLOY OK service=checkout env=prod runtime=python3.10 at=09:00",
        "ci-bot",
        "deploy_log",
        t("09:00"),
        [dict(**py, value="3.10", env="prod", event_time=t("09:00"), quote="env=prod runtime=python3.10")],
    )
    add(
        "E2",
        "Migration plan: checkout prod moves to Python 3.12 this Friday.",
        "platform-team (confluence)",
        "plan",
        t("09:30"),
        [dict(**py, value="3.12", env="prod", modality="planned", quote="prod moves to Python 3.12 this Friday")],
    )
    add(
        "E3",
        "DEPLOY OK service=checkout env=staging runtime=python3.12 at=09:40",
        "ci-bot",
        "deploy_log",
        t("09:40"),
        [dict(**py, value="3.12", env="staging", event_time=t("09:40"), quote="env=staging runtime=python3.12")],
    )
    add(
        "E4",
        "checkout upgraded to 3.12 🎉 (link to CI run)",
        "priya (slack)",
        "chat",
        t("09:42"),
        [dict(**py, value="3.12", env=None, quote="checkout upgraded to 3.12")],
        fwd="E3",
    )
    forwards = [
        ("E5", "fyi checkout is on 3.12 now", "arjun (slack)", None),
        ("E6", "checkout upgraded to 3.12", "meera (slack)", None),
        ("E7", "heads up: prod checkout is on python 3.12 now", "dev (slack)", "prod"),
        ("E8", "checkout on 3.12 👍", "sam (slack)", None),
        ("E9", "prod is running 3.12 for checkout", "lee (slack)", "prod"),
    ]
    for i, (eid, text, src, env) in enumerate(forwards):
        add(
            eid,
            f"Fwd: {text}",
            src,
            "chat",
            t("09:44") + timedelta(minutes=2 * i),
            [dict(**py, value="3.12", env=env, quote=text)],
            fwd="E4",
        )
    add(
        "E10",
        f"DEPLOY OK service=checkout env=prod runtime=python3.12 at={up:%H:%M} (delivered late by log pipeline)",
        "ci-bot",
        "deploy_log",
        t("10:20"),
        [dict(**py, value="3.12", env="prod", event_time=up, quote="env=prod runtime=python3.12")],
    )
    add(
        "E11",
        "DEPLOY OK service=checkout env=prod runtime=python3.9 at=2026-11-01 10:00 (backfilled record)",
        "log-backfill",
        "deploy_log",
        t("10:30"),
        [dict(**py, value="3.9", env="prod", event_time=datetime(2026, 11, 1, 10, 0), quote="runtime=python3.9 at=2026-11-01")],
    )
    return S


def build_memory(prod_upgrade_time: datetime | None = None, until: datetime | None = None, policy: Policy | None = None) -> Memory:
    mem = Memory(policy)
    for ev, claims in incident_stream(prod_upgrade_time):
        if until is not None and ev.arrival > until:
            break
        mem.add(ev, claims)
    return mem
