"""The Workspace (sandbox) handles evidence that no scenario anticipated."""

from __future__ import annotations

from datetime import datetime

import pytest

from memorymesh import Evidence, Policy
from memorymesh.sandbox import Sandbox, board, machine_record

DAY = datetime(2026, 12, 8)


def at(hhmm: str) -> datetime:
    h, m = hhmm.split(":")
    return DAY.replace(hour=int(h), minute=int(m))


def state(sb: Sandbox, **policy) -> dict:
    m = sb.build(Policy(**policy), use_llm=False)
    now = max(r.arrival for r in sb.rows)
    return {(r["Service"], r["Component"], r["Environment"]): r["Believed version"] for r in board(m, at=now)}


def test_unscripted_session_with_an_unseen_service():
    sb = Sandbox()
    sb.add(
        Evidence(
            "M1", machine_record("deploy_log", "orders", "prod", "node", "18.19", "09:00"), "deploy-pipeline", "deploy_log", at("09:00")
        )
    )
    assert state(sb) == {("orders", "Node.js", "prod"): "18.19"}

    # A rumour, forwarded by three people: still one source, so the machine record stands.
    sb.add(Evidence("M2", "pretty sure orders prod is already on node 22", "dana", "chat", at("09:05")))
    for i, who in enumerate(["kim", "raj", "lee"], start=3):
        sb.add(Evidence(f"M{i}", "Fwd: orders prod on node 22 now", who, "chat", at(f"09:0{i + 3}"), forwarded_from="M2"))
    assert state(sb)[("orders", "Node.js", "prod")] == "18.19"

    # The same rumour forwarded without tracking copies is accepted: the toggle changes the outcome.
    assert state(sb, use_provenance=False)[("orders", "Node.js", "prod")] == "22"

    # A second, independent person confirms a different version: two sources override the record.
    sb.add(Evidence("M6", "upgraded orders prod to node 20.11 by hand", "omar", "chat", at("09:20")))
    sb.add(Evidence("M7", "confirmed, orders prod health check says node 20.11", "lina", "chat", at("09:22")))
    assert state(sb)[("orders", "Node.js", "prod")] == "20.11"

    # A different component on the same service is tracked separately.
    sb.add(
        Evidence(
            "M8", machine_record("deploy_log", "orders", "prod", "postgres", "16.4", "09:30"), "deploy-pipeline", "deploy_log", at("09:30")
        )
    )
    s = state(sb)
    assert s[("orders", "PostgreSQL", "prod")] == "16.4" and s[("orders", "Node.js", "prod")] == "20.11"


def test_late_record_changes_the_past_but_not_what_was_known():
    sb = Sandbox()
    sb.add(Evidence("M1", machine_record("deploy_log", "ledger", "prod", "java", "17", "09:00"), "ci", "deploy_log", at("09:00")))
    sb.add(Evidence("M2", machine_record("deploy_log", "ledger", "prod", "java", "21", "09:30"), "ci", "deploy_log", at("10:00")))
    m = sb.build(use_llm=False)
    assert m.value_at("ledger", "java_version", "prod", at=at("09:45")).value == "21"
    assert m.value_at("ledger", "java_version", "prod", at=at("09:45"), known_at=at("09:45")).value == "17"


def test_questions_and_plans_do_not_become_facts():
    sb = Sandbox()
    sb.add(Evidence("M1", machine_record("deploy_log", "auth", "prod", "redis", "7.2", "09:00"), "ci", "deploy_log", at("09:00")))
    sb.add(Evidence("M2", "is auth prod on redis 7.4?", "sam", "chat", at("09:01")))
    sb.add(Evidence("M3", "we will move auth prod to redis 7.4 next week", "sam", "plan", at("09:02")))
    assert state(sb) == {("auth", "Redis", "prod"): "7.2"}


def test_forward_must_reference_an_earlier_item():
    sb = Sandbox()
    sb.add(Evidence("M1", "orders prod on node 22", "a", "chat", at("09:10")))
    with pytest.raises(ValueError):
        sb.add(Evidence("M2", "Fwd: orders prod on node 22", "b", "chat", at("09:05"), forwarded_from="M1"))
    with pytest.raises(ValueError):
        sb.add(Evidence("M3", "Fwd", "b", "chat", at("09:15"), forwarded_from="M9"))


def test_machine_record_builder_round_trips_through_the_parser():
    from memorymesh.extract import parse_machine_record

    for comp, ver in [("python", "3.12"), ("node", "20.11"), ("postgres", "16.2"), ("java", "21"), ("redis", "7.4")]:
        kind, claims = parse_machine_record(machine_record("deploy_log", "svc-x", "staging", comp, ver, "10:00"))
        assert kind == "DEPLOY OK" and [(c.service, c.component, c.value, c.environment) for c in claims] == [
            ("svc-x", comp, ver, "staging")
        ]
