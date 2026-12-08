"""Feature flags go through the same engine as versions: same rules, different fact."""

from __future__ import annotations

from datetime import datetime

import pytest

from memorymesh import Evidence
from memorymesh.extract import extract, parse_machine_record
from memorymesh.resolve import display_component, normalize_flag, value_noun
from memorymesh.review import build_review, parse_csv
from memorymesh.sandbox import Sandbox, board, flag_record

DAY = datetime(2026, 12, 10)
A = "flag:new_checkout"


def at(hhmm: str) -> datetime:
    return DAY.replace(hour=int(hhmm[:2]), minute=int(hhmm[3:]))


def flags(text, kind="chat", known_flags=(("checkout", "new_checkout"),), known_services=()):
    cs, _ = extract(Evidence("X", text, "t", kind, at("12:00")), use_llm=False, known_flags=known_flags, known_services=known_services)
    return sorted((c.entity, c.attribute, c.value, c.env, c.modality) for c in cs)


def test_names_and_display():
    assert normalize_flag("New-Checkout") == "new_checkout"
    assert display_component(A) == "new_checkout flag" and value_noun(A) == "state" and value_noun("python_version") == "version"


@pytest.mark.parametrize(
    "text, expected",
    [
        ("FLAG SET service=checkout env=prod flag=new_checkout state=on at=13:40", [("checkout", A, "on", "prod", "completed")]),
        ("FLAG SET service=checkout env=prod flag=New-Checkout state=disabled at=13:40", [("checkout", A, "off", "prod", "completed")]),
        ("FLAG SET service=checkout env=prod flag=new_checkout state=maybe at=13:40", []),
    ],
)
def test_flag_records(text, expected):
    assert flags(text, "flag_change") == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("turned off the new_checkout flag in checkout prod", [("checkout", A, "off", "prod", "completed")]),
        ("new_checkout flag is live", [("checkout", A, "on", None, "completed")]),  # service inferred, "live" is not an environment
        ("turned off new_checkout in prod", [("checkout", A, "off", "prod", "completed")]),  # known flag, no word "flag"
        ("We will enable the new_checkout flag in checkout prod", [("checkout", A, "on", "prod", "planned")]),
        ("the new checkout flag went live in checkout prod", [("checkout", A, "on", "prod", "completed")]),
        ("is the new_checkout flag on in checkout prod?", []),
        ("the new_checkout flag is not on yet in checkout prod", []),
    ],
)
def test_flag_messages(text, expected):
    assert flags(text) == expected


def test_flag_and_version_in_one_message():
    got = flags("orders prod is on node 22 and the express_checkout flag is enabled", known_flags=(), known_services=("orders",))
    assert ("orders", "flag:express_checkout", "on", "prod", "completed") in got
    assert ("orders", "node_version", "22", "prod", "completed") in got


def test_resolution_rules_apply_to_flags():
    sb = Sandbox()
    add = lambda eid, text, src, kind, t, fwd=None: sb.add(Evidence(eid, text, src, kind, at(t), fwd))  # noqa: E731
    add("F1", flag_record("checkout", "prod", "new_checkout", "off", "13:00"), "flag-service", "flag_change", "13:00")
    add("F2", flag_record("checkout", "staging", "new_checkout", "on", "13:20"), "flag-service", "flag_change", "13:20")
    add("F3", "new_checkout flag is on in checkout prod", "tom", "chat", "13:22", "F2")  # copy of a staging record
    add("F4", "new_checkout flag is on in checkout prod", "kim", "chat", "13:23", "F2")
    m = sb.build(use_llm=False)
    state = {(r["Service"], r["Environment"]): r["Believed version"] for r in board(m, at=at("13:30"))}
    assert state[("checkout", "prod")] == "off" and state[("checkout", "staging")] == "on"

    add("F5", flag_record("checkout", "prod", "new_checkout", "on", "13:40"), "flag-service", "flag_change", "13:41")
    add("F6", "pretty sure the new_checkout flag was turned off in checkout prod", "sam", "chat", "14:05")  # single rumour
    add("F7", flag_record("checkout", "prod", "new_checkout", "off", "14:20"), "flag-service", "flag_change", "14:30")  # late kill switch
    m = sb.build(use_llm=False)
    assert m.value_at("checkout", A, "prod", at=at("14:10"), known_at=at("14:10")).value == "on"
    assert m.value_at("checkout", A, "prod", at=at("14:00")).value == "on"
    assert m.value_at("checkout", A, "prod", at=at("14:40")).value == "off"
    assert m.value_at("checkout", A, "prod", at=at("14:25"), known_at=at("14:25")).value == "on"  # kill switch not yet known


def test_flag_records_import_from_csv():
    csv = (
        "id,arrival,source,kind,text,forwarded_from\n"
        "A1,2026-12-10 13:00,flag-service,flag_change,FLAG SET service=checkout env=prod flag=new_checkout state=on at=13:00,\n"
        "A2,2026-12-10 13:05,sam,chat,the new_checkout flag was turned off in prod,\n"
    )
    m = build_review(parse_csv(csv.encode()))
    a = m.value_at("checkout", A, "prod", at=at("13:10"))
    assert a.value == "on" and a.status == "verified_disputed"


def test_flag_record_builder_round_trips():
    kind, claims = parse_machine_record(flag_record("orders", "canary", "Smart Routing", "off", "10:00"))
    assert kind == "FLAG SET" and [(c.service, c.component, c.value, c.environment) for c in claims] == [
        ("orders", "flag:smart_routing", "off", "canary")
    ]
