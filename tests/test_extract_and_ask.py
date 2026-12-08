"""Extraction (offline rules) and question routing."""

from __future__ import annotations

import pytest

from memorymesh import Evidence
from memorymesh.ask import ask, rule_plan
from memorymesh.demo_data import build_memory, t
from memorymesh.extract import extract
from memorymesh.resolve import find_services_in_text, normalize_env, resolve_service


def claims(text, kind="chat"):
    cs, _ = extract(Evidence("X", text, "test", kind, t("10:00")), use_llm=False)
    return sorted((c.entity, c.value, c.env, c.modality) for c in cs)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("prod checkout is on python 3.12 now", [("checkout", "3.12", "prod", "completed")]),
        ("checkout upgraded to 3.12", [("checkout", "3.12", None, "completed")]),
        ("we will move payments prod to 3.13 next week", [("payments", "3.13", "prod", "planned")]),
        ("rolled back prod checkout from 3.12 to 3.10", [("checkout", "3.10", "prod", "completed")]),
        ("search prd -> cp311", [("search", "3.11", "prod", "completed")]),
        ("chekout prod on py312 now", [("checkout", "3.12", "prod", "completed")]),
        ("search: staging 3.13, prod 3.12", [("search", "3.12", "prod", "completed"), ("search", "3.13", "staging", "completed")]),
        (
            "checkout and payments are both on python 3.12 in prod",
            [("checkout", "3.12", "prod", "completed"), ("payments", "3.12", "prod", "completed")],
        ),
    ],
)
def test_claims_extracted(text, expected):
    assert claims(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "is prod checkout on 3.12?",
        "checkout prod is NOT on 3.12 yet",
        "search latency p99 is 3.12 seconds in prod",
        "all services upgraded to 3.12",
        "it's on 3.12 now",
        "lunch at 12:30?",
    ],
)
def test_non_claims_rejected(text):
    assert claims(text) == []


def test_machine_records_are_parsed_exactly_and_failures_ignored():
    assert claims("DEPLOY OK service=checkout env=prod runtime=python3.12.7 at=09:58", "deploy_log") == [
        ("checkout", "3.12.7", "prod", "completed")
    ]
    assert claims("DEPLOY FAILED service=checkout env=prod runtime=python3.12 at=09:58", "deploy_log") == []


def test_plan_documents_are_always_planned():
    assert claims("payments prod to Python 3.13", "plan") == [("payments", "3.13", "prod", "planned")]


def test_resolution_helpers():
    assert resolve_service("Checkout-API")[0] == "checkout"
    assert find_services_in_text("paymnets and the service mesh") == ["payments"]
    assert normalize_env("Production") == "prod" and normalize_env("stg") == "staging" and normalize_env("uat") is None


@pytest.mark.parametrize(
    "question, tool",
    [
        ("What could the engineer have known at 10:05?", "knowable_at"),
        ("What was prod checkout running at 10:05?", "value_at"),
        ("Show me the checkout history", "history"),
        ("Any rumours about checkout?", "conflicts"),
        ("What is staging checkout running?", "current"),
    ],
)
def test_question_routing(question, tool):
    assert rule_plan(question).tool == tool


def test_answers_are_grounded_in_memory():
    m = build_memory()
    r = ask(m, "What could the on-call engineer have known at 10:05?", t("10:40"), use_llm=False)
    assert "3.10" in r.text and r.answer.support[0].evidence_id == "E1"
    assert "actually Python 3.12" in r.text
    r = ask(m, "What is staging checkout running?", t("10:40"), use_llm=False)
    assert r.plan.environment == "staging" and r.answer.value == "3.12"


def full(text, kind="chat", known=()):
    cs, _ = extract(Evidence("X", text, "test", kind, t("10:00")), use_llm=False, known_services=known)
    return sorted((c.entity, c.attribute, c.value, c.env, c.modality) for c in cs)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("checkout prod moved to node 20", [("checkout", "node_version", "20", "prod", "completed")]),
        ("payments DB upgraded to postgres 16.2 in production", [("payments", "postgres_version", "16.2", "prod", "completed")]),
        (
            "search staging now on Node.js 22.1 and redis 7.2",
            [("search", "node_version", "22.1", "staging", "completed"), ("search", "redis_version", "7.2", "staging", "completed")],
        ),
        ("inventory canary runs java 21", [("inventory", "java_version", "21", "canary", "completed")]),
        ("checkout prod upgraded to python 3.12", [("checkout", "python_version", "3.12", "prod", "completed")]),
    ],
)
def test_any_component_version(text, expected):
    assert full(text) == expected


def test_component_numbers_with_units_are_not_versions():
    assert full("checkout prod node heap at 20 gb") == []
    assert full("search prod error rate 3.12% today") == []


def test_generic_machine_records():
    assert full("DEPLOY OK service=ledger env=prod runtime=node20.11.1 at=09:00", "deploy_log") == [
        ("ledger", "node_version", "20.11.1", "prod", "completed")
    ]
    assert full("DEPLOY OK service=ledger env=prod postgres=16.2 redis=7.2 at=09:00", "deploy_log") == [
        ("ledger", "postgres_version", "16.2", "prod", "completed"),
        ("ledger", "redis_version", "7.2", "prod", "completed"),
    ]


def test_services_learned_from_records_are_recognised_in_chat():
    assert full("ledger prod is on node 22 now") == []  # unknown service: no claim
    assert full("ledger prod is on node 22 now", known=("ledger",)) == [("ledger", "node_version", "22", "prod", "completed")]
