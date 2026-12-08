"""Properties the engine must satisfy on any input, not only on the demo incident."""

from __future__ import annotations

import random
from dataclasses import replace
from datetime import timedelta

import pytest

from eval.generate import dataset, generate
from memorymesh import Claim, Evidence, Memory, Policy
from memorymesh.demo_data import INCIDENT_TIME, incident_stream, t

Q = ("checkout", "python_version", "prod")
ACTIONS = {
    "new",
    "replace",
    "corroborate",
    "historical",
    "disputed",
    "coexist",
    "planned",
    "duplicate_forward",
    "unresolved_scope",
    "unresolved",
    "no_claim",
}


def _fresh(stream):
    return [(replace(ev), [replace(c) for c in cs]) for ev, cs in stream]


def _build(stream, policy=None):
    m = Memory(policy)
    for ev, cs in stream:
        m.add(ev, cs)
    return m


def _snapshot(m: Memory, service="checkout", times=None):
    times = times or [t("09:00"), t("09:50"), INCIDENT_TIME, t("10:25"), t("10:45")]
    out = []
    for at in times:
        for known in (None, at):
            a = m.value_at(service, "python_version", "prod", at=at, known_at=known)
            out.append((at, known, a.value, a.status))
    return out


@pytest.mark.parametrize("seed", range(10))
def test_answers_do_not_depend_on_ingestion_order(seed):
    """Any order that keeps originals before their forwards yields identical answers and history."""
    base = _build(_fresh(incident_stream()))
    items = _fresh(incident_stream())
    rng = random.Random(seed)
    placed, order = set(), []
    while items:
        ready = [x for x in items if x[0].forwarded_from in (None, *placed)]
        pick = rng.choice(ready)
        items.remove(pick)
        placed.add(pick[0].id)
        order.append(pick)
    shuffled = _build(order)
    assert _snapshot(shuffled) == _snapshot(base)
    assert shuffled.history(*Q) == base.history(*Q)


def test_knowing_everything_equals_no_cutoff():
    m = _build(_fresh(incident_stream()))
    last = max(ev.arrival for ev in m.evidence.values())
    for at in (t("09:30"), INCIDENT_TIME, t("10:40")):
        assert m.value_at(*Q, at=at, known_at=last) == m.value_at(*Q, at=at)


def test_unrelated_service_evidence_never_changes_an_answer():
    m = _build(_fresh(incident_stream()))
    before = _snapshot(m)
    for i, v in enumerate(["3.13", "3.9", "3.13"]):
        eid = f"P{i}"
        m.add(
            Evidence(eid, "payments prod on " + v, f"user{i}", "chat", t("10:00") + timedelta(minutes=i)),
            [Claim(eid + ".c", eid, "payments", "python_version", v, "prod")],
        )
    assert _snapshot(m) == before


def test_planned_claims_never_become_facts():
    m = Memory()
    for i in range(5):
        eid = f"PL{i}"
        m.add(
            Evidence(eid, "will move", f"p{i}", "plan", t("09:00") + timedelta(minutes=i)),
            [Claim(eid + ".c", eid, "checkout", "python_version", "3.13", "prod", modality="planned")],
        )
    assert m.value_at(*Q, at=t("12:00")).value is None
    assert len(m.planned("checkout", "python_version")) == 5


def test_retracting_and_answers_restore():
    m = _build(_fresh(incident_stream()))
    assert m.value_at(*Q, at=t("10:40")).value == "3.12"
    affected = m.retract("E10")
    assert affected == ["E10"]
    assert m.value_at(*Q, at=t("10:40")).value == "3.10"
    m.evidence["E10"].retracted = False
    assert m.value_at(*Q, at=t("10:40")).value == "3.12"


def test_retracting_an_original_reports_its_forwards():
    m = _build(_fresh(incident_stream()))
    assert set(m.retract("E4")) == {"E4", "E5", "E6", "E7", "E8", "E9"}


def test_duplicate_evidence_id_is_rejected():
    m = _build(_fresh(incident_stream()))
    ev, cs = _fresh(incident_stream())[0]
    with pytest.raises(ValueError):
        m.add(ev, cs)


@pytest.mark.parametrize("seed", range(20))
def test_index_matches_full_scan_and_labels_are_known(seed):
    inc = generate(seed, "dev")
    m = _build(_fresh(inc.stream))
    for entity, attr in m.entities():
        scan = [c for c in m.active_claims() if c.entity == entity and c.attribute == attr]
        assert m.claims_for(entity, attr) == scan
    assert {d.action for d in m.decisions} <= ACTIONS


@pytest.mark.parametrize("policy", [Policy(), Policy(use_provenance=False), Policy(use_event_time=False), Policy(use_scope=False)])
def test_every_answer_is_traceable_to_evidence(policy):
    """Any non-empty answer must cite at least one stored, non-retracted claim with that value."""
    for inc in dataset("dev", 30):
        m = _build(_fresh(inc.stream), policy)
        for at in inc.questions:
            a = m.value_at(inc.service, "python_version", "prod", at=at)
            if a.value is not None:
                assert a.support, (inc.id, at)
                assert all(c.value == a.value and not m.evidence[c.evidence_id].retracted for c in a.support)


def test_more_forwards_never_increase_support():
    """Forwarding a message any number of times adds no independent source."""
    m = Memory()
    m.add(
        Evidence("V", "deploy", "ci", "deploy_log", t("09:00")),
        [Claim("V.c", "V", "checkout", "python_version", "3.10", "prod", event_time=t("09:00"))],
    )
    m.add(Evidence("R", "prod checkout 3.13", "kai", "chat", t("09:10")), [Claim("R.c", "R", "checkout", "python_version", "3.13", "prod")])
    for i in range(25):
        eid = f"F{i}"
        m.add(
            Evidence(eid, "Fwd: prod checkout 3.13", f"user{i}", "chat", t("09:11") + timedelta(minutes=i), forwarded_from="R"),
            [Claim(eid + ".c", eid, "checkout", "python_version", "3.13", "prod")],
        )
    a = m.value_at(*Q, at=t("10:00"))
    assert a.value == "3.10" and a.status == "verified_disputed"
    assert a.conflicts[0]["independent_sources"] == 1


def test_generator_is_deterministic_and_truth_is_consistent():
    a, b = generate(123, "test"), generate(123, "test")
    assert [(e.id, e.text, e.arrival) for e, _ in a.stream] == [(e.id, e.text, e.arrival) for e, _ in b.stream]
    for start, value in a.prod_timeline:
        assert a.truth(start) == value
