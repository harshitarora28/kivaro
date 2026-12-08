"""Every scenario file must be consistent with what the engine computes.

Adding a scenario JSON automatically adds it to these tests.
"""

from __future__ import annotations

import pytest

from memorymesh import scenario
from memorymesh.demo_data import incident_stream, t

SCENARIOS = scenario.available()


def test_at_least_three_distinct_scenarios():
    assert len(SCENARIOS) >= 3
    assert len({(s.service, s.component) for s in SCENARIOS}) == len(SCENARIOS)


@pytest.mark.parametrize("sc", SCENARIOS, ids=lambda s: s.id)
def test_every_evidence_item_yields_claims_about_the_scenario(sc):
    for ev, claims in sc.stream():
        assert claims, f"{sc.id}/{ev.id}: no claim extracted from {ev.text!r}"
        assert all(c.entity == sc.service and c.attribute == sc.attribute for c in claims), (sc.id, ev.id)


@pytest.mark.parametrize("sc", SCENARIOS, ids=lambda s: s.id)
def test_step_outcomes_match_the_narration(sc):
    for i, step in enumerate(sc.steps, 1):
        clock = sc.time(step.time)
        at = sc.incident if step.at_incident else clock
        mm = sc.memory(until=clock).value_at(sc.service, sc.attribute, sc.environment, at=at, known_at=clock).value
        naive, _ = sc.naive_answer(clock)
        truth = sc.truth_at(at)
        got = {"memorymesh": "correct" if mm == truth else "wrong", "naive": "correct" if naive == truth else "wrong"}
        assert got == step.expect, f"{sc.id} step {i} ({step.time}): engine says {got}, narration says {step.expect}"


@pytest.mark.parametrize("sc", SCENARIOS, ids=lambda s: s.id)
def test_steps_reference_existing_evidence_in_time_order(sc):
    ids = {r["id"] for r in sc.evidence}
    times = [sc.time(s.time) for s in sc.steps]
    assert times == sorted(times)
    for step in sc.steps:
        assert set(step.evidence) <= ids
        for eid in step.evidence:
            arrival = sc.time(next(r["arrival"] for r in sc.evidence if r["id"] == eid))
            assert arrival <= sc.time(step.time), (sc.id, eid)


def test_checkout_scenario_extraction_matches_the_hand_labelled_fixture():
    """The app's scenario file, run through extraction, reproduces the hand-annotated engine fixture."""
    sc = scenario.load("checkout-python")
    extracted = sc.stream({"E10": "09:58"})
    gold = incident_stream(t("09:58"))
    assert [ev.id for ev, _ in extracted] == [ev.id for ev, _ in gold]
    for (ev, got), (_, want) in zip(extracted, gold, strict=True):
        key = lambda c: (c.entity, c.attribute, c.value, c.env, c.modality, c.event_time)  # noqa: E731
        assert sorted(map(key, got)) == sorted(map(key, want)), ev.id


def test_counterfactual_flips_the_retrospective_answer():
    sc = scenario.load("checkout-python")
    late = sc.memory(event_time_overrides={"E10": "10:08"})
    early = sc.memory(event_time_overrides={"E10": "09:58"})
    q = (sc.service, sc.attribute, sc.environment)
    assert late.value_at(*q, at=sc.incident).value == "3.10"
    assert early.value_at(*q, at=sc.incident).value == "3.12"
    assert early.value_at(*q, at=sc.incident, known_at=sc.incident).value == "3.10"
