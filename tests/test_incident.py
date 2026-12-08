from datetime import datetime

from memorymesh import Claim, Evidence, Memory, Policy
from memorymesh.demo_data import INCIDENT_TIME, build_memory, t

Q = ("checkout", "python_version", "prod")


def test_knowable_at_incident_is_last_verified_prod_record():
    m = build_memory()
    a = m.value_at(*Q, at=INCIDENT_TIME, known_at=INCIDENT_TIME)
    assert a.value == "3.10" and a.status == "verified"
    assert "trace to 1 original source" in a.explanation


def test_actual_at_incident_uses_late_log_event_time():
    m = build_memory()
    assert m.value_at(*Q, at=INCIDENT_TIME).value == "3.12"


def test_moving_upgrade_after_incident_flips_answer():
    m = build_memory(prod_upgrade_time=t("10:08"))
    assert m.value_at(*Q, at=INCIDENT_TIME).value == "3.10"
    assert m.value_at(*Q, at=t("10:10")).value == "3.12"


def test_forwards_collapse_and_cannot_change_scope():
    m = build_memory()
    actions = {d.evidence_id: d.action for d in m.decisions}
    assert all(actions[e] == "duplicate_forward" for e in ["E4", "E5", "E6", "E7", "E8", "E9"])
    assert all(m.origin(e) == "E3" for e in ["E5", "E7", "E9"])


def test_plan_and_backfill_do_not_change_current_fact():
    m = build_memory()
    actions = {d.evidence_id: d.action for d in m.decisions}
    assert actions["E2"] == "planned"
    assert actions["E11"] == "historical"
    assert m.value_at(*Q, at=t("10:40")).value == "3.12"
    assert [h["value"] for h in m.history(*Q)] == ["3.9", "3.10", "3.12"]


def test_each_ablation_breaks_its_case():
    k = lambda pol: build_memory(policy=pol).value_at(*Q, at=INCIDENT_TIME, known_at=INCIDENT_TIME).value  # noqa: E731
    assert k(Policy(use_provenance=False)) == "3.12"  # forwards counted as independent
    assert k(Policy(use_scope=False)) == "3.12"  # staging log leaks into prod
    cur = build_memory(policy=Policy(use_event_time=False)).value_at(*Q, at=t("10:40")).value
    assert cur == "3.9"  # backfilled old record treated as newest


def test_two_independent_reports_accept_genuine_update():
    m = Memory()
    base = datetime(2026, 12, 7, 9, 0)
    m.add(Evidence("A", "deploy", "ci", "deploy_log", base), [Claim("A.c", "A", "api", "python_version", "3.10", "prod", event_time=base)])
    for i, who in enumerate(["x", "y"]):
        eid = f"R{i}"
        at = base.replace(minute=10 + i)
        m.add(Evidence(eid, "prod api now on 3.12", who, "chat", at), [Claim(f"{eid}.c", eid, "api", "python_version", "3.12", "prod")])
    a = m.value_at("api", "python_version", "prod", at=base.replace(minute=30))
    assert a.value == "3.12" and a.status == "reported"


def test_retraction_restores_previous_fact():
    m = build_memory()
    m.retract("E10")
    assert m.value_at(*Q, at=t("10:40")).value == "3.10"


def test_same_author_and_distorted_forwards_cannot_outvote_a_deploy():
    m = build_memory()
    for eid, source, forwarded in [("U1", "Ravi", None), ("U2", "ravi", None), ("U3", "Kai", "E2")]:
        m.add(
            Evidence(eid, "checkout prod runs 3.13", source, "chat", t("10:36"), forwarded),
            [Claim(eid + ".c", eid, "checkout", "python_version", "3.13", "prod")],
        )
    a = m.value_at(*Q, at=t("10:40"))
    assert a.value == "3.12" and a.conflicts[0]["independent_sources"] == 1
