import json
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pytest

from memorymesh import Evidence
from memorymesh.case import import_batch, load_case
from memorymesh.review import build_review, export_csv, handoff, parse_csv, read_evidence
from memorymesh.slack_export import read_slack_day

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = (ROOT / "examples" / "payments.csv").read_bytes()
AT = datetime(2026, 12, 9, 0, 5)
QUERY = ("payments", "python_version", "prod")


def test_delayed_evidence_survives_restart_and_retries(tmp_path):
    case = tmp_path / "incident.sqlite3"
    events = parse_csv(SAMPLE)
    first = export_csv(events[:3]).encode()
    assert import_batch(case, first) == (3, 3)
    assert import_batch(case, first) == (0, 3)
    assert import_batch(case, export_csv(events[3:]).encode()) == (1, 4)
    memory = build_review(load_case(case))
    assert memory.value_at(*QUERY, at=AT).value == "3.12.7"
    assert memory.value_at(*QUERY, at=AT, known_at=AT).value == "3.11.9"
    report = handoff(memory, "payments", "prod", AT)
    assert "[P1]" in report and "[P4]" in report and "2026-12-09 00:05 UTC" in report
    assert read_evidence(export_csv(load_case(case)).encode()).evidence == memory.evidence


def test_invalid_batch_keeps_previous_case_intact(tmp_path):
    case = tmp_path / "incident.sqlite3"
    seed = parse_csv(SAMPLE)
    import_batch(case, export_csv(seed[:1]).encode())
    seed[0].source = "other"
    with pytest.raises(ValueError, match="different record"):
        import_batch(case, export_csv([seed[1], seed[0]]).encode())
    assert [e.id for e in load_case(case)] == ["P1"]
    with pytest.raises(ValueError, match="before its forward"):
        import_batch(case, export_csv([seed[3], seed[2]]).encode())
    assert [e.id for e in load_case(case)] == ["P1"]


@pytest.mark.parametrize(
    "change",
    [
        (b"DEPLOY OK", b"DEPLOY FAILED"),
        (b"at=23:40", b"at=25:40"),
        (b"at=23:40", b"at=23:41"),
        (b"env=prod", b"env=unknown"),
        (b"\nP2,", b"\nP1,"),
    ],
)
def test_bad_records_rejected(change):
    with pytest.raises(ValueError):
        read_evidence(SAMPLE.replace(*change))


def test_machine_records_with_same_time_disagree():
    rows = parse_csv(SAMPLE)
    rows[3].text = rows[0].text.replace("3.11.9", "3.13.1").replace("at=23:40", "at=2026-12-08 23:40")
    memory = build_review(rows)
    answer = memory.value_at(*QUERY, at=AT)
    assert answer.status == "disputed" and answer.value is None
    assert {c.evidence_id for c in answer.support} == {"P1", "P4"}
    assert memory.value_at(*QUERY, at=AT, known_at=AT).value == "3.11.9"
    assert len(memory.history(*QUERY)) == 1


def test_runtime_probe_uses_executing_interpreter_and_cli_reopens_case(tmp_path):
    csv_path = tmp_path / "runtime.csv"
    case = tmp_path / "local.sqlite3"
    subprocess.run(
        [sys.executable, str(ROOT / "capture_runtime.py"), "--service", "orders", "--env", "local", "--output", str(csv_path)], check=True
    )
    cli = [sys.executable, "-m", "memorymesh.case", str(case)]
    subprocess.run(cli + ["import", str(csv_path)], cwd=ROOT, check=True)
    ev = load_case(case)[0]
    query = ["report", "--service", "orders", "--env", "local", "--at", ev.arrival.strftime("%Y-%m-%d %H:%M")]
    out = tmp_path / "handoff.md"
    subprocess.run(cli + query + ["--out", str(out)], cwd=ROOT, check=True)
    assert "Python " + platform.python_version() in out.read_text(encoding="utf-8")
    assert ev.id in out.read_text(encoding="utf-8")


def test_slack_posts_keep_authors_and_threads_and_exclude_edited_text():
    def post(ts, **extra):
        return dict(type="message", user="U1", text="prod payments on Python 3.13", ts=ts, **extra)

    rows = [
        post("1796720700.000001"),
        post("1796720720.000002", thread_ts="1796720700.000001"),
        post("1796720760.000003", edited={"ts": "1796720930.000003"}),
        post("1796720820.000004"),
        {"type": "message", "subtype": "message_deleted", "deleted_ts": "1796720820.000004"},
    ]
    events, skipped = read_slack_day(json.dumps(rows).encode(), "on-call")
    assert len(events) == 2 and skipped == 3
    assert all(e.source == "slack/U1" and e.forwarded_from is None for e in events)
    memory = build_review(events)
    answer = memory.value_at(*QUERY, at=events[-1].arrival)
    assert answer.value == "3.13" and answer.confidence == "low"
    assert "1 independent source" in answer.explanation


def test_custom_service_and_rollback_destination():
    rows = parse_csv(SAMPLE)[:1]
    rows[0].text = rows[0].text.replace("payments", "orders")
    for eid in ("S1", "S2"):
        rows.append(Evidence(eid, "prod orders rolled back from Python 3.11.9 to Python 3.10.8", eid, "chat", AT))
    answer = build_review(rows).value_at("orders", "python_version", "prod", at=AT)
    assert answer.value == "3.10.8" and answer.status == "reported"
