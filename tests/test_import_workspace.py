from datetime import datetime
from io import BytesIO
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]

APP = f"""
from pathlib import Path
import streamlit as st
from memorymesh.review_ui import show_review
from memorymesh.sandbox_ui import show_sandbox
root = Path({str(ROOT)!r})
def workspace():
    show_sandbox({{}}, import_page, root / 'examples/refunds-incident.csv')
def imports():
    show_review(root / 'examples/payments.csv', workspace_page=workspace_page)
workspace_page = st.Page(workspace, title='Workspace')
import_page = st.Page(imports, title='Import', default=True)
st.navigation([workspace_page, import_page]).run()
"""


@pytest.mark.parametrize("filename,records", [("refunds-incident.csv", 6), ("payments.csv", 4)])
def test_csv_import_navigates_to_workspace_with_original_evidence(monkeypatch, filename, records):
    upload = BytesIO((ROOT / "examples" / filename).read_bytes())
    upload.name = filename
    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: upload)
    app = AppTest.from_string(APP).run()
    next(button for button in app.button if button.label == "Import and open Workspace").click().run()
    assert not app.exception
    assert app.title[0].value == "Incident review"
    assert len(app.session_state.sandbox.rows) == records
    assert any(tab.label == "What happened?" for tab in app.tabs)
    assert app.text_input(key="tt_at").value.startswith("2026-12-")
    assert any(button.label == "Download incident report" for button in app.get("download_button"))

    when = "2026-12-08 14:05" if filename == "refunds-incident.csv" else "2026-12-09 00:05"
    app.text_input(key="tt_at").set_value(when).run()
    assert not app.exception
    assert app.text_input(key="tt_at").label == "Problem started at"
    assert any(metric.label.startswith("What the team knew") for metric in app.metric)
    assert any(metric.label == "What later records revealed" for metric in app.metric)
    memory = app.session_state.sandbox.build(use_llm=False)
    query = ("refunds", "flag:fast_refunds", "prod") if filename == "refunds-incident.csv" else ("payments", "python_version", "prod")
    at = datetime.strptime(when, "%Y-%m-%d %H:%M")
    known = memory.value_at(*query, at=at, known_at=at).value
    later = memory.value_at(*query, at=at).value
    assert (known, later) == (("off", "on") if filename == "refunds-incident.csv" else ("3.11.9", "3.12.7"))
    next(button for button in app.button if button.label == "Check the records").click().run()
    assert not app.exception
    answer = app.session_state.investigation_result_workspace.local
    assert not answer.error
    assert set(answer.cited) >= ({"RF1", "RF6"} if filename == "refunds-incident.csv" else {"P1", "P4"})


def test_invalid_upload_keeps_the_existing_workspace(monkeypatch):
    from memorymesh.review import read_evidence
    from memorymesh.sandbox import Sandbox

    memory = read_evidence((ROOT / "examples/payments.csv").read_bytes())
    upload = BytesIO(b"bad,columns\nnot,evidence")
    upload.name = "bad.csv"
    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: upload)
    app = AppTest.from_string(APP)
    app.session_state.sandbox = Sandbox(rows=list(memory.evidence.values()))
    app.run()
    next(button for button in app.button if button.label == "Import and open Workspace").click().run()
    assert not app.exception
    assert app.error and "Missing CSV columns" in app.error[0].value
    assert app.title[0].value == "Import evidence"
    assert [record.id for record in app.session_state.sandbox.rows] == list(memory.evidence)
