"""Streamlit entry point."""

import argparse
from pathlib import Path

import streamlit as st

from memorymesh.guided_ui import show_guided
from memorymesh.results_ui import show_method, show_results
from memorymesh.review_ui import show_review
from memorymesh.sandbox_ui import show_sandbox
from memorymesh.scenario import available

ROOT = Path(__file__).resolve().parent
SCENARIOS = {scenario.id: scenario for scenario in available()}
DEFAULT_SCENARIO = "checkout-python"

st.set_page_config(page_title="Kivaro", page_icon=":material/hub:", layout="wide")
st.html(ROOT / ".streamlit" / "layout.css")


def walkthrough() -> None:
    ids = list(SCENARIOS)
    with st.container(key="scenario_picker"):
        scenario_id = st.selectbox("Incident", ids, index=ids.index(DEFAULT_SCENARIO), format_func=lambda key: SCENARIOS[key].title)
    show_guided(SCENARIOS[scenario_id])


def workspace() -> None:
    show_sandbox(SCENARIOS, import_page, ROOT / "examples" / "refunds-incident.csv")


def import_evidence() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--case", type=Path)
    config, _ = parser.parse_known_args()
    show_review(ROOT / "examples" / "payments.csv", config.case, workspace_page=workspace_page)


def results() -> None:
    show_results(ROOT / "results")


workspace_page = st.Page(workspace, title="Workspace", icon=":material/edit_note:", default=True)
import_page = st.Page(import_evidence, title="Import", icon=":material/upload_file:")
pages = [
    workspace_page,
    import_page,
    st.Page(walkthrough, title="Walkthrough", icon=":material/route:"),
    st.Page(results, title="Results", icon=":material/monitoring:"),
    st.Page(show_method, title="How it works", url_path="how_it_works", icon=":material/schema:"),
]
current_page = st.navigation(pages, position="hidden")
with st.container(key="portal_nav"):
    brand, *links = st.columns([2, 1, 0.8, 1.15, 0.9, 1.15], gap="small", vertical_alignment="center")
    brand.html('<div class="portal-brand"><span aria-hidden="true">K</span>Kivaro</div>')
    for column, page in zip(links, pages, strict=True):
        column.page_link(page, width="stretch")
current_page.run()
