"""Investigate panel: the agent answers a question by querying the memory step by step."""

from __future__ import annotations

import json
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass

import streamlit as st

from . import agent, llm, ollama
from .engine import Memory

GEMINI_WAIT_SECONDS = 15
LOCAL_WAIT_SECONDS = 90
RESULT_REVISION = 3
_worker = ThreadPoolExecutor(max_workers=2, thread_name_prefix="incident-agent")

TOOL_LABEL = {
    "plan_query": "Interpreted your question",
    "list_facts": "Listed tracked facts",
    "current_state": "Checked current state",
    "value_at": "Checked what was in effect",
    "knowable_at": "Checked what was known",
    "history": "Read the history",
    "conflicts": "Checked conflicting evidence",
    "get_evidence": "Read evidence",
}


@dataclass
class Investigation:
    memory: Memory
    local: agent.AgentResult
    cloud: Future[agent.AgentResult] | None = None
    deadline: float = 0.0
    notice: str | None = None
    label: str = "Agent"
    selection: tuple[str, str, bool] = ("", "", False)
    revision: int = RESULT_REVISION


@st.cache_data(ttl=3, show_spinner=False)
def _local_models() -> list[str]:
    return ollama.models()


def _summary(step: agent.Step) -> str:
    args = ", ".join(f"{v if not isinstance(v, list) else ' '.join(v)}" for v in step.input.values())
    if step.error:
        return f"{TOOL_LABEL.get(step.tool, step.tool)} ({args}): {step.output}"
    try:
        data = json.loads(step.output)
    except ValueError:
        return TOOL_LABEL.get(step.tool, step.tool)
    if isinstance(data, dict) and "value" in data:
        detail = f"{data['value'] or 'unknown'} ({data['status'].replace('_', ' ')})"
    elif step.tool == "history":
        detail = " → ".join(h["value"] for h in data) or "no records"
    elif step.tool == "list_facts":
        detail = f"{len(data['facts'])} facts, {data['evidence_count']} records"
    elif step.tool == "get_evidence":
        detail = "; ".join(f"{d['id']}: {d.get('text', d.get('error'))}" for d in data)
    elif step.tool == "conflicts":
        detail = f"{len(data['conflicts'])} disagreeing value(s)" if data["conflicts"] else "none"
    else:
        detail = ""
    return f"**{TOOL_LABEL.get(step.tool, step.tool)}**{f' · {args}' if args else ''} → {detail}"


def show_investigator(mem: Memory, key: str, example: str, *, allow_cloud: bool = True) -> None:
    st.subheader("Ask about this incident")
    providers = ["Local LLM (Ollama)", *(["Gemini (cloud)"] if allow_cloud else [])]
    installed_models = _local_models()
    default_provider = 1 if allow_cloud and llm.available() and not installed_models else 0
    selected = st.selectbox("Agent runs on", providers, index=default_provider, key=f"agent_provider_{key}")
    provider = "ollama" if selected == providers[0] else "gemini"
    if provider == "ollama":
        models = installed_models
        preferred = ollama.model_name()
        model = st.selectbox(
            "Local model",
            models or [preferred],
            index=models.index(preferred) if preferred in models else 0,
            disabled=not models,
            key=f"agent_model_{key}",
        )
        available = bool(models)
        st.caption(
            "Runs on this computer. No API key is needed." if available else "Start Ollama and install a model to enable the local agent."
        )
        label = f"Local LLM · {model}"
    else:
        model = llm.MODEL
        available = llm.available()
        st.caption(
            "Gemini receives the question and retrieved records."
            if available
            else "Gemini is not configured on this server. You can use a local model instead."
        )
        label = f"Gemini · {model}"
    with st.form(f"inv_{key}"):
        q = st.text_input("Question", value=example)
        use_agent = st.checkbox(
            "Use agent",
            disabled=not available,
            help="Let the selected language model investigate using the records. Leave off for the record-based answer.",
            key=f"agent_enabled_{key}_{provider}",
        )
        go = st.form_submit_button("Check the records", type="primary")
    selection = (provider, model, use_agent)
    state_key = f"investigation_result_{key}"
    result: Investigation | None = st.session_state.get(state_key)
    if result and (
        getattr(result, "revision", 0) != RESULT_REVISION
        or result.memory.evidence != mem.evidence
        or result.memory.policy != mem.policy
        or result.selection != selection
        or go
    ):
        if result.cloud:
            result.cloud.cancel()
        st.session_state.pop(state_key, None)
        result = None

    if go and q.strip():
        question = q.strip()
        result = Investigation(mem, agent.investigate(mem, question), label=label, selection=selection)
        if use_agent and available:
            result.deadline = time.monotonic() + (LOCAL_WAIT_SECONDS if provider == "ollama" else GEMINI_WAIT_SECONDS)
            result.cloud = _worker.submit(
                agent.investigate, mem, question, use_cloud=provider == "gemini", provider=provider, model=model, deadline=result.deadline
            )
        st.session_state[state_key] = result
    if not result:
        return

    answer = result.local
    if result.cloud and result.cloud.done():
        try:
            answer = result.cloud.result()
        except Exception:
            result.notice = f"{result.label} is unavailable. The record-based answer is ready below."
            result.cloud = None
    elif result.cloud and time.monotonic() >= result.deadline:
        result.cloud.cancel()
        result.cloud = None
        result.notice = f"{result.label} reached the time limit. The record-based answer is ready below."
    elif result.cloud:
        _pending_agent(result.cloud, result.deadline, result.label)

    if result.notice:
        st.info(result.notice)
    _show_answer(answer)


@st.fragment(run_every=0.75)
def _pending_agent(future: Future[agent.AgentResult], deadline: float, label: str) -> None:
    if future.done() or time.monotonic() >= deadline:
        st.rerun(scope="app")
    st.caption(f"Record-based answer ready. Waiting for {label}…")


def _show_answer(result: agent.AgentResult) -> None:
    st.caption(result.provider)
    if "(query planning)" in result.provider:
        st.caption("The local model chooses the query type. The answers below come directly from the checked records.")
    if result.notice:
        st.info(result.notice)
    if result.error:
        st.warning(result.error)
    else:
        st.markdown(result.answer)
        if result.unknown_citations:
            st.warning("Cited records not found in memory: " + ", ".join(result.unknown_citations))
        elif result.cited:
            st.caption("Supporting records found: " + ", ".join(result.cited))
    with st.expander(f"How the answer was checked ({len(result.steps)} steps)"):
        for i, s in enumerate(result.steps, 1):
            st.markdown(f"{i}. {_summary(s)}")
        if usage := result.usage:
            st.caption(
                f"{usage['calls']} model calls · {usage['input_tokens']} input / {usage['output_tokens']} output tokens · {usage['latency_ms']} ms"
            )
