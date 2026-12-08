# Kivaro

**A reliable account of what happened, what the team knew, and which records support it.**

During an outage, deployment records arrive late, messages get forwarded, and testing changes are mistaken for changes affecting customers. Kivaro brings those records into one workspace and answers two questions separately — what was in effect at the incident time, and what could the team have known then?

Load an incident, choose its time, and open the records behind each answer. Download a cited report for the next person taking over. A local language model through Ollama or an optional Gemini cloud agent can investigate through the same memory tools.

| | |
|---|---|
| Challenge | SNH-AI-03 · Conflict-Aware Long-Term AI Memory |
| Track | Artificial Intelligence · SNH'26 |
| Primary users | On-call engineers, incident leads, and teams reviewing an outage |
| Stack | Python 3.11+ · Streamlit · Pydantic · SQLite · Ollama / Qwen3 · optional Google Gemini API |
| Run locally | `python -m streamlit run app.py` |
| Recording case | [Six-record refunds incident](examples/refunds-incident.csv) · [five-minute recording guide](docs/DEMO_SCRIPT.md) |
| Evaluation | 240 generated incidents · 2,248 messages · 930 time-specific questions |

The included incidents are authored examples and generated evaluation data. The metrics measure the local resolution pipeline. Real company outages and Gemini answer quality need separate evaluation.

## Contents

1. [Try it](#1-try-it)
2. [The problem](#2-the-problem)
3. [What Kivaro does](#3-what-kivaro-does)
4. [System architecture](#4-system-architecture)
5. [How one investigation flows](#5-how-one-investigation-flows)
6. [The memory engine](#6-the-memory-engine)
7. [Data model](#7-data-model)
8. [Evidence and the AI data boundary](#8-evidence-and-the-ai-data-boundary)
9. [Resilience](#9-resilience)
10. [Engineering decisions](#10-engineering-decisions)
11. [Quality and evaluation](#11-quality-and-evaluation)
12. [Run it locally](#12-run-it-locally)
13. [Configuration](#13-configuration)
14. [Hosting](#14-hosting)
15. [Project structure](#15-project-structure)
16. [Limits and roadmap](#16-limits-and-roadmap)

## 1. Try it

After [installation](#12-run-it-locally), open the Streamlit address shown in the terminal.

1. Open **Workspace** and click **Load recording case**. Six records describe a faster-refunds feature and a customer problem at 14:05 UTC.
2. Open **What happened?**. Compare **What the team knew at 14:05** with **What later records revealed**, then open **See supporting records**.
3. Ask the prefilled question in **Ask the agent**, or download the incident report from **What happened?**.

| View | What it establishes |
|---|---|
| What the team knew at 14:05 | The available production record said the feature was off |
| What later records revealed | A record received at 14:20 says it was switched on at 13:58 |
| Evidence | The staging change and its forwarded copies remain traceable to their source |
| Incident report | The two answers, supporting record identifiers, conflicts, and review context |

The feature was on seven minutes before the example problem began. That timing identifies a change to investigate. It does not establish the cause of the problem.

For a fresh case, clear the Workspace and add a deployment, feature-flag change, or message. **Import** accepts a CSV or one Slack channel-day JSON export. Choose a file and click **Import and open Workspace**. An existing import also has an **Open in Workspace** button. The Workspace opens with the original records and UTC dates, ready for a time-specific query. For the refunds recording, set **Problem started at** to `2026-12-08 14:05`. Four checkpoint-based cases are available in **Walkthrough**.

## 2. The problem

Incident responders reconstruct events from deployment logs, chat, plans, and observations. The newest message can describe an older event. Three forwarded messages may come from one person. A planned upgrade may never have happened. A staging change may be reported as a production change.

An incident lead needs a defensible timeline and a clear handoff. A reviewer also needs to distinguish what happened from what the team reasonably understood with the evidence available at the time. Kivaro keeps those distinctions in the data and exposes them in the answer.

## 3. What Kivaro does

| Capability | Working behavior |
|---|---|
| Incident workspace | Enter deployments, feature-flag changes, and messages without editing code |
| Two views of time | Separate event time from the time a record arrived |
| Conflict resolution | Prefer machine records, require independent corroboration for overrides, and retain disputes |
| Environment separation | Resolve production, staging, and other environments independently |
| Forward tracing | Follow explicit forwarding links to the original source |
| Agent investigation | Qwen3 through Ollama, optional Gemini, or deterministic rules with cited records |
| Import review | Validate CSV or Slack exports and inspect supporting and disputed claims |
| Handoff report | Download a Markdown report with evidence identifiers |
| Persistent case | Save imported source records in a local SQLite file |

### Challenge mapping

| Conflict-aware memory requirement | Implementation |
|---|---|
| Retain history | Append-only evidence, with resolution computed at query time |
| Handle contradictions | Scope-aware, provenance-aware resolution policy |
| Incorporate corrections | Event-time reconstruction without rewriting earlier knowledge |
| Support later review | Persistent cases, history, conflict inspection, portable CSV export |
| Explain agent answers | Read-only memory tools and identifiers checked against the store |

## 4. System architecture

```mermaid
flowchart TD
    A[Deployments, flag changes, chat, plans, probes] --> B[Extraction and name resolution]
    V[Vocabulary and learned service names] --> B
    B --> C[Forward-chain provenance]
    C --> D[(Append-only evidence memory)]
    D --> E[Scope, event time, arrival time, corroboration]
    E --> F[Current state, history, conflicts, time-specific queries]
    Q[User question] --> G[Local Ollama LLM, Gemini, or rules]
    G -->|read-only tools| F
    F --> H[Answer with source records]
    H --> I[Workspace and incident report]
    S[(SQLite case)] --> B
    A -->|validated import| S
```

SQLite stores imported source records. The resolution engine rebuilds the case from those records. The vocabulary supplies component and environment aliases, while machine records teach the resolver additional service names. Both investigators query the same engine.

## 5. How one investigation flows

The [refunds case](examples/refunds-incident.csv) separates an event from its discovery.

| Time, UTC | Record | Interpretation |
|---|---|---|
| 13:30 | `RF1` | Production flag recorded as off |
| 13:45 | `RF2` | A plan to enable it tomorrow |
| 13:50 | `RF3` | Staging flag switched on |
| 13:52–13:55 | `RF4`, `RF5` | Forwarded staging information becomes a production claim |
| 14:05 | Investigation time | Example customer problem begins |
| 14:20 | `RF6` received | Production flag was switched on at 13:58 |

For **known at 14:05**, the engine excludes records that had not arrived. `RF1` supports an off answer. For **with later evidence**, `RF6` establishes the production change before the incident. The staging copies retain their forwarding chain, and the plan remains a plan.

The agent can call `value_at`, `knowable_at`, `history`, and `conflicts`, then explain the results with record citations. The report preserves both views for a handoff or review.

## 6. The memory engine

| Part | File | Responsibility |
|---|---|---|
| Evidence and resolution | [engine.py](memorymesh/engine.py) | Historical state, provenance, corroboration, disputes, query indexes |
| Extraction | [extract.py](memorymesh/extract.py) | Deterministic parsing and optional structured Gemini extraction |
| Name resolution | [resolve.py](memorymesh/resolve.py), [vocabulary.json](memorymesh/vocabulary.json) | Aliases, typo-tolerant matching, service learning |
| Investigation | [agent.py](memorymesh/agent.py), [ask.py](memorymesh/ask.py) | Local planning, bounded model loop, validated tools, citation checks |
| Model transport | [llm.py](memorymesh/llm.py) | Gemini requests, deadlines, retries, usage accounting |
| Local model transport | [ollama.py](memorymesh/ollama.py) | Local model discovery, native tool-calling requests, bounded timeouts |
| Case import | [case.py](memorymesh/case.py), [review.py](memorymesh/review.py) | SQLite transactions, CSV validation, export, reports |
| Slack import | [slack_export.py](memorymesh/slack_export.py) | Original channel messages with stable sender identifiers |
| Interfaces | [app.py](app.py), [cli.py](memorymesh/cli.py) | Browser application and command-line commands |

The engine resolves `(entity, attribute, environment)` facts. The application currently extracts software-component versions and feature-flag states. Adding another fact type requires extraction and interface support. Adding a walkthrough requires a JSON file under `memorymesh/scenarios/`.

## 7. Data model

| Record | Important fields | Purpose |
|---|---|---|
| Evidence | ID, text, source, kind, arrival, forwarded-from | Retain the original input and its provenance |
| Extracted fact | Entity, attribute, value, environment, event time | Describe what the record claims happened |
| Resolution | Value, status, confidence label, explanation, supporting records | Explain the answer under the selected policy |
| Saved case | SQLite `case_evidence` source rows | Reopen and reconstruct a local incident |

CSV columns are `id,arrival,source,kind,text,forwarded_from`. Timestamps use UTC at minute precision. Kinds include `chat`, `plan`, `doc`, `deploy_log`, `runtime_probe`, and `flag_change`. See [payments.csv](examples/payments.csv) and [refunds-incident.csv](examples/refunds-incident.csv).

Machine records make the scope explicit.

```text
DEPLOY OK service=checkout env=prod runtime=python3.12 at=10:08
FLAG SET service=refunds env=prod flag=fast_refunds state=on at=13:58
```

## 8. Evidence and the AI data boundary

- Local investigation requires no API key and makes no model request.
- **Ask the agent** shows the runtime and model explicitly. Select **Local LLM (Ollama)** for inference on this computer. It needs a downloaded model and a running Ollama server, without an API key.
- Selecting **Gemini (cloud)** and **Use agent** sends the question and retrieved evidence to Google's Gemini API. Redact sensitive records before cloud use.
- The Import review uses local extraction and offers rules or the local Ollama model. It does not offer Gemini.
- With **Use agent** off, the answer is labelled **Rules (no LLM)**. If a model fails, the notice identifies the failure and the displayed record-based answer.
- Model tool calls are read-only and validated. The investigator is bounded to eight model turns. Referenced record identifiers must exist in the case.
- A valid identifier does not prove that every sentence is supported by its record. Review the source before acting.
- Source labels and machine-record text are supplied by the operator. The application does not authenticate them against deployment systems.
- There is no multi-user authentication or tenant separation. Run the current application on a trusted local machine.

## 9. Resilience

| Situation | Behavior |
|---|---|
| No model key or offline mode | Local extraction and investigation remain available |
| Slow cloud investigation | Local answer appears first. The UI retains it after the 15-second cloud window |
| Local model warming up or working slowly | The record-based answer appears first. The local model has a separate 90-second time window |
| Temporary Gemini failure | One retry for selected gateway errors or timeouts, bounded by the request deadline |
| Model quota error | Local result remains available. HTTP 429 is not retried |
| Invalid import or conflicting ID | Batch rejected before partial records are committed |
| Identical records reimported | Existing records retained without duplication |
| Oversized import | CSV capped at 1 MiB and a case at 250 records |
| Slack edits, deletions, system events | Excluded from the original-message import |

These are implementation bounds. Production service-level guarantees have not been measured.

## 10. Engineering decisions

| Decision | Reason and trade-off |
|---|---|
| Preserve source evidence | Explain corrections without erasing the original understanding |
| Store two times | Reconstruct the past while preserving what was knowable earlier |
| Resolve at query time | Support historical and retrospective questions over the same evidence |
| Count original sources | Linked copies cannot manufacture corroboration. Missing links remain a limitation |
| Deterministic local rules | Main workflow runs without credentials and supports reproducible evaluation |
| Gemini through tools | Agent retrieves structured results and cites sources. Cloud quality needs separate evaluation |
| SQLite for saved cases | Simple transactional persistence within a small single-operator scope |

## 11. Quality and evaluation

### Resolution benchmark

The saved [results](results/results.json) cover **240 generated incidents, 2,248 messages, and 930 time-specific questions**. A hidden deployment timeline supplies ground truth. Eight services and three components are covered, including services learned at runtime. Brackets show 95% incident-cluster bootstrap intervals.

| System | False updates accepted ↓ | Genuine updates accepted ↑ | Point-in-time accuracy ↑ |
|---|---|---|---|
| Latest message wins | 84.6% [82.2, 87.1] | 100.0% [100.0, 100.0] | 53.9% [50.7, 57.3] |
| Prefer deployment logs | 16.1% [13.4, 18.7] | 70.5% [64.6, 76.4] | 65.8% [62.4, 69.5] |
| **Kivaro** | **16.1% [12.9, 19.4]** | **82.4% [78.4, 86.8]** | **86.0% [83.8, 88.5]** |

Kivaro answers **800 of 930** time-specific questions correctly. Against the deployment-log baseline, that is **20.2 percentage points** higher accuracy and **11.9 points** more genuine updates accepted. False-update acceptance is equal at the displayed precision. Its difference interval is −4.4 to +4.7 points, so this comparison does not establish a reduction in false updates.

### Extraction and checks

| Check | Saved result | Scope |
|---|---|---|
| Version-message extraction | 35/40 exact match · **87.5%** · F1 **0.91** | Held-out v2, hand-written messages |
| Feature-flag extraction | 21/22 exact match · **95.5%** · F1 **0.94** | Separate held-out flag set |
| Automated tests | **150 passing** at documentation update | Engine, extraction, cases, scenarios, model tools, provider selection, CSV-to-Workspace navigation |

Extraction inputs and results are in [data/](data) and [extraction_bench.json](results/extraction_bench.json). Version sets include 59 development messages, 36 earlier held-out messages, and the 40-message v2 set. The primary version figure uses v2.

The accuracy benchmark uses deterministic extraction and memory resolution. It does not measure Qwen3 or Gemini answer accuracy. Gemini was separately measured on three example investigations. General model answer quality and production performance have not been established. No model was trained or fine-tuned. The rule-based path uses CPU. Ollama can use a local GPU when supported. No embeddings or vector database are used.

```powershell
python -m pytest
python -m ruff check .
python -m ruff format --check .
python -m eval.run_eval --e2e
python -m eval.extraction_bench
```

### Local execution measurements

Measured on Windows 11, Python 3.12.10, using CPU only. Each case has five warmups and 100 timed runs. The timer covers extraction, memory reconstruction, and the local investigation. It excludes file loading, browser rendering, and network requests.

| Scenario | Records | Median | 95th percentile | Input / output tokens |
|---|---|---|---|---|
| Checkout / Python | 11 | 0.90 ms | 0.96 ms | 0 / 0 |
| Search / Node.js | 9 | 0.80 ms | 0.86 ms | 0 / 0 |
| Payments / PostgreSQL | 7 | 0.55 ms | 0.59 ms | 0 / 0 |

All three use the local investigator with zero model calls. These figures are local pipeline timings, rather than cloud or user-perceived UI latency. The [measurement record](results/demo_metrics.json) includes the capture time and environment. Reproduce the method with `python -m eval.demo_metrics`. Values vary by machine and run.

### Observed Gemini usage

The following are three single live runs of the multi-turn Gemini investigator, measured on 9 December 2026 IST. Tokens come from the provider's usage metadata. Wall time covers the agent loop and tools, excluding input loading and browser rendering.

| Scenario | Model calls | Input tokens | Output tokens | Agent wall time |
|---|---|---|---|---|
| Checkout / Python | 2 | 2,786 | 158 | 14.214 s |
| Payments / PostgreSQL | 3 | 4,438 | 196 | 13.814 s |
| Refunds / feature switch | 3 | 4,507 | 260 | 8.709 s |

All three completed with citations to existing records. These observations do not establish general answer accuracy, browser latency, or a production service guarantee. They precede the subsequent plain-language copy changes, so future token totals can differ. The [raw capture](results/presentation_audit.json) records the model version, each response's usage metadata, timing scope, and the backend measurement process's observed 40.91 MiB peak working set. It excludes Streamlit/browser memory and Google's inference infrastructure. Run `python -m eval.presentation_audit --cloud` with a configured key to capture another set.

Other measurements are available through `python -m eval.scaling` and, with credentials, `python -m eval.llm_usage`. CI runs linting, tests, and both primary benchmarks on pushes and pull requests. The [technical report](docs/TECHNICAL_REPORT.md) explains the protocol, ablations, and documented failure modes.

## 12. Run it locally

Python 3.11 or later is required. Commands use PowerShell.

```powershell
git clone https://github.com/harshitarora28/kivaro.git
cd kivaro
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[ui,eval,dev]"
.venv\Scripts\python -m streamlit run app.py
```

### Enable a local LLM

Install [Ollama](https://ollama.com/download/windows), then run the launcher below. The first run downloads Qwen3 0.6B, a compact model for a quick local setup. Downloading requires internet access; inference uses the local Ollama API.

```powershell
.\start_local_agent.ps1
```

Open **Workspace → Ask the agent**, select **Local LLM (Ollama)**, check **Use agent**, and click **Check the records**. The answer names the actual model and displays its tool steps and token counts. The record-based answer remains available while the model works.

For a larger model, run `.\start_local_agent.ps1 -Model qwen3:4b`. If Ollama and the model are already running, the normal Streamlit launch also discovers installed local models. Use `-Port 8504` on the launcher to choose another application port.

The compact Qwen3 0.6B model selects a query type through constrained JSON. The application supplies case scope and time, executes the validated memory queries, and renders their checked facts and citations. This model does not write the displayed factual answer. Gemini and the native loop for larger Ollama models support model-directed tool calls and generated explanations. The compact model's general query-planning accuracy has not been benchmarked. Two live refunds-case checks are saved in results/local_llm_smoke.json.

To keep imported evidence across restarts, launch with a local case file.

```powershell
.venv\Scripts\python -m streamlit run app.py -- --case incident.sqlite3
```

The command line uses the same case pipeline.

```powershell
.venv\Scripts\python -m memorymesh --offline demo
.venv\Scripts\python -m memorymesh case incident.sqlite3 import examples\payments.csv
.venv\Scripts\python -m memorymesh case incident.sqlite3 report --service payments --env prod --component python --at "2026-12-09 00:05" --out handoff.md
.venv\Scripts\python -m memorymesh case incident.sqlite3 export --out evidence.csv
```

`kivaro` is also installed as a CLI command. The Python package path remains `memorymesh` for compatibility with existing modules.

Capture the running interpreter's version as evidence by running the probe in the environment being observed.

```powershell
python capture_runtime.py --service checkout --env prod --output runtime.csv
```

## 13. Configuration

| Setting | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | Unset | Enables optional Gemini requests |
| `GOOGLE_API_KEY` | Unset | Alternative key variable |
| `MEMORYMESH_MODEL` | `gemini-3.5-flash-lite` | Gemini model identifier |
| `MEMORYMESH_OFFLINE` | Unset | Set to `1` to disable Gemini calls |
| `OLLAMA_HOST` | `http://127.0.0.1:11434` | Ollama API endpoint |
| `KIVARO_LOCAL_MODEL` | `qwen3:0.6b` | Preferred local model; the UI lists installed models |
| `OLLAMA_MODELS` | Ollama default | The launcher uses `.local/models` for its portable runtime |
| `--case PATH` | No persisted case | SQLite file for the Import page |
| `memorymesh/vocabulary.json` | Included aliases | Component and environment vocabulary |

Set variables before launching Streamlit, then restart after changes. A `.env` file is ignored by Git but is not automatically loaded. The Gemini client also reads `GEMINI_API_KEY` or `GOOGLE_API_KEY` from the Git-ignored `.streamlit/secrets.toml`, with environment variables taking precedence. Keep credentials out of source files and uploaded evidence.

## 14. Hosting

The current delivery runs locally through Streamlit. There is no maintained public deployment. Workspace state belongs to the browser session. Use a SQLite case file when imported records must survive a restart.

Before exposing a shared service, add authentication, per-user storage, access controls, upload isolation, and an operational deployment plan.

## 15. Project structure

```text
app.py                  Streamlit entry point and navigation
capture_runtime.py      Interpreter observation to CSV
memorymesh/             Engine, agent, import pipeline, UI modules
  scenarios/            Four walkthrough definitions
  vocabulary.json       Component and environment aliases
examples/               Portable incident CSV files
data/                   Development and held-out extraction messages
eval/                   Incident generation, benchmarks, scaling, model usage
tests/                  Automated tests
results/                Saved benchmark results and plot
docs/                   Technical report and evaluator recording guide
.streamlit/             Application theme and layout styles
.github/workflows/      Continuous integration
```

## 16. Limits and roadmap

- **Real-world validation.** The generator and policy were developed together. Evaluate on independently labelled operational incidents before making production accuracy claims.
- **Two extracted fact types.** Versions and feature-flag states are supported. Configuration, ownership, and other facts need extraction and interface work.
- **Incomplete provenance.** Copies without explicit forwarding links can count as independent sources. Contradictory independent reports can still defeat the policy.
- **Source trust.** Machine-record labels come from the operator. Connectors should verify records against original deployment and audit systems.
- **Conservative extraction.** Free-text service names need prior machine-record learning in the local path. Confidence labels are qualitative, rather than calibrated probabilities.
- **Agent evaluation.** Measure cloud answer support, token usage, and latency across representative incidents. Citation existence alone is a limited check.
- **Operational scope.** Cases hold 250 records. Shared use needs authentication, tenancy, stronger storage controls, and larger-case performance validation.

The next practical step is a read-only deployment-log connector and a small, independently reviewed set of real incidents. That would test whether the timeline and handoff reduce investigation effort in actual use.
