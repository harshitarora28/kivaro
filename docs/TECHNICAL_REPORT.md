# Kivaro: Bi-temporal, Provenance-aware Memory for Incident Response

**Technical report · SNH'26 AI track · Problem statement SNH-AI-03 (Conflict-Aware Long-Term AI Memory)**

## Abstract

Language-model agents increasingly keep long-term memory about the systems they operate. Most memory designs assume that the most recent statement is the most accurate. Operational evidence violates that assumption routinely: messages are forwarded and paraphrased, plans are announced before they happen, staging changes are reported as production changes, and machine records arrive late or are backfilled.

Kivaro is an append-only evidence store with three mechanisms:

- **bi-temporal indexing:** event time is kept separate from arrival time;
- **environment scoping;**
- **provenance tracking:** copies of a message are attributed to their original author.

Two kinds of fact are tracked: component versions and feature-flag states. A small, explainable policy resolves conflicts at query time. A language model extracts claims and routes queries but never decides which value is correct. The system is scenario-independent:

- the engine is agnostic to entity and attribute;
- components, environments and service aliases are data;
- unseen services are learned from machine records;
- demonstration scenarios are JSON files run through the normal pipeline.

We evaluate on 240 held-out generated incidents (2,248 messages) spanning three components (Python, Node.js, PostgreSQL) and eight services, half of them absent from the vocabulary. Ground truth is a hidden deployment timeline. Against a latest-message baseline, Kivaro reduces accepted false updates from 84.6% to 16.1% and raises point-in-time accuracy from 53.9% to 86.0%. Against a stronger baseline that trusts only deploy logs, false-update rates are equal (difference 0.0 points, 95% CI [−4.4, +4.7]). Kivaro's advantage there lies in accepting genuine updates before machine records arrive (+11.9 points) and in point-in-time accuracy (+20.2 points).

Accuracy is consistent across components and between known and learned services. Ablations show that each mechanism is necessary for a distinct failure class. We report three failure modes that we deliberately included in the test set.

## 1. Problem

The challenge asks for a memory that decides whether new information should **replace, modify, coexist with, or reject** existing memory, while maintaining temporal validity, provenance, confidence, contradictions, context and dependencies.

We study this in a concrete, general setting: establishing which version of a software component (a language runtime, database or server) a service was running at a given time. The setting has unambiguous ground truth, applies to any service and component, and exhibits every difficulty in the brief:

| Difficulty in the brief | Concrete form in incident response |
|---|---|
| Outdated | A deploy supersedes the previous version |
| Contradictory | Chat reports disagree with deploy logs |
| Duplicated | One announcement is forwarded many times |
| Context-dependent | Staging and production differ |
| Partially reliable | Hedged rumours; machine records vs. people |
| Temporally invalid | Plans precede events; logs arrive late; old records are backfilled |

Two questions must be answered distinctly:

- **Retrospective:** what was the version at time *t*, given all evidence now available?
- **Knowable:** what could have been concluded at time *t*, given only the evidence received by *t*?

Post-incident review needs both.

## 2. Model

### 2.1 Evidence and claims

An **evidence** item *e* has an identifier, source, kind (`deploy_log`, `runtime_probe`, `chat`, `plan`, `doc`), arrival time τ(e), and an optional reference to the evidence it copies.

Extraction maps evidence to **claims** *c* = (entity, attribute, value, environment, modality, *t*(c)). Here, entity is a service, attribute a component version such as `node_version`, modality ∈ {completed, planned}, and *t*(c) the event time when stated. Claims from machine records are *verified*.

The engine makes no assumption about which entities or attributes exist. The store is **append-only**; a retraction is a flag, so every past answer can be reconstructed.

### 2.2 Provenance

The copy relation forms a forest. The function *origin(e)* follows copy links to the root. Two rules follow:

- **Independence:** sources are counted at the original author of *origin(e)*, normalized by case. Forwards, and repeated posts by one author, therefore count once.
- **Provenance repair:** a copy inherits the environment and event time of its original. A copy that states a different environment is corrected and annotated.

Copies contribute no vote of their own.

### 2.3 Resolution policy

To evaluate value(*x*, *a*, ε, *t* | τ ≤ *k*) for entity *x*, attribute *a*, environment ε, event time *t* and knowledge cut-off *k*:

1. **Candidates.** Completed, non-retracted original claims about (*x*, *a*) in ε, with event time ≤ *t* and arrival ≤ *k*. Claims without an explicit event time use their arrival time.
2. **Anchor.** Let *v\** be the verified candidate with the latest event time. Disagreeing verified candidates at that time yield *disputed*.
3. **Override.** Unverified candidates later than *v\** are grouped by value. A value with at least *K* independent sources, and strictly more than any other challenger, is adopted as *reported*. Otherwise *v\** stands, as *verified*, or *verified_disputed* when later reports disagree.
4. **No anchor.** The value with strictly more independent sources is *reported*; ties are *disputed*.

The default is *K* = 2. Every answer carries its supporting claims, the conflicting claims with message and independent-source counts, a rationale, and the evidence excluded by scope or provenance.

### 2.4 Ingest decisions

Each claim's ingestion is labelled by comparing the answer before and after it is added:

| Label | Meaning |
|---|---|
| new | First fact for this key |
| replace | Changes the current answer |
| corroborate | Agrees with the current answer |
| historical | Older event time; fills history, current answer unchanged |
| coexist | Differs from another environment's value |
| planned | Plan stored separately; never treated as fact |
| duplicate_forward | Copy of an earlier source |
| disputed | Contradicts the current answer but does not meet the override rule |
| unresolved_scope | No environment stated |

These labels make the brief's replace / modify / coexist / reject operations explicit and auditable.

### 2.5 Extraction and scenario independence

- **Vocabulary as data.** `vocabulary.json` defines components with aliases (13 by default, including Python, Node.js, PostgreSQL, Java, Go, Redis and MySQL), environments with aliases (prod, staging, dev, qa, canary, local), and seed service aliases for typo tolerance.
- **Learned services.** Services named in machine records are learned as evidence arrives, so a new system requires no configuration.
- **Machine records** are parsed deterministically. The format is `DEPLOY OK | RUNTIME OBSERVED service=S env=E <fields> at=T`, where each component field is `runtime=<component><version>` or `<component>=<version>`; one record may report several components.
- **Free text** is extracted locally by default. An optional Gemini 3.5 Flash-Lite path uses structured output. The rule-based parser declines questions, negations and unsupported claims.
- **Investigator agent:** The local path lists known facts, checks the event-time and knowledge-time answers, and retrieves cited evidence. Optional Gemini tool calling uses the same seven read-only tools with an eight-call limit. The application checks returned citation IDs against the evidence store. Scripted tests exercise the Gemini request loop, tool errors, refusals and fallback.
- **Scenarios** are JSON files containing raw evidence, the true timeline and an optional guided walkthrough. Their evidence passes through the same extraction pipeline. Three are included: Python on `checkout`, Node.js on `search`, and PostgreSQL on `payments`. They reach different conclusions: the upgrade post-dated the failure; a manual hotfix was live; a migration preceded the failure. A test checks each scenario's narration against the engine.

## 3. Evaluation

### 3.1 Protocol

**Data.** For each incident, a generator first samples a component (Python 50%, Node.js 25%, PostgreSQL 25%) and a service. Half of the eight services are absent from the vocabulary and must be learned from machine records. The generator then samples a true deployment timeline, and emits the evidence an engineer would observe:

- deploy logs, on time, late or absent;
- staging announcements and their forwards, 40% of which are distorted to say "prod";
- wrong rumours and their forwards;
- plans and backfilled historical records;
- messages without an environment;
- independent genuine reports.

Three **hard cases** that violate the policy's assumptions are included at 15% each:

- two independent sources repeating the same wrong value;
- copies made without a forward link;
- a rollback reported by a single engineer with no machine record.

Development and test splits use disjoint seeds and disjoint message wording. The test split has 240 incidents and 2,248 messages.

**Metrics.** All gold labels derive from the hidden timeline:

- *False updates accepted:* the fraction of false stories whose value becomes the knowable answer immediately after any of their messages arrives, while the truth differs.
- *Genuine updates accepted:* the fraction of real changes adopted once their evidence has arrived.
- *Point-in-time accuracy:* retrospective answers at fixed times, including one before any evidence, where the correct answer is "unknown".

**Uncertainty.** We report 95% intervals from a cluster bootstrap over incidents with 2,000 resamples. Baseline comparisons are paired bootstrap differences.

**Baselines.** Both receive the same claims.
- *Latest message wins:* the latest message about production, or with no environment, determines the answer.
- *Prefer deploy logs:* the latest production deploy log by arrival determines the answer, falling back to the latest message.

### 3.2 Results

| System | False updates accepted ↓ | Genuine updates accepted ↑ | Point-in-time accuracy ↑ |
|---|---|---|---|
| Latest message wins | 84.6% [82.2, 87.1] | 100.0% [100.0, 100.0] | 53.9% [50.7, 57.3] |
| Prefer deploy logs | 16.1% [13.4, 18.7] | 70.5% [64.6, 76.4] | 65.8% [62.4, 69.5] |
| **Kivaro** | **16.1% [12.9, 19.4]** | **82.4% [78.4, 86.8]** | **86.0% [83.8, 88.5]** |
| without provenance tracking | 37.9% [34.0, 41.7] | 76.7% [72.0, 81.6] | 75.1% [72.6, 77.7] |
| without event-time ordering | 29.9% [26.3, 33.2] | 83.8% [79.9, 88.1] | 61.9% [58.7, 65.4] |
| without environment scoping | 47.8% [44.0, 51.6] | 82.4% [78.4, 86.8] | 68.1% [65.2, 71.0] |
| Kivaro, end to end from raw text | 16.1% [12.9, 19.4] | 82.4% [78.4, 86.8] | 86.0% [83.8, 88.5] |

**Paired differences (Kivaro minus baseline, percentage points):**

| Baseline | False updates | Genuine updates | Point-in-time accuracy |
|---|---|---|---|
| Latest message wins | −68.5 [−72.3, −64.6] | −17.6 [−22.0, −13.3] | +32.2 [+28.2, +36.3] |
| Prefer deploy logs | +0.0 [−4.4, +4.7] | +11.9 [+7.1, +16.8] | +20.2 [+16.5, +23.8] |

**Ablations.** Each mechanism is necessary for a distinct failure class:

| Story type (false stories accepted) | Full | No provenance | No event time | No scope |
|---|---|---|---|---|
| Rumour and its forwards | 14/117 | 81/117 | 15/117 | 14/117 |
| Staging announcement leaking to prod | 0/159 | 53/159 | 0/159 | 159/159 |
| Backfilled historical record | 2/82 | 6/82 | 82/82 | 2/82 |
| Message with no environment | 2/38 | 4/38 | 2/38 | 14/38 |

**Rumour stress test.** With a verified production record present, a wrong rumour forwarded *N* times (*N* = 0…10, 30 incidents per point) is accepted 100% of the time by the latest-message baseline. Kivaro without provenance accepts it 80–100% of the time for *N* ≥ 1. Kivaro accepts it 0% of the time (`results/rumor_curve.png`).

**Override threshold *K*:**

| *K* | False accepted | Genuine accepted | Point-in-time accuracy |
|---|---|---|---|
| 1 | 33.4% | 85.2% | 80.0% |
| **2 (default)** | 16.1% | 82.4% | 86.0% |
| 3 | 10.7% | 70.0% | 88.7% |
| never override | 0.7% | 70.5% | 94.1% |

*K* = 2 suits live response, where genuine changes must be adopted before machine records arrive. Never overriding suits retrospective review, after the logs have arrived.

**Known failure modes:**

| Hard case | Kivaro |
|---|---|
| Two independent sources repeating the same wrong value | 33/36 accepted |
| Copies made without a forward link | 35/39 accepted |
| Rollback reported by one engineer, no machine record | 0/32 adopted |

### 3.3 Generality

Results by component, and by whether the service was in the vocabulary or learned at runtime:

| Subset | Incidents | False updates: naive / logs / Kivaro | Point-in-time accuracy: naive / logs / Kivaro |
|---|---|---|---|
| Python | 115 | 82.8 / 18.6 / **14.2** | 51.9 / 62.7 / **86.7** |
| Node.js | 61 | 89.1 / 13.5 / **21.2** | 52.6 / 67.1 / **83.8** |
| PostgreSQL | 64 | 83.1 / 14.2 / **14.2** | 58.6 / 70.1 / **86.9** |
| Service in vocabulary | 109 | 83.2 / 16.4 / **13.8** | 53.9 / 64.4 / **86.4** |
| Service learned at runtime | 131 | 85.8 / 15.8 / **18.1** | 53.9 / 67.0 / **85.7** |

Point-in-time accuracy is 84–87% in every subset. The subsets are small, so differences between them, for example Node.js false updates, are within sampling variation and should not be over-interpreted.

### 3.4 Extraction on realistic messages

Generated messages follow templates, so extraction accuracy on them (100%) says nothing about robustness. We therefore wrote three sets by hand, independently of the generator. Their gold labels encode what each message means, not what the extractor is expected to output.

| Set | Messages | Use | Exact match | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Development (Python-centred, 15 categories) | 59 | Fixing general weaknesses; optimistic | 59/59 | 1.00 | 1.00 | 1.00 |
| Held-out v1 (Python-centred) | 36 | Held out for the Python-only extractor (32/36 then); a regression check now | 35/36 | 0.97 | 1.00 | 0.98 |
| **Held-out v2 (seven components, learned services)** | **40** | **Written after the generalised extractor was frozen** | **35/40 (87.5%)** | **0.94** | **0.88** | **0.91** |
| **Held-out flags** | **22** | **Feature-flag messages, written after flag extraction was frozen** | **21/22 (95.5%)** | **0.94** | **0.94** | **0.94** |

The single flag error reads "on" in "killed the bulk_export flag on ledger production" as the flag's state rather than a preposition.

Held-out v2 errors made by the rule-based extractor:

- an integer destination version after an arrow ("java 17 -> 21");
- a library version read as the default component ("stripe sdk to 12.1");
- a typo in a learned service name ("ledgr");
- two services never seen in any machine record.

These require semantic judgement, which is the role of the optional Gemini extractor. Its score requires credentials (`python -m eval.extraction_bench --llm`) and is not reported here.

**Corrections made during evaluation.** We record these for transparency:

- One generator rumour template was phrased as a question but labelled as a claim. It was rephrased as a statement.
- Two development messages ("node 20", "postgres 16") were non-claims while only Python was tracked. They were relabelled as claims when extraction was generalised.
- Three held-out v2 labels were first written to match the expected system output. They were corrected to the true meaning before scoring.

### 3.5 Efficiency

Measured on CPU with Python 3.12, offline path, over the test split:

| Stage | Median | p95 |
|---|---|---|
| Extraction (rule-based) | 0.06 ms | 0.08 ms |
| Ingest and decision | 0.02 ms | 0.03 ms |
| Query | 0.01 ms | 0.01 ms |
| Question → grounded answer | 0.05 ms | 0.05 ms |

Claims are indexed by (entity, attribute). Query cost grows with the number of claims for the queried key only.

| Evidence | Services | Ingest total | Per message | Query median |
|---|---|---|---|---|
| 1,000 | 50 | 0.03 s | 0.03 ms | 0.01 ms |
| 4,000 | 50 | 0.26 s | 0.07 ms | 0.05 ms |
| 4,000 | 1 (worst case) | 9.86 s | 2.47 ms | 1.87 ms |

Ingest is quadratic in the number of claims for a single key. This is acceptable at incident scale; a case is capped at 250 records.

## 4. Related work

- **Temporal knowledge graphs for agent memory.** Zep/Graphiti stores bi-temporal edges and invalidates superseded facts [1]. Kivaro adopts the two-clock model. It differs in treating source independence and copy provenance as first-class inputs to resolution, and in evaluating adversarial cases where the newest statement is false.
- **Extract-and-update memory.** Mem0 extracts facts and applies add/update operations [2].
- **Benchmarks.** LongMemEval evaluates knowledge updates and temporal reasoning [3]. MemoryAgentBench's FactConsolidation task evaluates conflict resolution where the newest statement is correct by construction [4]. Our test set targets the opposite case.
- **Stale and obsolete memory.** Obsolete facts in context degrade answers even when the current fact is retrieved [5]. Kivaro answers cite only resolved evidence.
- **Simple baselines.** Naive retrieval over raw history is strong on recall benchmarks [6]. We compare against simple policies on resolution.
- **Source credibility and truth discovery.** Repetition of low-credibility sources sways language-model conflict resolution [7]. Truth discovery estimates source reliability from agreement [8]. Kivaro counts independent sources by provenance but does not yet learn reliability.

## 5. Limitations

- **Evaluation data.** The generator and policy were designed by the same team. Hard cases, per-subset results and independently written extraction benchmarks mitigate this. No operational incident data was available.
- **Two fact types.** Extraction covers component versions and feature-flag states (`FLAG SET` records and free text). Other facts need extraction rules or prompts. The quantitative resolution evaluation covers versions only.
- **Provenance depends on metadata.** Copies without forward links are treated as independent.
- **Conservative rule extraction.** Free text about services never seen in a machine record is not extracted by the rule-based path.
- **Confidence labels are qualitative,** not calibrated probabilities.
- **The language-model path was not scored,** because no credentials were available in the evaluation environment.

## 6. Reproducibility

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[ui,eval,dev]"
.venv\Scripts\python -m pytest                      # 141 tests, including every scenario file
.venv\Scripts\python -m eval.run_eval --e2e         # Section 3.2
.venv\Scripts\python -m eval.extraction_bench       # Section 3.4
.venv\Scripts\python -m eval.scaling                # Section 3.5
```

All randomness is seeded. The evaluation is deterministic and runs in under a minute on a laptop CPU.

## References

1. Rasmussen et al. *Zep: A Temporal Knowledge Graph Architecture for Agent Memory.* arXiv:2501.13956, 2025.
2. Chhikara et al. *Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory.* arXiv:2504.19413, 2025.
3. Wu et al. *LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory.* ICLR 2025. arXiv:2410.10813.
4. Hu et al. *Evaluating Memory in LLM Agents via Incremental Multi-Turn Interactions (MemoryAgentBench).* arXiv:2507.05257, 2025.
5. *When Retrieval Is Not Enough: Obsolete Facts in Agent Memory.* NeurIPS 2026. arXiv:2610.36308.
6. Bao et al. *Is Complex Agentic Memory Always Needed? Naive RAG Is Stronger Than We Thought.* arXiv:2610.30755, 2026.
7. Schuster, Gautam and Markert. *Whose Facts Win? LLM Source Preferences under Knowledge Conflicts.* arXiv:2601.03746, 2026.
8. Li et al. *A Survey on Truth Discovery.* arXiv:1505.02463, 2015.
