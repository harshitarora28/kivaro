"""Extract component versions and flag states from machine records or prose."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from . import llm
from .engine import Claim, Evidence
from .resolve import FLAG_PREFIX, VOCAB, attribute_for, is_flag, normalize_component, normalize_env, normalize_flag, resolve_service


class ExtractedClaim(BaseModel):
    service: str = Field(description="Service the message is about, as written (e.g. 'checkout').")
    component: str = Field(
        description="Component whose version is stated (e.g. 'python', 'node', 'postgres'), or 'flag:<name>' for a feature flag."
    )
    value: str = Field(description="Version number (e.g. '3.12', '20.11.1') or, for a flag, 'on' or 'off'.")
    environment: str = Field(description="Environment only if the message itself states it (e.g. 'prod', 'staging'); otherwise 'unknown'.")
    modality: Literal["completed", "planned"] = Field(
        description="'planned' for future or intended changes ('will', 'next week', 'plan'); otherwise 'completed'."
    )
    event_time: str | None = Field(
        default=None, description="Time the change happened if explicitly stated, as 'HH:MM' or 'YYYY-MM-DD HH:MM'; otherwise null."
    )
    quote: str = Field(description="Exact span of the message that supports this claim.")


class Extraction(BaseModel):
    claims: list[ExtractedClaim]


def _system_prompt() -> str:
    comps = ", ".join(sorted(VOCAB.components))
    envs = ", ".join(sorted(VOCAB.environments))
    return f"""You extract facts about software services from engineering messages (chat posts, deploy logs, plans, documents).
A fact is either the version of a software component running in a service, or the state of a feature flag in a service.
Return one claim per (service, component or flag, environment) asserted.
Known components: {comps}. Use the lowercase canonical name; another clearly named runtime, database or server may also be used.
Feature flags: component is 'flag:<name>' with the flag name in lowercase words joined by underscores; value is 'on' or 'off'
(enabled, live, rolled out, switched on -> 'on'; disabled, killed, rolled back, switched off -> 'off').
Known environments: {envs}.
Rules:
- environment: only when the message explicitly states it. Never guess; use 'unknown'.
- modality: 'planned' for intentions or schedules (will move, plan, next Friday); 'completed' for things said to have happened.
- Hedged rumours ("I think", "pretty sure") are still 'completed' claims; keep the hedge in the quote.
- Questions, negations ("not yet", "failed", "never"), and numbers that are not component versions (latencies, percentages, sizes, application releases, library versions) are not claims.
- For a change "from A to B", the claim is B.
- event_time only when a time is explicitly written. Do not infer it from when the message was sent.
- If the message asserts no such fact, return an empty list."""


RECORD_RE = re.compile(
    r"^\s*(?P<record>DEPLOY OK|RUNTIME OBSERVED|FLAG SET)\s+(?P<body>.*?)\s+at=(?P<at>\d{4}-\d{2}-\d{2} \d{2}:\d{2}|\d{1,2}:\d{2})(?=\s|$)",
    re.I,
)
RECORD_KIND = {"DEPLOY OK": "deploy_log", "RUNTIME OBSERVED": "runtime_probe", "FLAG SET": "flag_change"}
MACHINE_KINDS = set(RECORD_KIND.values())
FLAG_STATES = {"on": "on", "off": "off", "true": "on", "false": "off", "enabled": "on", "disabled": "off"}
FIELD_RE = re.compile(r"([A-Za-z_.-]+)=(\S+)")
RUNTIME_VALUE_RE = re.compile(r"^([A-Za-z.]+?)-?v?(\d+(?:\.\d+){0,3})$")


def parse_machine_record(text: str) -> tuple[str, list[ExtractedClaim]] | None:
    """Return the record type and claims if the machine record header matches."""
    m = RECORD_RE.search(text)
    if not m:
        return None
    fields = dict(FIELD_RE.findall(m.group("body")))
    svc, env = fields.pop("service", None), normalize_env(fields.pop("env", None))
    record = m.group("record").upper()
    if not svc or not env:
        return record, []
    if record == "FLAG SET":
        name, state = normalize_flag(fields.get("flag", "")), FLAG_STATES.get(fields.get("state", "").lower())
        if not name or not state:
            return record, []
        claim = ExtractedClaim(
            service=svc,
            component=FLAG_PREFIX + name,
            value=state,
            environment=env,
            modality="completed",
            event_time=m.group("at"),
            quote=m.group(0),
        )
        return record, [claim]
    claims = []
    for key, val in fields.items():
        if key.lower() == "runtime":
            rm = RUNTIME_VALUE_RE.match(val)
            comp, ver = (normalize_component(rm.group(1)) or rm.group(1).lower(), rm.group(2)) if rm else (None, None)
        else:
            comp, ver = normalize_component(key) or key.lower(), val.lstrip("v")
        if comp and ver and re.fullmatch(r"\d+(?:\.\d+){0,3}", ver):
            claims.append(
                ExtractedClaim(
                    service=svc,
                    component=comp,
                    value=ver,
                    environment=env,
                    modality="completed",
                    event_time=m.group("at"),
                    quote=m.group(0),
                )
            )
    return m.group("record").upper(), claims


PLANNED_RE = re.compile(
    r"\b(will|plan|planned|planning|going to|next week|tomorrow|this (monday|tuesday|wednesday|thursday|friday)|scheduled|moves to"
    r"|eta|roadmap|tmrw|upcoming|todo|later this week)\b",
    re.I,
)
AT_RE = re.compile(r"\bat\s+(\d{1,2}:\d{2})\b", re.I)
QUESTION_RE = re.compile(r"^\s*(is|are|does|do|did|has|have|anyone|which|what|who|can|could|was|were)\b|\?\s*$", re.I)
NEGATION_RE = re.compile(r"\b(not|never|failed|didn't|wasn't|isn't|hasn't|haven't)\b", re.I)
UNIT_AFTER_RE = re.compile(r"^\s*(?:s|sec|secs|seconds|ms|%|x|gb|mb|kb|tb|rps|qps)\b|^%", re.I)
BARE_VERSION_RE = re.compile(r"(?<![\w.])v?(\d+\.\d+(?:\.\d+)?)(?![\w.])")
ARROW_RE = re.compile(r"^(?:\s+to\s*|\s*(?:->|→|=>)\s*)(?:[a-z.]+\s*)?v?$", re.I)


def _component_spans(text: str) -> list[tuple[str, int, int]]:
    """Mentions of known components as (canonical, start, end). Two-letter aliases (py, cp, pg) need a digit after them."""
    taken: list[tuple[int, int]] = []
    out = []
    for alias, canon in VOCAB.component_aliases():
        if len(alias) <= 2:
            pat = r"(?<![\w.])" + re.escape(alias) + r"(?=\s?\d)"
        else:
            pat = r"(?<![\w.])" + re.escape(alias) + r"(?![a-z])"
        for m in re.finditer(pat, text, re.I):
            if any(a < m.end() and m.start() < b for a, b in taken):
                continue
            taken.append((m.start(), m.end()))
            out.append((canon, m.start(), m.end()))
    return sorted(out, key=lambda x: x[1])


def _versions(text: str) -> list[tuple[str, str | None, int, int]]:
    """Version mentions as (value, component or None, start, end), excluding numbers followed by a unit."""
    comps = _component_spans(text)
    out: list[tuple[str, str | None, int, int]] = []
    used: list[tuple[int, int]] = []
    for canon, _, end in comps:
        m = re.match(r"\s*v?(\d+(?:\.\d+){0,2})(?![\d.]*\w)", text[end:])
        if not m or UNIT_AFTER_RE.match(text[end + m.end() :]):
            continue
        value = m.group(1)
        if canon == "python" and re.fullmatch(r"3\d{1,2}", value):  # py312, cp311
            value = f"3.{value[1:]}"
        start, stop = end + m.start(1), end + m.end(1)
        out.append((value, canon, start, stop))
        used.append((start, stop))
    for m in BARE_VERSION_RE.finditer(text):
        if any(a <= m.start(1) < b for a, b in used) or UNIT_AFTER_RE.match(text[m.end() :]):
            continue
        out.append((m.group(1), None, m.start(1), m.end(1)))
    out.sort(key=lambda v: v[2])

    distinct = list(dict.fromkeys(c for c, _, _ in comps))
    resolved = []
    for value, comp, start, stop in out:
        if comp is None:
            if len(distinct) == 1:
                comp = distinct[0]
            elif not distinct:
                comp = VOCAB.default_component
            else:
                before = [c for c, s, _ in comps if s < start]
                comp = before[-1] if before else distinct[0]
        resolved.append((value, comp, start, stop))
    return resolved


def _envs(text: str) -> list[str]:
    seen: list[str] = []
    for m in VOCAB.env_pattern().finditer(text):
        e = normalize_env(m.group(1))
        if e and e not in seen:
            seen.append(e)
    return seen


def _services(text: str, known_services: tuple[str, ...]) -> list[str]:
    named = [s for s in known_services if re.search(r"(?<![\w-])" + re.escape(s) + r"(?![\w-])", text, re.I)]
    return named or VOCAB.find_services(text)


_ON = r"on|enabled|enable|live|true|activated|rolled out|turned on|switched on|flipped on"
_OFF = r"off|disabled|disable|false|killed|kill|deactivated|rolled back|turned off|switched off|flipped off"
_NAME = r"(?P<name>[A-Za-z][\w.-]*(?:\s+[A-Za-z][\w.-]*)?)"
FLAG_PATTERNS = [
    # "<name> flag is now on", "the new_checkout flag was turned off", "fast_refunds feature flag: enabled"
    re.compile(
        _NAME + r"\s+(?:feature\s+)?flag\b[\s:]*(?:is|was|got|has been|is now|now|went|set|been)?\s*"
        r"(?:turned|switched|flipped|set)?\s*(?:to\s+)?(?P<state>" + _ON + "|" + _OFF + r")\b",
        re.I,
    ),
    # "turned off the new_checkout flag", "enabled fast_refunds flag", "will enable the dark mode flag"
    re.compile(r"\b(?P<state>" + _ON + "|" + _OFF + r")\s+(?:the\s+)?" + _NAME + r"\s+(?:feature\s+)?flag\b", re.I),
    # "flag new_checkout is on", "flag fast_refunds -> off"
    re.compile(r"\bflag\s+(?P<name>[A-Za-z][\w.-]*)\s*(?:is|now|is now|set to|->|=|:)?\s*(?P<state>" + _ON + "|" + _OFF + r")\b", re.I),
]
_NOT_NAME = {
    "the",
    "a",
    "an",
    "our",
    "this",
    "that",
    "its",
    "their",
    "feature",
    "is",
    "was",
    "has",
    "had",
    "got",
    "now",
    "been",
    "set",
    "went",
    "and",
    "but",
    "so",
}
_STATE_WORDS = {w for w in (_ON + "|" + _OFF).split("|")} | {"turned", "switched", "flipped", "rolled", "will", "to"}


def _clean_flag_name(raw: str, services: list[str]) -> str | None:
    words = [w for w in re.split(r"\s+", raw.strip()) if w]
    drop = _NOT_NAME | _STATE_WORDS | set(VOCAB._env_alias) | set(services)
    while words and words[0].lower() in drop:
        words.pop(0)
    if len(words) == 2 and words[1].lower() in (_NOT_NAME | _STATE_WORDS | set(VOCAB._env_alias)):
        words.pop()
    if not words or (len(words) == 1 and words[0].lower() in {"new", "feature"}):
        return None
    name = normalize_flag(" ".join(words))
    return name or None


def _flag_mentions(text: str, services: list[str], known_flags: tuple[tuple[str, str], ...]) -> list[tuple[str, str, int, int]]:
    """Flag mentions with a state, as (flag name, on/off, start, end)."""
    found: list[tuple[str, str, int, int]] = []
    for pat in FLAG_PATTERNS:
        for m in pat.finditer(text):
            name = _clean_flag_name(m.group("name"), services)
            if not name:
                continue
            state = "on" if re.fullmatch(_ON, m.group("state"), re.I) else "off"
            if not any(name == f for f, _, _, _ in found):
                found.append((name, state, m.start("state"), m.end("state")))
    # Known flags mentioned without the word "flag": "turned off new_checkout in prod".
    for _, flag in known_flags:
        if any(flag == f for f, _, _, _ in found):
            continue
        alias = re.escape(flag).replace("_", "[ _-]")
        m = re.search(r"\b(?P<state>" + _ON + "|" + _OFF + r")\s+(?:the\s+)?" + alias + r"\b", text, re.I) or re.search(
            r"\b" + alias + r"\b\s*(?:is|now|is now|got|was)?\s*(?:turned|switched|flipped)?\s*(?P<state>" + _ON + "|" + _OFF + r")\b",
            text,
            re.I,
        )
        if m:
            found.append((flag, "on" if re.fullmatch(_ON, m.group("state"), re.I) else "off", m.start("state"), m.end("state")))
    return found


def rule_extract(ev: Evidence, known_services: tuple[str, ...] = (), known_flags: tuple[tuple[str, str], ...] = ()) -> list[ExtractedClaim]:
    """Deterministic extractor: machine records exactly, free text conservatively.

    Free text yields no claim for questions, negations, unresolvable multi-version
    messages, or messages without a recognised service. ``known_flags`` holds
    (service, flag) pairs learned from flag records.
    """
    record = parse_machine_record(ev.text)
    if record is not None:
        return record[1]
    text = ev.text
    if QUESTION_RE.search(text) or NEGATION_RE.search(text):
        return []
    planned = bool(PLANNED_RE.search(text)) or ev.kind == "plan"
    at = AT_RE.search(text)
    quote = text.strip()[:160]
    envs = _envs(text)

    # Feature flags: service names are looked for outside the flag name itself.
    flag_claims: list[ExtractedClaim] = []
    pre_services = _services(text, known_services)
    mentions = _flag_mentions(text, pre_services, known_flags)
    if mentions:  # a flag's state word ("live", "on") is not an environment
        blanked = text
        for _, _, a, b in mentions:
            blanked = blanked[:a] + " " * (b - a) + blanked[b:]
        envs = _envs(blanked)
    for name, state, _start, _end in mentions:
        masked = text.replace(name, " ").replace(name.replace("_", "-"), " ")
        svcs = _services(masked, known_services)
        if not svcs:
            owners = sorted({s for s, f in known_flags if f == name})
            svcs = owners if len(owners) == 1 else []
        for svc in svcs:
            for env in envs or [None]:
                flag_claims.append(
                    ExtractedClaim(
                        service=svc,
                        component=FLAG_PREFIX + name,
                        value=state,
                        environment=env or "unknown",
                        modality="planned" if planned else "completed",
                        event_time=at.group(1) if at else None,
                        quote=quote,
                    )
                )

    # Flag names (e.g. "express_checkout") must not be mistaken for service names.
    unflagged = text
    for name, *_ in mentions:
        unflagged = re.sub(re.escape(name).replace("_", "[ _-]"), " ", unflagged, flags=re.I)
    services = _services(unflagged, known_services)
    versions = _versions(text)
    if not services or not versions:
        return flag_claims

    def claim(svc: str, comp: str, ver: str, env: str | None) -> ExtractedClaim:
        return ExtractedClaim(
            service=svc,
            component=comp,
            value=ver,
            environment=env or "unknown",
            modality="planned" if planned else "completed",
            event_time=at.group(1) if at else None,
            quote=quote,
        )

    out: list[ExtractedClaim] = []
    for comp in dict.fromkeys(c for _, c, _, _ in versions):
        cv = [v for v in versions if v[1] == comp]
        distinct = list(dict.fromkeys(v for v, _, _, _ in cv))
        if len(distinct) == 1:
            out += [claim(svc, comp, distinct[0], env) for svc in services for env in (envs or [None])]
            continue
        # Directional change "A to B" / "A -> B": the destination is the claim.
        if len(services) == 1 and len(cv) == 2 and ARROW_RE.match(text[cv[0][3] : cv[1][2]]):
            out.append(claim(services[0], comp, cv[1][0], envs[0] if len(envs) == 1 else None))
            continue
        # Clause-level pairing, e.g. "staging 3.13, prod 3.12" or "prod: checkout 3.12, payments 3.11".
        triples = []
        for seg in re.split(r"[,;/|]|\band\b", text):
            seg_v = [v for v in _versions(seg) if v[1] == comp]
            seg_s, seg_e = _services(seg, known_services), _envs(seg)
            if len({v for v, _, _, _ in seg_v}) != 1 or len(seg_s) > 1 or len(seg_e) > 1:
                continue
            svc = seg_s[0] if seg_s else (services[0] if len(services) == 1 else None)
            env = seg_e[0] if seg_e else (envs[0] if len(envs) == 1 else None)
            if svc:
                triples.append((svc, env, seg_v[0][0]))
        if len(triples) >= 2 and len({(s, e) for s, e, _ in triples}) == len(triples):
            out += [claim(s, comp, v, e) for s, e, v in triples]
    return flag_claims + out


def _parse_time(s: str | None, ref: datetime) -> datetime | None:
    if not s:
        return None
    s = s.strip()
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            pass
    m = re.fullmatch(r"(\d{1,2}):(\d{2})", s)
    if m:
        try:
            return ref.replace(hour=int(m.group(1)), minute=int(m.group(2)), second=0, microsecond=0)
        except ValueError:
            return None
    return None


def extract(
    ev: Evidence,
    use_llm: bool = True,
    known_services: tuple[str, ...] = (),
    known_flags: tuple[tuple[str, str], ...] = (),
) -> tuple[list[Claim], str]:
    """Return claims and the extraction method."""
    method = "rules"
    items: list[ExtractedClaim] = []
    if ev.kind in MACHINE_KINDS:
        record = parse_machine_record(ev.text)
        if record is None or RECORD_KIND.get(record[0]) != ev.kind:
            return [], "unrecognized machine record"
        items, method = record[1], "machine-record parser"
    elif use_llm and llm.available():
        out = llm.parse("extract", _system_prompt(), f"Message kind: {ev.kind}\nMessage:\n{ev.text}", Extraction)
        if out is not None:
            items, method = out.claims, f"Gemini ({llm.MODEL})"
        else:
            items, method = rule_extract(ev, known_services, known_flags), "rules (Gemini call failed)"
    else:
        items = rule_extract(ev, known_services, known_flags)

    claims = []
    for i, x in enumerate(items):
        event_time = _parse_time(x.event_time, ev.arrival)
        if x.event_time and event_time is None:
            continue
        raw = x.component.strip()
        if raw.lower().startswith(FLAG_PREFIX):
            comp = FLAG_PREFIX + normalize_flag(raw[len(FLAG_PREFIX) :])
            value = FLAG_STATES.get(x.value.strip().lower(), "on" if re.fullmatch(_ON, x.value.strip(), re.I) else "off")
        else:
            comp = normalize_component(raw) or raw.lower()
            value = x.value.strip().lstrip("v")
        known = {s.lower(): s for s in known_services}
        canon = known.get(x.service.strip().lower()) or resolve_service(x.service)[0]
        claims.append(
            Claim(
                id=f"{ev.id}.c{i}",
                evidence_id=ev.id,
                entity=canon,
                attribute=attribute_for(comp),
                value=value,
                env=normalize_env(x.environment) if x.environment != "unknown" else None,
                modality="planned" if ev.kind == "plan" else x.modality,
                event_time=event_time,
                quote=x.quote,
            )
        )
    return claims, method


def learn(ev: Evidence, claims: list[Claim], known_services: list[str], known_flags: list[tuple[str, str]]) -> None:
    """Learn services and (service, flag) pairs from machine records, in place."""
    if ev.kind not in MACHINE_KINDS:
        return
    for c in claims:
        if c.entity not in known_services:
            known_services.append(c.entity)
        if is_flag(c.attribute):
            pair = (c.entity, c.attribute[len(FLAG_PREFIX) :])
            if pair not in known_flags:
                known_flags.append(pair)
