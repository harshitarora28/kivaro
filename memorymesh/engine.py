"""Resolve claims at an effective time and, optionally, an evidence cutoff."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from itertools import groupby

VERIFIED_KINDS = {"deploy_log", "runtime_probe", "flag_change"}


@dataclass
class Evidence:
    id: str
    text: str
    source: str
    kind: str
    arrival: datetime
    forwarded_from: str | None = None
    retracted: bool = False


@dataclass
class Claim:
    id: str
    evidence_id: str
    entity: str
    attribute: str
    value: str
    env: str | None
    modality: str = "completed"
    event_time: datetime | None = None
    quote: str = ""
    stated_env: str | None = None  # Environment as stated before forward resolution.
    note: str = ""


@dataclass
class Answer:
    value: str | None
    status: str
    confidence: str
    support: list[Claim] = field(default_factory=list)
    conflicts: list[dict] = field(default_factory=list)
    explanation: str = ""


@dataclass
class Decision:
    evidence_id: str
    claim_id: str | None
    action: str
    reason: str
    before: str | None = None
    after: str | None = None


@dataclass
class Policy:
    use_event_time: bool = True
    use_provenance: bool = True
    use_scope: bool = True
    min_independent_reports: int = 2


def _n(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


class Memory:
    def __init__(self, policy: Policy | None = None):
        self.policy = policy or Policy()
        self.evidence: dict[str, Evidence] = {}
        self.claims: list[Claim] = []
        self.decisions: list[Decision] = []
        self._by_key: dict[tuple[str, str], list[Claim]] = defaultdict(list)
        self._by_evidence: dict[str, list[Claim]] = defaultdict(list)

    def origin(self, evidence_id: str) -> str:
        """Follow forward links back to the original message."""
        seen: set[str] = set()
        cur = evidence_id
        while True:
            ev = self.evidence.get(cur)
            if ev is None or ev.forwarded_from is None or cur in seen:
                return cur
            seen.add(cur)
            cur = ev.forwarded_from

    def source_key(self, claim: Claim) -> str:
        """Identity used to count *independent* sources."""
        if self.policy.use_provenance:
            root = self.evidence[self.origin(claim.evidence_id)]
            return root.source.strip().casefold()
        return claim.evidence_id

    def dependents(self, evidence_id: str) -> list[str]:
        """Evidence that (transitively) copies this evidence."""
        out = []
        for eid, ev in self.evidence.items():
            if eid != evidence_id and self.origin(eid) == evidence_id or ev.forwarded_from == evidence_id and eid not in out:
                out.append(eid)
        return out

    def is_verified(self, c: Claim) -> bool:
        ev = self.evidence[c.evidence_id]
        return ev.kind in VERIFIED_KINDS and c.modality == "completed" and not (self.policy.use_provenance and ev.forwarded_from)

    def eff_time(self, c: Claim) -> datetime:
        if self.policy.use_event_time and c.event_time is not None:
            return c.event_time
        return self.evidence[c.evidence_id].arrival

    def active_claims(self) -> list[Claim]:
        return [c for c in self.claims if not self.evidence[c.evidence_id].retracted]

    def claims_for(self, entity: str, attribute: str) -> list[Claim]:
        """Active claims about one (entity, attribute), via the index."""
        return [c for c in self._by_key.get((entity, attribute), ()) if not self.evidence[c.evidence_id].retracted]

    def _store(self, c: Claim) -> None:
        self.claims.append(c)
        self._by_key[(c.entity, c.attribute)].append(c)
        self._by_evidence[c.evidence_id].append(c)

    def entities(self) -> list[tuple[str, str]]:
        return sorted({(c.entity, c.attribute) for c in self.claims})

    def add(self, ev: Evidence, claims: list[Claim]) -> list[Decision]:
        """Ingest one piece of evidence and its extracted claims; log one decision per claim."""
        snapshot_at = ev.arrival
        if ev.id in self.evidence:
            raise ValueError(f"Evidence ID {ev.id} is already in this incident.")
        self.evidence[ev.id] = ev
        decisions: list[Decision] = []

        if not claims:
            d = Decision(ev.id, None, "no_claim", "No fact about a tracked system found in this message.")
            self.decisions.append(d)
            return [d]

        for c in claims:
            c.stated_env = c.env if c.stated_env is None else c.stated_env
            forwarded = ev.forwarded_from is not None
            origin_claim = self._origin_claim(ev, c) if forwarded else None

            if self.policy.use_provenance and origin_claim is not None:
                if c.env is None:
                    c.note = f"scope '{origin_claim.env}' inherited from original {origin_claim.evidence_id}"
                elif c.env != origin_claim.env:
                    c.note = (
                        f"forward says '{c.env}' but the original {origin_claim.evidence_id} is about '{origin_claim.env}'; original wins"
                    )
                c.env = origin_claim.env
                if c.event_time is None:
                    c.event_time = origin_claim.event_time or self.evidence[origin_claim.evidence_id].arrival

            env_for_check = c.env or "prod"
            before = self.value_at(c.entity, c.attribute, env_for_check, at=snapshot_at)
            self._store(c)
            after = self.value_at(c.entity, c.attribute, env_for_check, at=snapshot_at)

            d = self._label(ev, c, before, after, origin_claim)
            decisions.append(d)
            self.decisions.append(d)
        return decisions

    def _origin_claim(self, ev: Evidence, c: Claim) -> Claim | None:
        root = self.origin(ev.id)
        for oc in self._by_evidence.get(root, ()):
            if oc.entity == c.entity and oc.attribute == c.attribute:
                return oc
        return None

    def _label(self, ev: Evidence, c: Claim, before: Answer, after: Answer, origin_claim: Claim | None) -> Decision:
        b, a = before.value, after.value
        mk = lambda action, reason: Decision(ev.id, c.id, action, reason, b, a)  # noqa: E731

        if c.modality == "planned":
            return mk("planned", f"Plan to move to {c.value}; stored as planned, current fact unchanged.")
        if ev.forwarded_from is not None and self.policy.use_provenance:
            root = self.origin(ev.id)
            extra = f" ({c.note})" if c.note else ""
            return mk("duplicate_forward", f"Copy of {root}; counted as the same single source{extra}.")
        if c.env is None and self.policy.use_scope:
            return mk("unresolved_scope", "Environment not stated (prod or staging?); kept aside until clarified.")
        if a == b and a is not None and a != c.value:
            if before.support and self.eff_time(c) < self.eff_time(before.support[0]):
                return mk("historical", f"Older event ({self.eff_time(c):%b %d %H:%M}); added to history, current fact unchanged.")
            return mk("disputed", f"Contradicts the current fact but is not strong enough to replace it ({after.status}).")
        if a == c.value and b is not None and a != b:
            return mk("replace", f"Replaces {b}: {after.explanation}")
        other_envs = self._other_env_values(c) if self.policy.use_scope else []
        if other_envs and a == c.value:
            envs = ", ".join(f"{e}={v}" for e, v in other_envs)
            return mk("coexist", f"New fact for {c.env}; differs from other environments ({envs}), both stay valid.")
        if b is None and a == c.value:
            from .resolve import display_component

            return mk("new", f"First {display_component(c.attribute)} record for {c.entity} ({c.env}).")
        if a == b == c.value:
            return mk("corroborate", "Agrees with the current fact; adds support.")
        return mk("unresolved", f"Conflicting evidence; current answer: {a or 'unknown'}.")

    def _other_env_values(self, c: Claim) -> list[tuple[str, str]]:
        out = []
        envs = {x.env for x in self._by_key.get((c.entity, c.attribute), ()) if x.env and x.env != c.env}
        for e in sorted(envs):
            ans = self.value_at(c.entity, c.attribute, e, at=self.evidence[c.evidence_id].arrival)
            if ans.value and ans.value != c.value:
                out.append((e, ans.value))
        return out

    def retract(self, evidence_id: str) -> list[str]:
        """Mark evidence as wrong (e.g. a deploy that was rolled back). Returns affected evidence ids."""
        self.evidence[evidence_id].retracted = True
        return [evidence_id] + self.dependents(evidence_id)

    def value_at(
        self,
        entity: str,
        attribute: str,
        env: str,
        at: datetime,
        known_at: datetime | None = None,
    ) -> Answer:
        """What was true for (entity, attribute, env) at time ``at``, using evidence that arrived by ``known_at``."""
        p = self.policy
        cands: list[Claim] = []
        for c in self.claims_for(entity, attribute):
            if c.modality != "completed":
                continue
            ev = self.evidence[c.evidence_id]
            # Only the original can vote on the value.
            if p.use_provenance and ev.forwarded_from:
                continue
            if known_at is not None and ev.arrival > known_at:
                continue
            if p.use_scope and c.env != env:
                continue
            if self.eff_time(c) > at:
                continue
            cands.append(c)

        ans = self._resolve(cands)

        if p.use_scope:
            aside = [
                c
                for c in self.claims_for(entity, attribute)
                if c.modality == "completed"
                and c.env != env
                and (known_at is None or self.evidence[c.evidence_id].arrival <= known_at)
                and self.eff_time(c) <= at
                and not self.is_verified(c)
            ]
            unclear = [c for c in aside if c.env is None]
            moved = [c for c in aside if c.env is not None and c.note]  # scope repaired via provenance
            if moved:
                origins = sorted({self.origin(c.evidence_id) for c in moved})
                envs = sorted({c.env for c in moved})
                one = len(moved) == 1
                ans.explanation += (
                    f" {_n(len(moved), 'message')} reporting {', '.join(sorted({c.value for c in moved}))} "
                    f"{'was' if one else 'were'} set aside: {'it traces' if one else 'they trace'} to "
                    f"{_n(len(origins), 'original source')} ({', '.join(origins)}) about {', '.join(envs)}, not {env}."
                )
            if unclear:
                ans.explanation += (
                    f" {_n(len(unclear), 'message')} without a stated environment {'was' if len(unclear) == 1 else 'were'} kept aside."
                )
        return ans

    def _resolve(self, cands: list[Claim]) -> Answer:
        p = self.policy
        if not cands:
            return Answer(None, "insufficient", "none", explanation="No evidence yet.")

        verified = [c for c in cands if self.is_verified(c)]
        latest_v = max(verified, key=self.eff_time) if verified else None
        cutoff = self.eff_time(latest_v) if latest_v else None
        latest_records = [c for c in verified if self.eff_time(c) == cutoff]
        if len({c.value for c in latest_records}) > 1:
            conflicts = []
            for v in sorted({c.value for c in latest_records}):
                matching = [c for c in latest_records if c.value == v]
                conflicts.append(
                    {
                        "value": v,
                        "messages": len(matching),
                        "independent_sources": len({self.source_key(c) for c in matching}),
                        "evidence": [c.evidence_id for c in matching],
                    }
                )
            return Answer(
                None,
                "disputed",
                "none",
                support=latest_records,
                conflicts=conflicts,
                explanation=f"Machine records disagree at {cutoff:%Y-%m-%d %H:%M}. The source records must be checked to establish the order of changes.",
            )

        newer = [c for c in cands if not self.is_verified(c) and (cutoff is None or self.eff_time(c) > cutoff)]
        groups: dict[str, list[Claim]] = defaultdict(list)
        for c in newer:
            groups[c.value].append(c)

        def n_sources(cs: list[Claim]) -> int:
            return len({self.source_key(c) for c in cs})

        def conflict_list(exclude: str | None) -> list[dict]:
            out = []
            for v, cs in groups.items():
                if v == exclude:
                    continue
                out.append(
                    {
                        "value": v,
                        "messages": len(cs),
                        "independent_sources": n_sources(cs),
                        "evidence": [c.evidence_id for c in cs],
                    }
                )
            return sorted(out, key=lambda d: -d["independent_sources"])

        if latest_v is not None:
            base = latest_v.value
            challengers = [(v, cs) for v, cs in groups.items() if v != base]
            strong = [(v, cs) for v, cs in challengers if n_sources(cs) >= p.min_independent_reports]
            if len(strong) == 1 and all(n_sources(cs) < n_sources(strong[0][1]) for v, cs in challengers if v != strong[0][0]):
                v, cs = strong[0]
                return Answer(
                    v,
                    "reported",
                    "medium",
                    support=sorted(cs, key=self.eff_time, reverse=True),
                    conflicts=[{"value": base, "messages": 1, "independent_sources": 1, "evidence": [latest_v.evidence_id]}],
                    explanation=(
                        f"{n_sources(cs)} independent sources reported {v} after the latest machine record "
                        f"({latest_v.evidence_id}: {base}); adopted as an unverified update."
                    ),
                )
            conflicts = conflict_list(exclude=base)
            if conflicts:
                total_msgs = sum(c["messages"] for c in conflicts)
                total_src = sum(c["independent_sources"] for c in conflicts)
                return Answer(
                    base,
                    "verified_disputed",
                    "medium",
                    support=[latest_v],
                    conflicts=conflicts,
                    explanation=(
                        f"Latest machine record {latest_v.evidence_id} reports {base} ({self.eff_time(latest_v):%H:%M}). "
                        f"{_n(total_msgs, 'later message')} {'disagrees' if total_msgs == 1 else 'disagree'}, from "
                        f"{_n(total_src, 'independent source')}; this is not enough to override a machine record."
                    ),
                )
            return Answer(
                base,
                "verified",
                "high",
                support=[latest_v],
                explanation=f"Latest machine record {latest_v.evidence_id} reports {base} ({self.eff_time(latest_v):%H:%M}).",
            )

        # No verified record: fall back to independent reports.
        ranked = sorted(groups.items(), key=lambda kv: -n_sources(kv[1]))
        best_v, best_cs = ranked[0]
        best_n = n_sources(best_cs)
        second_n = n_sources(ranked[1][1]) if len(ranked) > 1 else 0
        if best_n > second_n:
            conf = "medium" if best_n >= p.min_independent_reports else "low"
            return Answer(
                best_v,
                "reported",
                conf,
                support=best_cs,
                conflicts=conflict_list(exclude=best_v),
                explanation=f"No machine record. {_n(best_n, 'independent source')} {'reports' if best_n == 1 else 'report'} {best_v}.",
            )
        return Answer(
            None,
            "disputed",
            "none",
            conflicts=conflict_list(exclude=None),
            explanation="No machine record, and independent reports disagree equally.",
        )

    def history(self, entity: str, attribute: str, env: str) -> list[dict]:
        """Validity intervals built from verified records, ordered by event time."""
        recs = sorted(
            [c for c in self.claims_for(entity, attribute) if c.env == env and self.is_verified(c)],
            key=self.eff_time,
        )
        out = []
        for event_time, batch in groupby(recs, key=self.eff_time):
            records = list(batch)
            versions = sorted({c.value for c in records})
            value = versions[0] if len(versions) == 1 else "disputed (" + ", ".join(versions) + ")"
            if out:
                out[-1]["valid_to"] = event_time
            out.append({"value": value, "valid_from": event_time, "valid_to": None, "evidence": ", ".join(c.evidence_id for c in records)})
        return out

    def planned(self, entity: str, attribute: str) -> list[Claim]:
        return [c for c in self.claims_for(entity, attribute) if c.modality == "planned"]
