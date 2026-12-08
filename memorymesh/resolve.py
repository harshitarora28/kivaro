"""Normalize service, environment and component names."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

VOCAB_PATH = Path(__file__).with_name("vocabulary.json")
GENERIC_WORDS = {"service", "services", "server", "servers", "system", "systems", "everything", "all"}


def _grams(s: str) -> Counter:
    s = f"  {re.sub(r'[^a-z0-9]+', ' ', s.lower()).strip()}  "
    return Counter(s[i : i + 3] for i in range(len(s) - 2))


def _cos(a: Counter, b: Counter) -> float:
    dot = sum(a[k] * b[k] for k in a if k in b)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


class Vocabulary:
    """Services, environments and components, with alias indexes."""

    def __init__(self, data: dict):
        self.default_component: str = data.get("default_component", "python")
        self.components: dict[str, list[str]] = {k: list(v) for k, v in data.get("components", {}).items()}
        self.environments: dict[str, list[str]] = {k: list(v) for k, v in data.get("environments", {}).items()}
        self.services: dict[str, list[str]] = {}
        self._env_alias = {a.lower(): canon for canon, aliases in self.environments.items() for a in [canon, *aliases]}
        self._comp_alias = {a.lower(): canon for canon, aliases in self.components.items() for a in [canon, *aliases]}
        for canon, aliases in data.get("services", {}).items():
            self.register_service(canon, aliases)

    @classmethod
    def load(cls, path: Path = VOCAB_PATH) -> Vocabulary:
        return cls(json.loads(path.read_text(encoding="utf-8")))

    def register_service(self, name: str, aliases: list[str] | tuple[str, ...] = ()) -> str:
        canon = re.sub(r"\s+", "-", name.strip().lower())
        known = self.services.setdefault(canon, [canon])
        for a in aliases:
            if a.lower() not in known:
                known.append(a.lower())
        self._index = [(c, _grams(a)) for c, al in self.services.items() for a in al]
        self._tokens = sorted({(c, tok) for c, al in self.services.items() for a in al for tok in re.split(r"[\s_-]+", a) if len(tok) >= 5})
        return canon

    def resolve_service(self, name: str, threshold: float = 0.45) -> tuple[str, float]:
        g = _grams(name)
        best, score = None, 0.0
        for canon, ag in self._index:
            s = _cos(g, ag)
            if s > score:
                best, score = canon, s
        if best and score >= threshold:
            return best, round(score, 2)
        return re.sub(r"\s+", "-", name.strip().lower()), round(score, 2)

    def find_services(self, text: str) -> list[str]:
        found: list[str] = []
        for w in re.findall(r"[A-Za-z][A-Za-z0-9_-]+", text):
            wl = w.lower()
            if wl in GENERIC_WORDS or wl in self._comp_alias or wl in self._env_alias:
                continue
            canon, _ = self.resolve_service(w, threshold=0.6)
            if canon not in self.services and len(w) >= 5 and self._tokens:
                best = max(self._tokens, key=lambda ct: SequenceMatcher(None, wl, ct[1]).ratio())
                if SequenceMatcher(None, wl, best[1]).ratio() >= 0.8:
                    canon = best[0]
            if canon in self.services and canon not in found:
                found.append(canon)
        return found

    def normalize_env(self, env: str | None) -> str | None:
        if not env:
            return None
        return self._env_alias.get(env.strip().lower())

    def env_pattern(self) -> re.Pattern:
        words = sorted(self._env_alias, key=len, reverse=True)
        return re.compile(r"\b(" + "|".join(map(re.escape, words)) + r")\b", re.I)

    def normalize_component(self, name: str | None) -> str | None:
        if not name:
            return None
        return self._comp_alias.get(name.strip().lower())

    def component_aliases(self) -> list[tuple[str, str]]:
        """(alias, canonical) pairs, longest alias first."""
        return sorted(self._comp_alias.items(), key=lambda kv: -len(kv[0]))


VOCAB = Vocabulary.load()


def resolve_service(name: str, threshold: float = 0.45) -> tuple[str, float]:
    return VOCAB.resolve_service(name, threshold)


def find_services_in_text(text: str) -> list[str]:
    return VOCAB.find_services(text)


def find_service_in_text(text: str) -> str | None:
    found = VOCAB.find_services(text)
    return found[0] if found else None


def register_service(name: str) -> str:
    return VOCAB.register_service(name)


def normalize_env(env: str | None) -> str | None:
    return VOCAB.normalize_env(env)


def normalize_component(name: str | None) -> str | None:
    return VOCAB.normalize_component(name)


FLAG_PREFIX = "flag:"


def normalize_flag(name: str) -> str:
    """Canonical flag name: lowercase, words joined by underscores (\"New-Checkout\" -> \"new_checkout\")."""
    return "_".join(w for w in re.split(r"[^a-z0-9]+", name.strip().lower()) if w)


def is_flag(attribute: str) -> bool:
    return attribute.startswith(FLAG_PREFIX)


def attribute_for(component: str) -> str:
    """Attribute key for a component version (\"python\" -> \"python_version\") or a flag (\"flag:x\" -> \"flag:x\")."""
    return component if is_flag(component) else f"{component}_version"


def component_of(attribute: str) -> str:
    return attribute if is_flag(attribute) else attribute.removesuffix("_version")


def value_noun(attribute: str) -> str:
    return "state" if is_flag(attribute) else "version"


DISPLAY = {
    "python": "Python",
    "node": "Node.js",
    "postgres": "PostgreSQL",
    "java": "Java",
    "go": "Go",
    "mysql": "MySQL",
    "k8s": "Kubernetes",
}


def display_component(attribute: str) -> str:
    if is_flag(attribute):
        return f"{attribute[len(FLAG_PREFIX) :]} flag"
    c = component_of(attribute)
    return DISPLAY.get(c, c.capitalize())


def display_fact(attribute: str) -> str:
    if is_flag(attribute):
        return f"{attribute[len(FLAG_PREFIX) :].replace('_', ' ').capitalize()} feature"
    return f"{display_component(attribute)} version"


def display_environment(environment: str) -> str:
    return {
        "prod": "Customers (production)",
        "staging": "Testing (staging)",
        "dev": "Development",
        "qa": "Quality checks",
        "canary": "Limited rollout",
        "local": "This computer",
    }.get(environment, environment)
