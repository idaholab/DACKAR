"""Plant profile: the plant's configuration (its part of the domain pack), as YAML.

``load_profile(plant_path)`` merges the plant's profile over ``profiles/default.yaml`` (dicts merge
key by key; any other value replaces). ``Profile.re(name)`` compiles a named pattern once.
"""
from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

DEFAULT = Path(__file__).resolve().parents[1] / "profiles" / "default.yaml"


def _merge(base: Dict[str, Any], over: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


class Profile(dict):
    """A merged profile. Plain dict access, plus compiled patterns and dotted lookups."""

    def __init__(self, data: Dict[str, Any]):
        super().__init__(data)
        self._compiled: Dict[str, re.Pattern] = {}

    def has_pattern(self, name: str) -> bool:
        return name in (self.get("patterns") or {})

    def re(self, name: str) -> re.Pattern:
        if name not in self._compiled:
            spec = (self.get("patterns") or {})[name]
            flags = re.VERBOSE if spec.get("verbose") else 0
            self._compiled[name] = re.compile(spec["pattern"], flags)
        return self._compiled[name]

    def get_path(self, dotted: str, default: Any = None) -> Any:
        cur: Any = self
        for part in dotted.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur


def load_profile(plant_path: Optional[str | Path] = None, default_path: Path = DEFAULT) -> Profile:
    with open(default_path) as fh:
        base = yaml.safe_load(fh) or {}
    over = {}
    if plant_path:
        with open(plant_path) as fh:
            over = yaml.safe_load(fh) or {}
    # a plant's pattern set replaces the default set as a whole: mixing two plants' word lists
    # pattern by pattern would give a filter neither was tuned for
    if "patterns" in over:
        base.pop("patterns", None)
    return Profile(_merge(base, over))
