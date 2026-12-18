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
    """
    Merge one configuration over another.

    Dicts merge key by key, recursively; any other value in ``over`` replaces the one in ``base``.
    Neither input is changed.

    Args:
        base: dict, the configuration to start from
        over: dict, the configuration that takes precedence; None counts as empty

    Returns:
        merged: dict, a deep copy with the merged values
    """
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


class Profile(dict):
    """
    A merged profile: plain dict access, plus compiled patterns and dotted lookups.

    Args:
        data: dict, the merged profile content
    """

    def __init__(self, data: Dict[str, Any]):
        super().__init__(data)
        self._compiled: Dict[str, re.Pattern] = {}

    def has_pattern(self, name: str) -> bool:
        """
        Whether the profile defines a named pattern.

        Args:
            name: str, the pattern name under ``patterns``

        Returns:
            found: bool, True when the pattern is defined
        """
        return name in (self.get("patterns") or {})

    def re(self, name: str) -> re.Pattern:
        """
        A named pattern, compiled once and cached.

        The pattern is compiled with ``re.VERBOSE`` when its entry sets ``verbose``.

        Args:
            name: str, the pattern name under ``patterns``

        Returns:
            pattern: re.Pattern, the compiled pattern
        """
        if name not in self._compiled:
            spec = (self.get("patterns") or {})[name]
            flags = re.VERBOSE if spec.get("verbose") else 0
            self._compiled[name] = re.compile(spec["pattern"], flags)
        return self._compiled[name]

    def get_path(self, dotted: str, default: Any = None) -> Any:
        """
        A value by its dotted path, for example ``embeddings.model``.

        Args:
            dotted: str, the keys joined with dots
            default: any, optional, the value when the path does not exist

        Returns:
            value: any, the value at the path, or the default
        """
        cur: Any = self
        for part in dotted.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur


def load_profile(plant_path: Optional[str | Path] = None, default_path: Path = DEFAULT) -> Profile:
    """
    Load a plant's profile merged over the default profile.

    A plant's ``patterns`` set replaces the default set as a whole rather than merging pattern by
    pattern.

    Args:
        plant_path: str or Path, optional, the plant's profile YAML; the default profile alone when
            not given
        default_path: Path, optional, the default profile YAML (``profiles/default.yaml``)

    Returns:
        profile: Profile, the merged profile
    """
    with open(default_path, encoding="utf-8") as fh:
        base = yaml.safe_load(fh) or {}
    over = {}
    if plant_path:
        with open(plant_path, encoding="utf-8") as fh:
            over = yaml.safe_load(fh) or {}
    # a plant's pattern set replaces the default set as a whole: mixing two plants' word lists
    # pattern by pattern would give a filter neither was tuned for
    if "patterns" in over:
        base.pop("patterns", None)
    return Profile(_merge(base, over))
