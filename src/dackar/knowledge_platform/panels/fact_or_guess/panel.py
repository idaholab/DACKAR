"""Fact or guess: how stated causes are written (A6, with A12's per-site entry counts)."""
from dackar.knowledge_platform.panels.common import ner_by_site

NEEDS = ["A6", "A12"]
ORDER = 110
KEY = "ner"


def data(F, profile, sites, text):
    return ner_by_site(F, sites)
