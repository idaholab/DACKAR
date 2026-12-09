"""Which equipment the problem entries name, and with what failure (A12, counts from A6)."""
from dackar.knowledge_platform.panels.common import ner_by_site

NEEDS = ["A12", "A6"]
ORDER = 90
KEY = "ner"


def data(F, profile, sites, text):
    return ner_by_site(F, sites)
