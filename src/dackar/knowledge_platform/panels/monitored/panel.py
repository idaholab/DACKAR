"""Conditions under long-term watch: the monitored-condition half of the issue lists."""
from dackar.knowledge_platform.panels.common import issue_lists

NEEDS = ["A9", "A10"]
ORDER = 80
KEY = "hookB"


def data(F, profile, sites, text):
    return issue_lists(F["A9"], F.get("A10"), F.get("A11"), F.get("A3"), profile, sites, text)
