"""Problems that keep coming back (A9, named by A10, with A11's stated causes when they ran).

The issue lists (``common.issue_lists``) are shared with the monitored-conditions panel."""
from dackar.knowledge_platform.panels.common import issue_lists

NEEDS = ["A9", "A10"]
ORDER = 70
KEY = "hookB"


def data(F, profile, sites, text):
    return issue_lists(F["A9"], F.get("A10"), F.get("A11"), F.get("A3"), profile, sites, text)
