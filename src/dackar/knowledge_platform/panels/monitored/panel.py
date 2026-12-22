"""Conditions under long-term watch: the monitored-condition half of the issue lists."""
from dackar.knowledge_platform.panels.common import issue_lists

NEEDS = ["A9", "A10"]
ORDER = 80
KEY = "hookB"


def data(F, profile, sites, text):
    """
    The issue lists, shared with the recurring-problems panel.

    The recurring-problems panel builds the same data under the same key; the page builder fills
    that key once, from the first of the two in ``ORDER`` that gives data.

    Args:
        F: dict, the findings, keyed by method code (A9 required; A10, A11 and A3 used when present)
        profile: Profile, the plant profile (the reviewer's names and exclusions, the page limits)
        sites: list, the site codes on the page
        text: TextSource, the sample texts by hash

    Returns:
        data: dict, the issue lists (see ``common.issue_lists``)
    """
    return issue_lists(F["A9"], F.get("A10"), F.get("A11"), F.get("A3"), profile, sites, text)
