"""Problems that keep coming back (A9, named by A10, with A11's stated causes when they ran).

The issue lists (``common.issue_lists``) are shared with the monitored-conditions panel."""
from dackar.knowledge_platform.panels.common import issue_lists

NEEDS = ["A9", "A10"]
ORDER = 70
KEY = "hookB"


def data(F, profile, sites, text):
    """
    The issue lists, shared with the monitored-conditions panel.

    Args:
        F: dict, the findings, keyed by method code (A9 required; A10, A11 and A3 used when present)
        profile: Profile, the plant profile (the reviewer's names and exclusions, the page limits)
        sites: list, the site codes on the page
        text: TextSource, the sample texts by hash

    Returns:
        data: dict, the issue lists (see ``common.issue_lists``)
    """
    return issue_lists(F["A9"], F.get("A10"), F.get("A11"), F.get("A3"), profile, sites, text)
