"""Fact or guess: how stated causes are written (A6, with A12's per-site entry counts)."""
from dackar.knowledge_platform.panels.common import ner_by_site

NEEDS = ["A6", "A12"]
ORDER = 110
KEY = "ner"


def data(F, profile, sites, text):
    """
    Per site, the hedging and cause counts (A6) with the equipment and failure terms (A12).

    The entities panel builds the same data under the same key; the page builder fills that key
    once, from the first of the two in ``ORDER`` that gives data.

    Args:
        F: dict, the findings, keyed by method code
        profile: Profile, the plant profile (not used here)
        sites: list, the site codes on the page
        text: TextSource, the sample texts by hash (not used here)

    Returns:
        data: dict, site code to that site's merged counts (see ``common.ner_by_site``)
    """
    return ner_by_site(F, sites)
