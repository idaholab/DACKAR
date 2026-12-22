"""Which equipment the problem entries name, and with what failure (A12, counts from A6)."""
from dackar.knowledge_platform.panels.common import ner_by_site

NEEDS = ["A12", "A6"]
ORDER = 90
KEY = "ner"


def data(F, profile, sites, text):
    """
    Per site, the equipment and failure terms (A12) with the hedging and cause counts (A6).

    Args:
        F: dict, the findings, keyed by method code
        profile: Profile, the plant profile (not used here)
        sites: list, the site codes on the page
        text: TextSource, the sample texts by hash (not used here)

    Returns:
        data: dict, site code to that site's merged counts (see ``common.ner_by_site``)
    """
    return ner_by_site(F, sites)
