"""Sensor anomalies the records back up (A13)."""
NEEDS = ["A13"]
ORDER = 50
KEY = "corroboration"


def data(F, profile, sites, text):
    """
    A13's findings as they are.

    Args:
        F: dict, the findings, keyed by method code
        profile: Profile, the plant profile (not used here)
        sites: list, the site codes on the page (not used here)
        text: TextSource, the sample texts by hash (not used here)

    Returns:
        data: dict or None, A13's findings, or None when they are empty (the panel is skipped)
    """
    return F["A13"] or None
