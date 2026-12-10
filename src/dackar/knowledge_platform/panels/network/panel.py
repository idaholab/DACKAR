"""Where the system model and the records meet (A14)."""
NEEDS = ["A14"]
ORDER = 60
KEY = "network"


def data(F, profile, sites, text):
    """
    A14's findings as they are.

    Args:
        F: dict, the findings, keyed by method code
        profile: Profile, the plant profile (not used here)
        sites: list, the site codes on the page (not used here)
        text: TextSource, the sample texts by hash (not used here)

    Returns:
        data: dict or None, A14's findings, or None when they are empty (the panel is skipped)
    """
    return F["A14"] or None
