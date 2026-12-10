"""The causes operators write down, read by a local language model (A11)."""
NEEDS = ["A11"]
ORDER = 120
SUBOF = "fact_or_guess"
KEY = "causal"


def data(F, profile, sites, text):
    """
    The stated causes per site, with what A11 read.

    Args:
        F: dict, the findings, keyed by method code
        profile: Profile, the plant profile (not used here)
        sites: list, the site codes on the page
        text: TextSource, the sample texts by hash (not used here)

    Returns:
        data: dict, ``sites`` (A11's per-site counts, for the sites A11 has), ``scope`` and ``read``
            (the number of cause-stating entries read)
    """
    a11 = F["A11"]
    return {"sites": {s: dict(a11["by_site"][s]) for s in sites if s in a11["by_site"]},
            "scope": a11["scope"], "read": a11["read"]}
