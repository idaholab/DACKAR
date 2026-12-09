"""The causes operators write down, read by a local language model (A11)."""
NEEDS = ["A11"]
ORDER = 120
SUBOF = "fact_or_guess"
KEY = "causal"


def data(F, profile, sites, text):
    a11 = F["A11"]
    return {"sites": {s: dict(a11["by_site"][s]) for s in sites if s in a11["by_site"]},
            "scope": a11["scope"], "read": a11["read"]}
