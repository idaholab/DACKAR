"""Where the system model and the records meet (A14)."""
NEEDS = ["A14"]
ORDER = 60
KEY = "network"


def data(F, profile, sites, text):
    return F["A14"] or None
