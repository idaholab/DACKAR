"""Sensor anomalies the records back up (A13)."""
NEEDS = ["A13"]
ORDER = 50
KEY = "corroboration"


def data(F, profile, sites, text):
    return F["A13"] or None
