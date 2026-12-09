"""One work-order thread followed over time (A7)."""
from dackar.knowledge_platform.panels.common import samples

NEEDS = ["A7"]
ORDER = 30
KEY = "hookA"


def data(F, profile, sites, text):
    a7 = F["A7"]
    if not a7.get("worked_example"):
        return None
    w = dict(a7["worked_example"])
    w["samples"] = samples(w["samples"], text, 200)
    w["title"] = (profile.get("worked_example") or {}).get("title", "")
    w.update(n_threads_event=a7["with_event"], n_event_first=a7["event_first"], n_precursor=a7["precursor_candidates"])
    return w
