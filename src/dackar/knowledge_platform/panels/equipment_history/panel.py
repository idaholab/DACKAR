"""Listed components the records keep naming (A5 in list-match mode)."""
from dackar.knowledge_platform.panels.common import samples

NEEDS = ["A5:list_match"]
ORDER = 40
KEY = "equipment_history"


def data(F, profile, sites, text):
    a5 = F["A5"]
    return {
        "records_linked": a5["records_linked"], "tags_linked": a5["tags_linked"],
        "documents_linked": a5.get("documents_linked", {}), "scope": a5.get("scope", "problem"),
        "recurring": {s: a5["recurring_ids_by_site"].get(s, 0) for s in sites},
        "top": {s: [{**r, "samples": samples(r["samples"], text, 200)} for r in a5["top"].get(s, [])] for s in sites},
        "documents_by_tag": a5.get("documents_by_tag") or _documents_by_tag(F),
        "note": ((profile.get("dashboard") or {}).get("notes") or {}).get("equipment_history", "")}


def _documents_by_tag(F):
    """Work orders and condition reports per listed tag, from A14's per-equipment counts."""
    out = {}
    for h in (F.get("A14") or {}).get("hubs", []):
        out[h["tag"]] = {"work_order": h["records_own"]["work_order"], "condition_report": h["records_own"]["condition_report"]}
    return out
