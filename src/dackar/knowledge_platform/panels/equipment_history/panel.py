"""Listed components the records keep naming (A5 in list-match mode)."""
from dackar.knowledge_platform.panels.common import samples

NEEDS = ["A5:list_match"]
ORDER = 40
KEY = "equipment_history"


def data(F, profile, sites, text):
    """
    The listed components the records name, with their history per site.

    Args:
        F: dict, the findings, keyed by method code (A5; A14 used for the documents per tag when
            A5 has none)
        profile: Profile, the plant profile (``dashboard.notes.equipment_history`` is the panel note)
        sites: list, the site codes on the page
        text: TextSource, the sample texts by hash

    Returns:
        data: dict, ``records_linked``, ``tags_linked``, ``documents_linked``, ``scope``,
            ``recurring`` (recurring components per site), ``top`` (per site, A5's top components
            with their sample texts fetched), ``documents_by_tag`` and ``note``
    """
    a5 = F["A5"]
    return {
        "records_linked": a5["records_linked"], "tags_linked": a5["tags_linked"],
        "documents_linked": a5.get("documents_linked", {}), "scope": a5.get("scope", "problem"),
        "recurring": {s: a5["recurring_ids_by_site"].get(s, 0) for s in sites},
        "top": {s: [{**r, "samples": samples(r["samples"], text, 200)} for r in a5["top"].get(s, [])] for s in sites},
        "documents_by_tag": a5.get("documents_by_tag") or _documents_by_tag(F),
        "note": ((profile.get("dashboard") or {}).get("notes") or {}).get("equipment_history", "")}


def _documents_by_tag(F):
    """
    Work orders and condition reports per listed tag, from A14's per-equipment counts.

    Args:
        F: dict, the findings, keyed by method code

    Returns:
        documents: dict, tag to ``work_order`` and ``condition_report`` counts; empty when A14
            did not run
    """
    out = {}
    for h in (F.get("A14") or {}).get("hubs", []):
        out[h["tag"]] = {"work_order": h["records_own"]["work_order"], "condition_report": h["records_own"]["condition_report"]}
    return out
