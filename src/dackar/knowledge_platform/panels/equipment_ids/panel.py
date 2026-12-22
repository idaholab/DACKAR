"""Specific equipment IDs that keep coming back (A5 in tag-shape mode)."""
from dackar.knowledge_platform.panels.common import samples

NEEDS = ["A5:tag_shape"]
ORDER = 100
SUBOF = "entities"
KEY = "tags"


def data(F, profile, sites, text):
    """
    Per site, how many entries carry an equipment ID, and the IDs that recur most.

    Args:
        F: dict, the findings, keyed by method code
        profile: Profile, the plant profile (not used here)
        sites: list, the site codes on the page
        text: TextSource, the sample texts by hash

    Returns:
        data: dict, site code to ``entries_with_tag``, ``entries``, ``list_entries``,
            ``tags_recurring`` and ``top`` (A5's top IDs, each with its sample texts fetched)
    """
    a5 = F["A5"]
    return {s: {"entries_with_tag": a5["units_with_id_by_site"].get(s, 0),
                "entries": a5["units_by_site"].get(s, 0), "list_entries": a5["list_units_by_site"].get(s, 0),
                "tags_recurring": a5["recurring_ids_by_site"].get(s, 0),
                "top": [{**r, "samples": samples(r["samples"], text, 200)} for r in a5["top"].get(s, [])]}
            for s in sites}
