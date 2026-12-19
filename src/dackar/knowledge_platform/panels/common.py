"""Helpers shared by more than one panel."""
from __future__ import annotations

from typing import Any, Dict, List


def samples(xs: List[Dict[str, Any]], text, maxlen: int) -> List[Dict[str, str]]:
    """
    Sample entries with their text fetched by hash.

    Args:
        xs: list, sample entries, each with ``date`` and ``text_hash``
        text: TextSource, the page builder's sample texts by hash (masked)
        maxlen: int, the longest text to show; longer texts are cut

    Returns:
        samples: list, one ``{"date", "text"}`` per entry, in the same order
    """
    return [{"date": x["date"], "text": text(x["text_hash"], maxlen)} for x in xs]


def ner_by_site(F: Dict[str, Any], sites: List[str]) -> Dict[str, Any]:
    """
    Per site: A12's equipment and failure terms with A6's hedging and cause counts.

    Args:
        F: dict, the findings, keyed by method code (A12 and A6 both required)
        sites: list, the site codes on the page

    Returns:
        by_site: dict, site code to A12's and A6's per-site entries merged into one dict, with
            ``offenders`` and ``pairs`` cut to the first 12; sites A12 does not have are left out
    """
    a12, a6 = F["A12"], F["A6"]
    out = {s: {**a12["by_site"][s], **a6["by_site"][s]} for s in sites if s in a12["by_site"]}
    for s in out:
        out[s]["offenders"] = out[s]["offenders"][:12]
        out[s]["pairs"] = out[s]["pairs"][:12]
    return out


def issue_lists(a9, a10, a11, a3, profile, sites, text) -> Dict[str, Any]:
    """
    Top issues per site and kind, named from A10, with the reviewer's two decisions applied.

    Both decisions are made by a person at the A10 review point (the run stops there, writes the
    names under review, and resumes once the person approves them), never by the model:

    - **merge:** issues the reviewer gave the same name (``issue_names``) are pooled into one row;
    - **exclude:** issues listed under ``issue_excluded: {<issue id>: <reason>}`` are left out, and
      counted on the method panel by reason.

    Issues A9 marks as generic are left out. Issues that span fewer months than the page's minimum
    for their kind (``dashboard.recurring_min_months``, ``dashboard.monitored_min_months``) are
    hidden and only counted. A name is the reviewed one when there is one, else A10's draft. The
    rows are ranked by score, and each site keeps the top ``dashboard.recurring_per_site`` (15)
    recurring problems and ``dashboard.monitored_per_site`` (6) monitored conditions; either
    setting is one number or one per site.

    Args:
        a9: dict, A9's findings (``issue_list``, ``threshold``, ``min_gap_days``)
        a10: dict or None, A10's findings (``names``), or None when A10 did not run
        a11: dict or None, A11's findings (``by_issue``, the stated causes per issue), or None
        a3: dict or None, A3's findings (``kept_by_site``, the problem entries per site), or None
        profile: Profile, the plant profile (``dashboard``, ``issue_names``, ``issue_excluded``)
        sites: list, the site codes on the page
        text: TextSource, the sample texts by hash

    Returns:
        lists: dict, ``top`` (``"<site>|<kind>"`` to its ranked rows; each row has the issue ids
            joined by ``+``, its label and ``name_basis``, counts, dates, ``quarters``, the top 3
            causes and sample texts), ``stats`` (per site: ``entries``, ``recurring``,
            ``monitored``), ``excluded`` (the issues left out, with the reason), ``hidden_short``,
            ``min_months``, ``threshold`` and ``min_gap``
    """
    dash = profile.get("dashboard") or {}
    names = {n["issue"]: n for n in (a10 or {}).get("names", [])}
    causes = (a11 or {}).get("by_issue", {})
    reviewed = profile.get("issue_names") or {}
    excluded_cfg = profile.get("issue_excluded") or {}
    def per_site(key, default, site):
        """
        A ``dashboard`` setting for one site: one number for every site, or one per site.

        Args:
            key: str, the setting under ``dashboard``
            default: int, the value when the setting, or the site's entry in it, is missing
            site: str, the site code

        Returns:
            value: int, the setting for that site
        """
        v = dash.get(key, default)
        return int(v.get(site, default) if isinstance(v, dict) else v)    # one number, or one per site

    min_months = {"recurring problem": int(dash.get("recurring_min_months", 0)),
                  "monitored condition": int(dash.get("monitored_min_months", 0))}
    pool, excluded, hidden = {}, [], 0
    for i in sorted((x for x in a9["issue_list"] if not x["generic"]), key=lambda x: -x["score"]):
        if i["id"] in excluded_cfg:
            excluded.append({"site": i["site"], "reason": excluded_cfg[i["id"]], "texts": i["texts"]})
            continue
        if i["months"] < min_months.get(i["kind"], 0):
            hidden += 1                     # real, but under the page's minimum span; still in the graph
            continue
        if i["id"] in reviewed:
            label, basis = reviewed[i["id"]], "human_confirmed"
        else:
            nm = names.get(i["id"]) or {}
            label, basis = nm.get("name") or "", nm.get("basis") or ""
        # merge only on a reviewed name: a person decided these are the same problem
        key = (i["site"], i["kind"], label) if basis == "human_confirmed" else (i["site"], i["kind"], i["id"])
        pool.setdefault(key, []).append((i, label, basis))
    rows_by = {}
    for (site, kind, _), parts in pool.items():
        i0, label, basis = parts[0]
        quarters: Dict[str, int] = {}
        for i, _, _ in parts:
            for q, v in i["quarters"].items():
                quarters[q] = quarters.get(q, 0) + v
        cz = sorted([c for i, _, _ in parts for c in causes.get(i["issue"], [])], key=lambda c: -c["n"])[:3]
        rows_by.setdefault((site, kind), []).append({
            "issue": "+".join(i["id"] for i, _, _ in parts), "site": site, "kind": kind,
            "label": label or "Recurring entries", "name_basis": basis if label else "none",
            "auto_label": False, "merged_from": len(parts),
            "texts": sum(i["texts"] for i, _, _ in parts), "months": max(i["months"] for i, _, _ in parts),
            "first": i0["first"], "last": i0["last"], "wo": sum(i["wo"] for i, _, _ in parts),
            "score": max(i["score"] for i, _, _ in parts), "quarters": quarters, "causes": cz,
            "samples": samples(i0["samples"], text, 220)})
    top = {}
    for s in sites:
        for kind, key, default in (("recurring problem", "recurring_per_site", 15),
                                   ("monitored condition", "monitored_per_site", 6)):
            top[f"{s}|{kind}"] = sorted(rows_by.get((s, kind), []), key=lambda r: -r["score"])[:per_site(key, default, s)]
    stats = {s: {"entries": (a3 or {}).get("kept_by_site", {}).get(s, 0),
                 "recurring": sum(1 for i in a9["issue_list"] if i["site"] == s and i["kind"] == "recurring problem"),
                 "monitored": sum(1 for i in a9["issue_list"] if i["site"] == s and i["kind"] == "monitored condition")}
             for s in sites}
    return {"top": top, "stats": stats, "excluded": excluded, "hidden_short": hidden, "min_months": min_months,
            "threshold": a9["threshold"], "min_gap": a9["min_gap_days"]}
