"""Ingest gate (phase 2 of the plant-dashboard workflow): parse, map, check, normalize, mint ids.

Reads a plant's files through its manifest (``contract.py`` checks the manifest first) and produces
**canonical records**: one per source row, with contract fields, attributes, a minted
``canonical_id``, a text hash, and a pointer back to the source file and row. It also writes an
**ingest report** (counts only, no text), the workflow's first review point.

What the gate does, per ``contract.yaml``:
- maps columns to contract fields (or takes a constant / per-file value);
- normalizes known quirks (padded codes, "1."/"0." flags, coded values) and counts each fix;
- parses dates and reports the share that fail;
- mints ``canonical_id = {source_type}:{type}:{source_id}``, or, with no record number, a hash of the
  row (every mapped column, by the type's identity rule) with row order as the tiebreak;
- keeps empty-text records for counts and marks them, so text analyses skip them;
- assigns identity only: equipment and entities inside a record are found later, by analysis.

Output in the run folder (git-ignored, holds plant text):
    <run>/ingest/<source_type>__<type>.parquet   canonical records
    <run>/ingest/ingest_report.json              counts only

The records feed phase 3 (``persist`` into Neo4j and Chroma).

Run:  python -m dackar.knowledge_platform.pipeline.ingest <manifest.yaml> <run_dir>
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

import pandas as pd

from .contract import (_as_list, _expand, _source_files, check_manifest, load_contract, load_manifest,
                       report as check_report)

TEXT_HASH_LEN = 16
ID_HASH_LEN = 16


# --------------------------------------------------------------------------------------- reading
def read_table(path: str, columns: Optional[List[str]] = None, sheets: Optional[str] = None) -> pd.DataFrame:
    """One table from a file. ``sheets='all'`` reads every sheet of a workbook into one table, with
    the sheet name in a ``sheet`` column (a workbook can hold one sheet per year)."""
    p = path.lower()
    if sheets == "all" and p.endswith((".xlsx", ".xls")):
        book = pd.read_excel(path, sheet_name=None, dtype=str)
        frames = [df.assign(sheet=str(name)) for name, df in book.items()]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if p.endswith(".parquet"):
        return pd.read_parquet(path, columns=columns)
    if p.endswith(".csv"):
        return pd.read_csv(path, usecols=columns, dtype=str, keep_default_na=False, na_values=[""])
    if p.endswith((".xlsx", ".xls")):
        return pd.read_excel(path, usecols=columns, dtype=str)
    raise ValueError(f"unsupported format: {os.path.basename(path)}")


def _hash(values: pd.DataFrame, n: int) -> pd.Series:
    """Stable per-row hash over the given columns (values joined with a unit separator)."""
    joined = values.astype("string").fillna("␀").agg("␟".join, axis=1)
    return joined.map(lambda s: hashlib.sha1(s.encode("utf-8")).hexdigest()[:n])


# --------------------------------------------------------------------------------- normalization
def normalize(df: pd.DataFrame, rules: Dict[str, Any], stats: Dict[str, int]) -> pd.DataFrame:
    """Apply the manifest's normalize rules in place of copies; count each fix (never values)."""
    df = df.copy()
    for c in _as_list(rules.get("strip")):
        s = df[c].astype("string")
        stripped = s.str.strip()
        stats[f"stripped {c}"] = stats.get(f"stripped {c}", 0) + int((s.notna() & (s != stripped)).sum())
        df[c] = stripped
    flags = rules.get("flags") or {}
    fmap = {str(k): v for k, v in (flags.get("values") or {}).items()}
    for c in _as_list(flags.get("columns")):
        s = df[c].astype("string").str.strip()
        known = s.isin(list(fmap))
        stats[f"flag {c}: mapped"] = stats.get(f"flag {c}: mapped", 0) + int(known.sum())
        stats[f"flag {c}: unknown value"] = stats.get(f"flag {c}: unknown value", 0) + int((s.notna() & ~known).sum())
        df[c] = s.map(fmap).astype("boolean")
    # a flag set when a column's value is in a list (for example: the system codes of one system)
    for flag, spec in (rules.get("member_flags") or {}).items():
        vals = df[spec["column"]].astype("string").str.strip()
        df[flag] = vals.isin([str(v) for v in spec["values"]]).astype("boolean")
        stats[f"member flag {flag}"] = stats.get(f"member flag {flag}", 0) + int(df[flag].sum())
    for c, vmap in (rules.get("values") or {}).items():
        s = df[c].astype("string").str.strip()
        vmap = {str(k): str(v) for k, v in vmap.items()}
        stats[f"recoded {c}"] = stats.get(f"recoded {c}", 0) + int(s.isin(list(vmap)).sum())
        df[c] = s.map(lambda x: vmap.get(x, x) if x is not pd.NA else x)
    return df


def _parse_dates(s: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    return pd.to_datetime(s, errors="coerce")


def _first_nonempty(df: pd.DataFrame, cols: List[str]) -> pd.Series:
    out = pd.Series(pd.NA, index=df.index, dtype="object")
    for c in cols:
        out = out.where(out.notna(), df[c].where(df[c].astype("string").str.strip() != ""))
    return out


def _join_text(df: pd.DataFrame, cols: List[str]) -> pd.Series:
    """Several narrative columns joined in order, each labelled with its column name."""
    if len(cols) == 1:
        return df[cols[0]].astype("string")
    parts = []
    for c in cols:
        v = df[c].astype("string").str.strip()
        parts.append(v.where(v.isna() | (v == ""), "[" + c + "] " + v))
    return pd.concat(parts, axis=1).apply(lambda r: "\n".join(x for x in r if isinstance(x, str) and x), axis=1)


# ------------------------------------------------------------------------------------- one source
def ingest_source(src: Dict[str, Any], manifest: Dict[str, Any], contract: Dict[str, Any],
                  env: Optional[Dict[str, str]] = None) -> tuple[pd.DataFrame, Dict[str, Any]]:
    """Canonical records and a counts-only report for one manifest source."""
    env = dict(os.environ) if env is None else env
    t = src["type"]
    spec = contract["types"][t]
    cols = src.get("columns") or {}
    files = _source_files(src, manifest, env)
    per_file = {os.path.basename(f["file"]): {k: v for k, v in f.items() if k != "file"}
                for f in src.get("files", [])}
    ignored = set(_as_list(src.get("ignored")))
    attrs = _as_list(src.get("attributes"))
    rep: Dict[str, Any] = {"type": t, "source_type": src["source_type"], "files": [], "fixes": {}}

    frames = []
    for path in files:
        raw = read_table(path, sheets=src.get("sheets"))
        raw = raw[[c for c in raw.columns if c not in ignored]]
        name = os.path.basename(path)
        # rows empty in every column (a spreadsheet export can carry thousands at its end) are not
        # records: they are dropped and counted, never minted
        empty = raw.astype("string").apply(lambda c: c.str.strip()).replace("", pd.NA).isna().all(axis=1)
        rep["files"].append({"file": name, "rows": int(len(raw)), "empty_rows_dropped": int(empty.sum())})
        raw = raw[~empty]
        raw = normalize(raw, src.get("normalize") or {}, rep["fixes"])

        out = pd.DataFrame(index=raw.index)
        for fld, col in cols.items():
            cl = _as_list(col)
            if fld == "text":
                out["text"] = _join_text(raw, cl)
            elif len(cl) > 1:                                   # several columns: first non-empty
                out[fld] = _first_nonempty(raw, cl)
            else:
                out[fld] = raw[cl[0]]
        for fld, val in (src.get("constants") or {}).items():
            out[fld] = val
        for fld, val in per_file.get(name, {}).items():
            out[fld] = val
        for a in attrs:
            out[f"attr.{a}"] = raw[a]
        out["source_file"] = name
        out["source_row"] = raw.index.astype("int64")             # the row in the raw file, kept after drops
        # the identity hash covers every non-ignored source column (contract: hash_fields [all])
        out["_row_hash"] = _hash(raw, 40)
        frames.append(out)
    df = pd.concat(frames, ignore_index=True)
    n = len(df)
    rep["rows"] = int(n)
    rep["empty_rows_dropped"] = int(sum(f["empty_rows_dropped"] for f in rep["files"]))

    # dates
    for fld, f in spec.get("fields", {}).items():
        if f.get("kind") in ("date", "datetime") and fld in df:
            parsed = _parse_dates(df[fld])
            rep.setdefault("dates", {})[fld] = {
                "missing": int(df[fld].isna().sum()), "unparsed": int((df[fld].notna() & parsed.isna()).sum()),
                "min": None if parsed.isna().all() else f"{parsed.min():%Y-%m-%d}",
                "max": None if parsed.isna().all() else f"{parsed.max():%Y-%m-%d}"}
            df[fld] = parsed.dt.normalize() if f["kind"] == "date" else parsed

    # text
    if spec.get("text"):
        txt = df["text"].astype("string").str.strip()
        df["text"] = txt
        df["has_text"] = txt.notna() & (txt != "")
        df["text_hash"] = txt.fillna("").map(lambda s: hashlib.sha1(s.encode("utf-8")).hexdigest()[:TEXT_HASH_LEN])
        rep["text"] = {"empty": int((~df["has_text"]).sum()),
                       "distinct": int(df.loc[df["has_text"], "text"].nunique())}
        if "site" in df:
            rep["text"]["distinct_by_site"] = {str(k): int(v) for k, v in
                                               df[df["has_text"]].groupby("site")["text"].nunique().items()}

    # identity
    ident = src.get("identity") or spec.get("identity") or {}
    if "source_id" in df:
        sid = df["source_id"].astype("string").str.strip()
        dup = sid.duplicated(keep=False) & sid.notna()
        rep["identity"] = {"rule": "source_id", "missing": int(sid.isna().sum()), "duplicated_rows": int(dup.sum())}
        df["source_id"] = sid
        key = sid
        if dup.any() or sid.isna().any():
            # the gate never writes on a guess: duplicated or missing record numbers are reported
            # and the row hash disambiguates, so no record overwrites another. Rows identical in
            # every column (a history export can repeat a row) also share a hash, so row order is
            # the final tiebreak, as for records without a number.
            key = sid.fillna("") + "#" + df["_row_hash"].str[:8]
            occ = key.groupby(key).cumcount()
            key = key.where(occ == 0, key + "-" + (occ + 1).astype(str))
            key = key.where(dup | sid.isna(), sid)
            rep["identity"]["identical_rows_tiebroken"] = int(((occ > 0) & (dup | sid.isna())).sum())
    else:
        rule = ident.get("rule", "content_hash")
        if rule == "fields":
            basis = df[[f for f in _as_list(ident.get("hash_fields"))]]
            h = _hash(basis, ID_HASH_LEN)
        else:
            h = df["_row_hash"].str[:ID_HASH_LEN]
        occ = h.groupby(h).cumcount()                                   # row-order tiebreak
        key = h.where(occ == 0, h + "-" + (occ + 1).astype(str))
        vc = h.value_counts()
        rep["identity"] = {"rule": rule, "rows_identical_to_an_earlier_row": int((occ > 0).sum()),
                           "groups_with_identical_rows": int((vc > 1).sum())}
    df["canonical_id"] = src["source_type"] + ":" + t + ":" + key.astype(str)
    assert df["canonical_id"].is_unique, "canonical ids must be unique"
    rep["canonical_ids"] = int(df["canonical_id"].nunique())

    if "site" in df:
        rep["rows_by_site"] = {str(k): int(v) for k, v in df["site"].value_counts().items()}
    df = df.drop(columns=["_row_hash"])
    lead = ["canonical_id", "source_id"] if "source_id" in df else ["canonical_id"]
    df = df[lead + [c for c in df.columns if c not in lead]]
    return df, rep


def check_expected(rep: Dict[str, Any], expected: Dict[str, Any]) -> List[str]:
    """Compare a source report against the manifest's ``expected`` block; return mismatches."""
    bad = []
    if "rows" in expected and rep["rows"] != expected["rows"]:
        bad.append(f"rows {rep['rows']} != expected {expected['rows']}")
    if "distinct_text" in expected and rep.get("text", {}).get("distinct") != expected["distinct_text"]:
        bad.append(f"distinct text {rep.get('text', {}).get('distinct')} != expected {expected['distinct_text']}")
    if "distinct_text_by_site_total" in expected:
        tot = sum((rep.get("text", {}).get("distinct_by_site") or {}).values())
        if tot != expected["distinct_text_by_site_total"]:
            bad.append(f"distinct text summed by site {tot} != expected {expected['distinct_text_by_site_total']}")
    if "date_range" in expected:
        d = (rep.get("dates") or {}).get("date") or {}
        if [d.get("min"), d.get("max")] != list(expected["date_range"]):
            bad.append(f"date range {d.get('min')}..{d.get('max')} != expected {expected['date_range']}")
    return bad


# ------------------------------------------------------------------------------------ whole manifest
def ingest(manifest_path: str, run_dir: str, env: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    env = dict(os.environ) if env is None else env
    contract = load_contract()
    manifest = load_manifest(manifest_path)
    checks = check_manifest(manifest, contract, env)
    if not all(c.ok for c in checks):
        raise ValueError("manifest check failed:\n" + check_report(checks))
    out_dir = os.path.join(run_dir, "ingest")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(run_dir, ".gitignore"), "w") as fh:       # the run folder holds plant text
        fh.write("*\n")
    full = {"plant": manifest.get("plant"), "contract_version": contract["contract_version"],
            "generated": datetime.now().isoformat(timespec="seconds"), "sources": []}
    used = set()
    for src, chk in zip(manifest["sources"], checks):
        if chk.unchecked:
            full["sources"].append({"type": src["type"], "file": chk.label, "skipped": "files not available"})
            continue
        t0 = time.time()
        df, rep = ingest_source(src, manifest, contract, env)
        rep["expected_mismatches"] = check_expected(rep, src.get("expected") or {})
        name = f"{src['source_type']}__{src['type']}"
        if name in used:                                  # two sources of one type (CWS equipment)
            name += f"_{len(full['sources'])}"
        used.add(name)
        df.to_parquet(os.path.join(out_dir, name + ".parquet"), index=False)
        rep["output"] = name + ".parquet"
        rep["seconds"] = round(time.time() - t0, 1)
        full["sources"].append(rep)
    with open(os.path.join(out_dir, "ingest_report.json"), "w") as fh:
        json.dump(full, fh, indent=2)
    return full


def summary(full: Dict[str, Any]) -> str:
    lines = [f"ingest: {full['plant']} (contract {full['contract_version']})"]
    for r in full["sources"]:
        if "skipped" in r:
            lines.append(f"  SKIPPED {r['type']:18} {r['file']}: {r['skipped']}")
            continue
        state = "OK  " if not r["expected_mismatches"] else "DIFF"
        drop = f", {r['empty_rows_dropped']:,} empty rows dropped" if r.get("empty_rows_dropped") else ""
        lines.append(f"  {state} {r['type']:18} {r['rows']:>9,} rows -> {r['canonical_ids']:,} ids{drop}  ({r['seconds']}s)  {r['output']}")
        if "text" in r:
            lines.append(f"       text: {r['text']['distinct']:,} distinct, {r['text']['empty']:,} empty"
                         + (f"; distinct by site {r['text'].get('distinct_by_site')}" if r['text'].get('distinct_by_site') else ""))
        for k, v in (r.get("dates") or {}).items():
            lines.append(f"       {k}: {v['min']}..{v['max']}, missing {v['missing']:,}, unparsed {v['unparsed']:,}")
        lines.append(f"       identity: {r['identity']}")
        fixes = {k: v for k, v in r["fixes"].items() if v}
        if fixes:
            lines.append(f"       fixes: {fixes}")
        for m in r["expected_mismatches"]:
            lines.append(f"       MISMATCH: {m}")
    return "\n".join(lines)


def main(argv: List[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    full = ingest(argv[0], argv[1])
    print(summary(full))
    return 0 if all(not r.get("expected_mismatches") for r in full["sources"]) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
