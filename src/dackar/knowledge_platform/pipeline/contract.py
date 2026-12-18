"""Plant data contract and manifest checking (phase 1 of the plant-dashboard workflow).

The contract (``contract.yaml``, plant-neutral, ships with DACKAR) declares the record types the
workflow accepts. A plant's manifest maps its real files and columns onto those types.
``check_manifest`` confirms that a manifest fully describes its files, reading **headers only**, so it
is safe on proprietary data:

- every source names a known, non-planned type;
- every required field of that type is mapped;
- every mapped column (fields, attributes, normalization, identity) exists in the file;
- every column in the file is described (a field, an attribute, or listed as ignored).

Run:  python -m dackar.knowledge_platform.pipeline.contract <manifest.yaml>
"""
from __future__ import annotations

import fnmatch
import glob
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

CONTRACT_PATH = Path(__file__).with_name("contract.yaml")
_ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def load_contract(path: Path = CONTRACT_PATH) -> Dict[str, Any]:
    """
    Read the data contract.

    Args:
        path: Path, optional, the contract YAML file; the ``contract.yaml`` shipped next to this module
            by default

    Returns:
        contract: dict, the parsed YAML (``contract_version``, ``formats``, ``types``, ``gate``, ...)
    """
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_manifest(path: str | Path) -> Dict[str, Any]:
    """
    Read a plant's manifest.

    Args:
        path: str or Path, the manifest YAML file

    Returns:
        manifest: dict, the parsed YAML (``contract_version``, the root paths, ``sources``, ...)
    """
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _expand(value: Optional[str], env: Dict[str, str]) -> Optional[str]:
    """
    Replace each ``${VAR}`` in a value with its value from the environment.

    An unset variable is left in place, so the caller can see it and report it later.

    Args:
        value: str or None, the text to expand
        env: dict, the environment variables to look up

    Returns:
        expanded: str or None, the value with known variables replaced; None when the value is None
    """
    if value is None:
        return None
    return _ENV_RE.sub(lambda m: env.get(m.group(1), m.group(0)), str(value))


def sheet_names(path: str) -> List[str]:
    """
    Sheet names of an Excel workbook, without reading its rows.

    Args:
        path: str, the workbook file

    Returns:
        names: list of str, the sheet names in workbook order
    """
    from openpyxl import load_workbook
    wb = load_workbook(path, read_only=True)
    try:
        return list(wb.sheetnames)
    finally:
        wb.close()


def read_header(path: str, sheet: Optional[str] = None) -> List[str]:
    """
    Column names of a CSV, Excel or Parquet file, without reading its rows.

    Args:
        path: str, the file; its extension (``.csv``, ``.xlsx``, ``.xls`` or ``.parquet``) picks the reader
        sheet: str, optional, the Excel sheet to read; the first sheet when not given

    Returns:
        columns: list of str, the column names in file order

    Raises:
        ValueError: if the file extension is not one of the supported formats
    """
    p = str(path).lower()
    if p.endswith(".parquet"):
        import pyarrow.parquet as pq
        return list(pq.ParquetFile(path).schema_arrow.names)
    import pandas as pd
    if p.endswith(".csv"):
        return list(pd.read_csv(path, nrows=0).columns)
    if p.endswith((".xlsx", ".xls")):
        return list(pd.read_excel(path, nrows=0, sheet_name=sheet or 0).columns)
    raise ValueError(f"unsupported format: {os.path.basename(path)}")


def _as_list(v) -> List[str]:
    """
    A manifest value as a list of strings.

    Args:
        v: any, None, a single value, or a list or tuple of values

    Returns:
        values: list of str, empty for None, one item for a single value, else each item as a string
    """
    if v is None:
        return []
    return [str(x) for x in v] if isinstance(v, (list, tuple)) else [str(v)]


@dataclass
class SourceCheck:
    """
    Result of checking one manifest source.

    The source passes (``ok``) when it has no errors; warnings do not fail it.

    Args:
        label: str, the source's file, glob or list of files, for the report
        type: str, the contract type the source declares
        files: list of str, optional, the file paths the source resolves to
        errors: list of str, optional, the problems that fail the check
        warnings: list of str, optional, notes that do not fail the check
        unchecked: bool, optional, True when the files are not reachable here (for example a root
            path from an unset environment variable), so the headers were not read
    """
    label: str
    type: str
    files: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    unchecked: bool = False          # files not reachable here (for example user-supplied paths)

    @property
    def ok(self) -> bool:
        """
        Whether the source passed the check.

        Returns:
            ok: bool, True when there are no errors
        """
        return not self.errors


def _mapped_columns(src: Dict[str, Any]) -> List[str]:
    """
    Every file column a source refers to.

    Collects the columns named by the field mappings, the attributes and the normalization rules
    (strip, flags, recoded values and the columns that member flags read). The ``sheet`` column and
    the member flag names are left out, since ingest adds them and they are not in the file.

    Args:
        src: dict, one source of the manifest

    Returns:
        columns: list of str, the column names, without duplicates, in first-seen order
    """
    cols: List[str] = []
    for v in (src.get("columns") or {}).values():
        cols.extend(_as_list(v))
    cols.extend(_as_list(src.get("attributes")))
    norm = src.get("normalize") or {}
    cols.extend(_as_list(norm.get("strip")))
    cols.extend(_as_list((norm.get("flags") or {}).get("columns")))
    cols.extend(_as_list(list((norm.get("values") or {}).keys())))
    made = {"sheet"} | set((norm.get("member_flags") or {}).keys())     # added by ingest, not file columns
    cols.extend(_as_list([f["column"] for f in (norm.get("member_flags") or {}).values()]))
    cols = [c for c in cols if c not in made]
    return list(dict.fromkeys(cols))


def _source_files(src: Dict[str, Any], manifest: Dict[str, Any], env: Dict[str, str]) -> List[str]:
    """
    The file paths a source refers to.

    The source's ``root`` picks the manifest root (``model`` for ``model_root``, ``anomaly`` for
    ``anomaly_root``, else ``data_root``), with environment variables expanded. The files then come
    from ``glob`` (matched on disk, sorted), ``files`` (a list of ``{file, ...}``) or ``file``.

    Args:
        src: dict, one source of the manifest
        manifest: dict, the whole manifest, for its root paths
        env: dict, the environment variables used to expand the root

    Returns:
        paths: list of str, the file paths; an unset variable stays as ``${VAR}`` in the path
    """
    root_key = {"model": "model_root", "anomaly": "anomaly_root"}.get(src.get("root"), "data_root")
    root = _expand(manifest.get(root_key), env) or ""
    if "glob" in src:
        return sorted(glob.glob(os.path.join(root, src["glob"])))
    if "files" in src:
        return [os.path.join(root, f["file"]) for f in src["files"]]
    return [os.path.join(root, src["file"])]


def check_source(src: Dict[str, Any], manifest: Dict[str, Any], contract: Dict[str, Any],
                 env: Optional[Dict[str, str]] = None) -> SourceCheck:
    """
    Check one manifest source against the contract, reading file headers only.

    First the mapping: the type must be known and built, every required field must be mapped (by a
    column, a constant or a per-file value), a type without ``source_id`` needs an identity rule, and
    every mapped name must be a field of the type. Then the files: they must exist, every mapped
    column must be in each header (each sheet when ``sheets: all``), every identity hash field must be
    a mapped field or a column, and every header column must be described. Files that are not
    reachable here mark the source unchecked instead of failing it.

    Args:
        src: dict, one source of the manifest
        manifest: dict, the whole manifest, for its root paths
        contract: dict, the data contract
        env: dict, optional, the environment variables for the root paths; ``os.environ`` by default

    Returns:
        result: SourceCheck, the files found, errors and warnings for this source
    """
    env = dict(os.environ) if env is None else env
    label = src.get("file") or src.get("glob") or ", ".join(f["file"] for f in src.get("files", []))
    t = src.get("type", "")
    res = SourceCheck(label=label, type=t)
    spec = contract["types"].get(t)
    if spec is None:
        res.errors.append(f"unknown type '{t}'")
        return res
    if spec.get("planned"):
        res.errors.append(f"type '{t}' is in the contract but not built yet")
        return res

    # 1. required fields mapped (identity rules may stand in for source_id). A field may also be a
    # constant for the whole source (``constants``) or come per file (``files: [{file, <field>}]``).
    per_file = {k for f in src.get("files", []) for k in f if k != "file"}
    mapped = set((src.get("columns") or {}).keys()) | set((src.get("constants") or {}).keys()) | per_file
    has_identity = bool(src.get("identity") or spec.get("identity"))
    for name, f in spec.get("fields", {}).items():
        if f.get("required") and name not in mapped:
            res.errors.append(f"required field '{name}' is not mapped")
        if name == "source_id" and name not in mapped and not has_identity:
            res.errors.append("no source_id and no identity rule")
    for name in mapped - set(spec.get("fields", {})):  # columns, constants and per-file values alike
        res.errors.append(f"'{name}' is not a field of type '{t}' (put it under attributes)")

    # 2. files and headers
    res.files = _source_files(src, manifest, env)
    if src.get("status") == "to_confirm":
        res.warnings.append("marked to_confirm in the manifest")
    if any(_ENV_RE.search(f) for f in res.files):
        res.unchecked = True
        res.warnings.append("root path not set (environment variable missing); headers not checked")
        return res
    if not res.files:
        res.errors.append("no file matches")
        return res
    missing = [f for f in res.files if not os.path.exists(f)]
    if missing:
        res.unchecked = True
        res.warnings.append(f"{len(missing)} of {len(res.files)} file(s) not found here; headers not checked")
        return res

    want = _mapped_columns(src)
    ignored = set(_as_list(src.get("ignored")))
    targets = []
    for path in res.files:
        if src.get("sheets") == "all" and path.lower().endswith((".xlsx", ".xls")):
            try:
                targets += [(path, sh) for sh in sheet_names(path)]
            except Exception as exc:  # noqa: BLE001
                res.errors.append(f"{os.path.basename(path)}: cannot list sheets ({type(exc).__name__})")
        else:
            targets.append((path, None))
    for path, sheet in targets:
        try:
            header = read_header(path, sheet)
        except Exception as exc:  # noqa: BLE001 — report the type only, never content
            res.errors.append(f"{os.path.basename(path)}: cannot read header ({type(exc).__name__})")
            continue
        hs = set(header)
        name = os.path.basename(path) + (f" [{sheet}]" if sheet else "")
        for c in want:
            if c not in hs:
                res.errors.append(f"{name}: column '{c}' not found")
        hash_fields = _as_list((src.get("identity") or spec.get("identity") or {}).get("hash_fields"))
        for c in hash_fields:
            if c != "all" and c not in mapped and c not in hs:
                res.errors.append(f"{name}: identity field '{c}' is neither a mapped field nor a column")
        undescribed = [c for c in header if c not in set(want) | ignored | {"sheet"}]
        want = [c for c in want if c not in set((src.get("normalize") or {}).get("member_flags") or {})]
        if undescribed:
            res.errors.append(f"{name}: {len(undescribed)} column(s) not described: {', '.join(undescribed)}")
    return res


def check_manifest(manifest: Dict[str, Any], contract: Optional[Dict[str, Any]] = None,
                   env: Optional[Dict[str, str]] = None) -> List[SourceCheck]:
    """
    Check every source of a manifest against the contract.

    Args:
        manifest: dict, the plant's manifest
        contract: dict, optional, the data contract; the shipped ``contract.yaml`` by default
        env: dict, optional, the environment variables for the root paths; ``os.environ`` by default

    Returns:
        results: list of SourceCheck, one per source, in manifest order

    Raises:
        ValueError: if the manifest's ``contract_version`` differs from the contract's
    """
    contract = contract or load_contract()
    if manifest.get("contract_version") != contract.get("contract_version"):
        raise ValueError(f"manifest is for contract {manifest.get('contract_version')}, "
                         f"this is {contract.get('contract_version')}")
    return [check_source(s, manifest, contract, env) for s in manifest.get("sources", [])]


def report(results: List[SourceCheck]) -> str:
    """
    A plain-text report of the source checks.

    Args:
        results: list of SourceCheck, the output of ``check_manifest``

    Returns:
        text: str, one line per source (OK, FAIL or UNCHECKED) with its errors and notes below it,
            then a closing line with the counts
    """
    lines = []
    for r in results:
        state = "UNCHECKED" if r.unchecked and r.ok else ("OK" if r.ok else "FAIL")
        n = f"{len(r.files)} file(s)" if r.files else ""
        lines.append(f"[{state:9}] {r.type:18} {r.label}  {n}")
        lines += [f"             error: {e}" for e in r.errors]
        lines += [f"             note:  {w}" for w in r.warnings]
    ok = sum(r.ok and not r.unchecked for r in results)
    lines.append(f"{ok} of {len(results)} sources checked OK; "
                 f"{sum(r.unchecked for r in results)} unchecked; {sum(not r.ok for r in results)} failed")
    return "\n".join(lines)


def main(argv: List[str]) -> int:
    """
    Command-line entry point: check a manifest and print the report.

    Args:
        argv: list of str, the arguments; exactly one, the manifest path

    Returns:
        code: int, 0 when every source passed, 1 when any failed, 2 (after printing the usage) when
            the arguments are wrong
    """
    if len(argv) != 1:
        print(__doc__)
        return 2
    results = check_manifest(load_manifest(argv[0]))
    print(report(results))
    return 0 if all(r.ok for r in results) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
