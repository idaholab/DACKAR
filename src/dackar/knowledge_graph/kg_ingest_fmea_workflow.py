"""
kg_ingest_fmea_workflow.py
─────────────────────────────────────────────────────────────────────────────
Ingest parsed FMEA records (output of fmeaParser.parse_fmea_file) into Neo4j.

Graph objects created per FMEA record
──────────────────────────────────────
Nodes:
  fmea_case         one per unique (fmea_source_ref, sheet) combination
  failure_mode      one per record (keyed by failure_mode_id; merged if duplicate)
  risk_assessment   one per record when at least one of severity/occurrence/detection
                    is present
  consequence       one per effect text present on the record (local_effect,
                    system_effect, end_effect); FMEA effects are modeled as the
                    shared hazopSchema ``consequence`` node (ontology-assessment A2)

Edges:
  fmea_case    -[:IDENTIFIES_FAILURE_MODE]->  failure_mode
  failure_mode -[:HAS_RISK_ASSESSMENT]->      risk_assessment
  failure_mode -[:LEADS_TO_EFFECT]->          consequence
  element_usage -[:SUBJECT_TO]->              failure_mode   (see below)

Component-type resolution (SUBJECT_TO edges)
─────────────────────────────────────────────
FMEA data is class-level: a row for "centrifugal_pump / seal degradation"
applies to *every* centrifugal pump in the plant.  During ingestion the
``component_type`` value is resolved to individual element_usage node IDs by
querying the live KG (mbseSchema v3.1):

  MATCH (c:element_usage)-[:instance_of]->(def:element_definition)
  WHERE toLower(def.domain_category) = toLower($component_type)
  RETURN c.id AS component_id

A ``subject_to`` edge (element_usage to failure_mode, as declared in
fmeaSchema.toml) is created for each matched element_usage.  If no
usages are found for a type the failure_mode node is still written (with the
``component_type`` property set) and a warning is logged so the gap can be
addressed when MBSE entities are loaded.

CLI usage
─────────
``hazopSchema.toml`` must be among the schemas: it defines the ``consequence``
node that ``leads_to_effect`` points at.

  python -m dackar.knowledge_graph.kg_ingest_fmea_workflow \\
      --schema src/dackar/knowledge_graph/schemas/fmeaSchema.toml \\
      --schema src/dackar/knowledge_graph/schemas/mbseSchema.toml \\
      --schema src/dackar/knowledge_graph/schemas/hazopSchema.toml \\
      --neo4j-uri bolt://localhost:7687 \\
      --neo4j-user neo4j --neo4j-pass secret \\
      fmea_pump.xlsx fmea_valve.xlsx
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

# ---------------------------------------------------------------------------
# Resolve imports whether run as a module or directly as a script.
# Intended invocation: ``python -m dackar.knowledge_graph.kg_ingest_fmea_workflow``.
# The sibling-import fallback supports running this file directly from within
# the ``knowledge_graph/`` directory.
# ---------------------------------------------------------------------------
try:
    from dackar.knowledge_graph.kg_schema_builder_workflow import (
        GraphBatch,
        _prefix,
        apply_schema_constraints,
        build_bfo_category_map,
        build_primary_key_map,
        build_relation_bounds_map,
        ingest_graph_toml,
        load_and_merge_schemas,
    )
    from dackar.knowledge_graph.py2neo import Py2Neo
except ModuleNotFoundError:  # pragma: no cover - bare-script fallback
    from kg_schema_builder_workflow import (  # type: ignore
        GraphBatch,
        _prefix,
        apply_schema_constraints,
        build_bfo_category_map,
        build_primary_key_map,
        build_relation_bounds_map,
        ingest_graph_toml,
        load_and_merge_schemas,
    )
    from py2neo import Py2Neo  # type: ignore

try:
    from dackar.RCA.doc_parsers.fmeaParser import parse_fmea_files
except ModuleNotFoundError:  # pragma: no cover - bare-script fallback
    from doc_parsers.fmeaParser import parse_fmea_files  # type: ignore

LOGGER = logging.getLogger(__name__)
if not LOGGER.handlers:
    _ch = logging.StreamHandler()
    _ch.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s"))
    LOGGER.addHandler(_ch)
LOGGER.setLevel(logging.INFO)

JsonLike = Optional[Dict[str, Any]]


# ---------------------------------------------------------------------------
# Component-type → element_usage ID resolver
# ---------------------------------------------------------------------------

def _resolve_component_type(
    client: Py2Neo,
    component_type: str,
    database: Optional[str],
    cache: Dict[str, List[str]],
) -> List[str]:
    """Return all element_usage IDs whose linked element_definition matches *component_type*.

    Matches against ``element_definition.domain_category`` (mbseSchema v3.1).
    Results are cached per component_type string to avoid redundant queries.

    Args:
        client: Active Neo4j connection.
        component_type: Equipment class string (e.g. ``"centrifugal_pump"``).
        database: Neo4j target database; ``None`` uses the driver default.
        cache: Mutable dict used as an in-process cache across calls.

    Returns:
        List of element_usage ``id`` values (may be empty).
    """
    key = component_type.lower().strip()
    if key in cache:
        return cache[key]

    try:
        rows = [dict(r) for r in client.query(
            "MATCH (c:element_usage)-[:instance_of]->(def:element_definition) "
            "WHERE toLower(def.domain_category) = toLower($ct) "
            "RETURN c.id AS component_id",
            {"ct": key},
            db=database,
        )]
        ids = [r["component_id"] for r in rows if r.get("component_id")]
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("KG query for component_type '%s' failed: %s", component_type, exc)
        ids = []

    if not ids:
        LOGGER.warning(
            "No element_usage nodes found for component_type '%s'. "
            "subject_to edges will be omitted; ensure MBSE entities are loaded first.",
            component_type,
        )

    cache[key] = ids
    return ids


def _extract_fmea_ingestion_quality(
    fmea_records: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Extract the shared normalization quality report attached by fmeaParser.
    """
    default = {
        "total_fms_ingested": int(len(fmea_records)),
        "critical_field_missing_count": 0,
        "enrichment_field_missing_count": 0,
        "derived_field_count": 0,
        "nlp_inferred_field_count": 0,
        "orphaned_fm_count": 0,
        "profile_used": "auto",
        "format_autodetect_confidence": 0.0,
    }
    if not fmea_records:
        return default
    orphaned = 0
    for rec in fmea_records:
        component_type = str(rec.get("component_type") or "").strip()
        if not component_type:
            continue
        resolved = rec.get("_resolved_component_ids")
        if isinstance(resolved, list):
            if not resolved:
                orphaned += 1

    report = fmea_records[0].get("_fmea_ingestion_quality")
    if isinstance(report, dict):
        out = dict(default)
        out.update(report)
        out["total_fms_ingested"] = int(out.get("total_fms_ingested") or len(fmea_records))
        if orphaned > 0 or any(isinstance(r.get("_resolved_component_ids"), list) for r in fmea_records):
            out["orphaned_fm_count"] = orphaned
        return out
    return default


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------

def build_fmea_graph(
    schema_paths: Union[str, Path, Iterable[Union[str, Path]]],
    fmea_records: Sequence[Dict[str, Any]],
    client: Optional[Py2Neo] = None,
    database: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Build a Neo4j graph batch from parsed FMEA records.

    Creates ``fmea_case``, ``failure_mode``, ``risk_assessment``, and
    ``consequence`` nodes with their connecting edges.  When *client* is supplied,
    ``subject_to`` edges from ``element_usage`` nodes are also created after
    resolving ``component_type`` against the live KG (mbseSchema v3.1).

    Args:
        schema_paths: One or more paths to TOML schema files.
        fmea_records: Output of :func:`fmeaParser.parse_fmea_file`.
        client: Optional live :class:`Py2Neo` connection used to resolve
            component types to element_usage IDs.  When ``None``, subject_to
            edges are omitted.
        database: Neo4j target database; ``None`` uses the driver default.

    Returns:
        A two-tuple ``(nodes, edges)`` suitable for
        :func:`kg_schema_builder_workflow.ingest_graph_toml`.
    """
    schema = load_and_merge_schemas(schema_paths)
    g = GraphBatch(schema)

    # Cache component_type → [element_usage_id, …] to avoid per-row queries.
    component_type_cache: Dict[str, List[str]] = {}

    # Track which fmea_case and failure_mode nodes are already in the batch.
    seen_cases: Set[str] = set()
    seen_fms: Set[str] = set()

    for rec in fmea_records:
        source_ref = rec.get("fmea_source_ref") or "unknown_fmea"
        sheet = rec.get("_sheet") or ""
        component_type = rec.get("component_type") or ""
        raw_fm_id = rec.get("failure_mode_id") or ""
        fm_name = rec.get("failure_mode_name") or ""

        if not raw_fm_id or not fm_name:
            LOGGER.debug("Skipping record with missing failure_mode_id / name: %s", rec)
            continue

        # Namespace the failure-mode node id as ``FM:<id>`` to match the RCA
        # workflow builder (``kg_schema_builder_workflow._prefix(..., "FM")``),
        # so a failure mode referenced from an RCA case and its FMEA-catalog
        # definition resolve to the SAME node instead of two unmergeable ones
        # (MR#48 review).  The raw id is retained as the ``fm_id`` property.
        fm_id = _prefix(raw_fm_id, "FM") or ""

        # ── fmea_case node ────────────────────────────────────────────────
        case_key = f"{source_ref}::{sheet}" if sheet else source_ref
        case_id = f"FMEA_CASE:{case_key}"
        if case_id not in seen_cases:
            g.add_node(
                case_id,
                "fmea_case",
                {
                    "title": case_key,
                    "scope": component_type or None,
                    "status": "approved",
                    "fmea_source_ref": source_ref,
                    "sheet": sheet or None,
                },
            )
            seen_cases.add(case_id)

        # ── failure_mode node ─────────────────────────────────────────────
        is_new_fm = fm_id not in seen_fms
        derivation = rec.get("_derivation_method")
        derivation_text = json.dumps(derivation, sort_keys=True) if isinstance(derivation, dict) else None
        g.add_node(
            fm_id,
            "failure_mode",
            {
                "fm_id": raw_fm_id,
                "name": fm_name,
                "description": rec.get("local_effect") or fm_name,
                "failure_mechanism": rec.get("failure_mechanism") or None,
                "component_type": component_type or None,
                "expected_symptoms": "; ".join(rec.get("expected_symptoms") or []) or None,
                "expected_anomaly_pattern": rec.get("expected_anomaly_pattern") or None,
                "expected_latency_min_hours": rec.get("expected_latency_min_hours"),
                "expected_latency_max_hours": rec.get("expected_latency_max_hours"),
                "system_effect": rec.get("system_effect") or None,
                "safety_effect": rec.get("end_effect") or rec.get("safety_function_impact") or None,
                "detection_method": rec.get("detection_method") or None,
                "potential_causes": "; ".join(rec.get("potential_causes") or []) or None,
                "fmea_revision_date": rec.get("fmea_revision_date") or None,
                "derivation_method": derivation_text,
                "fmea_source_ref": source_ref,
            },
        )
        if is_new_fm:
            seen_fms.add(fm_id)

        # ── fmea_case → failure_mode ──────────────────────────────────────
        g.add_edge(case_id, fm_id, "identifies_failure_mode", allow_untyped=True)

        # ── risk_assessment node ──────────────────────────────────────────
        sev = rec.get("severity")
        occ = rec.get("occurrence")
        det = rec.get("detection")
        rpn = rec.get("rpn")
        if any(x is not None for x in (sev, occ, det, rpn)):
            ra_id = f"RA:{fm_id}"
            g.add_node(
                ra_id,
                "risk_assessment",
                {
                    "severity": sev,
                    "occurrence": occ,
                    "detection": det,
                    "RPN": rpn,
                    "notes": rec.get("notes") or None,
                },
            )
            g.add_edge(fm_id, ra_id, "has_risk_assessment", allow_untyped=True)

        # ── effect → consequence node (A2: effect unified into consequence)
        local_effect = rec.get("local_effect")
        if local_effect:
            effect_id = f"EFF:{fm_id}"
            g.add_node(
                effect_id,
                "consequence",
                {
                    "level": "local",
                    "description": local_effect,
                },
            )
            g.add_edge(fm_id, effect_id, "leads_to_effect", allow_untyped=True)
        system_effect = rec.get("system_effect")
        if system_effect:
            effect_id = f"EFFSYS:{fm_id}"
            g.add_node(
                effect_id,
                "consequence",
                {
                    "level": "next_higher",
                    "description": system_effect,
                },
            )
            g.add_edge(fm_id, effect_id, "leads_to_effect", allow_untyped=True)
        end_effect = rec.get("end_effect") or rec.get("safety_function_impact")
        if end_effect:
            effect_id = f"EFFEND:{fm_id}"
            g.add_node(
                effect_id,
                "consequence",
                {
                    "level": "end_effect",
                    "description": end_effect,
                },
            )
            g.add_edge(fm_id, effect_id, "leads_to_effect", allow_untyped=True)

        # ── element_usage subject_to failure_mode ─────────────────────────
        if client is not None and component_type:
            mbse_ids = _resolve_component_type(
                client, component_type, database, component_type_cache
            )
            rec["_resolved_component_ids"] = list(mbse_ids)
            for mbse_id in mbse_ids:
                # element_usage nodes may already be in the KG; add stub here
                # so GraphBatch can track the edge endpoint.  MERGE semantics
                # in ingest_graph_toml will not overwrite existing properties.
                if mbse_id not in g.nodes:
                    g.add_node(mbse_id, "element_usage", {"id": mbse_id})
                try:
                    # fmeaSchema declares subject_to (element_usage to
                    # failure_mode); the former undeclared "applies_to" was
                    # rejected here for every record, so no link was written.
                    g.add_edge(mbse_id, fm_id, "subject_to", allow_untyped=False)
                except ValueError as exc:
                    # Schema endpoint mismatch — log and continue.
                    LOGGER.warning("subject_to edge skipped for %s → %s: %s", mbse_id, fm_id, exc)

    # Provenance summary node for governance/readiness checks.
    ingestion_quality = _extract_fmea_ingestion_quality(fmea_records)
    g.add_node(
        "kg_provenance_latest",
        "kg_provenance",
        {
            "id": "kg_provenance_latest",
            "fmea_ingestion_quality_total_fms_ingested": int(ingestion_quality.get("total_fms_ingested", 0) or 0),
            "fmea_ingestion_quality_critical_field_missing_count": int(ingestion_quality.get("critical_field_missing_count", 0) or 0),
            "fmea_ingestion_quality_enrichment_field_missing_count": int(ingestion_quality.get("enrichment_field_missing_count", 0) or 0),
            "fmea_ingestion_quality_derived_field_count": int(ingestion_quality.get("derived_field_count", 0) or 0),
            "fmea_ingestion_quality_nlp_inferred_field_count": int(ingestion_quality.get("nlp_inferred_field_count", 0) or 0),
            "fmea_ingestion_quality_orphaned_fm_count": int(ingestion_quality.get("orphaned_fm_count", 0) or 0),
            "fmea_ingestion_quality_profile_used": str(ingestion_quality.get("profile_used") or "auto"),
            "fmea_ingestion_quality_format_autodetect_confidence": float(ingestion_quality.get("format_autodetect_confidence", 0.0) or 0.0),
        },
    )

    return g.as_lists()


# ---------------------------------------------------------------------------
# Top-level ingestion function
# ---------------------------------------------------------------------------

def ingest_fmea_to_neo4j(
    client: Py2Neo,
    schema_paths: Union[str, Path, Iterable[Union[str, Path]]],
    fmea_records: Sequence[Dict[str, Any]],
    *,
    database: Optional[str] = None,
    create_constraints: bool = True,
) -> Tuple[int, int]:
    """Build and ingest a FMEA graph into Neo4j.

    Args:
        client: Active :class:`Py2Neo` connection.
        schema_paths: One or more TOML schema file paths.
        fmea_records: Parsed FMEA records from :func:`fmeaParser.parse_fmea_file`.
        database: Target Neo4j database; ``None`` uses the driver default.
        create_constraints: Apply DDL constraints/indexes before ingestion.

    Returns:
        ``(node_count, edge_count)`` written to the database.
    """
    if create_constraints:
        apply_schema_constraints(client, schema_paths, database=database)

    nodes, edges = build_fmea_graph(
        schema_paths,
        fmea_records,
        client=client,
        database=database,
    )
    LOGGER.info("Built FMEA graph: %d nodes, %d edges", len(nodes), len(edges))
    merged_schema = load_and_merge_schemas(schema_paths)
    # Same maps as the workflow-artifact ingestion path, so FMEA nodes get their
    # bfo_category as a second label and bounded edge values are range-checked.
    ingest_graph_toml(
        client,
        nodes,
        edges,
        database=database,
        primary_keys=build_primary_key_map(merged_schema),
        bfo_categories=build_bfo_category_map(merged_schema),
        relation_bounds=build_relation_bounds_map(merged_schema),
    )
    return len(nodes), len(edges)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Parse FMEA spreadsheet(s) and ingest into Neo4j",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "fmea_files",
        nargs="+",
        metavar="FMEA_FILE",
        help="Path(s) to .csv, .xlsx, or .xls FMEA spreadsheet(s)",
    )
    parser.add_argument(
        "--schema",
        action="append",
        required=True,
        dest="schemas",
        metavar="SCHEMA_TOML",
        help="Path to TOML schema file (repeat for multiple schemas)",
    )
    parser.add_argument("--neo4j-uri", required=True, help="Neo4j bolt URI")
    parser.add_argument("--neo4j-user", required=True, help="Neo4j username")
    parser.add_argument("--neo4j-pass", required=True, help="Neo4j password")
    parser.add_argument("--database", default=None, help="Neo4j database name")
    parser.add_argument(
        "--no-constraints",
        action="store_true",
        help="Skip DDL constraint/index creation",
    )
    parser.add_argument(
        "--sheet",
        action="append",
        dest="sheet_filter",
        metavar="SHEET_NAME",
        help="Only parse the named Excel sheet(s) (repeat for multiple; default: all)",
    )
    parser.add_argument(
        "--ingestion-report-out",
        default="fmea_ingestion_report.json",
        metavar="OUT_JSON",
        help="Output path for fmea_ingestion_report.json payload (default: ./fmea_ingestion_report.json).",
    )
    parser.add_argument(
        "--no-ingestion-report-out",
        action="store_true",
        help="Disable writing the fmea_ingestion_report.json artifact.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = _parse_args()
    client = Py2Neo(args.neo4j_uri, args.neo4j_user, args.neo4j_pass)
    try:
        records = parse_fmea_files(
            [Path(p) for p in args.fmea_files],
            sheet_filter=args.sheet_filter or None,
        )
        LOGGER.info("Parsed %d total FMEA records from %d file(s).", len(records), len(args.fmea_files))
        if not records:
            LOGGER.warning("No FMEA records parsed — nothing to ingest.")
            sys.exit(0)

        nodes, edges = ingest_fmea_to_neo4j(
            client,
            schema_paths=args.schemas,
            fmea_records=records,
            database=args.database,
            create_constraints=not args.no_constraints,
        )
        LOGGER.info("Ingestion complete: %d nodes, %d edges", nodes, edges)
        ingestion_quality = _extract_fmea_ingestion_quality(records)
        if (not args.no_ingestion_report_out) and args.ingestion_report_out:
            out_path = Path(args.ingestion_report_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(ingestion_quality, indent=2), encoding="utf-8")
            LOGGER.info("Wrote FMEA ingestion quality report: %s", out_path)
    finally:
        client.close()


if __name__ == "__main__":
    main()
