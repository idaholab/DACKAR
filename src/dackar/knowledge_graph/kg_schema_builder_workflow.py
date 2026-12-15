from __future__ import annotations

import json
import logging
import re
import tomllib
from copy import deepcopy
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from jsonschema import validate as _js_validate

from dackar.knowledge_graph.py2neo import Py2Neo, _safe_token
from dackar.knowledge_graph.schema_types import ALLOWED_SCHEMA_TYPES

LOGGER = logging.getLogger(__name__)

# Location of the meta-schema that governs every per-domain TOML schema. Kept
# beside this module (the same file KG.importGraphSchema validates against) so
# production ingestion and the interactive KG class share one contract.
_BASE_SCHEMA_PATH = Path(__file__).resolve().parent / "schemas" / "baseSchema.json"

# Manifest that enumerates the curated schema set (SCHEMA_FOLLOWUPS #4 / A8).
# Single source of truth for which schemas form the ontology, their versions,
# and owners, so the list is not hand-duplicated across KGconstruction and tests.
_MANIFEST_PATH = Path(__file__).resolve().parent / "schemas" / "MANIFEST.toml"


def load_curated_manifest() -> Dict[str, Any]:
    """Load the curated-set manifest (``schemas/MANIFEST.toml``).

    Returns:
        The parsed manifest dict: ``ontology_version``, ``description``, and a
        ``module`` list of ``{name, version, owner}`` entries.
    """
    with open(_MANIFEST_PATH, "rb") as f:
        return tomllib.load(f)


def curated_module_names() -> List[str]:
    """Return the curated schema module names, in manifest order.

    The single source of truth for the curated set, replacing the lists that
    were hand-maintained in ``KGconstruction`` and the tests.
    """
    return [m["name"] for m in load_curated_manifest().get("module", [])]


# ---------------------------------------------------------------------------
# Schema loading and helpers
# ---------------------------------------------------------------------------

def load_toml_schema(path: Union[str, Path]) -> Dict[str, Any]:
    """Load a TOML schema file and return its contents as a dict.

    Args:
        path: Filesystem path to the ``.toml`` schema file.

    Returns:
        Parsed TOML document as a nested dictionary.
    """
    with open(path, "rb") as handle:
        return tomllib.load(handle)


def _load_base_schema() -> Dict[str, Any]:
    """Load and return the knowledge-graph meta-schema (``baseSchema.json``)."""
    with open(_BASE_SCHEMA_PATH, "r", encoding="utf-8") as handle:
        return json.load(handle)


def validate_schema_document(schema: Dict[str, Any], source: str = "<schema>") -> None:
    """Validate a single parsed TOML schema the way ``KG.importGraphSchema`` does.

    Runs the per-file checks that the interactive :class:`KG` loader applies on
    import, so malformed *production* schemas fail at load time instead of much
    later during DDL generation, graph building, or the batch MERGE:

    1. Structural validation against the meta-schema ``baseSchema.json``.
    2. Property data types restricted to :data:`ALLOWED_SCHEMA_TYPES`.
    3. Each node's effective primary key (an explicit ``primary_key`` or the
       ``"id"`` default) must name a property that is declared on that node and
       is **non-optional** — otherwise the batch MERGE would later key on a null
       value.

    Cross-schema integrity (endpoint resolution, duplicate node labels /
    relation triples) is intentionally **not** checked here: it is a whole-set
    property, and partial sets (e.g. the FMEA CLI loading only ``fmeaSchema`` +
    ``mbseSchema``) legitimately reference node labels defined in sibling
    schemas. :func:`load_and_merge_schemas` enforces the whole-set duplicate
    checks after merging.

    Args:
        schema: A single parsed TOML schema document.
        source: Human-readable origin (path) used in error messages.

    Raises:
        jsonschema.ValidationError: If the document violates ``baseSchema.json``.
        ValueError: If a property uses a disallowed type, or a node's effective
            primary key is missing or optional.
    """
    _js_validate(instance=schema, schema=_load_base_schema())

    for label, spec in (schema.get("node") or {}).items():
        props = _schema_props(spec)
        for prop in props:
            if prop["type"] not in ALLOWED_SCHEMA_TYPES:
                raise ValueError(
                    f"{source}: node {label!r} property {prop['name']!r} uses "
                    f"disallowed type {prop['type']!r}"
                )
        pk = _node_primary_key(spec)
        by_name = {prop["name"]: prop for prop in props}
        if pk not in by_name:
            raise ValueError(
                f"{source}: node {label!r} primary key {pk!r} is not a declared property"
            )
        if by_name[pk].get("optional", True) is not False:
            raise ValueError(
                f"{source}: node {label!r} primary key {pk!r} must be non-optional"
            )

    for name, spec in (schema.get("relation") or {}).items():
        for prop in spec.get("relation_properties") or []:
            if prop["type"] not in ALLOWED_SCHEMA_TYPES:
                raise ValueError(
                    f"{source}: relation {name!r} property {prop['name']!r} uses "
                    f"disallowed type {prop['type']!r}"
                )


def load_and_merge_schemas(schema_paths: Union[str, Path, Iterable[Union[str, Path]]]) -> Dict[str, Any]:
    """Load one or more TOML schema files and merge them into a single schema dict.

    The merged dict has top-level keys ``"node"`` and ``"relation"``. A node
    label may be defined only once across the merged files, so a duplicate node
    key raises. Relation identity, however, is the
    ``(name, from_entity, to_entity)`` triple (matching
    :meth:`KG._crossSchemasCheck`): a generic verb such as ``caused_by`` or
    ``recommends_action`` may be reused across schemas as long as it connects a
    different pair of node labels. Each relation name therefore maps to a
    **list** of its spec dicts, preserving every distinct endpoint pair; only an
    exact-duplicate triple raises.

    Each file is validated by :func:`validate_schema_document` as it is loaded
    (structure against ``baseSchema.json``, allowed property types, and the
    primary-key semantic check), so a malformed production schema fails here
    rather than silently later during DDL/build/write.

    Args:
        schema_paths: A single path or an iterable of paths to ``.toml`` files.

    Returns:
        A merged schema dict ``{"node": {label: spec}, "relation": {name: [spec, ...]}}``.

    Raises:
        jsonschema.ValidationError: If a file violates ``baseSchema.json``.
        ValueError: If a file uses a disallowed property type or an invalid
            primary key (see :func:`validate_schema_document`), or if the same
            node label, or the same relation ``(name, from_entity, to_entity)``
            triple, appears more than once across the merged files.
    """
    if isinstance(schema_paths, (str, Path)):
        paths = [Path(schema_paths)]
    else:
        paths = [Path(p) for p in schema_paths]

    merged: Dict[str, Any] = {"node": {}, "relation": {}}
    seen_relation_triples: set = set()
    for path in paths:
        schema = load_toml_schema(path)
        validate_schema_document(schema, source=str(path))
        for key, value in (schema.get("node") or {}).items():
            if key in merged["node"]:
                raise ValueError(f"Duplicate schema key node.{key} in {path}")
            merged["node"][key] = value
        for name, spec in (schema.get("relation") or {}).items():
            triple = (name, spec.get("from_entity"), spec.get("to_entity"))
            if triple in seen_relation_triples:
                raise ValueError(f"Duplicate relation definition {triple} in {path}")
            seen_relation_triples.add(triple)
            merged["relation"].setdefault(name, []).append(spec)
    return merged


def _schema_props(spec: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Extract the property list from a node or relation schema spec.

    Checks both ``"node_properties"`` and ``"properties"`` keys for compatibility
    with different TOML schema conventions.

    Args:
        spec: A single node or relation entry from the merged schema.

    Returns:
        List of property descriptor dicts, or an empty list if none are defined.
    """
    return spec.get("node_properties") or spec.get("properties") or []


def _node_primary_key(spec: Dict[str, Any]) -> str:
    """Determine the primary key property name for a node spec.

    Honours an explicit ``primary_key`` declaration on the node spec first
    (the meta-schema's MERGE-key contract). Otherwise selects the first
    non-optional property; falls back to ``"id"`` if present in the property
    list, then to the first listed property name, and finally to the
    hard-coded default ``"id"``.

    Args:
        spec: A single node entry from the merged schema.

    Returns:
        The property name to use as the primary key.
    """
    declared = spec.get("primary_key")
    if declared:
        return declared
    props = _schema_props(spec)
    for prop in props:
        if not prop.get("optional", True):
            return prop["name"]
    names = [prop["name"] for prop in props]
    if "id" in names:
        return "id"
    return names[0] if names else "id"


def _label_candidates(name: str) -> List[str]:
    """Generate a list of label name variants to try when resolving a schema label.

    Produces the original name, its lowercase form, a PascalCase conversion,
    and a snake_case conversion (from PascalCase input) to account for naming
    conventions used across different TOML schemas.

    Args:
        name: Base label name.

    Returns:
        List of candidate strings (original, lowercase, PascalCase, snake_case),
        deduplicated while preserving order.
    """
    out = [name]
    low = name.lower()
    if low not in out:
        out.append(low)
    pascal = "".join(part.capitalize() for part in low.split("_"))
    if pascal not in out:
        out.append(pascal)
    # Reverse direction: PascalCase → snake_case (e.g. "ProcessedTextRecord" → "processed_text_record")
    snake = re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()
    if snake not in out:
        out.append(snake)
    return out


def resolve_node_label(schema: Dict[str, Any], *candidates: str) -> str:
    """Resolve the first candidate name that exists as a node label in the schema.

    For each candidate, tries the original name and common variants (lowercase,
    PascalCase, snake_case).  If none match, returns the first candidate
    unchanged as a safe fallback.

    Args:
        schema: Merged schema dict (must contain a ``"node"`` key).
        *candidates: One or more preferred label names, in priority order.

    Returns:
        The matched label string from the schema, or *candidates[0]* if no
        match is found.
    """
    available = schema.get("node") or {}
    for candidate in candidates:
        for variant in _label_candidates(candidate):
            if variant in available:
                return variant
    return candidates[0]


def resolve_node_label_strict(schema: Dict[str, Any], *candidates: str) -> str:
    """Resolve the first candidate name that exists as a node label in the schema.

    Identical to :func:`resolve_node_label` but raises :class:`KeyError` instead
    of silently falling back when no candidate matches.  Use this wherever a
    miss should be a hard error (e.g. building the ``labels`` registry at graph
    construction time).

    Args:
        schema: Merged schema dict (must contain a ``"node"`` key).
        *candidates: One or more preferred label names, in priority order.

    Returns:
        The matched label string from the schema.

    Raises:
        KeyError: If no variant of any candidate is found in the schema's node
            registry.  The error message lists the available node labels so the
            caller can diagnose schema/TOML mismatches immediately.
    """
    available = schema.get("node") or {}
    for candidate in candidates:
        for variant in _label_candidates(candidate):
            if variant in available:
                return variant
    available_keys = sorted(available.keys())
    raise KeyError(
        f"No schema node label found for candidates {list(candidates)}. "
        f"Available node labels: {available_keys}"
    )


def relation_endpoint_map(schema: Dict[str, Any]) -> Dict[str, List[Tuple[str, str]]]:
    """Build a lookup from relation type name to its declared endpoint pairs.

    A relation name may be reused across schemas for different endpoint pairs
    (relation identity is the ``(name, from_entity, to_entity)`` triple), so each
    name maps to a **list** of ``(from_entity, to_entity)`` tuples, one per
    declared definition. Only definitions that declare both ``from_entity`` and
    ``to_entity`` are included; exact-duplicate pairs are collapsed.

    Accepts both the list-valued ``"relation"`` section produced by
    :func:`load_and_merge_schemas` and a single-schema dict whose relation values
    are plain spec dicts.

    Args:
        schema: Merged schema dict (must contain a ``"relation"`` key).

    Returns:
        Dict mapping each relation name to a list of ``(source_entity,
        target_entity)`` tuples of entity type strings.
    """
    out: Dict[str, List[Tuple[str, str]]] = {}
    for name, value in (schema.get("relation") or {}).items():
        specs = value if isinstance(value, list) else [value]
        for spec in specs:
            from_entity = spec.get("from_entity")
            to_entity = spec.get("to_entity")
            if from_entity and to_entity:
                pair = (from_entity, to_entity)
                pairs = out.setdefault(name, [])
                if pair not in pairs:
                    pairs.append(pair)
    return out


# ---------------------------------------------------------------------------
# Property sanitisation
# ---------------------------------------------------------------------------

def _is_primitive(value: Any) -> bool:
    """Return True if *value* is a Neo4j-native scalar type (str, int, float, or bool).

    Args:
        value: Any Python object.

    Returns:
        ``True`` if *value* can be stored directly as a Neo4j property scalar.
    """
    return isinstance(value, (str, int, float, bool))


def sanitize_value(value: Any) -> Any:
    """Convert an arbitrary Python value to a Neo4j-compatible property value.

    Conversion rules:
    - ``datetime`` / ``date`` → ISO-8601 string.
    - ``dict`` → JSON string (sorted keys, UTF-8).
    - ``list`` of primitives → kept as-is; mixed/complex lists → JSON string.
    - ``None`` and primitive scalars → returned unchanged.
    - Anything else → ``str(value)``.

    Args:
        value: Python value to sanitize.

    Returns:
        A value safe for storage as a Neo4j node or relationship property.
    """
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    if isinstance(value, list):
        return value if all(_is_primitive(v) for v in value) else json.dumps(value, ensure_ascii=False)
    if value is None or _is_primitive(value):
        return value
    return str(value)


def sanitize_props(props: Dict[str, Any]) -> Dict[str, Any]:
    """Sanitize all values in a property dict, dropping ``None`` entries.

    Args:
        props: Raw property dict potentially containing non-Neo4j-native types.

    Returns:
        New dict with all values converted by :func:`sanitize_value` and
        keys whose value was ``None`` removed.
    """
    return {k: sanitize_value(v) for k, v in props.items() if v is not None}


# ---------------------------------------------------------------------------
# DDL generation
# ---------------------------------------------------------------------------

def generate_ddl_from_schema(schema: Dict[str, Any]) -> List[str]:
    """Generate Neo4j DDL statements (constraints and indexes) from a merged schema.

    For every node label a ``UNIQUE`` constraint is created on that label's
    primary-key property (as resolved by :func:`_node_primary_key`), so an
    explicit ``primary_key`` such as ``document_id`` is enforced rather than a
    hard-coded ``id``. Additionally, a ``CREATE INDEX`` statement is emitted for
    each property that carries ``"indexed": true`` in its spec.

    Args:
        schema: Merged schema dict as returned by :func:`load_and_merge_schemas`.

    Returns:
        List of Cypher DDL strings ready to be executed against Neo4j.

    Raises:
        ValueError: If a node label or indexed-property name is not a safe
            Neo4j identifier (see :func:`dackar.knowledge_graph.py2neo._safe_token`).
    """
    ddl: List[str] = []
    for label, spec in (schema.get("node") or {}).items():
        # Validate + backtick-quote interpolated identifiers to guard against
        # Cypher injection through schema-supplied labels / property names.
        safe_label = _safe_token(label, "label")
        safe_pk = _safe_token(_node_primary_key(spec), "primary key")
        ddl.append(
            f"CREATE CONSTRAINT IF NOT EXISTS FOR (n:`{safe_label}`) REQUIRE n.`{safe_pk}` IS UNIQUE"
        )
        for prop in _schema_props(spec):
            if prop.get("indexed"):
                safe_prop = _safe_token(prop["name"], "property name")
                ddl.append(f"CREATE INDEX IF NOT EXISTS FOR (n:`{safe_label}`) ON (n.`{safe_prop}`)")
    return ddl


def apply_schema_constraints(
    client: Py2Neo,
    schema_paths: Union[str, Path, Iterable[Union[str, Path]]],
    database: Optional[str] = None,
) -> None:
    """Load schemas and apply all DDL constraints and indexes to the database.

    Combines :func:`load_and_merge_schemas`, :func:`generate_ddl_from_schema`,
    and :meth:`Py2Neo.query` into a single convenience call.

    Args:
        client: Active :class:`Py2Neo` connection.
        schema_paths: One or more paths to TOML schema files.
        database: Target database name; uses the driver default when ``None``.
    """
    schema = load_and_merge_schemas(schema_paths)
    for stmt in generate_ddl_from_schema(schema):
        client.query(stmt, db=database)


# ---------------------------------------------------------------------------
# Generic graph batch builder
# ---------------------------------------------------------------------------

class GraphBatch:
    """In-memory accumulator for nodes and edges before bulk Neo4j ingestion.

    Nodes are keyed by their ``id`` string; duplicate additions are merged.
    Edges are keyed by ``(source_id, target_id, rel_type)`` and support
    optional schema-based endpoint validation.
    """

    def __init__(self, schema: Optional[Dict[str, Any]] = None):
        """Initialise an empty batch, optionally bound to a schema.

        Args:
            schema: Merged schema dict used for label resolution and endpoint
                validation.  Defaults to an empty schema when ``None``.
        """
        self.schema = schema or {"node": {}, "relation": {}}
        self.nodes: Dict[str, Dict[str, Any]] = {}
        self.edges: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
        self.relation_map = relation_endpoint_map(self.schema)
        self.primary_key_map = build_primary_key_map(self.schema)

    def add_node(self, node_id: str, label: str, attrs: Optional[Dict[str, Any]] = None) -> str:
        """Add or merge a node into the batch.

        If a node with *node_id* already exists its attributes are updated with
        the new values (shallow merge after sanitization).

        Args:
            node_id: Unique identifier for the node (used as the ``id`` property).
            label: Neo4j label for the node.
            attrs: Optional property dict; ``id`` is always set from *node_id*.

        Returns:
            The *node_id* string, for convenience when chaining calls.

        Notes:
            *node_id* is the one canonical identity for the node: it is both the
            ``id`` property and the value the edge builder stores as the edge
            endpoint. When the label's schema declares a natural primary key
            (e.g. ``document_id``), that property is populated with the same
            *node_id* so the MERGE key the ingestion batch uses lines up with
            the edge-endpoint match and Neo4j never merges on a null key. For
            the default ``id`` key this is a no-op.
        """
        attrs = deepcopy(attrs or {})
        attrs["id"] = node_id
        pk = self.primary_key_map.get(label, "id")
        if pk != "id":
            attrs[pk] = node_id
        clean = sanitize_props(attrs)
        if node_id in self.nodes:
            self.nodes[node_id]["attrs"].update(clean)
        else:
            self.nodes[node_id] = {"id": node_id, "label": label, "attrs": clean}
        return node_id

    def add_edge(
        self,
        src: str,
        dst: str,
        rel_type: str,
        attrs: Optional[Dict[str, Any]] = None,
        allow_untyped: bool = True,
    ) -> None:
        """Add or update a directed edge in the batch.

        Endpoint labels are looked up from already-added nodes.  When *rel_type*
        is declared in the schema its expected endpoint types are validated.

        Args:
            src: Node id of the source node (must already be in the batch).
            dst: Node id of the target node (must already be in the batch).
            rel_type: Relationship type name.
            attrs: Optional property dict for the relationship.
            allow_untyped: When ``True``, relationship types not declared in the
                schema are accepted.  When ``False``, an undeclared type raises
                :class:`ValueError`.

        Raises:
            KeyError: If *src* or *dst* has not been added to the batch yet.
            ValueError: If the schema declares endpoint types for *rel_type* and
                the actual node labels do not match, or if *allow_untyped* is
                ``False`` and *rel_type* is not in the schema.
        """
        if src not in self.nodes or dst not in self.nodes:
            raise KeyError(f"Cannot create edge {rel_type}: missing node {src!r} or {dst!r}")

        src_label = self.nodes[src]["label"]
        dst_label = self.nodes[dst]["label"]
        pairs = self.relation_map.get(rel_type)
        if pairs:
            _rel_resolve = resolve_node_label_strict if self.schema.get("node") else resolve_node_label
            expected = [(_rel_resolve(self.schema, p[0]), _rel_resolve(self.schema, p[1])) for p in pairs]
            if (src_label, dst_label) not in expected:
                allowed = ", ".join(f"({s} -> {d})" for s, d in expected)
                raise ValueError(
                    f"Relation {rel_type} expects {allowed}, got ({src_label} -> {dst_label})"
                )
        elif not allow_untyped:
            raise ValueError(f"Relation {rel_type} is not declared in the TOML schema")

        key = (src, dst, rel_type)
        payload = sanitize_props(attrs or {})
        edge = self.edges.setdefault(
            key,
            {"from": src, "to": dst, "type": rel_type, "from_label": src_label, "to_label": dst_label, "attrs": {}},
        )
        edge["attrs"].update(payload)

    def as_lists(self) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Return the accumulated nodes and edges as plain lists.

        Returns:
            A two-tuple ``(nodes, edges)`` where each element is a list of
            dicts suitable for passing to :meth:`Py2Neo.upsert_nodes_batch`
            and :meth:`Py2Neo.upsert_edges_batch` respectively.
        """
        return list(self.nodes.values()), list(self.edges.values())


# ---------------------------------------------------------------------------
# Workflow-specific KG construction
# ---------------------------------------------------------------------------

def _prefix(value: Optional[str], prefix: str) -> Optional[str]:
    """Build a namespaced node id by prepending *prefix* to *value*.

    Strips whitespace, collapses internal spaces to underscores, and skips
    empty values.  Normalising spaces ensures the resulting ID is safe to use
    unquoted in Cypher — ``FM:loss_of_lubrication`` rather than
    ``FM:loss of lubrication``.  Casing is preserved so that structured IDs
    (e.g. ``CMP-001``) are not altered.

    Strings already namespaced with *this* prefix (``"<prefix>:..."``) are
    returned unchanged to avoid double-prefixing.  A colon appearing elsewhere
    in the value (e.g. a time ``"12:30"`` or an ``OPCTX``/``PM`` context value)
    no longer suppresses namespacing, so distinct raw values can no longer
    collide onto the same un-prefixed id.

    Args:
        value: Raw identifier string (e.g. ``"pump-101"`` or ``"loss of lubrication"``).
        prefix: Namespace prefix (e.g. ``"ASSET"``).

    Returns:
        A string like ``"ASSET:pump-101"``, or ``None`` if *value* is falsy
        or blank after stripping.
    """
    if not value:
        return None
    value = str(value).strip()
    if not value:
        return None
    if value.startswith(prefix + ":"):
        return value
    # Collapse internal whitespace to underscores (Cypher-safe, casing preserved).
    value = "_".join(value.split())
    return f"{prefix}:{value}"

def _truthy(value: Any) -> bool:
    """Return True if *value* is non-empty and not a sentinel null-like string.

    Treats ``"unknown"``, ``"none"``, and ``"null"`` as falsy in addition to
    standard Python falsy values.

    Args:
        value: Any value to test.

    Returns:
        ``True`` if the value is considered meaningfully present.
    """
    return bool(value) and value not in ("unknown", "none", "null")

def _norm_text_key(value: Optional[str]) -> Optional[str]:
    """Normalise a text string into a stable, lowercase key.

    Collapses internal whitespace, strips leading/trailing whitespace, and
    lowercases the result.  Used to derive deterministic node ids from free-text
    labels.

    Args:
        value: Input string to normalise, or ``None``.

    Returns:
        Normalised string, or ``None`` if *value* is ``None`` or blank.
    """
    if value is None:
        return None
    text = " ".join(str(value).split()).strip().lower()
    return text or None

def _safe_rel(g: GraphBatch, src: str, dst: str, preferred: str, fallback: str, attrs: Optional[Dict[str, Any]] = None) -> None:
    """Add an edge using *preferred* relation type, falling back to *fallback* if not in schema.

    Args:
        g: The :class:`GraphBatch` to add the edge to.
        src: Source node id.
        dst: Target node id.
        preferred: Preferred relationship type name.
        fallback: Fallback relationship type name used when *preferred* is not
            declared in the schema's relation map.
        attrs: Optional property dict for the relationship.
    """
    rel = preferred if preferred in g.relation_map else fallback
    g.add_edge(src, dst, rel, attrs or {})

def _safe_ptr_entity_rel(
    g: GraphBatch,
    src: str,
    dst: str,
    attrs: Optional[Dict[str, Any]] = None,
) -> None:
    """
    ProcessedTextRecord -> entity relation chooser.
    Avoid using document-scoped relations like 'mentions' when the schema
    types them as condition_report/work_order -> element_usage.
    """
    src_label = g.nodes[src]["label"]
    dst_label = g.nodes[dst]["label"]

    def _relation_matches(rel_name: str) -> bool:
        pairs = g.relation_map.get(rel_name)
        if not pairs:
            return False
        _r = resolve_node_label_strict if g.schema.get("node") else resolve_node_label
        for p in pairs:
            if src_label == _r(g.schema, p[0]) and dst_label == _r(g.schema, p[1]):
                return True
        return False

    # Only use typed relations if they truly match PTR -> entity endpoints.
    for rel_name in ("targets_entity", "references_entity", "mentions"):
        if _relation_matches(rel_name):
            g.add_edge(src, dst, rel_name, attrs or {})
            return

    # Otherwise use an untyped fallback relation that is safe for PTR evidence links.
    g.add_edge(src, dst, "references_entity", attrs or {}, allow_untyped=True)

def _safe_ptr_failure_mode_rel(
    g: GraphBatch,
    src: str,
    dst: str,
    attrs: Optional[Dict[str, Any]] = None,
) -> None:
    """Add a ProcessedTextRecord → failure_mode edge using the best available relation type.

    Tries ``"supports_hypothesis"``, ``"references_failure_mode"``, and
    ``"caused_by"`` in order, picking the first whose endpoint types match the
    actual node labels.  Falls back to an untyped ``"references_failure_mode"``
    edge if none match.

    Args:
        g: The :class:`GraphBatch` to add the edge to.
        src: Source node id (a ProcessedTextRecord node).
        dst: Target node id (a failure_mode node).
        attrs: Optional property dict for the relationship.
    """
    src_label = g.nodes[src]["label"]
    dst_label = g.nodes[dst]["label"]

    def _relation_matches(rel_name: str) -> bool:
        pairs = g.relation_map.get(rel_name)
        if not pairs:
            return False
        _r = resolve_node_label_strict if g.schema.get("node") else resolve_node_label
        for p in pairs:
            if src_label == _r(g.schema, p[0]) and dst_label == _r(g.schema, p[1]):
                return True
        return False

    for rel_name in ("supports_hypothesis", "references_failure_mode", "caused_by"):
        if _relation_matches(rel_name):
            g.add_edge(src, dst, rel_name, attrs or {})
            return

    g.add_edge(src, dst, "references_failure_mode", attrs or {}, allow_untyped=True)

def build_graph_from_workflow_artifacts(
    schema_paths: Optional[Union[str, Path, Iterable[Union[str, Path]]]] = None,
    *,
    event: Optional[Dict[str, Any]] = None,
    kg_context: Optional[Dict[str, Any]] = None,
    telemetry_summary: Optional[Dict[str, Any]] = None,
    evidence_bundle: Optional[Dict[str, Any]] = None,
    causality_candidates: Optional[Dict[str, Any]] = None,
    rca_card: Optional[Dict[str, Any]] = None,
    operational_context: Optional[Dict[str, Any]] = None,
    pm_compliance: Optional[Dict[str, Any]] = None,
    documents: Optional[Sequence[Dict[str, Any]]] = None,
    processed_text_records: Optional[Sequence[Dict[str, Any]]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Translate all RCA workflow artifacts into a graph of nodes and edges.

    Iterates over every supplied artifact, creates typed nodes for each
    entity (assets, components, failure modes, events, telemetry signals,
    anomalies, causal candidates, evidence snippets, etc.), and links them
    with labelled directed edges.  All artifacts are optional; only those
    provided contribute nodes and edges.

    Args:
        schema_paths: Optional path(s) to TOML schema file(s) used for label
            resolution and endpoint validation.  An empty schema is used when
            ``None``.
        event: Parsed ``event`` artifact dict.
        kg_context: Parsed ``kg_context`` artifact dict (components, failure
            modes, past events).
        telemetry_summary: Parsed ``telemetry_summary`` artifact dict.
        evidence_bundle: Parsed ``evidence_bundle`` artifact dict.
        causality_candidates: Parsed ``causality_candidates`` artifact dict.
        rca_card: Parsed ``rca_card`` artifact dict.
        operational_context: Parsed ``operational_context`` artifact dict.
        pm_compliance: Parsed ``pm_compliance`` artifact dict.
        documents: List of document descriptor dicts.
        processed_text_records: List of ``processed_text_record`` dicts.

    Returns:
        A two-tuple ``(nodes, edges)`` — lists of dicts ready for bulk
        ingestion via :func:`ingest_graph_toml`.
    """
    schema = load_and_merge_schemas(schema_paths) if schema_paths else {"node": {}, "relation": {}}
    g = GraphBatch(schema=schema)

    if schema.get("node"):
        _resolve = resolve_node_label_strict
    else:
        # No schema loaded — fall back to lenient resolver so callers that
        # intentionally pass no schema_paths still work.
        _resolve = resolve_node_label

    # ``event`` and ``processed_text_record`` are not (yet) declared as node
    # labels in any shipped schema TOML, so they are resolved leniently
    # (falling back to the literal label) even when a schema is loaded — using
    # the strict resolver here would raise KeyError on every real ingest.
    # All other labels remain strict so genuine schema/TOML mismatches surface.
    labels = {
        "asset": _resolve(schema, "element_usage", "asset"),
        "component": _resolve(schema, "element_usage", "component"),
        "failure_mode": _resolve(schema, "failure_mode"),
        "document": _resolve(schema, "Document", "document"),
        "processed_text_record": resolve_node_label(schema, "ProcessedTextRecord", "processed_text_record"),
        "condition_report": _resolve(schema, "condition_report"),
        "work_order": _resolve(schema, "work_order"),
        "event": resolve_node_label(schema, "abnormal_event", "event"),
        "rca_case": _resolve(schema, "rca_case"),
        "causal_factor": _resolve(schema, "causal_factor", "candidate_hypothesis"),
    }

    event_id: Optional[str] = None

    if event:
        event_id = _prefix(event.get("event_id"), "EVT")
        asset_id = _prefix(event.get("asset_id"), "ASSET")
        component_id = _prefix(event.get("component_id"), "CMP")

        if asset_id:
            g.add_node(asset_id, labels["asset"], {"source_key": event.get("asset_id"), "kind": "asset"})
        if component_id:
            g.add_node(component_id, labels["component"], {"source_key": event.get("component_id"), "kind": "component"})
        if event_id:
            symptom = event.get("symptom_signature") or {}
            g.add_node(
                event_id,
                labels["event"],
                {
                    **event,
                    "event_key": event.get("event_id"),
                    "symptom_signature_json": symptom,
                    "temporal_type": event.get("temporal_type"),
                    "analysis_window_json": event.get("analysis_window"),
                },
            )
            if asset_id:
                g.add_edge(event_id, asset_id, "mentions", {"role": "asset"})
            if component_id:
                g.add_edge(event_id, component_id, "mentions", {"role": "component"})

    for doc in documents or []:
        doc_label = labels["document"]
        doc_type = (doc.get("doc_type") or "").upper()
        if doc_type == "CR":
            doc_label = labels["condition_report"]
        elif doc_type == "WO":
            doc_label = labels["work_order"]

        doc_node_id = _prefix(doc.get("doc_id"), "DOC")
        if not doc_node_id:
            continue
        g.add_node(doc_node_id, doc_label, {**doc, "doc_key": doc.get("doc_id")})

        for equipment_id in doc.get("equipment_ids") or []:
            asset_id = _prefix(equipment_id, "ASSET")
            g.add_node(asset_id, labels["asset"], {"source_key": equipment_id, "kind": "asset"})
            rel = "mentions" if doc_label == labels["condition_report"] else "targets_entity"
            if rel == "targets_entity" and rel not in g.relation_map:
                rel = "mentions"
            g.add_edge(doc_node_id, asset_id, rel, {"source": "document_equipment_ids"})

        for rel_doc in doc.get("related_docs") or []:
            target = _prefix(rel_doc.get("doc_id"), "DOC")
            if target:
                g.add_node(target, labels["document"], {"doc_key": rel_doc.get("doc_id")})
                g.add_edge(doc_node_id, target, "linked_to_report", {"relation_type": rel_doc.get("relation_type")})

        for fm in doc.get("failure_mode_refs") or []:
            fm_id = _prefix(fm.get("fm_id"), "FM")
            if fm_id:
                g.add_node(fm_id, labels["failure_mode"], {"source_key": fm.get("fm_id"), "label": fm.get("fm_label")})
                # CR makes a causal assertion; other doc types merely reference the FM.
                edge_type = "attributes_cause_to" if doc_label == labels["condition_report"] else "references_failure_mode"
                g.add_edge(doc_node_id, fm_id, edge_type, {"confidence": fm.get("confidence")})

    for rec in processed_text_records or []:
        rec_id = _prefix(rec.get("record_id"), "PTR")
        if not rec_id:
            continue
        provenance = rec.get("provenance") or {}
        enrichment = rec.get("enrichment") or {}
        metadata = rec.get("metadata") or {}
        stage5 = enrichment.get("stage5_causal_condition") or {}

        g.add_node(
            rec_id,
            labels["processed_text_record"],
             {
                "record_key": rec.get("record_id"),
                "doc_id": rec.get("doc_id"),
                "doc_type": rec.get("doc_type"),
                "chunk_index": rec.get("chunk_index"),
                "section_path": rec.get("section_path") or provenance.get("section_path"),
                "embedding_text": rec.get("embedding_text"),
                "metadata_json": metadata,
                "provenance_json": provenance,
                "condition_assessment_json": rec.get("condition_assessment") or stage5.get("condition_state"),
                "stage5_causal_condition_json": stage5,
            },
        )
        doc_id = _prefix(rec.get("doc_id"), "DOC")
        if doc_id:
            rec_doc_label = labels["document"]
            rec_doc_type = str(rec.get("doc_type") or "").upper()
            if rec_doc_type == "CR":
                rec_doc_label = labels["condition_report"]
            elif rec_doc_type == "WO":
                rec_doc_label = labels["work_order"]
            g.add_node(doc_id, rec_doc_label, {"doc_key": rec.get("doc_id")})
            g.add_edge(rec_id, doc_id, "derived_from_document", {})
        metadata = rec.get("metadata") or {}

        for equipment_id in metadata.get("equipment_ids") or []:
            asset_id = _prefix(equipment_id, "ASSET")
            g.add_node(asset_id, labels["asset"], {"source_key": equipment_id, "kind": "asset"})
            _safe_ptr_entity_rel(
                g,
                rec_id,
                asset_id,
                {"source": "processed_text_metadata.equipment_ids"},
            )

        for comp_name in metadata.get("component_names") or []:
            node_id = _prefix(comp_name, "CMP")
            g.add_node(node_id, labels["component"], {"source_key": comp_name, "kind": "component"})
            _safe_ptr_entity_rel(
                g,
                rec_id,
                node_id,
                {"source": "processed_text_metadata.component_names"},
            )

        for fm_raw in (metadata.get("mechanisms") or []) + (metadata.get("failure_outcomes") or []):
            fm_key = _norm_text_key(fm_raw)
            if not fm_key:
                continue
            fm_id = _prefix(fm_key, "FM")
            g.add_node(fm_id, labels["failure_mode"], {"source_key": fm_raw})
            _safe_ptr_failure_mode_rel(
                g,
                rec_id,
                fm_id,
                {"source": "processed_text_metadata.failure_semantics"},
            )

        for row in stage5.get("extracted_causal_statements") or []:
            cause_text = _norm_text_key(row.get("cause_text"))
            effect_text = _norm_text_key(row.get("effect_text"))
            confidence = row.get("confidence")
            if not cause_text or not effect_text:
                continue

            cause_id = _prefix(cause_text, "FM")
            effect_id = _prefix(effect_text, "FM")
            g.add_node(cause_id, labels["failure_mode"], {"source_key": cause_text})
            g.add_node(effect_id, labels["failure_mode"], {"source_key": effect_text})

            g.add_edge(cause_id, effect_id, "textual_cause_of", {
                "source": "processed_text_record.stage5",
                "record_id": rec.get("record_id"),
                "confidence": confidence,
                "connector": row.get("connector"),
            })

    if kg_context:
        subgraph_id = _prefix(kg_context.get("subgraph_id"), "KGCTX")
        if subgraph_id:
            g.add_node(subgraph_id, "KGContext", {**kg_context, "subgraph_key": kg_context.get("subgraph_id")})
        asset_id = _prefix(kg_context.get("asset_id"), "ASSET")
        if asset_id:
            g.add_node(asset_id, labels["asset"], {"source_key": kg_context.get("asset_id"), "kind": "asset"})
            if subgraph_id:
                g.add_edge(subgraph_id, asset_id, "context_for_asset", {})
        if event_id and subgraph_id:
            g.add_edge(subgraph_id, event_id, "context_for_event", {})

        for comp in kg_context.get("components") or []:
            comp_id = _prefix(comp.get("component_id"), "CMP")
            if not comp_id:
                continue
            g.add_node(comp_id, labels["component"], {**comp, "source_key": comp.get("component_id"), "kind": "component"})
            if asset_id:
                rel = comp.get("relation_to_asset") or "composition"
                if rel not in g.relation_map:
                    rel = "composition"
                g.add_edge(asset_id, comp_id, rel, {"hop_distance": comp.get("hop_distance")})
            if subgraph_id:
                g.add_edge(subgraph_id, comp_id, "contains_component", {"hop_distance": comp.get("hop_distance")})

        for fm in kg_context.get("failure_modes") or []:
            fm_id = _prefix(fm.get("fm_id"), "FM")
            comp_id = _prefix(fm.get("applies_to_component_id"), "CMP")
            if not fm_id:
                continue
            g.add_node(fm_id, labels["failure_mode"], {**fm, "source_key": fm.get("fm_id")})
            if comp_id:
                g.add_node(comp_id, labels["component"], {"source_key": fm.get("applies_to_component_id"), "kind": "component"})
                g.add_edge(comp_id, fm_id, "has_failure_mode", {"source": "kg_context"})
            if subgraph_id:
                g.add_edge(subgraph_id, fm_id, "contains_failure_mode", {})

        for past in kg_context.get("past_events") or []:
            pe_id = _prefix(past.get("event_id"), "EVT")
            if not pe_id:
                continue
            g.add_node(pe_id, labels["event"], {**past, "event_key": past.get("event_id")})
            if event_id:
                g.add_edge(pe_id, event_id, "preceded_event", {"evidence_type": "historical_precedent"})
            fm_id = _prefix(past.get("fm_id"), "FM")
            if fm_id:
                g.add_node(fm_id, labels["failure_mode"], {"source_key": past.get("fm_id")})
                # The past event's identified root cause was this failure mode.
                g.add_edge(pe_id, fm_id, "root_cause_was", {"source": "kg_context.past_events"})

    if telemetry_summary:
        tel_id = _prefix(f"{telemetry_summary.get('event_id')}:{telemetry_summary.get('generated_at')}", "TEL")
        g.add_node(
            tel_id,
            "TelemetrySummary",
            {
                **telemetry_summary,
                "window_json": telemetry_summary.get("window"),
                "overall_assessment_json": telemetry_summary.get("overall_assessment"),
            },
        )
        if event_id:
            g.add_edge(tel_id, event_id, "summarizes_event", {})

        for signal in telemetry_summary.get("signals") or []:
            sig_id = _prefix(f"{telemetry_summary.get('event_id')}:{signal.get('sensor_id')}:{signal.get('parameter')}", "SIG")
            g.add_node(
                sig_id,
                "monitored_variable",
                {
                    "sensor_id": signal.get("sensor_id"),
                    "parameter": signal.get("parameter"),
                    "unit": signal.get("unit"),
                    "stats_json": signal.get("stats"),
                    "baseline_comparison_json": signal.get("baseline_comparison"),
                    "data_quality_json": signal.get("data_quality"),
                    "within_normal_limits": signal.get("within_normal_limits"),
                },
            )
            g.add_edge(tel_id, sig_id, "monitors", {})

            for idx, anomaly in enumerate(signal.get("anomalies") or []):
                an_id = _prefix(f"{signal.get('sensor_id')}:{idx}:{anomaly.get('start')}", "ANOM")
                g.add_node(an_id, "anomaly", {**anomaly, "sensor_id": signal.get("sensor_id"), "parameter": signal.get("parameter")})
                g.add_edge(sig_id, an_id, "detects", {"source": "telemetry_summary"})
                if event_id:
                    g.add_edge(an_id, event_id, "indicates_event", {"evidence_type": "telemetry_symptom"})

            for idx, cp in enumerate(signal.get("changepoints") or []):
                cp_id = _prefix(f"{signal.get('sensor_id')}:{idx}:{cp.get('timestamp')}", "CP")
                g.add_node(cp_id, "ChangePoint", {**cp, "sensor_id": signal.get("sensor_id"), "parameter": signal.get("parameter")})
                g.add_edge(sig_id, cp_id, "detects_changepoint", {})

    if operational_context:
        ctx_id = _prefix(f"{operational_context.get('asset_id')}:{operational_context.get('window', {}).get('start')}", "OPCTX")
        g.add_node(ctx_id, "OperationalContext", {**operational_context, "window_json": operational_context.get("window")})
        asset_id = _prefix(operational_context.get("asset_id"), "ASSET")
        if asset_id:
            g.add_node(asset_id, labels["asset"], {"source_key": operational_context.get("asset_id"), "kind": "asset"})
            g.add_edge(ctx_id, asset_id, "context_for_asset", {})
        if event_id:
            g.add_edge(ctx_id, event_id, "context_for_event", {})
        for alarm in operational_context.get("recent_alarms") or []:
            alarm_id = _prefix(alarm.get("alarm_id"), "ALARM")
            g.add_node(alarm_id, "Alarm", alarm)
            g.add_edge(ctx_id, alarm_id, "includes_alarm", {})
            if event_id:
                g.add_edge(alarm_id, event_id, "co_occurred_with_event", {"evidence_type": "alarm_context"})
        for wo in operational_context.get("nearby_maintenance") or []:
            wo_id = _prefix(wo.get("wo_id"), "WO")
            g.add_node(wo_id, labels["work_order"], {**wo, "ID": wo.get("wo_id")})
            g.add_edge(ctx_id, wo_id, "includes_maintenance", {"proximity": wo.get("proximity")})

    if pm_compliance:
        pm_id = _prefix(f"{pm_compliance.get('asset_id')}:{pm_compliance.get('window', {}).get('start')}", "PM")
        g.add_node(pm_id, "PMCompliance", {**pm_compliance, "window_json": pm_compliance.get("window"), "summary_json": pm_compliance.get("summary")})
        asset_id = _prefix(pm_compliance.get("asset_id"), "ASSET")
        if asset_id:
            g.add_node(asset_id, labels["asset"], {"source_key": pm_compliance.get("asset_id"), "kind": "asset"})
            g.add_edge(pm_id, asset_id, "context_for_asset", {})
        for check in pm_compliance.get("checks") or []:
            check_id = _prefix(check.get("check_id"), "PMC")
            g.add_node(check_id, "PMCheck", check)
            g.add_edge(pm_id, check_id, "includes_check", {})
            if check.get("status") in {"failed", "overdue"} and event_id:
                g.add_edge(check_id, event_id, "contributed_to", {"evidence_type": "pm_noncompliance"})

    if evidence_bundle:
        bundle_id = _prefix(evidence_bundle.get("bundle_id"), "BUNDLE")
        g.add_node(
            bundle_id,
            "EvidenceBundle",
            {
                **evidence_bundle,
                "retrieval_scope_json": evidence_bundle.get("retrieval_scope"),
                "filters_json": evidence_bundle.get("filters"),
            },
        )
        if event_id:
            g.add_edge(bundle_id, event_id, "retrieved_for_event", {})
        for result in evidence_bundle.get("results") or []:
            snippet_id = _prefix(result.get("snippet_id"), "SNIP")
            g.add_node(snippet_id, "EvidenceSnippet", {**result, "metadata_json": result.get("metadata")})
            g.add_edge(bundle_id, snippet_id, "contains_evidence", {"score": result.get("score")})
            doc_id = _prefix(result.get("doc_id"), "DOC")
            if doc_id:
                g.add_node(doc_id, labels["document"], {"doc_key": result.get("doc_id")})
                g.add_edge(snippet_id, doc_id, "derived_from_document", {})

    if causality_candidates:
        if not event_id:
            event_id = _prefix(causality_candidates.get("event_id"), "EVT")
            if event_id:
                g.add_node(event_id, labels["event"], {"event_key": causality_candidates.get("event_id")})
        for candidate in causality_candidates.get("candidates") or []:
            cand_id = _prefix(candidate.get("candidate_id"), "CAND")
            g.add_node(
                cand_id,
                labels["causal_factor"],
                {
                    **candidate,
                    "candidate_key": candidate.get("candidate_id"),
                    "scores_json": candidate.get("scores"),
                    "kg_path_json": candidate.get("kg_path"),
                    "components_involved_json": candidate.get("components_involved"),
                    "supporting_evidence_refs_json": candidate.get("supporting_evidence_refs"),
                },
            )
            if event_id:
                # RCA hypothesis: this causal factor is proposed as the explanation for the event.
                g.add_edge(cand_id, event_id, "hypothesized_cause_of", {"composite_score": candidate.get("composite_score")})
            cause_node_id = candidate.get("cause_node_id")
            if cause_node_id:
                # Keep original key; if it already carries a namespace do not double-prefix.
                if ":" in cause_node_id:
                    cause_id = cause_node_id
                else:
                    cause_id = _prefix(cause_node_id, "CAUSE")
                g.add_node(cause_id, labels["component"], {"source_key": candidate.get("cause_node_id"), "label": candidate.get("cause_label")})
                g.add_edge(cand_id, cause_id, "supported_by_path", {})
            fm_id = _prefix(candidate.get("cause_fm_id"), "FM")
            if fm_id:
                g.add_node(fm_id, labels["failure_mode"], {"source_key": candidate.get("cause_fm_id"), "label": candidate.get("cause_label")})
                # The causal hypothesis is structurally associated with this failure mode.
                g.add_edge(cand_id, fm_id, "implicates_failure_mode", {})
            for ref in candidate.get("supporting_evidence_refs") or []:
                ref_id = _prefix(ref, "REF")
                g.add_node(ref_id, "EvidenceReference", {"source_key": ref})
                g.add_edge(cand_id, ref_id, "supported_by_evidence", {})

    if rca_card:
        rca_id = _prefix(rca_card.get("rca_id"), "RCA")
        g.add_node(
            rca_id,
            labels["rca_case"],
            {
                **rca_card,
                "rca_key": rca_card.get("rca_id"),
                "input_artifacts_json": rca_card.get("input_artifacts"),
                "validation_status_json": rca_card.get("validation_status"),
                "provenance_json": rca_card.get("provenance"),
                "human_review_json": rca_card.get("human_review"),
            },
        )
        if event_id:
            g.add_edge(rca_id, event_id, "investigates", {})

        primary = rca_card.get("primary_hypothesis") or {}
        primary_id = _prefix(primary.get("candidate_id") or f"{rca_card.get('rca_id')}:primary", "CAND")
        g.add_node(primary_id, labels["causal_factor"], {**primary, "candidate_key": primary.get("candidate_id")})
        g.add_edge(rca_id, primary_id, "identifies_causal_factor", {"is_primary": True})

        for alt in rca_card.get("alternatives") or []:
            alt_id = _prefix(alt.get("candidate_id"), "CAND")
            g.add_node(alt_id, labels["causal_factor"], {**alt, "candidate_key": alt.get("candidate_id")})
            g.add_edge(rca_id, alt_id, "identifies_causal_factor", {"is_primary": False})

        for ev in rca_card.get("evidence") or []:
            ev_id = _prefix(ev.get("evidence_id"), "EVREF")
            g.add_node(ev_id, "EvidenceReference", ev)
            g.add_edge(rca_id, ev_id, "uses_evidence", {"source_type": ev.get("source_type")})
            if _truthy(ev.get("doc_id")):
                doc_id = _prefix(ev.get("doc_id"), "DOC")
                g.add_node(doc_id, labels["document"], {"doc_key": ev.get("doc_id")})
                g.add_edge(ev_id, doc_id, "derived_from_document", {})

        for action in rca_card.get("recommended_actions") or []:
            act_id = _prefix(action.get("action_id"), "ACT")
            g.add_node(act_id, "corrective_action", action)
            g.add_edge(rca_id, act_id, "recommends_action", {"priority": action.get("priority")})
            target_component_id = _prefix(action.get("target_component_id"), "CMP")
            if target_component_id:
                g.add_node(target_component_id, labels["component"], {"source_key": action.get("target_component_id"), "kind": "component"})
                rel = "targets_entity" if "targets_entity" in g.relation_map else "mentions"
                g.add_edge(act_id, target_component_id, rel, {})
            linked_candidate_id = _prefix(action.get("linked_candidate_id"), "CAND")
            if linked_candidate_id:
                g.add_node(linked_candidate_id, labels["causal_factor"], {"candidate_key": action.get("linked_candidate_id")})
                g.add_edge(act_id, linked_candidate_id, "addresses_causal_factor", {})

    return g.as_lists()


# ---------------------------------------------------------------------------
# Ingest
# ---------------------------------------------------------------------------

def build_primary_key_map(schema: Dict[str, Any]) -> Dict[str, str]:
    """Build a ``{node_label: primary_key}`` map from a (merged) TOML schema.

    Resolves each node's merge key via :func:`_node_primary_key`, so an
    explicit ``primary_key`` declaration is honoured and ``"id"`` is used as
    the default. Suitable for passing as the ``primary_keys`` argument to
    :meth:`Py2Neo.upsert_nodes_batch` / :meth:`Py2Neo.upsert_edges_batch`.

    Args:
        schema: A schema dict (or merged schema) with a ``"node"`` mapping.

    Returns:
        Mapping of node label to the property name used as its MERGE key.
    """
    return {label: _node_primary_key(spec) for label, spec in schema.get("node", {}).items()}


def build_bfo_category_map(schema: Dict[str, Any]) -> Dict[str, str]:
    """Build a ``{node_label: bfo_category}`` map from a (merged) TOML schema.

    Includes only nodes that declare a ``bfo_category`` (the tag is optional in
    the meta-schema, so a node without it is simply absent from the map).
    Suitable for passing as the ``bfo_categories`` argument to
    :meth:`Py2Neo.upsert_nodes_batch`, which adds the category as a second Neo4j
    label so cross-schema queries such as ``MATCH (n:disposition)`` work.

    Args:
        schema: A schema dict (or merged schema) with a ``"node"`` mapping.

    Returns:
        Mapping of node label to its declared ``bfo_category``; labels without a
        declared category are omitted.
    """
    return {
        label: spec["bfo_category"]
        for label, spec in schema.get("node", {}).items()
        if spec.get("bfo_category")
    }


def require_bfo_categories(
    schema: Dict[str, Any], allowed: Optional[Iterable[str]] = None
) -> None:
    """Assert that every node in *schema* carries a valid ``bfo_category``.

    The meta-schema keeps ``bfo_category`` optional so external or experimental
    schemas are not forced to carry it; this enforces the stronger contract for
    the **curated** set — every node present and drawn from the allowed
    vocabulary. Called by :meth:`KGconstruction.KG.importGraphSchemas` on each
    curated file of a batch before the batch is committed (so it also covers
    :meth:`KGconstruction.KG.loadPredefinedGraphSchemas`), not by the
    meta-schema (SCHEMA_FOLLOWUPS #2).

    Args:
        schema: A schema dict (or merged schema) with a ``"node"`` mapping.
        allowed: Iterable of permitted category values (e.g. the base
            meta-schema's ``bfo_category`` enum). When ``None``, membership is
            not checked and only presence is enforced.

    Raises:
        ValueError: if a node omits ``bfo_category``, or declares one outside
            *allowed* (when *allowed* is given). The message lists every
            offending node so one pass surfaces all problems.
    """
    allowed_set = set(allowed) if allowed is not None else None
    missing: List[str] = []
    invalid: List[str] = []
    for label, spec in schema.get("node", {}).items():
        category = spec.get("bfo_category")
        if not category:
            missing.append(label)
        elif allowed_set is not None and category not in allowed_set:
            invalid.append(f"{label}={category!r}")
    problems = []
    if missing:
        problems.append(f"missing bfo_category on node(s): {sorted(missing)}")
    if invalid:
        problems.append(
            f"bfo_category not in allowed set {sorted(allowed_set)} for: {sorted(invalid)}"
        )
    if problems:
        raise ValueError("Curated schema set bfo_category check failed - " + "; ".join(problems))


def build_relation_bounds_map(schema: Dict[str, Any]) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Build a ``{relation_type: {prop_name: {"minimum": .., "maximum": ..}}}`` map.

    Collects the numeric ``minimum`` / ``maximum`` bounds declared on relation
    properties in a (merged) TOML schema, so the ingestion path can range-check
    edge property values. Only properties that declare at least one bound are
    included; a relation with no bounded properties is absent from the map.

    Relations are list-valued after merge (one spec per declared endpoint pair);
    bounds are keyed by relation type (name), merged across endpoint pairs — the
    same bound is expected to hold for every pair sharing a relation name.

    Args:
        schema: A schema dict (or merged schema) with a ``"relation"`` mapping.

    Returns:
        Mapping of relation type to ``{prop_name: bounds}``; relation types with
        no bounded properties are omitted. Each ``bounds`` dict carries whichever
        of ``"minimum"`` / ``"maximum"`` was declared.
    """
    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    for rel_name, spec in schema.get("relation", {}).items():
        specs = spec if isinstance(spec, list) else [spec]
        for one in specs:
            for prop in one.get("relation_properties", []):
                bounds = {k: prop[k] for k in ("minimum", "maximum") if k in prop}
                if bounds:
                    out.setdefault(rel_name, {}).setdefault(prop["name"], {}).update(bounds)
    return out


def ingest_graph_toml(
    client: Py2Neo,
    nodes: List[Dict[str, Any]],
    edges: List[Dict[str, Any]],
    database: Optional[str] = None,
    primary_keys: Optional[Dict[str, str]] = None,
    bfo_categories: Optional[Dict[str, str]] = None,
    relation_bounds: Optional[Dict[str, Dict[str, Dict[str, float]]]] = None,
) -> None:
    """Bulk-upsert a node list and edge list into Neo4j.

    A thin wrapper that calls :meth:`Py2Neo.upsert_nodes_batch` followed by
    :meth:`Py2Neo.upsert_edges_batch`, skipping each call when the
    corresponding list is empty.

    Args:
        client: Active :class:`Py2Neo` connection.
        nodes: List of node dicts as returned by :func:`build_graph_from_workflow_artifacts`.
        edges: List of edge dicts as returned by :func:`build_graph_from_workflow_artifacts`.
        database: Target database name; uses the driver default when ``None``.
        primary_keys: Optional ``{label: key_name}`` merge-key map (e.g. from
            :func:`build_primary_key_map`); defaults to ``"id"`` per label.
        bfo_categories: Optional ``{label: bfo_category}`` map (e.g. from
            :func:`build_bfo_category_map`); adds the category as a second node
            label. Labels absent from the map get no second label.
        relation_bounds: Optional ``{rel_type: {prop: {min/max}}}`` map (e.g. from
            :func:`build_relation_bounds_map`); edge property values outside a
            declared bound are rejected at ingestion.
    """
    if nodes:
        client.upsert_nodes_batch(
            nodes, db=database, primary_keys=primary_keys, bfo_categories=bfo_categories
        )
    if edges:
        client.upsert_edges_batch(
            edges, db=database, primary_keys=primary_keys, relation_bounds=relation_bounds
        )
