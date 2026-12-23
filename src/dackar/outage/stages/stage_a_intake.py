"""
Stage A — Activity Intake Processor.

Responsibilities:
    1. Clean and normalize the raw activity description.
    2. Expand abbreviations and shorthand using the nuclear abbreviation dictionary.
    3. Run the NER pipeline to extract component, system, action, failure-mode,
       tag-ID, WO-reference, and CR-reference entities.
    4. Resolve extracted entity mentions to canonical component / system IDs.
    5. Classify the emergence type (discovery, scope_expansion,
       regulatory_driven, schedule_optimization).  The former name
       truly_unplanned is accepted as an alias of discovery.
    6. Detect regulatory constraints (TS surveillance, NRC commitment, CAP
       commitment, hold points, ALARA).
    7. Compute data quality score and unknown abbreviation rate.

Output schema: outage/schemas/activity_intake_result.json

Reuse targets:
    outage_uncertainty.preprocessing.cleaners          → _clean_description()
    outage_uncertainty.preprocessing.abbreviations     → _expand_abbreviations()
    outage_uncertainty.preprocessing.nuclear_abbreviations
    outage_uncertainty.preprocessing.label_mapper      → _classify_labels()
    outage_uncertainty.preprocessing.feature_builder
    RCA.ner.hybrid_ner.pipeline.HybridNERPipeline      → _run_ner()
    RCA.ner.spacy_annotator.SpacyAnnotator             → _run_ner() (temporal, measurements)
    RCA.ner.entity_normalizer.EntityNormalizer         → _resolve_references()
"""
from __future__ import annotations

import logging
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

LOGGER = logging.getLogger(__name__)

JsonDict = Dict[str, Any]

# ---------------------------------------------------------------------------
# Module-level imports for preprocessing — tried once at import time so that
# _clean_description() and _expand_abbreviations() don't re-try on every call.
# ---------------------------------------------------------------------------
try:
    from dackar.outage.outage_uncertainty.preprocessing.cleaners import (
        ComponentIdRemover as _ComponentIdRemover,
        TextacyPreprocessor as _TextacyPreprocessor,
        IdentityTransform as _IdentityTransform,
    )
    _CLEANERS_AVAILABLE = True
except ImportError:
    _CLEANERS_AVAILABLE = False

try:
    from dackar.outage.outage_uncertainty.preprocessing.abbreviations import (
        AbbreviationResolver as _AbbreviationResolver,
    )
    _ABBR_RESOLVER_AVAILABLE = True
except ImportError:
    _ABBR_RESOLVER_AVAILABLE = False

# ---------------------------------------------------------------------------
# Module-level keyword sets for rule-based classifiers
# ---------------------------------------------------------------------------

# Emergence type: regulatory_driven.
# Acronyms are matched CASE-SENSITIVELY so the common word "cap" (e.g. "end
# cap") is not mistaken for the CAP acronym; phrases are case-insensitive.
# Applied to raw text (see _classify_emergence_type), consistent with the
# case-sensitive acronym patterns in _REGULATORY_PATTERNS.
_REGULATORY_ACRONYMS_RE = re.compile(
    r"\b(TS\s*[\d.]+|LCO\s*[\d.]+|NRC|ALARA|CAP|10\s*CFR)\b"
)
_REGULATORY_PHRASES_RE = re.compile(
    r"\b(technical\s+specification|limiting\s+condition"
    r"|corrective\s+action\s+program|surveillance"
    r"|operability\s+determination|hold\s+point|quality\s+hold"
    r"|mode\s+change|entry\s+condition)\b",
    re.IGNORECASE,
)


def _match_regulatory_keyword(raw_text: str, expanded_text: Optional[str] = None):
    """Return the first regulatory keyword match, or None.

    Acronyms (TS/LCO/NRC/ALARA/CAP/10 CFR) are matched CASE-SENSITIVELY on the
    RAW text, so the common word "cap" is not mistaken for the CAP acronym and
    uppercased acronyms are not lost to lower-casing.  Phrases are matched
    case-insensitively on the EXPANDED text, so abbreviation expansion is
    preserved (e.g. "ts" → "technical specification", "surv" → "surveillance").
    When no expanded text is supplied, phrases fall back to the raw text.
    """
    phrase_text = expanded_text if expanded_text is not None else raw_text
    return _REGULATORY_ACRONYMS_RE.search(raw_text) or _REGULATORY_PHRASES_RE.search(phrase_text)

# NER group ids (from RCA/ner/data/group-schema.json) denoting a physical
# component or asset/system — the mentions worth normalising against the
# failure-mode KG via EntityNormalizer.
_PHYSICAL_LABEL_GROUPS = frozenset({
    "G1_PHYSICAL_COMPONENT",
    "G2_PHYSICAL_ASSET_SYSTEM",
})

# Emergence type: scope_expansion — typically tied to an existing WO
_SCOPE_KEYWORDS_RE = re.compile(
    r"\b(additional\s+scope|add\s+scope|scope\s+(change|expansion|addition)"
    r"|additional\s+work|extend\s+scope|supplemental|augment"
    r"|while\s+we\s+(have|are)|while\s+in\s+the\s+area|opportunistic)\b",
    re.IGNORECASE,
)

# Emergence type: schedule_optimization — no failure language
_SCHEDULE_OPT_KEYWORDS_RE = re.compile(
    r"\b(reschedule|advance\s+schedule|pull\s+(ahead|in)|optimize\s+schedule"
    r"|schedule\s+(change|optimization|advancement)"
    r"|move\s+up|pull\s+forward)\b",
    re.IGNORECASE,
)

# Emergence types.  ``discovery`` is the paper's DISCOVERY category; it
# replaces the former name ``truly_unplanned``, which is still accepted.
EMERGENCE_TYPES = (
    "discovery",
    "scope_expansion",
    "regulatory_driven",
    "schedule_optimization",
    "unknown",
)
_EMERGENCE_TYPE_ALIASES = {
    "truly_unplanned": "discovery",
    # The paper's short labels for the last two categories.
    "regulatory": "regulatory_driven",
    "optimization": "schedule_optimization",
}


def normalize_emergence_type(value: Any) -> Optional[str]:
    """Return the canonical emergence type for ``value``, or None.

    Case-insensitive; spaces and hyphens read as underscores, so the paper's
    labels (``DISCOVERY``, ``SCOPE EXPANSION``, ``REGULATORY``,
    ``OPTIMIZATION``) are accepted, and the former name ``truly_unplanned``
    maps to ``discovery``.

    Args:
        value: An emergence type from a source record, in any case.

    Returns:
        One of ``EMERGENCE_TYPES``, or None for an empty or unrecognized value.
    """
    if value is None:
        return None
    key = re.sub(r"[\s\-]+", "_", str(value).strip().lower())
    if not key:
        return None
    key = _EMERGENCE_TYPE_ALIASES.get(key, key)
    return key if key in EMERGENCE_TYPES else None


# Emergence type: discovery — degradation / failure language
_DEGRADATION_KEYWORDS_RE = re.compile(
    r"\b(leak(ing)?|failure|failed|failing|damage[d]?|degraded|degradation"
    r"|broken|inoperable|inoperability|abnormal|emergency|corrective"
    r"|deficiency|defect|unusual|unexpected|unplanned|discovery|finding"
    r"|alarm|trip(ped)?|spurious|vibration|noise|smoke|sparks?|crack[s]?)\b",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Regex patterns for entity extraction
# ---------------------------------------------------------------------------

# Instrument/equipment tag IDs: up to 4 uppercase letters, hyphen, 2–7 digits,
# optional trailing letter  (e.g. PT-1234, MOV-4567A, 1A-RHR-PP-003)
_TAG_ID_RE = re.compile(
    r"\b(?:[0-9][A-Z]-)?[A-Z]{1,4}-\d{2,7}[A-Z]?\b"
)

# Work-order references: WO or WC, optional separator, 4+ digits
_WO_REF_RE = re.compile(r"\bW[OC]\s*[-#]?\s*(\d{4,})\b", re.IGNORECASE)

# Condition-report references: CR, optional separator, 4+ digits
_CR_REF_RE = re.compile(r"\bCR\s*[-#]?\s*(\d{4,})\b", re.IGNORECASE)

# Unknown-abbreviation candidates: isolated ALL-CAPS tokens of 2–8 characters
_ABBR_CANDIDATE_RE = re.compile(r"\b[A-Z]{2,8}\b")

# Common English words that happen to be all-caps after normalisation — not abbreviations
_COMMON_CAPS = frozenset([
    "IN", "IS", "IT", "TO", "OF", "ON", "AS", "AT", "BE", "BY", "DO",
    "GO", "HE", "IF", "ME", "MY", "NO", "OR", "SO", "UP", "US", "WE",
    "AND", "ARE", "BUT", "CAN", "FOR", "GET", "HAS", "HAD", "HIM", "HIS",
    "HOW", "ITS", "LET", "NOT", "NOW", "OLD", "OUR", "OUT", "OWN", "PUT",
    "SAY", "SHE", "THE", "TOO", "TWO", "USE", "WAS", "WAY", "WHO", "WHY",
    "WITH", "WILL", "FROM", "HAVE", "THAT", "THIS", "WHEN", "WERE", "THEY",
    "BEEN", "INTO", "SOME", "THEN", "THAN", "ALSO", "EACH", "MOST",
    "OVER", "SUCH", "TAKE", "THEM", "WELL", "WHAT",
])

# ---------------------------------------------------------------------------
# Regulatory constraint detection patterns
# Each tuple: (compiled_pattern, driver_type, defer_prohibited)
# ---------------------------------------------------------------------------

# Regulatory driver patterns, split the same way as the emergence-classifier
# keyword matcher so both methods apply ONE consistent rule:
#   * ACRONYM patterns are case-sensitive and matched on the RAW text (so the
#     uppercase acronym is required and survives the cleaner's lower-casing;
#     'cap' the word never matches the CAP acronym).
#   * PHRASE patterns are case-insensitive and matched on the EXPANDED text, so
#     abbreviation expansion ('ts' → 'technical specification', 'surv' →
#     'surveillance') still reaches them.
# Each tuple: (compiled_pattern, driver_type, defer_prohibited).
_REGULATORY_ACRONYM_PATTERNS: List[Tuple[re.Pattern, str, bool]] = [
    (re.compile(r"\bTS\s*[\d.]+\b"), "ts_surveillance", True),
    (re.compile(r"\bLCO\s*[\d.]+\b"), "ts_surveillance", True),
    (re.compile(r"\bNRC\b"), "nrc_commitment", True),
    (re.compile(r"\b10\s*CFR\b"), "nrc_commitment", True),
    (re.compile(r"\bALARA\b"), "alara_constraint", False),
    (re.compile(r"\bCAP\b"), "cap_commitment", False),
]
_REGULATORY_PHRASE_PATTERNS: List[Tuple[re.Pattern, str, bool]] = [
    (re.compile(r"\btechnical\s+specification\b", re.IGNORECASE),
     "ts_surveillance", True),
    (re.compile(r"\blimiting\s+condition\s+for\s+operation\b", re.IGNORECASE),
     "ts_surveillance", True),
    (re.compile(r"\bsurveillance\b", re.IGNORECASE),
     "ts_surveillance", True),
    (re.compile(r"\boperability\s+determination\b", re.IGNORECASE),
     "license_basis_inspection", True),
    (re.compile(r"\bhold\s+point\b", re.IGNORECASE),
     "hold_point", True),
    (re.compile(r"\bmode\s+(change|entry|exit)\b", re.IGNORECASE),
     "other", True),
]
# Back-compat alias: the full set (used where the acronym/phrase split is not
# needed, and by any external importer).
_REGULATORY_PATTERNS: List[Tuple[re.Pattern, str, bool]] = (
    _REGULATORY_ACRONYM_PATTERNS + _REGULATORY_PHRASE_PATTERNS
)

# ---------------------------------------------------------------------------
# Execution mode flag patterns
# Each flag maps to a frozenset of keyword patterns (case-insensitive).
# Matched against the expanded description in _extract_execution_mode_flags().
# These flags are strong predictors of duration variance (disrupted-execution
# pool) and feed the mixture_weight computation in Stage D.
# ---------------------------------------------------------------------------

_RP_HOLD_PATTERNS = re.compile(
    r"\b("
    r"rp\s+hold|radiation\s+protection\s+hold|radiological\s+hold|"
    r"rad\s+hold|hp\s+hold|alara\s+hold|stay\s+time|dose\s+rate\s+limit|"
    r"radiation\s+survey\s+required|ew\s+permit"
    r")\b",
    re.IGNORECASE,
)

_SCAFFOLD_PATTERNS = re.compile(
    r"\b("
    r"scaffold|scaffolding|staging\s+platform|erect\s+scaffold|"
    r"access\s+platform|temporary\s+platform|work\s+platform\s+erect"
    r")\b",
    re.IGNORECASE,
)

_CLEARANCE_PATTERNS = re.compile(
    r"\b("
    r"clearance|e\s*/\s*m\s+clearance|electrical\s+clearance|"
    r"mechanical\s+clearance|lock\s*out|lockout|tagout|loto|"
    r"isolation\s+clearance|equipment\s+isolation"
    r")\b",
    re.IGNORECASE,
)

_VENDOR_PATTERNS = re.compile(
    r"\b("
    r"vendor|oem|original\s+equipment\s+manufacturer|"
    r"specialist\s+contractor|factory\s+rep(?:resentative)?|"
    r"manufacturer\s+rep(?:resentative)?|technical\s+representative|"
    r"tech\s+rep|field\s+service\s+engineer"
    r")\b",
    re.IGNORECASE,
)

# Source confidence mapping (from activity source_system field).
# Keys are lowercase (Stage A normalises source_system via .lower() before lookup).
# Schema enum values: P6 → "p6", CMMS → "cmms", CAP → "cap", manual, other, maximo, sap, primavera.
_SOURCE_CONFIDENCE: Dict[str, float] = {
    "maximo": 0.90,    # IBM Maximo CMMS — structured WO/PM records, high field completeness
    "primavera": 0.85, # Oracle Primavera P6 — schedule-native, reliable timestamps
    "p6": 0.85,        # P6 alias (schema canonical uppercase → lowercased)
    "sap": 0.85,       # SAP PM module — structured, but field mapping varies by plant
    "cmms": 0.80,      # Generic CMMS export — structured but system unknown
    "cap": 0.70,       # Corrective Action Program record — narrative-heavy, less structured
    "manual": 0.55,    # Human-entered; higher error rate and abbreviation density
    "other": 0.40,     # Unknown source type
    "unknown": 0.40,   # source_system field absent or not recognised
}


@dataclass
class ActivityIntakeConfig:
    """Configuration for Stage A."""

    ner_generator_mode: str = "anchored_np"
    """NER pipeline generator mode. One of: gazetteer_only, anchored_np, full_np.
    anchored_np is the recommended default (precision/recall balance)."""

    np_score_threshold: float = 0.65
    """Minimum score for noun-phrase NER candidates."""

    unknown_abbreviation_rate_warning: float = 0.25
    """Fraction of unresolved tokens above which downstream NER results are
    flagged as unreliable (WBS exit criterion 4.7)."""

    abbreviation_dict_path: Optional[Path] = None
    """Path to the plant-specific abbreviation dictionary (CSV or JSON).
    Falls back to the built-in nuclear abbreviations if None."""

    taxonomy_rules_path: Optional[Path] = None
    """Path to custom taxonomy rules (YAML/JSON).
    Merged on top of DEFAULT_TAXONOMY_RULES if provided."""

    gazetteer_path: Optional[Path] = None
    """Path to the gazetteer Excel file for HybridNERPipeline."""

    regulatory_keywords_path: Optional[Path] = None
    """Path to a pipe-delimited file of supplementary regulatory patterns.
    Each non-comment line: <regex_pattern>|<driver_type>|<defer_prohibited>
    Patterns are unioned with the built-in _REGULATORY_PATTERNS set at
    construction time.  Use this for plant-specific TS numbers or local
    program acronyms not covered by the default vocabulary."""

    entity_normalizer_token_overlap_threshold: float = 0.60
    """Minimum Jaccard token-overlap score for EntityNormalizer phase-1 match."""


class ActivityIntakeProcessor:
    """Concrete Stage A implementation.

    All NLP backends are injected to keep this class testable without a live
    model or dictionary file.  Pass None to defer injection until a backend
    is available; calls to process() will raise NotImplementedError.

    Args:
        config: Stage configuration.
        text_cleaner: Callable or object with a clean(text) → str method.
                      Use outage_uncertainty.preprocessing.cleaners.TextCleaner.
        abbreviation_expander: Callable or object with an expand(text) → str method.
                               Use outage_uncertainty.preprocessing.abbreviations.AbbreviationExpander.
        ner_pipeline: HybridNERPipeline instance from RCA.ner.hybrid_ner.pipeline.
                      Must be pre-built with the outage gazetteer and schema.
        spacy_annotator: SpacyAnnotator from RCA.ner.spacy_annotator.
        entity_normalizer: EntityNormalizer from RCA.ner.entity_normalizer.
        label_mapper: TaskLabelMapper from outage_uncertainty.preprocessing.label_mapper.
    """

    def __init__(
        self,
        config: Optional[ActivityIntakeConfig] = None,
        *,
        text_cleaner=None,
        abbreviation_expander=None,
        ner_pipeline=None,
        spacy_annotator=None,
        entity_normalizer=None,
        label_mapper=None,
    ) -> None:
        self.config = config or ActivityIntakeConfig()
        self.text_cleaner = text_cleaner
        self.abbreviation_expander = abbreviation_expander
        self.ner_pipeline = ner_pipeline
        self.spacy_annotator = spacy_annotator
        self.entity_normalizer = entity_normalizer
        self.label_mapper = label_mapper

        # Fallback cleaning chain — used when text_cleaner is not injected.
        # Built once at init time from the preprocessing module so that
        # _clean_description() has no conditional import logic.
        if _CLEANERS_AVAILABLE:
            self._fallback_id_remover = _ComponentIdRemover()
            self._fallback_preprocessor = _TextacyPreprocessor()
        else:
            self._fallback_id_remover = None  # plain whitespace collapse below
            self._fallback_preprocessor = None

        # Supplementary regulatory patterns loaded from config.regulatory_keywords_path.
        # Each non-blank, non-comment line must be pipe-delimited:
        #   <regex_pattern>|<driver_type>|<defer_prohibited>
        # where defer_prohibited is "true" or "false" (case-insensitive).
        # Lines prefixed with "#" are treated as comments and skipped.
        # Patterns are unioned with _REGULATORY_PATTERNS at detection time.
        self._supplementary_regulatory_patterns: List[Tuple[re.Pattern, str, bool]] = (
            self._load_supplementary_regulatory_patterns()
        )

        # Fallback abbreviation resolver — used when abbreviation_expander is not injected.
        if _ABBR_RESOLVER_AVAILABLE:
            abbr_file = (
                str(self.config.abbreviation_dict_path)
                if self.config.abbreviation_dict_path
                else None
            )
            self._fallback_abbr_resolver = _AbbreviationResolver(abbreviations_file=abbr_file)
        else:
            self._fallback_abbr_resolver = None  # passthrough below

    # ── Protocol method ───────────────────────────────────────────────────────

    def process(
        self,
        emergent_activity: JsonDict,
        run_context: JsonDict,
    ) -> JsonDict:
        """Execute Stage A for one emergent activity.

        Returns:
            ActivityIntakeResult artifact conforming to
            outage/schemas/activity_intake_result.json.
        """
        run_id: str = run_context["run_id"]
        activity_id: str = emergent_activity["activity_id"]
        LOGGER.debug("Stage A processing activity %s (run=%s)", activity_id, run_id)

        raw = emergent_activity.get("raw_description", "")

        normalized = self._clean_description(raw)
        expanded, abbr_rate = self._expand_abbreviations(normalized)
        entities = self._run_ner(expanded, emergent_activity, raw_text=raw)
        (
            resolved_components,
            resolved_systems,
            resolved_wos,
            resolved_crs,
            resolved_failure_modes,
        ) = self._resolve_references(entities, emergent_activity)
        discipline, task_family, component_family = self._classify_labels(
            expanded, entities
        )
        emergence_type, emergence_confidence, emergence_rationale = (
            self._classify_emergence_type(emergent_activity, entities, expanded, raw_text=raw)
        )
        has_regulatory, regulatory_drivers = self._detect_regulatory_constraints(
            emergent_activity, entities, expanded, raw_text=raw
        )
        execution_flags = self._extract_execution_mode_flags(expanded)
        dq_score = self._compute_data_quality(emergent_activity, entities, abbr_rate)
        lco_expires_at, hours_to_action_level, lco_clock_status = self._compute_lco_clock(
            emergent_activity, run_context
        )

        return {
            "activity_id": activity_id,
            "run_id": run_id,
            "generated_at": run_context.get("started_at", ""),
            # N1: signal NLP preprocessing mode so downstream consumers and
            # analyst UIs can warn when description cleaning is degraded.
            "preprocessing_available": _CLEANERS_AVAILABLE,
            "emergence_type": emergence_type,
            "emergence_type_confidence": emergence_confidence,
            "emergence_type_rationale": emergence_rationale,
            "has_regulatory_constraint": has_regulatory,
            "regulatory_drivers": regulatory_drivers,
            # Licensing safety classification carried through from the intake
            # record (not NER-derived).  Defaults to "unknown" when the source
            # record did not supply it, so downstream fail-closed logic has a
            # definite value rather than a missing field.
            "safety_classification": (
                emergent_activity.get("safety_classification") or "unknown"
            ),
            "execution_mode_flags": execution_flags,
            "normalized_description": normalized,
            "expanded_description": expanded if expanded != normalized else None,
            "extracted_entities": entities,
            "resolved_component_ids": resolved_components,
            "resolved_system_ids": resolved_systems,
            "resolved_work_order_ids": resolved_wos,
            "resolved_cr_ids": resolved_crs,
            "resolved_failure_mode_ids": resolved_failure_modes,
            "discipline": discipline,
            "task_family": task_family,
            "component_family": component_family,
            "data_quality_score": dq_score,
            "unknown_abbreviation_rate": abbr_rate,
            # M1: TS/LCO action-level clock fields.
            # lco_clock_status: "not_applicable" | "unknown" | "expired" |
            #                   "critical" | "urgent" | "normal"
            # X2: lco_number forwarded so Stage G can display it in the clock
            # warning prefix (e.g. "LCO 3.5.1 — 14.0 h remaining").
            "lco_number": emergent_activity.get("lco_number"),
            "lco_action_level_expires_at": lco_expires_at,
            "hours_to_action_level": hours_to_action_level,
            "lco_clock_status": lco_clock_status,
            "provenance": {
                "generated_by": self.__class__.__name__,
                "run_id": run_id,
                "ner_pipeline_version": None,
                "taxonomy_version": None,
                "abbreviation_dict_version": None,
            },
        }

    # ── Private step methods ──────────────────────────────────────────────────

    def _compute_lco_clock(
        self,
        emergent_activity: JsonDict,
        run_context: JsonDict,
    ) -> Tuple[Optional[str], Optional[float], str]:
        """Compute the TS/LCO action-level countdown clock fields.

        M1 fix: surfaces the remaining time before an LCO action-level deadline
        so the outage manager has the single most time-critical piece of
        information immediately, rather than having to look it up manually.

        Returns:
            (lco_action_level_expires_at, hours_to_action_level, lco_clock_status)

            lco_action_level_expires_at — ISO datetime passed through from
                emergent_activity["lco_action_level_expires_at"], or None.
            hours_to_action_level       — float hours between reference_time and
                expiry; negative means the action level has already expired.
                None when the expiry timestamp is unavailable.
            lco_clock_status — one of:
                "not_applicable" — active_lco falsy AND no lco_action_level_expires_at
                "unknown"        — active_lco=True but no expiry timestamp; the LCO
                                   clock is running but the deadline was not supplied
                "expired"        — hours_to_action_level < 0
                "critical"       — 0 ≤ hours < 4   (immediate management action required)
                "urgent"         — 4 ≤ hours < 24  (same shift action required)
                "normal"         — hours ≥ 24       (deadline is beyond current shift)

        Reference time priority:
            run_context["started_at"] > emergent_activity["detection_timestamp"]
            > datetime.now(UTC)
        """
        expires_iso: Optional[str] = emergent_activity.get("lco_action_level_expires_at")
        active_lco: bool = bool(emergent_activity.get("active_lco"))

        # No LCO involvement at all
        if not expires_iso and not active_lco:
            return None, None, "not_applicable"

        # Active LCO but no expiry timestamp provided — clock running, unknown deadline
        if not expires_iso:
            LOGGER.warning(
                "M1: active_lco=True for activity %s but lco_action_level_expires_at "
                "not provided — cannot compute hours_to_action_level",
                emergent_activity.get("activity_id", "?"),
            )
            return None, None, "unknown"

        # Parse expiry timestamp
        expires_dt = self._parse_iso(expires_iso)
        if expires_dt is None:
            LOGGER.warning(
                "M1: lco_action_level_expires_at '%s' is not a valid ISO datetime "
                "for activity %s",
                expires_iso,
                emergent_activity.get("activity_id", "?"),
            )
            return expires_iso, None, "unknown"

        # Reference time: pipeline start > detection timestamp > now
        ref_iso: Optional[str] = (
            run_context.get("started_at")
            or emergent_activity.get("detection_timestamp")
        )
        ref_dt = self._parse_iso(ref_iso) if ref_iso else None
        if ref_dt is None:
            ref_dt = datetime.now(timezone.utc)

        hours_remaining = round((expires_dt - ref_dt).total_seconds() / 3600.0, 2)

        if hours_remaining < 0:
            status = "expired"
        elif hours_remaining < 4.0:
            status = "critical"
        elif hours_remaining < 24.0:
            status = "urgent"
        else:
            status = "normal"

        return expires_iso, hours_remaining, status

    @staticmethod
    def _parse_iso(iso_str: Optional[str]) -> Optional[datetime]:
        """Parse an ISO-8601 string to a timezone-aware datetime.  Returns None on failure."""
        if not iso_str:
            return None
        try:
            dt = datetime.fromisoformat(iso_str)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt
        except (ValueError, TypeError):
            return None

    def _clean_description(self, raw: str) -> str:
        """Normalize whitespace, punctuation, and case.

        Uses the injected text_cleaner if available.  Falls back to
        ComponentIdRemover → TextacyPreprocessor from the preprocessing module
        (initialised once in __init__).  Does NOT run abbreviation expansion —
        that is a separate step so the abbreviation rate can be computed
        independently.
        """
        if not raw:
            return raw

        if self.text_cleaner is not None:
            # Injected cleaner may accept a plain string or an ActivityCase.
            # Try plain string first; fall back to ActivityCase wrapper.
            try:
                result = self.text_cleaner.clean(raw)
                if isinstance(result, str):
                    return result
                return getattr(result, "cleaned_description", raw) or raw
            except TypeError:
                pass

        # Use preprocessing module components (initialised at __init__ time).
        if self._fallback_id_remover is not None:
            text = self._fallback_id_remover.transform(raw)
            text = self._fallback_preprocessor.transform(text)
            return text

        # Last-resort: collapse whitespace only (preprocessing module absent).
        return re.sub(r"\s+", " ", raw).strip()

    def _expand_abbreviations(self, text: str) -> Tuple[str, float]:
        """Expand nuclear abbreviations and return (expanded_text, unknown_rate).

        unknown_rate: fraction of ALL-CAPS candidate tokens in the *original*
        text that remain unresolved (still ALL-CAPS) after expansion.
        Values > config.unknown_abbreviation_rate_warning trigger analyst
        review flag (WBS exit criterion 4.7).

        Uses the injected abbreviation_expander if available.  Falls back to
        AbbreviationResolver with the built-in NUCLEAR_OUTAGE_ABBREVIATIONS dict.
        """
        if not text:
            return text, 0.0

        # Collect ALL-CAPS candidate tokens in the pre-expansion text
        pre_caps = [
            t for t in _ABBR_CANDIDATE_RE.findall(text) if t not in _COMMON_CAPS
        ]

        # Expand
        if self.abbreviation_expander is not None:
            expanded = self.abbreviation_expander.transform(text)
        elif self._fallback_abbr_resolver is not None:
            expanded = self._fallback_abbr_resolver.transform(text)
        else:
            expanded = text  # preprocessing module absent — passthrough

        # Compute unknown rate: candidates still ALL-CAPS after expansion
        if not pre_caps:
            return expanded, 0.0

        post_caps = {
            t for t in _ABBR_CANDIDATE_RE.findall(expanded) if t not in _COMMON_CAPS
        }
        unresolved = sum(1 for t in pre_caps if t in post_caps)
        abbr_rate = unresolved / len(pre_caps)

        if abbr_rate > self.config.unknown_abbreviation_rate_warning:
            LOGGER.warning(
                "High unknown abbreviation rate %.2f (>%.2f) — NER results may be unreliable",
                abbr_rate,
                self.config.unknown_abbreviation_rate_warning,
            )

        return expanded, round(abbr_rate, 4)

    def _run_ner(
        self, text: str, emergent_activity: JsonDict, raw_text: Optional[str] = None
    ) -> List[JsonDict]:
        """Extract named entities from the activity description.

        Returns a list of entity dicts conforming to the extracted_entities
        array in activity_intake_result.json.

        Extraction layers (applied in order, results merged):
            1. Regex patterns for tag IDs, WO references, CR references — run on
               the RAW description (``raw_text``), because ComponentIdRemover in
               the cleaning stage strips exactly those identifiers from the
               expanded text, so running regex on the expanded text would find
               nothing.
            2. HybridNERPipeline (if injected) for component, action, failure-mode
               entities via gazetteer + anchored NP generators (on expanded text).
            3. SpacyAnnotator (if injected) for temporal references and measurements.

        Each entity dict has keys: entity_id, text, entity_type, start, end,
        source, confidence.
        """
        entities: List[JsonDict] = []

        # ── Layer 1: regex extraction (always runs) ───────────────────────────
        # Run on the raw description so stripped tag/WO/CR identifiers are seen.
        regex_text = raw_text if raw_text is not None else text
        for match in _TAG_ID_RE.finditer(regex_text):
            entities.append(_make_entity(
                text=match.group(),
                entity_type="tag_id",
                start=match.start(),
                end=match.end(),
                source="regex",
                confidence=0.95,
                offset_basis="raw_description",
            ))

        for match in _WO_REF_RE.finditer(regex_text):
            entities.append(_make_entity(
                text=match.group(),
                entity_type="work_order_reference",
                start=match.start(),
                end=match.end(),
                source="regex",
                confidence=0.95,
                offset_basis="raw_description",
            ))

        for match in _CR_REF_RE.finditer(regex_text):
            entities.append(_make_entity(
                text=match.group(),
                entity_type="condition_report_reference",
                start=match.start(),
                end=match.end(),
                source="regex",
                confidence=0.95,
                offset_basis="raw_description",
            ))

        # ── Layer 2: HybridNERPipeline (injected) ────────────────────────────
        # The real RCA pipeline exposes run(Document) -> PipelineResult, whose
        # .entities are ResolvedSpan dataclasses (start/end/text/labels/groups).
        if self.ner_pipeline is not None:
            try:
                from dackar.RCA.ner.hybrid_ner.models import Document
                doc = Document(doc_id=emergent_activity.get("activity_id", "intake"), text=text)
                result = self.ner_pipeline.run(doc)
                for span in getattr(result, "entities", []):
                    label = span.labels[0] if getattr(span, "labels", None) else "unknown"
                    group = span.groups[0] if getattr(span, "groups", None) else None
                    entities.append(_make_entity(
                        text=span.text,
                        entity_type=label,
                        start=span.start,
                        end=span.end,
                        source="hybrid_ner",
                        confidence=_span_confidence(span),
                        label_group=group,
                        offset_basis="normalized_description",
                    ))
            except Exception:  # noqa: BLE001
                LOGGER.warning(
                    "HybridNERPipeline.run() failed; skipping pipeline entities",
                    exc_info=True,
                )

        # ── Layer 3: SpacyAnnotator (injected) ───────────────────────────────
        # The real SpacyAnnotator.annotate(text) returns a SpacyAnnotationResult
        # dataclass, not a list of dicts.  Only its `measurements` entries carry
        # an entity_type/text (temporal/location refs are offset-less strings),
        # so those are the items surfaced into extracted_entities; offsets are
        # recovered by locating the surface text.
        if self.spacy_annotator is not None:
            try:
                spacy_result = self.spacy_annotator.annotate(text)
                for meas in getattr(spacy_result, "measurements", []):
                    surface = meas.get("text", "")
                    pos = text.find(surface) if surface else -1
                    entities.append(_make_entity(
                        text=surface,
                        entity_type=meas.get("entity_type", "measurement"),
                        start=pos if pos >= 0 else 0,
                        end=(pos + len(surface)) if pos >= 0 else 0,
                        source="spacy",
                        confidence=0.75,
                        offset_basis="normalized_description",
                    ))
            except Exception:  # noqa: BLE001
                LOGGER.warning(
                    "SpacyAnnotator.annotate() failed; skipping spacy entities",
                    exc_info=True,
                )

        LOGGER.debug("Stage A NER: extracted %d entities", len(entities))
        return entities

    def _resolve_references(
        self,
        entities: List[JsonDict],
        emergent_activity: JsonDict,
    ) -> Tuple[List[str], List[str], List[str], List[str], List[str]]:
        """Resolve entity mentions to canonical IDs.

        Returns (component_ids, system_ids, work_order_ids, cr_ids,
        failure_mode_ids).

        Resolution strategy:
            - Pass-through known IDs from emergent_activity (highest confidence).
            - Collect WO/CR regex matches from extracted entities.
            - EntityNormalizer (if injected) for physical component/asset NER
              mentions (token-overlap → LLM fallback).  It indexes failure
              modes, so it yields the owning component_id plus a failure-mode id.
        """
        # ── Pass-through known IDs from the intake record ─────────────────────
        comp_ids: List[str] = []
        sys_ids: List[str] = []
        wo_ids: List[str] = []
        cr_ids: List[str] = []
        fm_ids: List[str] = []

        if emergent_activity.get("known_component_id"):
            comp_ids.append(emergent_activity["known_component_id"])
        if emergent_activity.get("known_system_id"):
            sys_ids.append(emergent_activity["known_system_id"])
        if emergent_activity.get("work_order_id"):
            wo_ids.append(str(emergent_activity["work_order_id"]))
        if emergent_activity.get("condition_report_id"):
            cr_ids.append(str(emergent_activity["condition_report_id"]))

        # ── Collect regex-extracted references ────────────────────────────────
        for ent in entities:
            if ent["entity_type"] == "work_order_reference":
                wo_val = ent["text"]
                if wo_val not in wo_ids:
                    wo_ids.append(wo_val)
            elif ent["entity_type"] == "condition_report_reference":
                cr_val = ent["text"]
                if cr_val not in cr_ids:
                    cr_ids.append(cr_val)

        # ── EntityNormalizer for component / failure-mode mentions ────────────
        # NER entity_type is a schema label id (e.g. "ast_mech", "syst"), never
        # the literal "component"/"system"/"equipment"; filter on the entity's
        # group id instead.  Physical component/asset-system groups are the ones
        # worth normalising against the failure-mode KG.
        if self.entity_normalizer is not None:
            component_mentions = [
                ent for ent in entities
                if ent.get("label_group") in _PHYSICAL_LABEL_GROUPS
            ]
            for mention in component_mentions:
                try:
                    # EntityNormalizer.normalize(surface_form, entity_type="")
                    # returns a NormResult; the token-overlap threshold is a
                    # constructor arg, not a per-call argument.  The normalizer
                    # indexes FAILURE MODES, so canonical_id is an fm_id and
                    # component_id is the owning component ("" when the failure
                    # mode has none) — canonical_id is never a system id.
                    normalized = self.entity_normalizer.normalize(
                        mention["text"],
                        entity_type=mention.get("entity_type", ""),
                    )
                    component_id = getattr(normalized, "component_id", None)
                    fm_id = getattr(normalized, "canonical_id", None)
                    method = getattr(normalized, "method", "none")
                    if method != "none":
                        if component_id and component_id not in comp_ids:
                            comp_ids.append(component_id)
                        # Keep the failure-mode id in its own list, not in
                        # resolved_system_ids (which Stage D uses for retrieval);
                        # an fm_id is not a system.
                        if fm_id and fm_id not in fm_ids:
                            fm_ids.append(fm_id)
                except Exception:  # noqa: BLE001
                    LOGGER.warning(
                        "EntityNormalizer failed for mention '%s'",
                        mention["text"],
                        exc_info=True,
                    )

        return comp_ids, sys_ids, wo_ids, cr_ids, fm_ids

    def _classify_labels(
        self,
        text: str,
        entities: List[JsonDict],
    ) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        """Classify discipline, task_family, component_family.

        Returns (discipline, task_family, component_family).

        Uses the injected label_mapper (TaskLabelMapper) via an ActivityCase
        wrapper when available.  Falls back to direct pattern iteration over
        label_mapper._patterns if ActivityCase cannot be imported, or returns
        (None, None, None) if no label_mapper is injected.
        """
        if self.label_mapper is None:
            return None, None, None

        # Attempt to use the injected TaskLabelMapper via ActivityCase wrapper
        try:
            from dackar.outage.outage_uncertainty.domain.activity import ActivityCase
            activity = ActivityCase.__new__(ActivityCase)
            object.__setattr__(activity, "raw_description", text)
            object.__setattr__(activity, "cleaned_description", text)
            object.__setattr__(activity, "discipline", None)
            object.__setattr__(activity, "task_family", None)
            object.__setattr__(activity, "component_family", None)
            result = self.label_mapper.map(activity)
            return (
                getattr(result, "discipline", None),
                getattr(result, "task_family", None),
                getattr(result, "component_family", None),
            )
        except (ImportError, TypeError, AttributeError):
            pass

        # Fallback: iterate _patterns directly (avoids ActivityCase dependency)
        try:
            inferred: Dict[str, str] = {}
            for pattern, labels in self.label_mapper._patterns:
                if pattern.search(text):
                    inferred.update(labels)
            return (
                inferred.get("discipline"),
                inferred.get("task_family"),
                inferred.get("component_family"),
            )
        except AttributeError:
            LOGGER.debug("label_mapper has no _patterns attribute; skipping label classification")
            return None, None, None

    def _classify_emergence_type(
        self,
        emergent_activity: JsonDict,
        entities: List[JsonDict],
        text: str,
        raw_text: Optional[str] = None,
    ) -> Tuple[str, float, Optional[str]]:
        """Classify the emergence type of this activity.

        Returns (emergence_type, confidence, rationale).

        Rule priority (highest to lowest):
            1. regulatory_driven  — TS/NRC/LCO/ALARA/CAP keyword match, or
                                    explicit regulatory fields in intake record.
            2. scope_expansion    — scope-language keywords AND an existing WO
                                    is referenced (expanding known work).
            3. schedule_optimization — schedule-change language, no failure terms.
            4. discovery          — default; degradation / failure language, or
                                    no other rule matched.

        An explicit ``emergence_type`` on the intake record is normalized with
        normalize_emergence_type (case, spaces and the truly_unplanned alias);
        an unrecognized value is ignored and the rules above classify instead.

        Args:
            text: the expanded (abbreviation-resolved) description; regulatory
                PHRASE patterns and the scope/schedule/degradation keyword
                matches run against this.
            raw_text: the original raw description; regulatory ACRONYM patterns
                match case-sensitively against this. Falls back to ``text`` when
                not provided.
        """
        # Use the lowercase text for keyword matching
        text_lower = text.lower()

        # Check for explicit emergence type in the intake record (highest trust)
        explicit = emergent_activity.get("emergence_type")
        normalized = normalize_emergence_type(explicit)
        if normalized and normalized != "unknown":
            rationale = "explicitly provided in intake record"
            if explicit != normalized:
                rationale += f" as {explicit!r}"
            return normalized, 1.0, rationale
        if explicit and normalized is None:
            LOGGER.warning(
                "Stage A: unrecognized emergence_type %r in intake record; "
                "classifying from the description instead.", explicit,
            )

        # ── Rule 1: regulatory_driven ─────────────────────────────────────────
        # Acronyms match case-sensitively on raw text ('CAP' the acronym, not the
        # word 'cap'); phrases match on the expanded text so abbreviation
        # expansion ('ts' → 'technical specification') still reaches them.  Same
        # split and case rules as _detect_regulatory_constraints.
        reg_match = _match_regulatory_keyword(
            raw_text if raw_text is not None else text, expanded_text=text
        )
        if reg_match:
            return (
                "regulatory_driven",
                0.85,
                f"regulatory keyword matched: '{reg_match.group()}'",
            )
        # Also check structured regulatory fields in the intake record
        if (
            emergent_activity.get("technical_specification_reference")
            or emergent_activity.get("nrc_commitment_number")
            or emergent_activity.get("lco_number")
        ):
            return (
                "regulatory_driven",
                0.90,
                "structured regulatory reference fields populated in intake record",
            )

        # ── Rule 2: scope_expansion ───────────────────────────────────────────
        has_existing_wo = (
            bool(emergent_activity.get("work_order_id"))
            or any(e["entity_type"] == "work_order_reference" for e in entities)
        )
        scope_match = _SCOPE_KEYWORDS_RE.search(text)
        if scope_match and has_existing_wo:
            return (
                "scope_expansion",
                0.80,
                f"scope language '{scope_match.group()}' with existing WO reference",
            )
        # Scope keyword alone (no existing WO) is weaker
        if scope_match:
            return (
                "scope_expansion",
                0.60,
                f"scope language '{scope_match.group()}' detected (no WO reference)",
            )

        # ── Rule 3: schedule_optimization ────────────────────────────────────
        sched_match = _SCHEDULE_OPT_KEYWORDS_RE.search(text)
        degrad_match = _DEGRADATION_KEYWORDS_RE.search(text)
        if sched_match and not degrad_match:
            return (
                "schedule_optimization",
                0.75,
                f"schedule-optimization language '{sched_match.group()}' without failure terms",
            )

        # ── Rule 4: discovery (default) ──────────────────────────────────────
        if degrad_match:
            return (
                "discovery",
                0.80,
                f"degradation/failure keyword '{degrad_match.group()}' detected",
            )

        # Default: insufficient signal → discovery with low confidence
        return (
            "discovery",
            0.45,
            "no strong classification signal; defaulting to discovery",
        )

    def _extract_execution_mode_flags(self, text: str) -> JsonDict:
        """Detect execution mode conditions from the expanded work description.

        These four flags are strong predictors of duration variance — tasks
        that require radiation protection holds, scaffold erection, equipment
        clearances, or vendor/OEM support consistently run longer and more
        variably than routine tasks.  They feed the mixture_weight computation
        in Stage D (disrupted-execution pool weighting).

        Pattern matching is intentionally conservative: a flag is set only when
        a specific keyword or phrase is found, not inferred from absence.

        Returns a dict with boolean values for each flag:
            has_rp_hold          — radiation protection hold or ALARA constraint
            requires_scaffold    — scaffold erection or temporary access platform
            has_clearance        — electrical/mechanical clearance or LOTO
            is_vendor_supported  — OEM/vendor/manufacturer representative involved

        These map directly to the corresponding fields on ActivityCase and are
        persisted into the HistoricalAnalogs artifact so Stage D can weight
        the extended (disrupted) duration pool appropriately.
        """
        if not text:
            return {
                "has_rp_hold": False,
                "requires_scaffold": False,
                "has_clearance": False,
                "is_vendor_supported": False,
            }

        return {
            "has_rp_hold":         bool(_RP_HOLD_PATTERNS.search(text)),
            "requires_scaffold":   bool(_SCAFFOLD_PATTERNS.search(text)),
            "has_clearance":       bool(_CLEARANCE_PATTERNS.search(text)),
            "is_vendor_supported": bool(_VENDOR_PATTERNS.search(text)),
        }

    def _load_supplementary_regulatory_patterns(
        self,
    ) -> List[Tuple[re.Pattern, str, bool]]:
        """Load plant-specific regulatory patterns from config.regulatory_keywords_path.

        File format — pipe-delimited, one entry per line::

            # comment lines are ignored
            TS\s*3\.4\.\d+|technical_specification|true
            MAINT-HOLD|custom_hold_point|true
            ALARA\s+review|alara_requirement|false

        Fields:
            regex_pattern   — Python regex string (re.IGNORECASE applied)
            driver_type     — driver_type label written to the artifact
            defer_prohibited — "true" / "false"

        Invalid lines are skipped with a WARNING.  Returns [] when the path
        is not configured or the file cannot be read.
        """
        path = self.config.regulatory_keywords_path
        if not path:
            return []
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            LOGGER.warning(
                "Stage A: could not read regulatory_keywords_path %s: %s", path, exc
            )
            return []

        patterns: List[Tuple[re.Pattern, str, bool]] = []
        for lineno, raw_line in enumerate(text.splitlines(), start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("|")
            if len(parts) != 3:
                LOGGER.warning(
                    "Stage A: regulatory_keywords_path line %d malformed "
                    "(expected 3 pipe-delimited fields, got %d): %r",
                    lineno, len(parts), line,
                )
                continue
            raw_pattern, driver_type, defer_str = (p.strip() for p in parts)
            defer_prohibited = defer_str.lower() == "true"
            try:
                compiled = re.compile(raw_pattern, re.IGNORECASE)
            except re.error as exc:
                LOGGER.warning(
                    "Stage A: regulatory_keywords_path line %d invalid regex %r: %s",
                    lineno, raw_pattern, exc,
                )
                continue
            patterns.append((compiled, driver_type, defer_prohibited))

        LOGGER.debug(
            "Stage A: loaded %d supplementary regulatory pattern(s) from %s",
            len(patterns), path,
        )
        return patterns

    def _detect_regulatory_constraints(
        self,
        emergent_activity: JsonDict,
        entities: List[JsonDict],
        text: str,
        raw_text: Optional[str] = None,
    ) -> Tuple[bool, List[JsonDict]]:
        """Identify regulatory constraints that restrict deferral.

        Returns (has_regulatory_constraint, regulatory_drivers).

        Args:
            text: the expanded (abbreviation-resolved) description; phrase
                patterns match against this.
            raw_text: the original raw description; acronym patterns match
                case-sensitively against this. Falls back to ``text`` when not
                provided (older call sites).

        Sources checked in order:
            1. Structured regulatory fields in emergent_activity
               (technical_specification_reference, nrc_commitment_number, lco_number).
            2. Acronym patterns (TS/LCO/NRC/10 CFR/ALARA/CAP) matched
               case-sensitively on the RAW text, and phrase patterns
               (technical specification, surveillance, operability determination,
               hold point, …) matched case-insensitively on the EXPANDED text —
               the same split and case rules as the emergence classifier.
            3. Supplementary patterns from config.regulatory_keywords_path
               (treated as phrases), unioned with the built-in set.

        Every driver includes: driver_id, driver_type, matched_text,
        defer_prohibited, source.
        """
        drivers: List[JsonDict] = []
        seen_types: set = set()

        def _add_driver(
            driver_type: str,
            matched_text: str,
            defer_prohibited: bool,
            source: str,
        ) -> None:
            if driver_type not in seen_types:
                seen_types.add(driver_type)
                drivers.append({
                    "driver_id": f"REG::{driver_type}::{uuid.uuid4().hex[:6]}",
                    "driver_type": driver_type,
                    "matched_text": matched_text,
                    "defer_prohibited": defer_prohibited,
                    "source": source,
                })

        # ── Structured fields ─────────────────────────────────────────────────
        if emergent_activity.get("technical_specification_reference"):
            _add_driver(
                "ts_surveillance",
                str(emergent_activity["technical_specification_reference"]),
                defer_prohibited=True,
                source="intake_record_field",
            )
        if emergent_activity.get("nrc_commitment_number"):
            _add_driver(
                "nrc_commitment",
                str(emergent_activity["nrc_commitment_number"]),
                defer_prohibited=True,
                source="intake_record_field",
            )
        if emergent_activity.get("lco_number"):
            _add_driver(
                "ts_surveillance",
                str(emergent_activity["lco_number"]),
                defer_prohibited=True,
                source="intake_record_field",
            )

        # ── Text pattern matching (built-in + supplementary) ──────────────────
        # Same split and case rules as the emergence classifier
        # (_match_regulatory_keyword): acronyms match case-sensitively on the RAW
        # text; phrases match case-insensitively on the EXPANDED text so
        # abbreviation expansion ('ts' → 'technical specification') is preserved.
        # Supplementary (plant-config) patterns are treated as phrases.
        raw = raw_text if raw_text is not None else text
        expanded = text
        acronym_patterns = _REGULATORY_ACRONYM_PATTERNS
        phrase_patterns = _REGULATORY_PHRASE_PATTERNS + self._supplementary_regulatory_patterns

        for pattern, driver_type, defer_prohibited in acronym_patterns:
            match = pattern.search(raw)
            if match:
                _add_driver(driver_type, match.group(),
                            defer_prohibited=defer_prohibited, source="text_pattern")
        for pattern, driver_type, defer_prohibited in phrase_patterns:
            match = pattern.search(expanded)
            if match:
                _add_driver(driver_type, match.group(),
                            defer_prohibited=defer_prohibited, source="text_pattern")

        has_regulatory = bool(drivers)
        return has_regulatory, drivers

    def _compute_data_quality(
        self,
        emergent_activity: JsonDict,
        entities: List[JsonDict],
        abbr_rate: float,
    ) -> float:
        """Compute a composite [0, 1] data quality score for this intake record.

        Composite formula (weights sum to 1.0):
            0.35 × field_completeness   — description length, timestamps,
                                          component_id, source fields
            0.25 × ner_yield            — entity count relative to description tokens
            0.25 × abbreviation_clarity — 1.0 − abbr_rate
            0.15 × source_confidence    — source system reliability tier

        All sub-scores are clamped to [0, 1] before weighting.
        """
        # ── Field completeness ────────────────────────────────────────────────
        completeness_score = 0.0
        checks = [
            bool(emergent_activity.get("raw_description", "").strip()),    # has description
            len(emergent_activity.get("raw_description", "")) >= 20,       # non-trivial length
            bool(emergent_activity.get("detection_timestamp")              # has timestamp
                 or emergent_activity.get("actual_start")),
            bool(emergent_activity.get("known_component_id")              # component identified
                 or emergent_activity.get("known_system_id")),
            bool(emergent_activity.get("work_order_id")                    # WO or CR linked
                 or emergent_activity.get("condition_report_id")),
            bool(emergent_activity.get("source_system")),                  # source system known
        ]
        completeness_score = sum(checks) / len(checks)

        # ── NER yield ─────────────────────────────────────────────────────────
        desc = emergent_activity.get("raw_description", "")
        token_count = len(desc.split())
        if token_count > 0:
            # Expected ~1 entity per 5–8 tokens in a typical activity description
            raw_yield = len(entities) / max(token_count / 6.0, 1.0)
            ner_yield = min(1.0, raw_yield)
        else:
            ner_yield = 0.0

        # ── Abbreviation clarity ──────────────────────────────────────────────
        abbr_clarity = max(0.0, 1.0 - abbr_rate)

        # ── Source confidence ─────────────────────────────────────────────────
        source_system = str(emergent_activity.get("source_system", "unknown")).lower()
        source_conf = _SOURCE_CONFIDENCE.get(source_system, _SOURCE_CONFIDENCE["unknown"])

        dq_score = (
            0.35 * completeness_score
            + 0.25 * ner_yield
            + 0.25 * abbr_clarity
            + 0.15 * source_conf
        )
        return round(min(1.0, max(0.0, dq_score)), 4)


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------

_DEFAULT_NER_CONFIDENCE = 0.7


def _span_confidence(span: Any) -> float:
    """Best available confidence for a HybridNER ResolvedSpan.

    ``ResolvedSpan.provenance`` has no top-level ``score`` key — it is
    ``{"sources": [SourceHit.__dict__, ...], "selected_by": ...}`` (or
    ``{"split_from": ...}``).  Take the max ``score`` across the source hits
    when present; otherwise fall back to the default prior.
    """
    prov = getattr(span, "provenance", None) or {}
    scores = [
        s["score"] for s in prov.get("sources", [])
        if isinstance(s, dict) and s.get("score") is not None
    ]
    if scores:
        try:
            return float(max(scores))
        except (TypeError, ValueError):
            pass
    return _DEFAULT_NER_CONFIDENCE


def _make_entity(
    *,
    text: str,
    entity_type: str,
    start: int,
    end: int,
    source: str,
    confidence: float,
    label_group: Optional[str] = None,
    offset_basis: Optional[str] = None,
) -> JsonDict:
    """Construct a standardised entity dict for the extracted_entities array.

    ``offset_basis`` records which text the start/end offsets index
    ("raw_description" for regex entities, "normalized_description" for NER/
    spaCy entities), since regex runs on the raw text and NER on the expanded
    text.
    """
    entity = {
        "entity_id": f"ENT::{entity_type}::{uuid.uuid4().hex[:6]}",
        "text": text,
        "entity_type": entity_type,
        "start": start,
        "end": end,
        "source": source,
        "confidence": round(confidence, 4),
    }
    if label_group is not None:
        entity["label_group"] = label_group
    if offset_basis is not None:
        entity["offset_basis"] = offset_basis
    return entity


