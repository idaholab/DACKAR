# Plant data to dashboard: a structured pipeline (working plan)

**Created:** 2026-12-04 · local planning doc, to iterate on
**Decisions so far:** see section 13 (Chroma keeps text; Neo4j for the KG; YAML profiles; notebooks
stay as the exploration tool; LLM-drafted issue names, reviewed by a person; one plant at a time).
**What this is:** the first workflow of the general knowledge platform, and the first implementation
of its access protocol (section 3).
**Builds on:** `../sep_29/cross_project_analysis.md` (the platform design: stores, ingestion pipeline,
interaction model, access protocol), `../sep_29/platform_design_notes.md` (ingest gate, canonical IDs,
store roles; local, not in the repository), `../sep_29/KG_ARCHITECTURE_NOTES.md` (local), and the two
analyses done so far:
- **CWS** (circulating water system): `RCA/diagrams/sep_11/` stages 1 to 11, `showtell_dashboard.html`.
- **eSOMS** (a utility's operator logs): `RCA/diagrams/esoms/` notebooks, `esoms_ner.py`, `esoms_causal.py`,
  `build_esoms_dashboard.py`.

---

## 1. Goal

Given a set of raw data from one plant, produce **one dashboard** through four fixed steps:

1. **Parse and ingest:** raw files of known types and formats, checked against a data contract.
2. **Store:** each record goes to the knowledge graph (KG), Chroma, or both, by fixed rules.
3. **Analyze:** DACKAR methods and the methods built for the two analyses run in a set order. Each
   writes its findings as a saved artifact.
4. **Present:** the dashboard is assembled from the findings.

**In scope:** a structured, repeatable path, with clear inputs and outputs at each step, that a person
runs and checks step by step.

**Out of scope for now:** full automation, live connections to plant databases, a server or web app,
agents.

## 2. Assessment

The direction is right, and most of the parts exist. The two analyses are the best possible test
cases, because they are so different:

| | CWS | eSOMS |
|---|---|---|
| Sources | work orders, condition reports, outage reports, operator logs, equipment master, topology, sensor anomalies | operator logs only |
| Equipment identity | resolved to an equipment master and a topology | equipment IDs found in free text; no master |
| Dates | per source, uneven | every entry dated |
| Scale | about 9,000 records | 1.4 million entries, 390,000 distinct |
| Strongest analyses | cross-source corroboration, topology, co-occurrence | semantic recurrence, work-order threads, equipment IDs, stated causes |

Five points shape the design:

1. **Each analysis declares what it needs, and runs only when that is present.** The same pipeline
   has to handle a plant that sends six data types and a plant that sends one. Corroboration needs
   sensors and a topology; work-order threads need work-order numbers in the text; recurrence needs
   dates. An analysis whose inputs are missing is skipped, and the dashboard says so. This is the
   central idea, and it already exists in small form in the sep_11 stages (the graceful skip when a
   module or file is absent).
2. **Each dashboard panel declares the finding it reads.** The dashboard is then a list of panels
   whose findings exist, not a hand-written page per plant. Both current dashboards were written by
   hand, and both are about 600 lines of HTML template.
3. **Plant-specific knowledge moves into configuration.** A lot of the eSOMS work is word lists and
   regular expressions tuned by reading the data: the problem filter, the negation rules, the issue
   labels, the not-equipment terms ("cap", "alarm"), the tag shapes, the outcome groups. In a
   pipeline these become a **plant profile** (one config file per plant), not code. Keeping them out
   of the code also keeps plant-specific content out of the public DACKAR repository.
4. **Some steps need a person, and the plan should say where.** Issue labels were written by reading
   the clusters. Thresholds (similarity 0.90, 6 months) were set by reading pairs. Drop lists came from
   reading the top terms. The structured approach should keep these as explicit **review points**,
   each with a review file (as the eSOMS notebooks already do), rather than pretend they are automatic.
5. **Reuse the platform design already written.** The platform drafts already settle the ingest
   gate, minting of a canonical ID, the KG and Chroma roles, one write path with a journal, and the
   provenance envelope. This plan uses those decisions rather than making new ones (section 3), and
   sends back the few new rules it needs.

**Risks:**
- **Building a framework before it is needed.** Mitigation: the first milestone is to regenerate the
  eSOMS dashboard through the new structure, and nothing is built that this doesn't need.
- **Proprietary text in Chroma** (decided: keep it). The Chroma store therefore holds plant text: it
  stays local, in the run folder, git-ignored, like the eSOMS caches today. This matches
  `cross_project_analysis.md` (Chroma is the content layer); the older line in
  `platform_design_notes.md` ("persist annotations and spans, not the text") is superseded and should
  be updated.
- **Two plans drifting apart.** Anything this plan decides at platform level is written back into
  `cross_project_analysis.md` (section 3c).
- **Clashing with the blocked ingest consolidation.** `cross_project_analysis.md` §6c holds ingest
  consolidation until the licensing merge lands. This plan's ingest therefore covers tabular exports
  only (CSV, Excel, Parquet) and leaves PDF and DOCX parsing to the licensing parsers after the merge.
- **Overbuilding the protocol.** Only what this workflow needs is built (section 3b).
- **Neo4j was not used in either analysis.** CWS built KG node and edge tables as a dry run, and
  eSOMS used no KG. DACKAR's `Py2Neo` wrapper already has `upsert_nodes_batch` and
  `upsert_edges_batch`, which match the `GraphSink` contract, so the write path exists. Two needs
  follow: a running Neo4j database for real runs (Neo4j Desktop is installed on this machine; no
  database was running on 2026-12-04), and an in-memory stand-in behind the same contract so tests
  run without one.
- **Scale in Neo4j.** eSOMS has 390,000 distinct entries. One node per distinct entry is fine for
  Neo4j, but loading should use the batch upserts and be resumable.
- **Runtime.** eSOMS embedding took about 45 minutes and causal extraction 72 minutes. Every expensive
  step needs a cache keyed by content, so reruns only process new or changed records.

## 3. Relation to the knowledge platform

### 3a. This is the platform's first workflow

`cross_project_analysis.md` describes a general platform shared by RCA, outage and licensing:
- three stores (the KG as the identity and relation spine, Chroma as the content layer, and later an
  LLM wiki);
- an ingestion pipeline (parse, classify against a schema, populate the stores, analyze through APIs);
- a catalog of workflows that a user picks, parameterizes and reviews;
- an access protocol through which engines read and write the stores.

None of it is built beyond the two seam drafts (`persistence.py`, `validation.py`, both untracked). This
plan is the first concrete instance:

| Platform concept | In this plan |
|---|---|
| Ingestion steps 1 to 3 (parse, classify, populate) | step 1, ingest (section 6), and step 2, store (section 7) |
| Ingestion step 4 (analyze through APIs) | step 3, the methods (section 8) |
| Workflow in the catalog | "plant dashboard" is workflow 1; its parameters are the manifest and the plant profile; its artifact is the dashboard |
| Domain pack (schemas, source configs, ontology profile, analytics config) | the data contract plus one plant profile; a plant profile is a domain pack for one plant |
| Platform layer 6 (presentation) | step 4, the panel registry (section 9) |
| Human in the loop | the review points (section 8), which extend the platform's model (3c) |

### 3b. The access protocol: the minimum this workflow needs

Every store write in this workflow goes through the protocol's three write intents (§5c of the
platform notes). No method writes Neo4j or Chroma directly.

| Intent | What it writes | Used by |
|---|---|---|
| `persist(canonical_object)` | a canonical concept: a log entry, a work order, an equipment item. Mints or reuses `canonical_id`; fans out to Neo4j (node, no text) and Chroma (text, embedding) | ingest (step 1) |
| `assert_relation(from_id, relation, to_id, attrs, producer)` | a relation between existing concepts: an entry mentions equipment; two entries are similar; an entry belongs to an issue. A rerun of the same producer replaces its earlier output | methods A4, A5, A9, A11, A15 |
| `save_artifact(run_id, name, payload)` | a run output: a findings file, a review file, the dashboard | every method; step 4 |

Reads use `retrieve` (Chroma) and `graph_query` (Neo4j through `Py2Neo.query`); `get` is not needed yet.

**Built in a minimal form:**
- **The three write intents,** over two adapters: Neo4j through `Py2Neo.upsert_nodes_batch` and
  `upsert_edges_batch`, and Chroma through DACKAR's Chroma store; plus an in-memory stand-in for both,
  so tests run without a database.
- **The write journal,** as a local append-only file in the run folder. Each `persist` and
  `assert_relation` is logged, applied to both stores, and marked done when both confirm; a rerun
  replays unfinished entries. Writes are idempotent (keyed by `canonical_id`, or by endpoints, relation
  and producer), so replay is safe.
- **The gate:** relation names and node types must be declared in the KG schemas; endpoints must exist.
- **The envelope** on every derived write (below).

**Not built:** agents, the wiki, `get`, access control, cross-plant anything.

**The envelope.** Every `assert_relation` and every derived property carries:
- `producer`: method and version, for example `ner-tagshape-v1`;
- `run_id`;
- `origin`: `deterministic`, `model` or `human`;
- `confidence`: a value with its basis named.

The bases this workflow produces, from the two analyses:

| Basis | Example |
|---|---|
| `exact_id` | equipment ID matched against an equipment master |
| `tag_shape` | equipment ID found in free text by its written shape |
| `rule_ner` | equipment type or failure term from the OPM entity ruler |
| `similarity` | two entries linked by embedding similarity, with the score |
| `model_asserted` | a stated cause from the LLM extractor; a drafted issue name |
| `human_confirmed` | an issue name edited by a person; a reviewed drop list |

### 3c. New rules this plan proposes back to the platform

These come from the two analyses. **Agreed 2026-12-04** and written into `cross_project_analysis.md`
as §2f.

1. **Provisional equipment.** The platform assumes an equipment list or an MBSE model exists. eSOMS had
   neither: equipment IDs were found in free text. Proposal:
   - an ID found in text becomes a **provisional equipment node** (`status: provisional`, basis
     `tag_shape`), with the description operators write next to it as an attribute;
   - when an equipment list arrives, a provisional node that matches a listed ID is merged into it,
     keeping its edges; one that matches nothing stays provisional;
   - CWS already had a version of this (`alias_unresolved` nodes in `stage67_kg_ingest`).

   This sharpens the platform's existing rule that a full model must keep the ID list's node ids:
   provisional nodes must also keep theirs when merged.
2. **Derived concepts.** Some analyses create new concepts rather than relations: a recurring-issue
   cluster (A9), a work-order thread (A7). These fit neither `persist` (a canonical concept from a
   source) nor `assert_relation` (a link between existing concepts). Proposal: write them with
   `persist`, with `origin: deterministic` or `model`, a `producer`, and a `canonical_id` minted from
   the producer and the sorted member ids. A rerun with the same members gives the same id; when the
   members change, the producer replaces its earlier output, as for relations.
3. **Review points inside a workflow.** The platform puts people at the two ends of a workflow
   (choosing it, reviewing its artifact). Both analyses needed people in the middle: tuning the problem
   filter, the drop lists, the thresholds and the issue names. Proposal: a workflow may declare review
   points; at each, it writes a review file and stops; the person's edits go into the plant profile (or
   as `human_confirmed` writes), and the workflow resumes from that point.
4. **Capability declarations.** Each method declares the data it needs, and is skipped, with the reason
   reported, when that data is missing. This is what lets the workflow catalog tell a user what a
   workflow can do with a given plant's data.

## 4. What exists, by step

| Step | DACKAR (general) | Built for CWS | Built for eSOMS |
|---|---|---|---|
| Parse | `RCA/doc_parsers`, `RCA/cmms_integration`, `RCA/cap_integration` | `stage1_preprocess.load_raw` (column names supplied) | parquet reader in each notebook |
| Validate | `RCA/schemas/*.json`, `RCAArtifactValidator`, `knowledge_platform/validation.py` (gate) | | |
| Clean text | `text_processing.Preprocessing` | `stage1_preprocess` | normalization in `esoms_recurrence` rc07 (dates, times, numbers, work orders masked) |
| Profile | | | `esoms_profile.ipynb`, `esoms_site_comparison.ipynb` |
| Filter to problems | | | `esoms_recurrence` rc05 (problem words, negation, titles, templates, monitoring) |
| Entities (NER) | OPM entity ruler, `pipelines/*Entity` | `stage2_ner` | `esoms_ner.clean_entities` (lowercase, drop lists, variant merge) |
| Equipment identity | `RCA/kg` entity resolution | `stage3_resolve` (alias table, equipment master), `topology_refresh` | `esoms_ner.find_tags` (tag shapes, descriptions) |
| Hedging, epistemics | `ConjectureEntity`, `RCA/doc_extraction/epistemics` | `stage4_epistemics` | `esoms_ner.add_flags` (extra hedges, schedule words) |
| Causes | `causal/CausalSentence` | `stage5_causal`, `stage5_llm_causal` | `esoms_causal` (scope, cache, outcome groups) |
| Embeddings, similarity | `RCA/storage/chroma_store`, `RCA/equipment_similarity` | `doc_similarity` | `esoms_recurrence` rc08 to rc12 (embed, link, group, rank) |
| Cross-reference threads | | | `esoms_wo_threads.ipynb` |
| KG build | `knowledge_graph` schemas and workflows | `stage67_kg_ingest` (dry run), `stage6_mbse_v31` | |
| Discovery | `RCA/cross_pattern`, `RCA/log_pattern_recognition`, `RCA/pm_compliance` | `stage8_discovery` (axes 2, 3, 4, 5, 7), `stage8_writeback` | `esoms_ner.summarize`, `tag_summary` |
| Dashboard | | `stage11_present` | `build_esoms_dashboard` |
| Store seams | `knowledge_platform/persistence.py` (`Retriever`, `RecordSink`, `ArtifactSink`, `GraphSink`) | | |

## 5. The pipeline at a glance

```
raw files + manifest
  1. INGEST     parse, map columns, check the contract, mint canonical IDs    -> canonical records
  2. STORE      persist each record: Neo4j node (no text) + Chroma (text)      -> Neo4j, Chroma, journal
  3. ANALYZE    run the methods in order; each checks its inputs first;     -> relations (assert_relation),
                write relations and derived concepts through the protocol      findings/<method>.json
  4. PRESENT    pick panels whose findings exist; render one HTML page        -> dashboard.html (save_artifact)
```

One **run folder** holds everything for one plant and one run: the manifest, the plant profile, the
canonical records, the stores, the findings, the review files, and the dashboard. Rerunning a step
reads the previous step's outputs from that folder.

## 6. Step 1: raw data types and formats (draft)

The first deliverable is a **data contract**: the data types the pipeline accepts, the format of
each, and the columns it needs. A plant supplies files plus a **manifest** that says which file is
which type and maps the plant's column names to the contract's.

### 6a. Data types

| Type | What it is | Seen in | Needed by |
|---|---|---|---|
| `operator_log` | shift log entries | CWS (OSL), eSOMS | recurrence, threads, NER, hedging, causes |
| `work_order` | maintenance work orders | CWS | threads, equipment history, repair and recurrence |
| `condition_report` | condition or corrective-action reports | CWS | causes, epistemics, corroboration |
| `outage_report` | outage or event reports | CWS | causes, corroboration |
| `equipment_master` | equipment list (ID, type, system, name) | CWS | equipment identity, topology |
| `topology` | system and equipment connections (MBSE or edge list) | CWS | corroboration, network analysis |
| `sensor_anomaly` | detected anomalies with time and sensor | CWS | corroboration, timing |
| `alarm_log` | alarm and annunciator events | (schema exists) | timing, alarm sequences |
| `pm_schedule` | preventive maintenance plan and history | (schema exists) | PM compliance |

Only `operator_log`, `work_order`, `condition_report`, `outage_report` and `equipment_master` are needed
for the first two acceptance tests (section 12). The rest stay in the contract but are not built until
a plant sends them.

### 6b. File formats

- **Accepted:** CSV (UTF-8), Excel (`.xlsx`, one sheet per type or a named sheet), Parquet.
- **Later:** PDF and text reports through `RCA/doc_parsers` (CWS outage reports were already tables).
- **One type per file or sheet.** A file mixing types is split by the plant or rejected.

### 6c. Columns (draft contract)

Every record type needs:

| Field | Required | Notes |
|---|---|---|
| `source_id` | yes, or a minted hash | the plant's own record number, kept as given |
| `date` | yes for anything time-based | one timestamp; date-only is allowed |
| `site` | yes when more than one unit or site | a site or unit code, for example unit 1 or 2 |
| `text` | yes for text types | the narrative; may be several columns joined in a stated order |
| `equipment_ref` | optional | a structured equipment ID if the source has one |
| other fields | optional | kept as attributes (status, priority, entry type, flags) |

Type-specific required fields, for example:
- `work_order`: `source_id`, open date, status; a close date when available.
- `equipment_master`: equipment ID, type, system; name optional.
- `sensor_anomaly`: sensor ID, start time; end time and score optional.

### 6d. Ingestion constraints (the gate)

A record passes the gate only if:
1. its type is declared in the manifest and its required fields are mapped;
2. dates parse (the format is stated in the manifest, or detected and reported);
3. its `source_id` is unique within its type, or a deterministic hash is minted;
4. text is not empty after cleaning (empty-text records are kept for counts, not for text analysis).

The gate also:
- **Normalizes known quirks, and says so.** Examples from eSOMS: flags stored as "1."/"0."; codes
  padded with spaces; work-order numbers zero-padded at one site.
- **Mints a canonical ID** `{source_type}:{doc_type}:{source_id}` (as in the platform notes) and keeps
  the raw ID. For log entries with no source record number, the ID is minted from the content hash and
  the timestamp, so the same entry logged twice is two records with one shared text.
- **Assigns identity only.** Finding equipment or entities inside a record is not done at ingest; it is
  an analysis step (A4, A5), as the platform's ingestion rules require. Each record keeps a pointer to
  its raw file and row.
- **Counts exact repeats** without dropping them. eSOMS was 72% repeated text: the counts use every
  entry, while the text analyses read each distinct text once.
- **Writes an ingest report:** records read, passed, rejected (with reasons), quirks found, and date
  range per type. It is the first review point.

## 7. Step 2: storage routing (draft)

All writes go through the protocol (section 3b). The routing below is what `persist` and
`assert_relation` fan out to; no method chooses a store.

| What | Written by | Neo4j | Chroma | Artifacts |
|---|---|---|---|---|
| equipment from a master list | `persist` (ingest) | node, with attributes | | |
| equipment found in text | `persist` (A5), provisional | node, `status: provisional` (rule 3c-1) | | |
| topology | `persist` and `assert_relation` (ingest) | nodes and edges | | |
| documents and log entries | `persist` (ingest) | node: ID, type, date, site, attributes; **no text** | text and embedding, keyed by canonical ID | |
| entry mentions equipment, type or failure term | `assert_relation` (A4, A5) | edge, with the envelope | the entry's record gains the equipment ID | |
| two entries are similar | `assert_relation` (A9) | edge with score | | |
| issue cluster, work-order thread | `persist` (A7, A9), derived concept (rule 3c-2) | node, plus member edges | | summary |
| stated cause | `assert_relation` (A11) | edge or properties, `origin: model` | | |
| counts, rankings, review files, dashboard | `save_artifact` | | | yes |

**Rules:**
- **Neo4j holds no narrative; Chroma holds no relations,** except the reference IDs that
  `assert_relation` adds to a record so the two stores agree. They join on the canonical ID.
- **The journal keeps them in step.** A write is done only when both stores confirm it (section 3b).
- **Distinct text is embedded once.** eSOMS already caches vectors by text hash; Chroma does the same
  by canonical ID and content hash.
- **Scale.** eSOMS has 1.4 million entries and 390,000 distinct texts. Ingest uses the batch upserts,
  and the journal is written in batches, not one line per record.
- **The node and edge types come from DACKAR's KG schemas** (`knowledge_graph/schemas/*.toml`), with the
  crosswalk `stage67_kg_ingest` uses (`OPM_TO_CLASS` and the CWS label crosswalk). New types needed for
  logs (log entry, issue cluster, work-order thread) are added to the schemas, not invented in the
  pipeline; the gate rejects undeclared types.
- **Neo4j runs locally,** one database per plant (decision 7). The in-memory stand-in serves the tests.

## 8. Step 3: analytics sequence (draft)

Each method is a unit with:
- **needs:** record types, fields and other findings (rule 3c-4);
- **produces:** relations and derived concepts (through the protocol) and a findings file;
- **producer name and version,** and the **confidence basis** it writes (section 3b);
- **config** from the plant profile;
- an optional **review file:** text samples for a person, kept local.

The runner checks the needs, runs or skips, and logs which, with the reason.

| # | Method | Needs | Produces | Source today |
|---|---|---|---|---|
| A1 | Profile | any records | per-type and per-site counts, logging practice, date coverage | eSOMS profiler, site comparison |
| A2 | Clean text | text | cleaned and normalized text (kept in memory or Chroma) | `stage1_preprocess`, eSOMS rc07 |
| A3 | Problem filter | text | problem flag, event and symptom flags, monitoring flag | eSOMS rc05 (word lists into the profile) |
| A4 | Entities (NER) | A2 | equipment type, failure term and hedge entities | `stage2_ner`, `esoms_ner` |
| A5 | Equipment identity | A2; equipment master or tag shapes | document-mentions-equipment edges, recurring IDs | `stage3_resolve`, `esoms_ner.find_tags` |
| A6 | Hedging and stated causes | A2, A4 | hedged and cause-stating flags | `esoms_ner.add_flags`, `stage4_epistemics` |
| A7 | Cross-reference threads | work-order numbers in text, dates | threads, precursor candidates | `esoms_wo_threads` |
| A8 | Embeddings | A2 (A3 to choose scope) | vectors in Chroma | eSOMS rc08, `doc_similarity` |
| A9 | Semantic recurrence | A8, dates | issue clusters, ranking, recurring and monitored kinds | eSOMS rc10 to rc12 |
| A10 | Issue names | A9, local LLM | a draft short name per cluster, then the reviewed name | eSOMS `LABEL_RULES` (hand-written); decision 5 |
| A11 | Causal extraction | A6 (cause-stating), local LLM | component, cause, effect, outcome group | `stage5_llm_causal`, `esoms_causal` |
| A12 | Co-occurrence | A4 | equipment and failure pairs, with lift | `stage8` axis 3, `esoms_ner.summarize` |
| A13 | Corroboration | sensor anomalies, topology, A5 | anomaly, sensor, equipment and document chains | `stage8` axis 4 |
| A14 | Network | topology | hubs, communities, co-failing clusters | `stage8` axis 7 |
| A15 | Write back | A12, A14 | co-failing and co-occurrence clusters as derived concepts (A9 writes its own clusters) | `stage8_writeback` |

The order follows the dependencies. Expensive steps (A4, A8, A11) are cached by content hash.

**Review points** (rule 3c-3: the workflow writes a review file and stops; a person adjusts the plant
profile, or confirms items as `human_confirmed`, and the workflow resumes):
- after A1 (is the data what we think it is?);
- after A3 (is the filter dropping real problems?);
- after A4 and A5 (drop lists, tag shapes);
- after A9 and A10 (thresholds, labels).

## 9. Step 4: dashboard assembly (draft)

- **A panel registry.** Each panel names the findings it reads and has a render function. The page is
  the ordered list of panels whose findings exist.
- **A fixed frame on every page:**
  - header and headline;
  - a coverage panel (which data was read and which analyses ran or were skipped, and why);
  - the ask;
  - a method panel;
  - a footer with the privacy marking.
- **The panels come from what both dashboards already have:**
  - logging practice and work-order links (eSOMS sections 1 and 2);
  - worked example (eSOMS 3);
  - recurring and monitored issues (eSOMS 4 and 5);
  - equipment and failure (eSOMS 6, CWS axis 3);
  - recurring equipment IDs (eSOMS 6b, CWS axis 2);
  - fact or guess and stated causes (eSOMS 7 and 7b, CWS axis 5);
  - corroboration and topology (CWS axes 4 and 7).
- **Shared style and helpers:**
  - one CSS and token set;
  - one self-contained page with no external requests;
  - personnel masking applied to every sample line.
- **A "stories" panel (later).** It picks items that several analyses agree on, for example one
  boiler in the first plant. This is the cross-analysis view both dashboards lack today.

## 10. The plant profile (configuration)

One YAML file per plant, kept with the run, never in the repository if it holds plant content. In
platform terms it is the plant's part of a domain pack (section 3a); the general part (data contract,
schemas, default word lists) ships with DACKAR. It holds:
- site names, units, date formats;
- column mapping per data type (or this sits in the manifest);
- work-order and cross-reference patterns (eSOMS needed two spellings);
- equipment tag shapes and not-a-tag prefixes;
- problem, negation, template and monitoring word lists;
- NER drop lists and variant merges;
- hedge additions and schedule words;
- outcome groups for causes;
- issue label rules;
- thresholds (similarity, minimum gap, minimum months, pair minimums).

DACKAR ships general defaults; the plant profile overrides them.

## 11. Code layout (proposal)

A sibling package, off the merge-request path, as decided for the platform layer:

```
src/dackar/knowledge_platform/
  persistence.py, validation.py        (exist, untracked; sink-level drafts)
  protocol/
    intents.py       persist, assert_relation, save_artifact; retrieve, graph_query
    journal.py       append-only write journal, replay
    envelope.py      producer, run_id, origin, confidence and basis
    adapters.py      Neo4j (Py2Neo), Chroma, in-memory stand-in
  pipeline/
    contract.py      data types, required fields, manifest reading
    ingest.py        parse, map, check, mint IDs, ingest report
    methods/         one module per method A1 to A15, thin wrappers over existing code
    runner.py        dependency check, run or skip, caching, run log
    panels/          one folder per panel (markup, script, data), plus the page frame and shared CSS
  profiles/default.yaml                general defaults (no plant content)
```

The protocol sits on the existing sink-level contracts in `persistence.py` (the adapters satisfy them),
so those drafts are kept, not replaced.

The CWS and eSOMS code stays where it is. The methods import it, or move into DACKAR proper once
they are stable.

**Notebooks stay as the exploration tool** (decided). The working pattern:
- explore and tune in a notebook on real data (as with eSOMS);
- when a cell's logic is settled, move it into a method module or into DACKAR itself, and the
  notebook calls the module instead;
- the notebooks get simpler as the workflow grows, and end as thin front ends for review.

**Enhancements to feed back into DACKAR's own methods** (from the two analyses):

| DACKAR method | Enhancement found | Where it came from |
|---|---|---|
| OPM entity ruler (`build_entity_nlp`, `extractNER`) | lowercase text before matching (capitals are missed by the lemma patterns) | eSOMS NER |
| OPM entity ruler | configurable drop lists and variant merges per plant | eSOMS NER |
| `ConjectureEntity` keyword list | add shift-log hedges (suspected, appears to, may be, might, could be); separate schedule words (upcoming, anticipated) from hedges | eSOMS hedging |
| `CausalSentence` (rule-based) | on short log text it gives fragments and reversed directions; route log-type text to the LLM extractor by default | CWS and eSOMS causal tests |
| LLM causal extractor (`stage5_llm_causal`) | cache per text, resumable runs, outcome groups for log effects, component name cleanup | `esoms_causal` |
| Equipment resolution | tag-shape extraction with not-a-tag prefixes, list-entry skipping, and "description written next to the ID" | `esoms_ner.find_tags` |
| Similarity (`doc_similarity`) | semantic recurrence with a minimum gap in days, connected groups, monitoring split, ranking | eSOMS recurrence |

Each enhancement lands as its own small change with tests, on a branch, after the user's review.

## 12. Acceptance tests

1. **eSOMS first.** The pipeline, fed the eSOMS log export and its plant profile, rebuilds the
   eSOMS dashboard with the same numbers: the same problem entries, issue groups and equipment IDs. It is the simplest case: one data type, no master.
2. **CWS second.** Fed the CWS files and a CWS profile, it rebuilds the CWS dashboard's panels. This
   tests the multi-source path, the equipment master, the topology, and the skip logic in reverse
   (eSOMS lacks what CWS has).
3. **Skip test.** CWS with the sensor and topology files removed: corroboration and network panels are
   skipped and reported as skipped, and the rest still renders.
4. **Synthetic test data** for every method, as each existing module already has, so tests run
   without plant data.

## 13. Decisions

**Decided (2026-12-04):**
1. **Chroma keeps the text.** A local Chroma store holds the plant text and embeddings, in the run
   folder, git-ignored.
2. **Neo4j is the KG store**, through DACKAR's `Py2Neo` wrapper.
3. **Plant profiles are YAML.**
4. **Notebooks stay** as the exploration and review tool, simplified as their logic moves into
   modules; NER and causal improvements found in them feed back into DACKAR's methods (section 11).
5. **Issue names: a local LLM drafts, a person edits.** The recurrence step (A9) produces groups of
   similar entries; the dashboard shows each with a short name ("Pump oil leaks, oil topped up
   repeatedly"). For eSOMS these were hand-written pattern rules (`LABEL_RULES` in
   `build_esoms_dashboard.py`), which don't carry over to a new plant. Instead, A10 sends each group's
   sample entries to the local LLM (the same Ollama setup as causal extraction), which proposes a
   name. The drafts go into a review file; a person edits them, and the edits are saved in the plant
   profile keyed by the group's member entries, so they stick on rerun. A group with no reviewed name
   shows its draft, marked as a draft.
6. **This plan lives in `knowledge_platform/dec_04/`.**
7. **One plant at a time.** Each plant gets its own Neo4j database and its own Chroma store, in its run
   folder. Nothing is shared across plants, so a plant's data can be reset or deleted on its own.
   Cross-plant analysis is out of scope for now.

8. **This plan is the platform's first workflow** and the first implementation of its access protocol
   (section 3). All writes go through `persist`, `assert_relation` and `save_artifact`, with a write
   journal and the envelope.

9. **The four rules in section 3c are agreed** (provisional equipment, derived concepts, review
   points inside a workflow, capability declarations), and written into `cross_project_analysis.md`
   §2f. The superseded line in `platform_design_notes.md` is marked.

## 14. Phases (first cut)

0. **Agree the section 3c rules** with the platform notes. **Done 2026-12-04:** written into
   `cross_project_analysis.md` §2f.
1. **Contract and manifest:** data types, formats and required fields (section 6), plus a manifest
   for eSOMS and one for CWS. Check: both manifests describe the real files fully.
   **Done 2026-12-04.**
2. **Ingest gate:** parse, map, check, mint IDs, ingest report. Check: the eSOMS counts match the
   profiler. **Done for eSOMS 2026-12-04**; CWS waits for the narrative files to be confirmed.
3. **Protocol and stores:** the three write intents, the journal, the envelope, and the Neo4j, Chroma
   and in-memory adapters. Check:
   - the eSOMS records load into Neo4j and Chroma through `persist`;
   - a rerun adds nothing new;
   - a write that fails in one store is finished by journal replay;
   - the tests pass on the in-memory stand-in, without a database.
   **Done for eSOMS 2026-12-04**.
4. **Methods A1 to A12 for eSOMS,** wrapping existing code, with the plant profile. Check: acceptance
   test 1. Split in two: **4a** (A1, A3, A4, A5, A6, A12) **done 2026-12-04**; **4b** (A7,
   A8, A9, A10, A11) **done 2026-12-07**. A2 (clean text) is not needed as a separate
   method: each method that reads text cleans it as the notebooks did.
5. **Panels and page frame.** Check: the eSOMS dashboard rebuilt from findings matches today's.
   **Done 2026-12-07**: every section matches except the issue lists, which now carry
   model-drafted names (marked as drafts) and await review.
6. **CWS path:** A5 with the master, A13 to A15, the CWS panels. Check: acceptance tests 2 and 3.
   **Phases 1 to 3 done for CWS 2026-12-09:** all 11 sources (40 files) checked, ingested and loaded into
   their own Neo4j database, with every structural relation resolved. **Analysis and page done
   2026-12-09** (section 16).

## 15. Progress on the eSOMS test case (to 2026-12-09)

Phases 0 to 5 are done for eSOMS. The run's detailed results (counts, ids, issue names, timings) stay
local with the plant's files (`plants/<plant>/RESULTS.md`, git-ignored), because they come from
proprietary data. In neutral terms:

- **Phase 1, contract:** the eSOMS manifest describes every column of the export. CWS: 7 of 11
  sources checked; the 4 narrative sources wait for their files.
- **Phase 2, ingest:** every count matches the profiler. No column or combination identifies an entry,
  so ids are minted from a hash of every column, with row order as the tiebreak for exact repeats.
- **Phase 3, protocol and stores:** all records loaded into Neo4j (one database per plant) and Chroma.
  A rerun adds nothing. The journal finished two real partial failures (an embedding-server error and
  a Chroma duplicate-id rejection) by replay.
- **Phase 4, methods:** A1 to A12 run from the plant profile and reproduce the hand-built dashboard's
  numbers, method by method. Graph writes: provisional equipment and mentions (A5), issue clusters and
  membership (A9), work-order threads (A7), draft names (A10).
- **Phase 5, page:** the dashboard is rebuilt from findings alone. It matches the hand-built page
  section by section, except the issue lists, which show computed groups with model-drafted names.
- **Issue-name review (2026-12-09):** a person reviewed the drafted names from a review sheet that
  proposed a decision per issue (keep, rename, merge, exclude). Every issue row on the page now carries
  a reviewed name. Page settings added: list size per site, and a minimum span per list.

**Lessons that shape the design:**
- **Grouping on category columns changes results** (pandas returns combinations that never occur).
  Only columns that are never grouped on are stored as categories.
- **Derived ids need a key when members do not identify the concept:** the same entries can cite two
  work orders and so form two threads. `derived_id` takes a `key`.
- **Model-drafted names need a person.** Drafts were mostly good, but one came back in another
  language and some over-claimed. The method rejects non-English drafts, forbids judgments in the
  prompt, and keeps the reviewer in charge of merging and excluding issues.
- **Freeing a slot on a page brings an unreviewed item onto it.** Excluding or merging issues lets the
  next-ranked ones in. A10 drafts a few spares beyond the page's list, so each newcomer arrives with a
  marked draft; the review is done when no row on the page is still a draft.
- **An upsert never removes a property.** A node rewritten by one method keeps properties another method
  set, so a decision that removes a value (an exclusion clearing a draft name) must write the removal
  explicitly. A10 does this, and records the exclusion on the node with the reviewer's reason.
- **A second plant tests the contract, not just the code.** CWS brought what eSOMS did not have: one file
  per unit, a workbook with one sheet per year, a full export and a filtered subset of the same logs,
  record numbers that repeat in a history export, thousands of blank trailing rows, plant codes to map
  onto the schemas' lists, and structural relations. Each became a general rule (`sheets: all`,
  `member_flags`, blank-row dropping, an identical-row tiebreak, profile code maps, one node per tag).
- **Write one relation in one call.** `assert_relations` replaces a producer's earlier edges of a
  relation, so writing a relation from two files in two calls made the second delete the first. The
  load now pools every relation's edges first.
- **Records missing a required field are set aside, not forced.** A log entry with no date stays in the
  ingest records and is counted, but is not written to the graph.
- **One process per local Chroma store.** Opening a store from a second process while the load writes
  it fails inside Chroma. Progress is checked through the journal.
- **Long runs need the machine awake.** In this environment `caffeinate -i` is itself killed on start
  (signal 9, like an out-of-memory kill), which was first misread as memory pressure. Long runs go
  without it and rely on the journal to resume after a sleep.

## 16. Second plant: equipment history, corroboration, network, and one page for both plants (2026-12-09)

The second test case has an equipment list, a system model and sensor anomalies, so its page leads with
equipment rather than problems (a per-plant choice: `dashboard.panel_order`).

**Methods added or extended:**
- **A5, list match** (`equipment_ids.mode: list_match`). Operators write short equipment codes, and the
  same code names different equipment in different systems, so a code is read together with the record's
  system code and looked up in the equipment list. Documents without a system code match where they write
  the full tag, optionally prefixed by a unit number (kept on the link). Basis `exact_id`; edges go to the
  listed `element_usage` nodes (`mentions_element`, `targets_element`, `mentions`). A scope setting links
  every log entry, because in this plant the equipment history lives mostly in routine entries.
- **A13, corroboration:** each sensor anomaly traced to the equipment its variable monitors, then to
  records about that equipment within a window. Records about direct topology neighbours are counted
  separately, so "corroborated" always means the monitored equipment itself. Same-system outages in the
  window are counted.
- **A14, network:** topology hubs ranked by records about each component itself, then by degree.

**What the second test case shows (neutral terms):**
- about a third of the log entries' equipment mentions resolve to a listed component; the components that
  recur longest are the auxiliaries and the main pumps;
- pump bearing and winding temperature anomalies are backed by records on the same pump about half the
  time; environmental sensors (air and water temperature) never are, as expected;
- the work-order records available cover the main pumps only, so the most-logged auxiliaries have
  almost no work orders here. The page states this, and the ask names the missing record sets.

**One page template for both plants:** page wording (header, lead, the ask, the source) comes from the
plant profile (`dashboard.text`), with neutral defaults; headline chips, coverage rows and the method
panel are built from what actually ran; panels whose analyses did not run are dropped and listed. The
first plant's page is unchanged.

**Bugs found on the way:** several sources of one type were loaded as only the last one (an equipment
list split over two files), which hid most of the list from analysis; unit-prefixed tags were missed in
documents; the corroboration count first mixed neighbour matches with own-equipment matches.

**Not done for the second plant:** the problem view (recurrence, issue names, stated causes) needs a
plant-tuned problem filter and NER drop lists first; it was left for a later review round, by choice.

## 17. Methods made self-contained (2026-12-09)

Six methods ran code from the exploration notebooks and their helper scripts (A1b, A4, A7, A9, A10,
A11), which are not in the repository: on a fresh clone they would have failed, and the tests did not
show it because they replaced those calls with stand-ins. Their logic now lives in platform modules:

| Module | Holds | Ported from |
|---|---|---|
| `nlp/ner.py` | DACKAR's OPM entity ruler and conjecture pipe, per-run cache | the sep_11 NER stage and the eSOMS NER script |
| `nlp/causal.py` | grounded cause-effect extraction with a local model, outcome groups, per-run cache | the sep_11 causal stage and the eSOMS causal script |
| `pipeline/methods/grouping.py` | normalize, embed (vector cache), link, group, describe, rank | the recurrence notebook |
| `pipeline/methods/logs.py` | site comparison; work-order threads and the worked example | the site-comparison and thread notebooks |

The ported methods read the ingested records instead of the raw export, take every pattern from the
plant profile, and keep their caches in the plant's run folder. A11 now extracts causes itself for any
cause-stating entry not yet cached.

**Checked against the notebook results:** rerunning every first-plant method through the ported code
reproduces its findings exactly, except two deliberate differences: the equipment list gains a
"months" field, and the site comparison no longer counts distinct users (personnel ids are never
loaded). The first plant's page data differs only in that unused field; the second plant's page is
identical.

**Found on the way:**
- Each notebook had its own version of the same-named patterns (work order, event, equipment word).
  Each method keeps its own set in the profile (`threads.patterns`, `site_comparison.patterns`) so
  results are unchanged; unifying them is a later decision, since it would change the numbers.
- Issue ids were minted only in store-backed runs, so a run without the stores could not find the
  reviewed names. They are minted in every run now.
- A plant whose logs have no entry time, and a plant where nothing recurs, used to fail; both are
  handled.

**New test:** `test_end_to_end.py` ingests a small synthetic plant and runs every method in a tree
without the notebooks. It passes in a clean copy of the repository.

## 18. One command per plant (2026-12-09)

`pipeline/run.py` runs a plant folder (`manifest.yaml`, `profile.yaml`, `run/`) through the five steps
in order: check, ingest, load, analyze, present. It stops at each review point the plan lists (the
ingest report, then A1, A3, A4, A5, A9, A10), says what to look at, and writes the output under review
to `run/review/<point>.json`. The person edits the profile if needed and reruns; when the output looks
right, `--approve <point>` records it and the run goes on to the next point.

    python -m dackar.knowledge_platform.pipeline.run <plant_dir> [--approve POINT]

- **An approval covers what was seen.** It is kept in `run/state.json` as a fingerprint of the output
  at that point (run-to-run noise such as timings, cache hits and write counts left out). New data or
  a profile edit that changes the output stops the run there again; one that does not, does not.
- **Resuming.** Ingest is skipped when the manifest, the contract and the files are unchanged; load
  when the ingest and the profile settings it reads are unchanged. The analysis reruns from its first
  method each time, since methods pass large tables to each other in memory; its slow parts (NER,
  embeddings, cause extraction, name drafts) come from the run cache.
- **Stores.** Load and store writes run only when `NEO4J_URI` is set. Without it the analysis runs
  without stores: the in-memory graph does not outlive one process, and the gate refuses relations to
  nodes it cannot see.
- **The page is built from this run's findings,** not from whatever findings files are newest on disk.

The runner's unused `stop_at_review` flag became a `stop_at(method, findings)` callback, so the
runner itself stays free of any notion of approval.

**New test:** on the synthetic plant, the command stops at all seven points in order, builds the page
once all are approved, skips ingest on a rerun, and stops at A3 again after a profile edit that changes
what the filter keeps.

## 19. One folder per panel (2026-12-09)

A panel used to take edits in four places across two files: its needs in the page builder, its data in
the builder's one long function, its section in the page template, and its script further down the
same template. Section marks ("4", "6b") were written into the markup by hand. Now each panel is one
folder under `panels/`:

| File | Holds |
|---|---|
| `panel.py` | what findings it needs, its place on the page, its key in the page data, and the function that builds that data |
| `panel.html` | its section, with `{{mark}}` where the section mark goes |
| `panel.js` | its script, run in a block of its own |

`panels/page.html` is the frame (styles, header, headline, shared script helpers). The page builder
keeps only what is page-wide: the headline, coverage, page text, headline numbers and the method notes.
Adding a panel is adding a folder.

- **Section marks are numbered from the panels shown.** A panel can be a sub-section of another
  (equipment IDs under equipment terms, "6b"), marked so only when it follows that panel directly.
- **Needs are complete.** The fact-or-guess panel reads A12's counts as well as A6's but declared only
  A6; it now declares both. The panel scripts no longer share variables, so dropping one panel can no
  longer break another.
- **Checked on both plants**, rendered in a headless browser against the pages from before the change:
  the first plant's page is identical; the second plant's is identical apart from its section marks,
  which were letters and are now numbers (0 to 6). The second plant's page data also loses an
  equipment-ID table that nothing on its page showed.

## 20. Problem view for the second plant (2026-12-09)

The second plant's log covers every station system, while its page is about one system. Its problem
view (recurring problems, issue names, stated causes) reads that system's entries only.

- **The filter can be limited to part of the log** (`problem_filter.only_where: <record attribute>`):
  a distinct entry is kept only when one of its records carries that flag. Only the problem view
  narrows; equipment linking still reads every entry.
- **Word set:** the first plant's general problem and symptom words, with negated wording and zero
  readings blanked first; its plant-specific exclusions (procedure titles, status records) are not
  used. Chosen from counts (how many entries each word catches, and how many only it catches); sample
  entries per word went to a local review file for the plant owner. The words are not yet tuned
  against those samples: "low", "high" and "alarm" add the most entries and are the most likely to
  catch routine readings.
- **Wording follows the plant:** `dashboard.problem_scope` names the part of the log the problem view
  reads, for the coverage and method notes; the method note mentions status lines only when the filter
  has such a flag.
- **Found on the way:** A8 (embeddings) wrote log entries with no date, which the load had set aside;
  the gate refused them. A8 now sets them aside too, and counts them.

**First result (neutral terms):** a few hundred problem entries for the system, a handful of recurring
problems (all with model-drafted names, awaiting review), no monitored conditions, and few stated causes
(most cause-stating entries are not in a recurring issue).
