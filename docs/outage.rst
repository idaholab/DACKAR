=====================================
Outage Schedule Analysis
=====================================

The ``dackar.outage`` subsystem analyzes nuclear-plant outage schedules for
unexpected activities, schedule risk and duration uncertainty.  It ingests a
Primavera P6 schedule (XER or CSV export), reconciles it against the plant
knowledge graph and event narratives, and produces ranked options and
recommendations together with a quantified duration-uncertainty estimate.

.. note::

   A complete, auto-generated API reference for every ``dackar.outage`` module
   is produced by ``autoapi`` (see the *API Reference* section of the sidebar).
   This page is a narrative overview of the architecture and entry points.

.. note::

   ``dackar.outage`` builds on the :doc:`RCA <rca>` subsystem — it reuses the
   RCA knowledge-graph context, temporal-relation reasoning and validation.
   RCA must therefore be available for the outage pipeline to run.

Architecture overview
======================

The subsystem is organized as a staged pipeline, each stage backed by a module
under ``src/dackar/outage``:

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Package
     - Responsibility
   * - ``P6_adapter`` (``outage_model``)
     - Parse and transform Primavera P6 exports (XER parser, CSV transformer)
       into the canonical outage dataset (tasks, dependencies, WBS, calendars,
       resources, activity codes).
   * - ``schemas``
     - Schemas for the canonical outage model and the pipeline artifacts.
   * - ``stages``
     - The Stage A–G analysis pipeline (see below), plus the completion-feedback
       and insertion-point-determiner helpers.
   * - ``workflows``
     - Higher-level workflow wiring (e.g. the completion-feedback workflow).
   * - ``orchestrators``
     - The outage-activity orchestrator that drives an end-to-end run and its
       artifact-store / config protocols.
   * - ``outage_uncertainty``
     - Duration-uncertainty and schedule-risk analysis (domain models,
       preprocessing, retrieval, schedule-risk, services, uncertainty and
       visualization submodules).
   * - ``validators``
     - Validation of pipeline inputs and outputs.

Pipeline stages (A–G)
======================

The ``stages`` package implements the unexpected-activity analysis pipeline:

- **A. Intake** (``stage_a_intake``) — normalize inputs, extract entities and
  regulatory patterns from the activity narrative, and classify the emergence
  type: ``discovery`` (an unexpected find, the paper's DISCOVERY),
  ``scope_expansion``, ``regulatory_driven``, ``schedule_optimization`` or
  ``unknown``.  An emergence type given on the input is normalized: case is
  ignored, and the paper's labels and the former name ``truly_unplanned`` are
  accepted.
- **B. KG + timeline** (``stage_b_kg_timeline``) — build knowledge-graph
  context and the schedule timeline.
- **C. Temporal chain** (``stage_c_temporal_chain``) — assemble the temporal
  chain of activities and precursors.  Off by default
  (``OutageOrchestratorConfig.run_temporal_chain = False``): causal attribution
  from CR/WO timing is not reliable enough on plant data, so downstream stages
  receive an empty chain with posture ``not_assessed``, which option scoring
  treats as neutral.
- **D. Analogs** (``stage_d_analogs``) — retrieve analogous historical
  activities.
- **E. Schedule** (``stage_e_schedule``) — schedule-network / critical-path and
  Monte-Carlo schedule analysis.
- **F. Options** (``stage_f_options``) — generate candidate response options:
  insert now, defer within the outage, defer to post-outage, contingency buffer,
  parallel execution, scope reduction and escalate.  Deferral within the outage
  moves the work into the float left on its path; it is ruled out when no float
  is left, the float is unknown, Stage E labels the work critical, the P80
  finish moves with the work inserted (or the engine did not reach it), or an
  LCO clock is running, and
  blocked by a hold point or when the insertion displaces a task with a
  regulatory constraint.  It is scored like inserting now, because the work is
  still done in this outage, so it is preferred only when it clears a crew or
  equipment conflict.  Option texts state the P80 / P90 delay when it differs
  from the median, and say "float on the unconstrained network" when a
  resource-constrained engine gave the impact; delays under 0.05 h are not
  stated.  Parallel execution is offered only with displaced tasks Stage E
  labels non-critical, never with the plan's START or END; without such tasks
  it is not offered when the P80 finish moves, and it is never offered when
  the work's criticality is unknown.  The escalation text names its actual
  cause (drag over the threshold, an impact that could not be computed, or the
  fail-closed regulatory / LCO policy).
- **G. Recommendation** (``stage_g_recommendation``) — rank options and produce
  the recommendation.  Zero-analog rule: with no similar past job that has a
  recorded duration, Stage D's estimate comes from the fallback (planned
  duration or fallback policy) and is marked ``reference_only``, and the
  decision is never PROCEED or DEFER.  It is MONITOR for
  non-critical work with no fail-closed condition and no running LCO clock (the
  duration estimate is withheld), and ESCALATE otherwise (the estimate is
  shown as reference only).  Stage F's top option is still reported, with a
  ``decision_note`` saying it is not what the tool recommends.

The ``completion_feedback`` stage and ``completion_feedback_workflow`` close the
loop by folding realized-activity feedback back into the model.

Before the outage, ``outage_uncertainty.workflows.pre_outage_risk_workflow``
ranks components into a risk register by confidence tier: DATA-SUPPORTED
(strong causal evidence), SME-INFORMED (partial evidence or an escalating
trend), MONITOR (some evidence, such as a single prior emergent event, too
weak to justify pre-staging), and WATCH (a weak trend only).  The tier rules
are in ``services.risk_tier_service``.

P6 adapter
==========

``P6_adapter`` (its package is ``dackar.outage.P6_adapter.outage_model``, e.g.
``from dackar.outage.P6_adapter.outage_model.loaders.xer_loader import
load_xer_dataset`` as in ``P6_adapter/examples/load_sample_xer.py``) reads
Primavera P6 data from two sources — a native ``.xer`` file or a directory of CSV
exports — and transforms either into the same canonical :class:`OutageDataset`.
Example inputs live under ``P6_adapter/examples`` (a sample ``.xer`` project and
a mock CSV export) and are used directly by the test suite.

Testing
=======

The outage test suite lives under the repository-level ``tests`` directory:

- ``tests/outage/`` — unit, component and end-to-end tests.  Production imports
  resolve as ``dackar.outage.*`` via ``pythonpath = src`` in ``pytest.ini`` (no
  ``sys.path`` manipulation is needed for them).  Its ``conftest.py`` exposes the
  mock-CSV / sample-XER fixture paths and puts the two workflow demo directories
  (``examples/outage/unexpected_act_workflow_1`` and ``…_2``) and the Millbrook
  Unit 2 case (``examples/outage/millbrook_u2``) on ``sys.path`` so the
  end-to-end tests can import them by bare module name.

Run it from the repository root (``pytest.ini`` sets ``pythonpath = src``)::

    python -m pytest tests/outage -q

Design documentation
====================

P6 adapter design notes are kept alongside the code under
``src/dackar/outage/P6_adapter/docs`` — the canonical outage model and pipeline,
the XER pipeline and the physical schema.

Runnable demonstrations of the pipeline live under ``examples/outage/`` (four
demos, the synthetic Millbrook Unit 2 test case and a minimal API example); see
``examples/outage/README.md`` for an overview of what each one shows.
