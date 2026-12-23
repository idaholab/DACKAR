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
  regulatory patterns from the activity narrative.
- **B. KG + timeline** (``stage_b_kg_timeline``) — build knowledge-graph
  context and the schedule timeline.
- **C. Temporal chain** (``stage_c_temporal_chain``) — assemble the temporal
  chain of activities and precursors.
- **D. Analogs** (``stage_d_analogs``) — retrieve analogous historical
  activities.
- **E. Schedule** (``stage_e_schedule``) — schedule-network / critical-path and
  Monte-Carlo schedule analysis.
- **F. Options** (``stage_f_options``) — generate candidate response options.
- **G. Recommendation** (``stage_g_recommendation``) — rank options and produce
  the recommendation.

The ``completion_feedback`` stage and ``completion_feedback_workflow`` close the
loop by folding realized-activity feedback back into the model.

P6 adapter
==========

``P6_adapter`` (its package is ``dackar.outage.P6_adapter.outage_model``, e.g.
``from dackar.outage.P6_adapter.outage_model.loaders.xer_loader import
load_xer_dataset`` as in ``P6_adapter/examples/load_sample_xer.py``) reads
Primavera P6 data from two sources — a native ``.xer`` file or a directory of CSV
exports — and transforms either into the same canonical :class:`OutageDataset`.
Example inputs live under ``P6_adapter/examples`` (a sample ``.xer`` project and
a mock CSV export) and are used directly by the test suite.

Schedule engine
===============

Stage E can hand its schedule-impact calculation to an injected schedule
engine: ``ScheduleImpactAssessor(..., schedule_engine=engine)``, where
``engine`` implements ``dackar.outage.schedule_engine.ScheduleImpactEngine``
(one method, ``assess_insertion(request) -> response``).  The engine inserts
the job into the outage plan and returns its resource-constrained finish
percentiles.  DACKAR never imports a scheduler; the LOGOS implementation is
``CPM.dackar_adapter.LogosScheduleAdapter``.  The request and response fields,
the distribution forms and how an engine signals failure are documented in
``dackar.outage.schedule_engine``.  If the engine fails or its response is
unusable, Stage E falls back to its critical-path Monte Carlo and records
``provenance.schedule_engine_status = "failed"`` with the error.

Options on ``ScheduleImpactConfig``:

- ``use_schedule_engine`` (default True) — set False to force the
  critical-path calculation even when an engine is given.
- ``engine_min_samples`` (default 100) — fewest samples requested from an
  engine.
- ``duration_sampling`` (default ``"stage_d"``) — the critical-path Monte
  Carlo draws from Stage D's ``sampling_distribution`` (the one an engine is
  sent); ``"lognormal_fit"`` fits a lognormal to Stage D's numbers instead,
  as earlier versions did.  The distribution actually sampled is reported as
  ``duration_estimate.sampling_distribution``.

When the job can start.  The job's earliest start is its actual start if work
has begun, otherwise its detection time, in hours from the outage start (0
when found before the outage); it is reported as
``insertion_point.earliest_start_hours`` and sent to the engine, which holds
the job until then.  It also places the job: Stage E inserts it after the task
running at that time, or, with none running, after the last task finished by
then, instead of after the task with the most float (used only when neither
time is known).  The proposed start is never before the earliest start.
Stage E's own critical-path figures still start the job when its predecessor
finishes: a note says by how much they may understate the impact, and the
float it reports to Stage F is reduced by that wait
(``float_analysis.earliest_start_wait_hours``).  A job that can only start at
or after the planned finish is inserted after the plan's last task and is
flagged with ``insertion_point.starts_after_planned_finish``.  The request also
carries ``contract_version`` (``dackar.outage.schedule_engine.CONTRACT_VERSION``,
``"<major>.<minor>"``); an engine reporting a different major version is
noted, and a response whose version is not such a string is rejected.  So is
a response with a null percentile when too few samples were incomplete to
leave it unreached.

Placing the job on the engine's schedule.  An engine that also implements
``planned_schedule(outage_id, schedule_version)`` (contract 1.2) gives the
plan's own resource-constrained start and finish times.  Stage E then picks
the task running when the job can start, its proposed start, and "after the
planned finish" from those times instead of the critical path, and records
``insertion_point.schedule_basis = "resource_constrained"`` with
``insertion_point.planned_finish_hours``.  The schedule may leave tasks out
(milestones, unscheduled work): Stage E chooses only among the tasks it
lists.  A pre-pass insertion point (``schedule_context``) is kept as given, on
the critical-path schedule; when the engine's schedule would place the job
after a different task, a note says so.  If the schedule is unavailable, fails
its check, or matches none of the plan's tasks, Stage E stays on the critical
path and adds a note; a planned finish before the critical path is used, with
a note.  If the engine's assessment then fails, Stage E chooses the insertion
point again on the critical-path schedule, which its fallback figures use.

A plan whose working day is under 24 h gets a note: the critical-path figures
ignore the shift, so they are on a different time base from a scheduler that
works only in the shift.

Sampled against reported percentiles.  What is sampled does not always
reproduce Stage D's percentiles: a three-point (3 to 9 similar jobs) has its
P80 equal to its P90, and the weighted past durations (10 or more) sit
somewhat below Stage D's plotting positions.  Stage E reports the exact
percentiles of the sampled distribution as
``duration_estimate.sampled_percentiles`` and sets
``duration_estimate.sampled_percentiles_differ``, with a note, when one is off
by more than 5% and 0.1 h.  The schedule figures follow the sampled
distribution.  When Stage D gives no ``sampling_distribution``, the one
rebuilt from its numbers keeps any spread it reports: a lognormal through P50
and P80, else through P50 and P90, else with its mean and standard deviation;
a point at P50 only when there is no spread at all.

Displaced tasks carry a ``criticality_label`` from their float after the
insertion and a ``discipline`` from their crews; milestones (START, END and
any other zero-duration task) are never listed.

Testing
=======

The outage test suite lives under the repository-level ``tests`` directory:

- ``tests/outage/`` — unit, component and end-to-end tests.  Production imports
  resolve as ``dackar.outage.*`` via ``pythonpath = src`` in ``pytest.ini`` (no
  ``sys.path`` manipulation is needed for them).  Its ``conftest.py`` exposes the
  mock-CSV / sample-XER fixture paths and puts the two workflow demo directories
  (``examples/outage/unexpected_act_workflow_1`` and ``…_2``) on ``sys.path`` so
  the end-to-end tests can import the demos by bare module name.

Run it from the repository root (``pytest.ini`` sets ``pythonpath = src``)::

    python -m pytest tests/outage -q

Design documentation
====================

P6 adapter design notes are kept alongside the code under
``src/dackar/outage/P6_adapter/docs`` — the canonical outage model and pipeline,
the XER pipeline and the physical schema.

Runnable demonstrations of the pipeline live under ``examples/outage/`` (four
demos plus a minimal API example); see ``examples/outage/README.md`` for an
overview of what each one shows.
