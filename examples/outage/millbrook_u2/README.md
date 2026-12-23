# Millbrook Unit 2: synthetic outage test case

Millbrook Nuclear Station Unit 2 is a fictional PWR unit. It is one plant that
feeds both DACKAR outage pipelines and the LOGOS scheduler:

- **Planning** (pre-outage risk register, `unexpected_act_workflow_2/pipeline.py`):
  22 components in four systems, five training outages (RF-17 to RF-21) and
  the RF-22 holdout.
- **Execution** (emergent-work advisor, Stages A–G): three RF-22 emergent-work
  scenarios whose history and analogs come from the same dataset.
- **Schedule**: RF-22 is the LOGOS 68-activity outage example.

All data is synthetic. No plant records were used. The case follows the PHM
paper's description of its planning case study (Section 6.1: 22 components,
about 150 work orders, RF-17 to RF-21 training, RF-22 holdout) and the record
formats of the Millbrook Unit 1 demo. It is **not** the paper's Table 1
dataset, which is not available; see `tests/outage/test_paper_regression.py`.

## Files

| File | What it is |
|---|---|
| `generate_dataset.py` | Seeded generator. `python generate_dataset.py` rewrites the dataset; `--check` fails if the committed file differs. |
| `millbrook_u2_dataset.json` | The generated dataset: components, CRs, WOs, activities, schedule records and the RF-22 ground truth. |
| `rf22_schedule.json` | The RF-22 outage schedule (see Provenance). |
| `millbrook_u2_case.py` | Loaders (`load_planning_dataset()` for `run_pipeline(dataset=...)`) and the execution scenarios (`run_scenario(name)`). |
| `backtest_analogs.py` | Backtest of Stage D's analog retrieval over the Unit 2 history (see below). |

## Components and what they exercise

Each component's history is written out in `PROFILES` in the generator
(degradation and observation CRs per cycle, and emergent work on or off the
critical path). The random generator only fills in dates, durations and IDs.
Tiers below are what the code gives (Eq. 1 trend, Eq. 2 risk score, with
N = 5 training outages). Eq. 1's frequency term compares the degradation CRs
of the earliest two training cycles (RF-17, RF-18) with the most recent two
(RF-20, RF-21).

| Component | Case | Risk score | Tier | Emerged in RF-22 |
|---|---|---|---|---|
| 2RCS-P-001A RCP-1 seal | Strong evidence, 5 of 5, critical path | 2.0 | DATA-SUPPORTED | Yes (seal leak at RCS leak check) |
| 2EGS-G-001A EDG-1 | Strong evidence, 4 of 5, critical path | 1.6 | DATA-SUPPORTED | Yes |
| 2RCS-E-001A SG-1 tubes | 4 of 5, SME override (progressive wear) | 1.6 | SME-INFORMED | Yes |
| 2RHS-P-001A RHR pump A | Moderate, 2 of 5, critical path | 0.8 | SME-INFORMED | No |
| 2RCS-S-014A snubbers | Moderate, 3 of 5, off critical path | 0.6 | SME-INFORMED | Yes |
| 2SIS-V-012A ECCS valve A | First failure: escalating trend, no emergent history | 0.0 | SME-INFORMED (trend) | Yes |
| 2FWS-P-001A MFW pump A | **D.8** one emergent outage, critical path | 0.4 | MONITOR | No |
| 2CCW-P-001A CCW pump A | **D.8** one emergent outage, off critical path | 0.2 | MONITOR | No |
| 2RCS-H-001A pressurizer heaters | Weak trend | 0.0 | WATCH | No |
| 2TBS-B-003A turbine bearing | **D.10** high but stable overrun (about 1.30) | 0.0 | WATCH | No |
| 2AFW-P-001A AFW pump A | **D.11** early CR burst (RF-18) that died out | 0.0 | WATCH | No |
| 2EPS-B-001B bus 1B | Emergent work with no preceding CR | 0.0 | — | Yes (missed) |
| 10 others | Stable, or known degradation with no emergent work | 0.0 | — | No |

RF-22 also has emergent work on 2AFW-V-033A, an AFW drain valve that is not in
the component list (no history, no analogs).

The D.8, D.10 and D.11 rows are the acceptance cases for those
risk-platform plan items, all implemented (`TestPhase1DAcceptance` in
`tests/outage/test_millbrook_u2.py`):

- **D.8:** a risk score between 0 and 0.5 without an escalating trend is listed
  as MONITOR, with no pre-staging action (previously SME-INFORMED).
- **D.10:** an overrun adds to the trend only when its mean is above 1.15 and
  it is worsening (previously any mean above 1.15: the bearing scored 0.6,
  escalating).
- **D.11:** the frequency trend compares the recent half of the training cycles
  with the earliest half (previously the first two training cycles only, which
  read the AFW pump's RF-18 burst as rising).

D.5 (the zero-analog rule) is the AFW drain-valve scenario below.

## Execution scenarios

| Scenario | Component | Inserted after | Today |
|---|---|---|---|
| `RCP1_SEAL_LEAK` | 2RCS-P-001A, TS 3.4.13 | T11 RCS leak check | ESCALATE, 5 analogs, 51.3 h drag |
| `SNUBBER_SCOPE` | 2RCS-S-014A | T28 containment isolation valve test | DEFER, 3 analogs |
| `AFW_DRAIN_VALVE` | 2AFW-V-033A (uncatalogued) | T56 CCW return to service | MONITOR, 0 analogs, no estimate shown (D.5) |

- **Stage B** uses the component's CR and WO history from the dataset.
- **Stage D** gets the training-outage emergent jobs on components of the same
  component family and task family. As in `unexpected_act_workflow_1`, no
  similarity engine is injected, so the analogs are kept with a placeholder
  score. Ranking a whole-plant pool would need the NLP stack and would make
  the pinned results environment-dependent.
- **Stage E** is an unconstrained CPM on `rf22_schedule.json` (238 h
  baseline): the emergent job, at Stage D's p80, is inserted after the
  insertion activity. The resource-constrained Monte Carlo through the LOGOS
  adapter will replace it (risk platform plan items 1.2a and 1.3a); DACKAR
  does not import LOGOS.

## Running it

```python
import sys
sys.path[:0] = ["examples/outage/millbrook_u2",
                "examples/outage/unexpected_act_workflow_1",
                "examples/outage/unexpected_act_workflow_2"]
import millbrook_u2_case as u2
import pipeline

# Pre-outage risk register for RF-22, compared with what emerged
planning = pipeline.run_pipeline(include_ground_truth=True,
                                 dataset=u2.load_planning_dataset())

# Emergent-work advisor for one RF-22 event
rcp = u2.run_scenario("RCP1_SEAL_LEAK")
rcp["recommendation"]["decision_status"]   # "ESCALATE"
```

The RF-22 schedule (`rf22_schedule.json`) loads directly into the PRISM GUI.

## What the records look like

- **CRs** are raised during each operating cycle (at least about four months
  before the outage). Readings in degradation CRs (seal leakoff, vibration,
  stroke time, tube counts) rise within a cycle, restart near baseline after
  the outage repair, and drift up from cycle to cycle.
- **CR and WO numbers** run in date order within each year, and every WO
  cites a CR that was written before it.
- **RF-22 planned activities** use the LOGOS task text, duration, early start
  and total float (unconstrained CPM). **RF-22 emergent work** starts when its
  anchor activity finishes; its float and critical-path flag come from
  inserting it into the same CPM.
- The behavior each component exercises is recorded in
  `metadata.component_profiles`, not in the component records, so the records
  read like a plant export.

## Backtest of the analog retrieval

`backtest_analogs.py` judges Stage D by its forecasts rather than by its
similarity scores. Each outage's emergent jobs (RF-18 to RF-22, 24 jobs) are
estimated from the earlier outages only, and the P50/P80/P90 are compared with
the actual durations (`dackar.outage.evaluation.backtest_analogs`):

```bash
PYTHONPATH=src python examples/outage/millbrook_u2/backtest_analogs.py
```

It compares token overlap with BM25, Hazen with Weibull quantiles, similarity
thresholds 0.35 / 0.45 / 0.60, and retrieval with or without the component labels.
With the defaults (token overlap, Weibull, threshold 0.60, labels), 21 of the 24
jobs get analog-based estimates; 81% finish within their P80 and 86% within
their P90, and 93% of the analogs are from the same component and task family.

What it shows on this history:

- **Weibull and Hazen are close on this history.** P80 coverage is 81%
  against 76% at threshold 0.60, but that gap is a single job, whose actual
  20.5 h equals Weibull's P80 and is 0.05 h above Hazen's; the P80 pinball
  loss is about the same (0.066 against 0.065). 8 of the 21 estimates rest on
  one analog, where the quantile method has no effect. Weibull stays the
  default because of its coverage on small samples in general (see
  `distribution_fitter.py`), not because of this table: with equal weights a
  P80 reaches its nominal coverage from 4 analogs and a P90 from 9; with
  fewer, the estimate is the largest analog.
- **The paper's 0.35 threshold admits wrong-family analogs**: about a third of
  the analogs are from another family and P80 coverage drops to about 67%.
- **With the labels, BM25 gives the same P80 coverage as token overlap
  (0.81), with lower analog precision and a higher P50 error** (precision 0.79
  against 0.93, P50 error 0.11 against 0.09). Without the labels its P80
  coverage is lower (0.77 against 0.82), and so is its precision (0.50
  against 0.75). The synthetic descriptions reuse the same phrases across
  families, which is exactly where BM25 cannot help, so the default stays
  token overlap until a backtest on plant history.

The history is synthetic and 24 queries is small (one job moves a coverage
figure by about 5 points): the table shows how to compare settings, not which
is best on real data.

## Limitations

Keep these in mind when presenting results from this case:

- **One planned work order per component per outage.** Real histories have
  many WOs per component; this keeps every score traceable to the table above.
- **Training outages have no full schedule.** Their activity records carry
  float and critical-path flags only; RF-22 is the only outage with a network.
- **Schedule impact is unconstrained CPM** (238 h for RF-22). With crews,
  equipment and dose limits, LOGOS schedules RF-22 in 319 h, and the impact of
  an emergent job can be larger. Most RF-22 emergent jobs have float in the
  unconstrained network; RCP-1 at the leak check is on the critical path.
- **Analogs are selected by a fixed family rule**, not by similarity ranking
  (see Execution scenarios).
- **Durations, dates and readings are synthetic.** They are chosen to be
  plausible, not calibrated to any plant.
- **The risk register's misses are by design.** 2EPS-B-001B (no CR before the
  failure) and 2AFW-V-033A (not in the component list) show the method's blind
  spots; they are not bugs.

## Provenance

`rf22_schedule.json` is a verbatim copy of LOGOS
`doc/demos/rcpsp/outage_demo/npp_outage.json` (LOGOS commit `5a09f88`;
content digest `75688d09250c4182` from `generate_dataset.content_digest`,
which hashes the parsed JSON so it does not depend on line endings). LOGOS is Apache-2.0, like DACKAR. It is
copied rather than imported because DACKAR does not depend on LOGOS. If the
LOGOS file changes, copy it again, rerun `generate_dataset.py` and update the
pinned values in `test_millbrook_u2.py`.
