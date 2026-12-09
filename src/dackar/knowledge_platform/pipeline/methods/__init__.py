"""Analysis methods A1 to A15 (plan section 8), in run order."""
from .core import A1_profile, A3_problem_filter, A4_entities, A5_equipment_ids, A6_hedging_causes, A12_cooccurrence
from .embed import A8_embeddings
from .recurrence import A1b_site_comparison, A7_threads, A9_recurrence, A10_issue_names, A11_stated_causes

PHASE_4A = [A1_profile, A3_problem_filter, A4_entities, A5_equipment_ids, A6_hedging_causes, A12_cooccurrence]
ALL = [A1_profile, A1b_site_comparison, A3_problem_filter, A4_entities, A5_equipment_ids, A6_hedging_causes, A7_threads,
       A8_embeddings, A9_recurrence, A10_issue_names, A11_stated_causes, A12_cooccurrence]

__all__ = ["ALL", "PHASE_4A", "A1_profile", "A3_problem_filter", "A4_entities", "A5_equipment_ids",
           "A6_hedging_causes", "A1b_site_comparison", "A7_threads", "A8_embeddings", "A9_recurrence", "A10_issue_names",
           "A11_stated_causes", "A12_cooccurrence"]
