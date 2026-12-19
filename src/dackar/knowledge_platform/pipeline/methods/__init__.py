"""Analysis methods A1 to A14 (with A1b), in run order.

``ALL`` lists every method in the order the runner runs them; ``PHASE_4A`` lists the first text
methods, those in ``core`` (A1, A3 to A6 and A12).
"""
from .core import A1_profile, A3_problem_filter, A4_entities, A5_equipment_ids, A6_hedging_causes, A12_cooccurrence
from .embed import A8_embeddings
from .structure import A13_corroboration, A14_network
from .logs import A1b_site_comparison
from .recurrence import A7_threads, A9_recurrence, A10_issue_names, A11_stated_causes

PHASE_4A = [A1_profile, A3_problem_filter, A4_entities, A5_equipment_ids, A6_hedging_causes, A12_cooccurrence]
ALL = [A1_profile, A1b_site_comparison, A3_problem_filter, A4_entities, A5_equipment_ids, A6_hedging_causes, A7_threads,
       A8_embeddings, A9_recurrence, A10_issue_names, A11_stated_causes, A12_cooccurrence,
       A13_corroboration, A14_network]

__all__ = ["ALL", "PHASE_4A", "A1_profile", "A3_problem_filter", "A4_entities", "A5_equipment_ids",
           "A6_hedging_causes", "A1b_site_comparison", "A7_threads", "A8_embeddings", "A9_recurrence", "A10_issue_names",
           "A11_stated_causes", "A12_cooccurrence", "A13_corroboration", "A14_network"]
