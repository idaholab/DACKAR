"""DACKAR's NLP capabilities, wrapped for the platform's methods.

``ner``: the OPM entity ruler (keyword library ``data/tag_keywords_lists.xlsx``) plus DACKAR's
conjecture pipe, with a per-run cache. ``causal``: grounded cause-effect extraction with a local
language model, with a per-run cache. Both depend only on committed DACKAR packages and data.
"""
