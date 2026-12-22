=========================
Identifiers in Free Text
=========================

Records name things by identifier: equipment (``P-101``, ``CV-2034``), work orders, condition
reports, procedures and other documents. DACKAR finds them by their written shape, with a
configuration that holds everything plant-specific, so the same code serves any plant. For a plant
whose conventions nobody has written down, it can also propose those conventions from the plant's
own text, for a person to review.

* ``dackar.utils.nlp.identifiers``: the finder and its configuration.
* ``dackar.pipelines.IdentifierEntity``: the finder as a spaCy pipe, ``identifier_entity``.
* ``dackar.utils.nlp.identifier_discovery``: shape discovery and review.

The *Identifiers* notebook in the usage notebooks walks through all three on synthetic text.

Find identifiers
----------------

``find_ids(text, config)`` returns each identifier with its type (``label``), the identifier as kept
(``text``, uppercased), as written (``raw``) and its character offsets. Types are tried in their
configured order, so a token that fits two types is resolved by rule: with work orders listed before
equipment, a work-order number is never read as equipment.

.. code-block:: python

    from dackar.utils.nlp.identifiers import find_ids, preset

    ids = find_ids("pump p-101 tripped; WO-4471230 written", preset("platform_default"))
    [(x.label, x.text) for x in ids]
    # [('equipment_id', 'P-101'), ('document_ref', 'WO-4471230')]

Two matching modes:

* ``token`` (``preset("platform_default")``): the text is split into tokens and the first type and
  shape that match a whole token decide. Suited to terse operator logs.
* ``search`` (``preset("rca_default")``): each shape is searched for anywhere in the text. Suited to
  documents, where identifiers sit inside longer strings.

The two presets reproduce the finders DACKAR's RCA NER adapter and the knowledge platform used before
this module.

Configure a plant
-----------------

A configuration is plain data, so it can live in YAML next to a plant's other settings. Each type has
a label, its shapes (regular expressions; a first capturing group is the prefix), prefixes that rule a
match out, and optional cue words that must come right before it (``WO 4471230``, ``CR# 2024-00123``,
``WO NO. 4471230``).

.. code-block:: yaml

    mode: token
    mask: ['\b\d{1,2}/\d{1,2}/\d{4}\b', '\b\d{1,2}:\d{2}\b']   # dates and times, blanked first
    types:
      - label: work_order
        shapes: ['\d{6,9}']
        cue_words: [WO, W/O]
      - label: condition_report
        shapes: ['(CR)-\d{4}-\d{5}']
      - label: equipment_id
        shapes: ['([A-Z]{1,3})-\d{2,5}[A-Z]?']
        not_prefixes: [U, CR]

.. code-block:: python

    import yaml
    from dackar.utils.nlp.identifiers import IdentifierConfig

    config = IdentifierConfig.from_dict(yaml.safe_load(open("identifiers.yaml")))

Other settings: ``skip_after`` (words whose next token is never an identifier), ``reject`` and
``reject_prefixes`` (identifiers to drop after matching), ``normalize``, ``unique``, ``max_ids`` and
``drop_contained`` (drop ``P-101`` when ``AFW-P-101`` is also found).

As a spaCy pipe
---------------

.. code-block:: python

    import spacy
    import dackar.pipelines.IdentifierEntity  # registers identifier_entity

    nlp = spacy.load("en_core_web_lg")
    nlp.add_pipe("identifier_entity", config={"preset": "platform_default", "labels": ["equipment_id"]})
    doc = nlp("pump p-101 tripped")
    [(e.text, e.label_, e._.identifier) for e in doc.ents]
    # [('p-101', 'equipment_id', 'P-101')]

The pipe's ``config`` setting also takes a full configuration as a dictionary. Identifiers merge with
the entities already on the document; where they overlap, the longer span wins, so the pipe runs
alongside DACKAR's OPM entity ruler and the conjecture pipe.

Discover a plant's identifier shapes
------------------------------------

``discover_shapes(texts, dates)`` groups identifier-like tokens by their written shape (letters become
``A``, digits ``9``, separators stay: ``P-101A`` becomes ``A-9A``, pooled with ``A-9``). For each
family, and each letter prefix within a family, it reports:

* occurrences, distinct tokens and texts;
* recurrence: how often the tokens come back over months (when dates are given);
* equipment context: how often an equipment word from DACKAR's entity library sits nearby;
* cue words before the token, or as its own prefix (``WO-45101``);
* look-alikes: dates, ranges, decimals, versions, ordinals, quantities with a unit;

and proposes a regular expression and a type. Plain numbers are typed only by their cue words, and in
the resulting configuration they need that cue, so readings and counts are never read as identifiers.

.. code-block:: python

    from dackar.utils.nlp.identifier_discovery import discover_shapes, to_config

    found = discover_shapes(texts, dates)     # found.families, found.prefixes
    # review: edit the "suggested" column of either table, or pass accept=
    config = to_config(found)

**Review before use.** The suggestions are a starting point. On terse operator logs the evidence
separates equipment from other codes only weakly, so a person confirms which shapes and prefixes are
equipment, or an equipment list does. Discovery's strength is recall: it finds every identifier shape,
and it types document numbers well by their cue words.

**Keep the tables local.** They include example tokens, which on a real plant are plant data.
