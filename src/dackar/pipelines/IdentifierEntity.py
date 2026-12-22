# Copyright 2024, Battelle Energy Alliance, LLC  ALL RIGHTS RESERVED

from spacy.tokens import Span
from spacy.language import Language
# filter_spans is used to resolve the overlap issue in entities
# It gives primacy to longer spans (entities)
from spacy.util import filter_spans

from ..utils.nlp.identifiers import IdentifierConfig, find_ids, preset as identifier_preset

import logging
logger = logging.getLogger(__name__)

# The identifier as kept (uppercased, normalized by the configuration) and the shape that matched
if not Span.has_extension('identifier'):
  Span.set_extension('identifier', default=None)
if not Span.has_extension('id_shape'):
  Span.set_extension('id_shape', default=None)


@Language.factory("identifier_entity", default_config={"preset": "platform_default", "config": None, "labels": None})
def create_identifier_component(nlp, name, preset, config, labels):
  """
    Factory for the identifier entity pipe.

    Args:

      nlp: spacy.language.Language, the pipeline
      name: str, the pipe's name
      preset: str, the name of an identifier preset, used when ``config`` is not given
      config: dict, optional, a full identifier configuration (``IdentifierConfig.from_dict``)
      labels: list, optional, keep only identifiers of these types

    Returns:

      component: IdentifierEntity, the pipe
  """
  return IdentifierEntity(nlp, preset=preset, config=config, labels=labels)


class IdentifierEntity(object):
  """
    Identifier Entity Recognition class: equipment IDs, work orders, condition reports and other
    identifiers, found by their written shape (``dackar.utils.nlp.identifiers``).

    Each identifier becomes an entity labelled with its type (``equipment_id``, ``document_ref``,
    ...). ``span._.identifier`` holds the identifier as kept (uppercased, and normalized when the
    configuration says so) and ``span._.id_shape`` the index of the shape that matched. Identifiers
    are merged with the entities already on the document; where they overlap, the longer span wins.

    How to use it:

    .. code-block:: python

      from dackar.pipelines.IdentifierEntity import IdentifierEntity
      nlp = spacy.load("en_core_web_sm")
      ids = IdentifierEntity(nlp)
      doc = nlp("Pump P-101 tripped; WO-123456 written.")
      updatedDoc = ids(doc)

    or:

    .. code-block:: python

      nlp.add_pipe("identifier_entity", config={"preset": "platform_default", "labels": ["equipment_id"]})
      newDoc = nlp(doc.text)
  """

  def __init__(self, nlp, preset="platform_default", config=None, labels=None):
    """
      Args:

        nlp: spacy.language.Language, the pipeline
        preset: str, optional, the name of an identifier preset, used when ``config`` is not given
        config: dict or IdentifierConfig, optional, a full identifier configuration
        labels: list, optional, keep only identifiers of these types
    """
    self.name = 'identifier_entity'
    self.nlp = nlp
    if config is None:
      self.config = identifier_preset(preset)
    elif isinstance(config, IdentifierConfig):
      self.config = config
    else:
      self.config = IdentifierConfig.from_dict(config)
    self.labels = list(labels) if labels is not None else None

  def __call__(self, doc):
    """
      Add the identifiers of a document to its entities.

      Args:

        doc: spacy.tokens.doc.Doc, the processed document using nlp pipelines

      Returns:

        doc: spacy.tokens.doc.Doc, the document with the identifiers among its entities
    """
    newEnts = []
    for x in find_ids(doc.text, self.config, labels=self.labels):
      if x.start is None:
        logger.debug("identifier %s has no character offsets; skipped", x.text)
        continue
      # alignment_mode="expand" covers identifiers that the tokenizer splits ("P", "-", "101")
      span = doc.char_span(x.start, x.end, label=x.label, alignment_mode="expand")
      if span is None:
        continue
      span._.identifier = x.text
      span._.id_shape = x.shape
      newEnts.append(span)
    doc.ents = filter_spans(newEnts + list(doc.ents))
    return doc
