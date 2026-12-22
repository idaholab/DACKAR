"""The identifier entity pipe (dackar.pipelines.IdentifierEntity), on synthetic text.

Most tests use a blank English pipeline: the pipe needs no trained model. One test runs it next to
en_core_web_lg's own entities, and is skipped when that model is not installed.
"""
import importlib.util

import pytest
import spacy

import dackar.pipelines.IdentifierEntity  # noqa: F401  registers identifier_entity
from dackar.pipelines.IdentifierEntity import IdentifierEntity


def ents(doc, label=None):
  return [(e.text, e.label_) for e in doc.ents if label is None or e.label_ == label]


@pytest.fixture
def blank():
  return spacy.blank("en")


def test_direct_call_finds_typed_identifiers(blank):
  doc = IdentifierEntity(blank)(blank("Pump P-101 tripped; WO-123456 written, see U-12."))
  assert ents(doc) == [("P-101", "equipment_id"), ("WO-123456", "document_ref")]
  span = doc.ents[0]
  assert span._.identifier == "P-101" and span._.id_shape == 0


def test_pipe_with_a_label_filter(blank):
  blank.add_pipe("identifier_entity", config={"labels": ["equipment_id"]})
  assert ents(blank("Pump P-101 tripped; WO-123456 written.")) == [("P-101", "equipment_id")]


def test_lowercase_text_keeps_its_case_and_gets_the_uppercased_identifier(blank):
  blank.add_pipe("identifier_entity")
  doc = blank("pump p-101 tripped again")
  assert ents(doc) == [("p-101", "equipment_id")] and doc.ents[0]._.identifier == "P-101"


def test_identifiers_the_tokenizer_splits_become_one_span(blank):
  blank.add_pipe("identifier_entity")
  doc = blank("Stroked (MOV-204A). Then 2R-34 alarmed.")
  assert ents(doc) == [("MOV-204A", "equipment_id"), ("2R-34", "equipment_id")]


def test_config_as_a_dict_with_cue_words(blank):
  cfg = {"types": [{"label": "work_order", "shapes": [r"\d{6,9}"], "cue_words": ["WO"]},
                   {"label": "equipment_id", "shapes": [r"([A-Z]{1,3})-\d{2,5}[A-Z]?"]}]}
  blank.add_pipe("identifier_entity", config={"config": cfg})
  doc = blank("P-101 tripped, WO 4471230 written; part 4471232 ordered")
  assert ents(doc) == [("P-101", "equipment_id"), ("4471230", "work_order")]


def test_search_mode_preset(blank):
  blank.add_pipe("identifier_entity", config={"preset": "rca_default"})
  assert ents(blank("AFW-P-101 isolated per CR-2026-00123")) == [("AFW-P-101", "equipment_id")]


def test_merged_with_existing_entities_longer_span_wins(blank):
  ruler = blank.add_pipe("entity_ruler")
  ruler.add_patterns([{"label": "comp", "pattern": [{"LOWER": "pump"}]},
                      {"label": "tag", "pattern": [{"TEXT": "P-101"}]},
                      {"label": "phrase", "pattern": [{"LOWER": "fan"}, {"TEXT": "F-22"}]}])
  blank.add_pipe("identifier_entity")
  doc = blank("pump P-101 and fan F-22 checked")
  # "pump" stays; on the same span the identifier wins the tie (its spans come first);
  # the longer "fan F-22" keeps the identifier inside it
  assert ents(doc) == [("pump", "comp"), ("P-101", "equipment_id"), ("fan F-22", "phrase")]


@pytest.mark.skipif(importlib.util.find_spec("en_core_web_lg") is None, reason="en_core_web_lg not installed")
def test_next_to_a_trained_model():
  nlp = spacy.load("en_core_web_lg")
  nlp.add_pipe("identifier_entity")
  doc = nlp("Operators found pump P-101 tripped on Monday; WO-123456 was written.")
  found = ents(doc)
  assert ("P-101", "equipment_id") in found and ("WO-123456", "document_ref") in found


@pytest.mark.skipif(importlib.util.find_spec("en_core_web_lg") is None, reason="en_core_web_lg not installed")
def test_alongside_the_opm_entity_ruler():
  """In the same pipeline as DACKAR's OPM entity ruler, its normalizing pipes and the conjecture pipe."""
  from dackar.knowledge_platform.nlp.ner import build_nlp
  nlp = build_nlp()
  nlp.add_pipe("identifier_entity", config={"labels": ["equipment_id"]})
  doc = nlp("the pump p-101 tripped due to a seal leak, possibly from bearing wear")
  labels = {e.label_ for e in doc.ents}
  assert ("p-101", "equipment_id") in ents(doc)
  assert labels - {"equipment_id"}, "the OPM entities should still be there"
  assert doc.ents[[e.text for e in doc.ents].index("p-101")]._.identifier == "P-101"
