"""Phase-1 contract and manifest checks, on synthetic files only (no plant data)."""
import pandas as pd
import pytest

from dackar.knowledge_platform.pipeline.contract import check_manifest, load_contract, read_header


@pytest.fixture
def contract():
    return load_contract()


@pytest.fixture
def logdir(tmp_path):
    pd.DataFrame({"shift_date": ["2020-01-01"], "site": ["A"], "txt": ["pump tripped"],
                  "flag": ["1."], "junk": [None]}).to_parquet(tmp_path / "log.parquet")
    pd.DataFrame({"WO": ["1"], "Title": ["fix pump"], "Opened": ["2020-01-02"]}).to_csv(tmp_path / "wo.csv", index=False)
    return tmp_path


def manifest(root, sources):
    return {"plant": "test", "contract_version": "0.1", "data_root": str(root), "sources": sources}


LOG = {"file": "log.parquet", "type": "operator_log", "source_type": "t",
       "columns": {"date": "shift_date", "site": "site", "text": "txt"},
       "attributes": ["flag"], "ignored": ["junk"]}


def test_contract_types_have_fields_or_are_planned(contract):
    for name, spec in contract["types"].items():
        assert spec.get("planned") or spec.get("fields"), name


def test_read_header_formats(logdir):
    assert read_header(str(logdir / "log.parquet")) == ["shift_date", "site", "txt", "flag", "junk"]
    assert read_header(str(logdir / "wo.csv")) == ["WO", "Title", "Opened"]


def test_complete_manifest_passes(logdir, contract):
    wo = {"file": "wo.csv", "type": "work_order", "source_type": "t",
          "columns": {"source_id": "WO", "text": "Title", "date": "Opened"}}
    res = check_manifest(manifest(logdir, [LOG, wo]), contract, env={})
    assert all(r.ok and not r.unchecked for r in res), [r.errors for r in res]


def test_missing_required_field(logdir, contract):
    src = dict(LOG, columns={"date": "shift_date", "text": "txt"})        # no site
    (r,) = check_manifest(manifest(logdir, [src]), contract, env={})
    assert any("required field 'site'" in e for e in r.errors)


def test_mapped_column_not_in_file(logdir, contract):
    src = dict(LOG, columns={"date": "shift_date", "site": "site", "text": "entry_text"})
    (r,) = check_manifest(manifest(logdir, [src]), contract, env={})
    assert any("column 'entry_text' not found" in e for e in r.errors)


def test_undescribed_column_is_an_error(logdir, contract):
    src = {k: v for k, v in LOG.items() if k != "ignored"}
    (r,) = check_manifest(manifest(logdir, [src]), contract, env={})
    assert any("not described: junk" in e for e in r.errors)


def test_unknown_field_and_planned_type(logdir, contract):
    bad = dict(LOG, columns=dict(LOG["columns"], colour="flag"))
    planned = {"file": "log.parquet", "type": "alarm_log", "source_type": "t", "columns": {}}
    r1, r2 = check_manifest(manifest(logdir, [bad, planned]), contract, env={})
    assert any("'colour' is not a field" in e for e in r1.errors)
    assert any("not built yet" in e for e in r2.errors)


def test_source_id_needed_without_identity_rule(logdir, contract):
    wo = {"file": "wo.csv", "type": "work_order", "source_type": "t",
          "columns": {"text": "Title", "date": "Opened"}, "attributes": ["WO"]}
    (r,) = check_manifest(manifest(logdir, [wo]), contract, env={})
    assert any("required field 'source_id'" in e for e in r.errors)


def test_unset_root_is_unchecked_not_failed(contract):
    m = {"plant": "t", "contract_version": "0.1", "data_root": "${NOT_SET_ANYWHERE}", "sources": [LOG]}
    (r,) = check_manifest(m, contract, env={})
    assert r.ok and r.unchecked


def test_contract_version_mismatch(contract):
    with pytest.raises(ValueError):
        check_manifest({"contract_version": "9.9", "sources": []}, contract, env={})


def test_constants_and_per_file_values_count_as_mapped(logdir, contract):
    src = {"files": [{"file": "log.parquet", "unit": "u1"}], "type": "operator_log", "source_type": "t",
           "constants": {"site": "PLANT"}, "columns": {"date": "shift_date", "text": "txt"},
           "attributes": ["site", "flag"], "ignored": ["junk"]}
    (r,) = check_manifest(manifest(logdir, [src]), contract, env={})
    assert r.ok and not r.unchecked, r.errors
