"""Phase-2 ingest gate, on synthetic files only (no plant data)."""
import json

import pandas as pd
import pytest
import yaml

from dackar.knowledge_platform.pipeline.ingest import ingest


@pytest.fixture
def plant(tmp_path):
    rows = pd.DataFrame({
        "shift_date": pd.to_datetime(["2020-01-01", "2020-01-01", "2020-01-02", "2020-01-02", "2020-01-02", "2020-01-03"]),
        "site": ["A  ", "A  ", "A  ", "A  ", "B  ", "B  "],
        "txt": ["Pump tripped ", "Pump tripped", "Pump tripped", "Pump tripped", "fan noise", " "],
        "shift": ["1.", "1.", "2.", "2.", "1.", "2."],
        "flag": ["1.", "1.", "0.", "0.", None, "x"],
        "junk": [None] * 6})
    rows.to_parquet(tmp_path / "log.parquet")
    pd.DataFrame({"WO": ["7", "8", "8"], "Title": ["fix pump", "fix fan", "fix fan again"],
                  "Opened": ["2020-01-02", "not a date", "2020-02-01"]}).to_csv(tmp_path / "wo.csv", index=False)
    m = {"plant": "t", "contract_version": "0.1", "data_root": str(tmp_path), "sources": [
        {"file": "log.parquet", "type": "operator_log", "source_type": "t",
         "columns": {"date": "shift_date", "site": "site", "text": "txt", "shift": "shift"},
         "attributes": ["flag"], "ignored": ["junk"],
         "normalize": {"strip": ["site"], "flags": {"values": {"1.": True, "0.": False}, "columns": ["flag"]},
                       "values": {"shift": {"1.": "1", "2.": "2"}}},
         "identity": {"rule": "content_hash", "hash_fields": ["all"], "tiebreak": "row_order"},
         "expected": {"rows": 6, "distinct_text_by_site_total": 2, "date_range": ["2020-01-01", "2020-01-03"]}},
        {"file": "wo.csv", "type": "work_order", "source_type": "t",
         "columns": {"source_id": "WO", "text": "Title", "date": "Opened"}}]}
    path = tmp_path / "manifest.yaml"
    path.write_text(yaml.safe_dump(m))
    return path, tmp_path / "run"


def test_ingest_operator_log(plant):
    manifest, run = plant
    full = ingest(str(manifest), str(run), env={})
    log = full["sources"][0]
    assert log["rows"] == 6 and log["canonical_ids"] == 6 and log["expected_mismatches"] == []
    assert log["text"] == {"empty": 1, "distinct": 2, "distinct_by_site": {"A": 1, "B": 1}}
    # rows 0 and 1 differ only by a trailing space, so they are NOT identical rows; rows 2 and 3 are
    assert log["identity"]["rows_identical_to_an_earlier_row"] == 1
    assert log["identity"]["groups_with_identical_rows"] == 1
    assert log["fixes"]["stripped site"] == 6
    assert log["fixes"]["flag flag: mapped"] == 4 and log["fixes"]["flag flag: unknown value"] == 1
    df = pd.read_parquet(run / "ingest" / log["output"])
    assert df["canonical_id"].is_unique and df["canonical_id"].str.startswith("t:operator_log:").all()
    assert df["canonical_id"].str.endswith("-2").sum() == 1
    assert set(df["site"]) == {"A", "B"} and set(df["shift"]) == {"1", "2"}
    assert df["attr.flag"].tolist()[:4] == [True, True, False, False]
    assert df["source_row"].tolist() == list(range(6)) and (df["source_file"] == "log.parquet").all()
    assert df["has_text"].tolist() == [True, True, True, True, True, False]
    assert df.loc[0, "text_hash"] == df.loc[1, "text_hash"]          # same stripped text, one embedding
    assert (run / ".gitignore").read_text() == "*\n"


def test_ingest_ids_are_stable_across_runs(plant):
    manifest, run = plant
    a = pd.read_parquet(run / "ingest" / ingest(str(manifest), str(run), env={})["sources"][0]["output"])
    b = pd.read_parquet(run / "ingest" / ingest(str(manifest), str(run), env={})["sources"][0]["output"])
    assert a["canonical_id"].tolist() == b["canonical_id"].tolist()


def test_ingest_work_order_duplicates_and_bad_dates(plant):
    manifest, run = plant
    wo = ingest(str(manifest), str(run), env={})["sources"][1]
    assert wo["identity"] == {"rule": "source_id", "missing": 0, "duplicated_rows": 2}
    assert wo["dates"]["date"]["unparsed"] == 1
    df = pd.read_parquet(run / "ingest" / wo["output"])
    assert df["canonical_id"].is_unique
    assert "t:work_order:7" in set(df["canonical_id"])               # unique ids are kept as given
    assert df["canonical_id"].str.startswith("t:work_order:8#").sum() == 2


def test_report_has_counts_not_text(plant):
    manifest, run = plant
    ingest(str(manifest), str(run), env={})
    rep = (run / "ingest" / "ingest_report.json").read_text()
    assert "Pump tripped" not in rep and "fan noise" not in rep and json.loads(rep)["plant"] == "t"


def test_failed_manifest_check_stops_ingest(plant, tmp_path):
    manifest, run = plant
    m = yaml.safe_load(manifest.read_text())
    m["sources"][0]["columns"]["text"] = "no_such_column"
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(m))
    with pytest.raises(ValueError, match="manifest check failed"):
        ingest(str(bad), str(run), env={})
