"""The link from a record's analyses to its coordinate parse, on real ns-pond records.

Each fixture under `fixtures/record_parse_links/<article id>/` is a catalog record trimmed to
the link fields (analyses' `source_table_analysis`, coordinate sets' `local_id`, `analysis`
and `role`), beside the paper's coordinate parse cut to the analyses those fields name:

    k7iqieq24uuk  five seed analyses share `source_table_analysis` = the 'Table 2' anchor;
                  each one's coordinate set names its own seed's result
    lvxjjjen5yyi  normalized after a re-parse: the analysis names the new key, its set the
                  old one, which the parse no longer has
    2cmadjabwdpu  a result set naming no analysis, whose key one analysis names
    ebcuvjdibtvy  analyses with no `source_table_analysis`, each with one result set
    aomazcxxuujh  an analysis with no `source_table_analysis` and two result sets
    yevvumq34zrn  an analysis with no `source_table_analysis`, whose one set the parse has is
                  an anchor
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from pondie.extraction.record import fix
from pondie.formats import parse_keys, values
from pondie.normalization.coordinate_space import resolve

FIXTURES = Path(__file__).parent / "fixtures" / "record_parse_links"
ARTICLES = sorted(p.name for p in FIXTURES.iterdir())


def paper(article: str, tmp_path: Path) -> tuple[dict, Path]:
    """The trimmed record, and its parse copied where a repair may read it."""
    shutil.copy(FIXTURES / article / "coordinate_parse.json", tmp_path / "coordinate_parse.json")
    record = json.loads((FIXTURES / article / "record.json").read_text())
    return record, tmp_path / "coordinate_parse.json"


def known(parse: Path) -> set[str]:
    return set(parse_keys.parse_keys(parse_keys.load(parse)))


def keys_by_analysis(record: dict, parse: Path) -> dict[str, list[str]]:
    return {
        a["local_id"]: parse_keys.analysis_keys(a, record, known(parse))
        for a in record["analyses"]
    }


def test_a_coordinate_set_outranks_a_source_table_analysis_shared_by_its_siblings(tmp_path):
    record, parse = paper("k7iqieq24uuk", tmp_path)
    linked = keys_by_analysis(record, parse)
    # 'Table 2 (Left FFA, positive)' reports the left-FFA seed's map, not the anchor table
    # all five seeds' `source_table_analysis` names.
    assert linked["a_s1_table_003_2_4"] == ["analysis#b4f16f545ea6b269"]
    assert len({k for keys in linked.values() for k in keys}) == 5
    assert "analysis#ea5c5991aa18314c" not in {k for keys in linked.values() for k in keys}


def test_a_key_the_parse_no_longer_has_links_nothing(tmp_path):
    record, parse = paper("lvxjjjen5yyi", tmp_path)
    [coordinate_set] = record["coordinate_sets"]
    assert coordinate_set["local_id"] not in known(parse)
    assert keys_by_analysis(record, parse) == {
        "a_analysis_8385027718606d40": ["analysis#8385027718606d40"]
    }


def test_analyses_with_no_set_keep_the_key_they_share(tmp_path):
    record, parse = paper("ebcuvjdibtvy", tmp_path)
    linked = keys_by_analysis(record, parse)
    axes = [a for a in linked if a.startswith("a_analysis_df03adc40ac492c0")]
    assert len(axes) == 3
    assert all(linked[a] == ["analysis#df03adc40ac492c0"] for a in axes)
    assert linked["a_t2_1"] == ["analysis#df03adc40ac492c0"]


def test_without_the_parse_nothing_is_linked(tmp_path):
    record, _ = paper("k7iqieq24uuk", tmp_path)
    assert all(not parse_keys.analysis_keys(a, record, set()) for a in record["analyses"])


def test_a_stale_set_takes_its_analysis_s_key(tmp_path):
    record, parse = paper("lvxjjjen5yyi", tmp_path)
    notes = fix.reconcile_coordinate_set_links(record, parse)
    assert record["coordinate_sets"][0]["local_id"] == "analysis#8385027718606d40"
    assert notes == [
        (
            "coordinate_sets['analysis#a4cca602fd750d3d'] -> 'analysis#8385027718606d40': not a "
            "key of the parse; its analysis 'a_analysis_8385027718606d40' names "
            "'analysis#8385027718606d40'"
        )
    ]


def test_a_result_set_naming_no_analysis_takes_the_one_that_names_it(tmp_path):
    record, parse = paper("2cmadjabwdpu", tmp_path)
    notes = fix.reconcile_coordinate_set_links(record, parse)
    assert record["coordinate_sets"][0]["analysis"] == "a_brb32646_tbl1_1"
    assert len(notes) == 1


def test_a_set_several_analyses_name_is_left_and_each_disagreement_reported(tmp_path):
    record, parse = paper("k7iqieq24uuk", tmp_path)
    notes = fix.reconcile_coordinate_set_links(record, parse)
    anchor = next(c for c in record["coordinate_sets"] if c["local_id"].endswith("aa18314c"))
    assert "analysis" not in anchor
    assert sum("all name 'analysis#ea5c5991aa18314c'" in n for n in notes) == 1
    assert sum("disagrees with its coordinate sets" in n for n in notes) == 5
    # Reported, not rewritten: what the model wrote stays.
    assert {values.read(a["source_table_analysis"]) for a in record["analyses"]} == {
        "analysis#ea5c5991aa18314c"
    }


def test_a_set_is_not_given_an_analysis_that_has_its_own(tmp_path):
    record, parse = paper("k7iqieq24uuk", tmp_path)
    left_ffa = "a_s1_table_003_2_4"
    record["analyses"] = [a for a in record["analyses"] if a["local_id"] == left_ffa]
    record["coordinate_sets"] = [
        c for c in record["coordinate_sets"] if c.get("analysis") in (None, left_ffa)
    ]
    fix.reconcile_coordinate_set_links(record, parse)
    anchor = next(c for c in record["coordinate_sets"] if c["local_id"].endswith("aa18314c"))
    assert "analysis" not in anchor


@pytest.mark.parametrize("article", ["aomazcxxuujh", "yevvumq34zrn"])
def test_source_table_analysis_is_filled_only_from_one_result_set(article, tmp_path):
    record, parse = paper(article, tmp_path)
    fix.reconcile_coordinate_set_links(record, parse)
    assert "source_table_analysis" not in record["analyses"][0]


def test_an_analysis_with_one_result_set_takes_its_key(tmp_path):
    record, parse = paper("ebcuvjdibtvy", tmp_path)
    fix.reconcile_coordinate_set_links(record, parse)
    by_id = {a["local_id"]: a for a in record["analyses"]}
    filled = by_id["a_t2_1"]["source_table_analysis"]
    assert filled["value"] == "analysis#df03adc40ac492c0"
    assert (filled["value_source"], filled["evidence"]["status"]) == ("generated", "not_found")
    assert by_id["a_t2_2"]["source_table_analysis"]["value"] == "analysis#ccc52bd953a6083b"


@pytest.mark.parametrize("article", ARTICLES)
def test_reconciling_twice_changes_nothing_more(article, tmp_path):
    record, parse = paper(article, tmp_path)
    fix.reconcile_coordinate_set_links(record, parse)
    once = json.dumps(record, sort_keys=True)
    fix.reconcile_coordinate_set_links(record, parse)
    assert json.dumps(record, sort_keys=True) == once


@pytest.mark.parametrize("article", ARTICLES)
def test_reconciling_changes_no_analysis_s_keys(article, tmp_path):
    """The fills make the record say what `analysis_keys` already reads from it."""
    record, parse = paper(article, tmp_path)
    before = keys_by_analysis(record, parse)
    fix.reconcile_coordinate_set_links(record, parse)
    assert keys_by_analysis(record, parse) == before


def test_the_space_is_read_off_the_coordinate_set_s_points():
    analysis = {"local_id": "a1", "coordinate_space": None, "tables": [],
                "source_table_analysis": "anchor"}
    record = {"tables": [], "analyses": [analysis],
              "coordinate_sets": [{"local_id": "seed_map", "analysis": "a1", "role": "result"}]}
    points = {"anchor": [{"space": "TAL"}], "seed_map": [{"space": "MNI"}]}
    decided = resolve(analysis, record, points)
    assert (decided.value, decided.reason) == ("MNI", "parsed coordinates")
