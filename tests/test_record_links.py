"""`CoordinateSet.analyses`, the one link from a record's analyses to its coordinate parse, on
real ns-pond records.

`fixtures/record_links/<article id>/` holds a catalog record in the earlier form (an analysis's
`source_table_analysis`, a set's single `analysis`), trimmed to those fields, beside the paper's
coordinate parse cut to the analyses they name:

    k7iqieq24uuk  five seed analyses name the 'Table 2' anchor; each has its own result set
    ebcuvjdibtvy  three axis analyses name one entry another analysis's set already holds
    2cmadjabwdpu  a result set naming no analysis, whose key one analysis names
    lvxjjjen5yyi  normalized after a re-parse: the analysis names the new key, its set the old
    aomazcxxuujh  an analysis with two result sets and no `source_table_analysis`
    yevvumq34zrn  an analysis whose sets are an anchor and a result on a superseded key

`revisions.json` holds, per paper, the normalized record's sets, the uploaded revision's old
key -> new keys map and the revised parse's keys: lvxjjjen5yyi (an edit), tlhtifbml3uw (a
split), mdywwdfjkvlb (eight analyses merged into one), x34do2nztvnw (every analysis omitted).
"""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import pytest

from pondie.formats import parse_keys, record_links
from pondie.formats import values

FIXTURES = Path(__file__).parent / "fixtures" / "record_links"
ARTICLES = sorted(p.name for p in FIXTURES.iterdir() if p.is_dir())
REVISIONS = json.loads((FIXTURES / "revisions.json").read_text())


def paper(article: str, tmp_path: Path) -> tuple[dict, list[dict]]:
    """The trimmed record, and its parse's entries."""
    shutil.copy(FIXTURES / article / "coordinate_parse.json", tmp_path / "coordinate_parse.json")
    record = json.loads((FIXTURES / article / "record.json").read_text())
    return record, parse_keys.load(tmp_path / "coordinate_parse.json")


def keys(record: dict) -> dict[str, list[str]]:
    return {a["local_id"]: record_links.analysis_keys(a, record) for a in record["analyses"]}


def test_an_analysis_s_own_set_wins_over_a_key_its_siblings_share(tmp_path):
    record, entries = paper("k7iqieq24uuk", tmp_path)
    notes = record_links.convert(record, entries)
    linked = keys(record)
    # 'Table 2 (Left FFA, positive)' reports the left-FFA seed's map, not the anchor table
    # all five seeds named.
    assert linked["a_s1_table_003_2_4"] == ["analysis#b4f16f545ea6b269"]
    assert len({k for ks in linked.values() for k in ks}) == 5
    anchor = next(c for c in record["coordinate_sets"] if c["local_id"].endswith("aa18314c"))
    assert not anchor.get("analyses")
    assert sum("its coordinate sets" in n for n in notes) == 5


def test_analyses_naming_one_entry_are_all_listed_under_its_set(tmp_path):
    record, entries = paper("ebcuvjdibtvy", tmp_path)
    record_links.convert(record, entries)
    key = "analysis#df03adc40ac492c0"
    held = next(c for c in record["coordinate_sets"] if c["local_id"] == key)
    assert held["analyses"] == [
        "a_t2_1",
        "a_analysis_df03adc40ac492c0",
        "a_analysis_df03adc40ac492c0_2",
        "a_analysis_df03adc40ac492c0_3",
    ]


def test_a_set_naming_no_analysis_lists_the_one_that_names_it(tmp_path):
    record, entries = paper("2cmadjabwdpu", tmp_path)
    record_links.convert(record, entries)
    assert record["coordinate_sets"][0]["analyses"] == ["a_brb32646_tbl1_1"]


def test_a_key_with_no_set_gets_one_with_the_parse_s_role(tmp_path):
    record, entries = paper("lvxjjjen5yyi", tmp_path)
    notes = record_links.convert(record, entries)
    created = next(c for c in record["coordinate_sets"]
                   if c["local_id"] == "analysis#8385027718606d40")
    assert created["analyses"] == ["a_analysis_8385027718606d40"]
    role = values.at(created, "role")
    assert (role["value"], role["value_source"]) == ("result", "generated")
    assert notes == [
        "coordinate_sets['analysis#8385027718606d40']: created for 'a_analysis_8385027718606d40'"
    ]


def test_a_key_the_parse_does_not_have_is_dropped_and_said(tmp_path):
    record, entries = paper("lvxjjjen5yyi", tmp_path)
    entries = [e for e in entries if e["key"] != "analysis#8385027718606d40"]
    notes = record_links.convert(record, entries)
    assert notes == ["analyses[0].source_table_analysis: 'analysis#8385027718606d40' dropped: "
                     "not a key of the parse"]


@pytest.mark.parametrize("article", ARTICLES)
def test_the_old_slots_are_gone_and_converting_again_changes_nothing(article, tmp_path):
    record, entries = paper(article, tmp_path)
    record_links.convert(record, entries)
    assert not any(record_links.OLD_LINK in a for a in record["analyses"])
    assert not any("analysis" in c for c in record["coordinate_sets"])
    once = copy.deepcopy(record)
    assert record_links.convert(record, entries) == []
    assert record == once


def test_a_set_on_a_revised_key_takes_the_revision_s_key():
    held = REVISIONS["lvxjjjen5yyi"]
    record = {"coordinate_sets": copy.deepcopy(held["coordinate_sets"])}
    notes = record_links.revise(record, held["map"], held["known"])
    assert {c["local_id"] for c in record["coordinate_sets"]} <= set(held["known"])
    moved = next(c for c in record["coordinate_sets"]
                 if c["local_id"] == "analysis#8385027718606d40")
    assert moved["analyses"] == ["a_analysis_8385027718606d40"]
    assert "coordinate_sets['analysis#a4cca602fd750d3d'] -> ['analysis#8385027718606d40']" in notes


def test_a_split_set_becomes_one_set_per_part_each_with_its_analyses():
    held = REVISIONS["tlhtifbml3uw"]
    record = {"coordinate_sets": copy.deepcopy(held["coordinate_sets"])}
    record_links.revise(record, held["map"], held["known"])
    parts = {c["local_id"]: c["analyses"] for c in record["coordinate_sets"]}
    assert parts["analysis#3465b295ddcd52f4"] == parts["analysis#b495459a4801c757"] == ["a_t2_1"]


def test_sets_merged_into_one_key_list_every_analysis_of_each():
    held = REVISIONS["mdywwdfjkvlb"]
    record = {"coordinate_sets": copy.deepcopy(held["coordinate_sets"])}
    record_links.revise(record, held["map"], held["known"])
    merged = next(c for c in record["coordinate_sets"]
                  if c["local_id"] == "analysis#a939d372a2717c2d")
    assert merged["analyses"] == [f"a_tbl2_{n}" for n in range(1, 9)]
    ids = [c["local_id"] for c in record["coordinate_sets"]]
    assert len(ids) == len(set(ids))


def test_a_set_the_revision_omits_is_dropped_with_the_reason():
    held = REVISIONS["x34do2nztvnw"]
    record = {"coordinate_sets": copy.deepcopy(held["coordinate_sets"])}
    notes = record_links.revise(record, held["map"], held["known"])
    assert record["coordinate_sets"] == []
    assert len(notes) == 3 and all("the revision omits it" in n for n in notes)


def test_converted_then_revised_the_analysis_has_one_current_key(tmp_path):
    """lvxjjjen5yyi's set and its analysis's old field named two parse revisions of one
    analysis; converted, then carried through the revision, they are one set."""
    record, entries = paper("lvxjjjen5yyi", tmp_path)
    record_links.convert(record, entries)
    held = REVISIONS["lvxjjjen5yyi"]
    record_links.revise(record, held["map"], held["known"])
    assert keys(record) == {"a_analysis_8385027718606d40": ["analysis#8385027718606d40"]}
    assert len(record["coordinate_sets"]) == 1
