"""The wrapped reply, the in-memory record and the study record convert into each other
without loss."""

import json
from pathlib import Path

import pytest

from pondie.formats import values
from pondie.schema import sidecar

BENCHMARKS = sorted((Path(__file__).resolve().parents[1] / "benchmarks").glob("*/*.extraction.json"))


def _without_evidence_status(node):
    """The record has no `evidence.status`: `sets` already says whether quotes were found."""
    if isinstance(node, dict):
        return {
            k: _without_evidence_status(v)
            for k, v in node.items()
            if not (k == "status" and set(node) <= {"status", "sets", "unlocated_quotes"})
        }
    if isinstance(node, list):
        return [_without_evidence_status(v) for v in node]
    return node


@pytest.mark.parametrize("path", BENCHMARKS, ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_benchmark_records_round_trip(path):
    wrapped = json.loads(path.read_text())
    record = sidecar.to_record(wrapped)
    assert not any(sidecar.is_wrapped(v) for v in record.values())
    back = values.unown(sidecar.from_record(record))
    for name in sidecar.ROOT_LISTS:
        if name not in wrapped:
            assert record[name] == []
            back.pop(name)
    assert _without_evidence_status(back) == _without_evidence_status(wrapped)


def test_a_wrapper_becomes_a_value_and_an_evidence_entry():
    spans = [{"spans": [{"text": "twenty adults", "section": "methods"}]}]
    wrapped = {
        "local_id": "STUDY",
        "groups": [
            {
                "local_id": "g1",
                "enrolled_count": {
                    "extraction_status": "extracted",
                    "value": 20,
                    "value_source": "reported",
                    "evidence": {"status": "present", "sets": spans},
                },
                "age_mean": {
                    "extraction_status": "not_reported",
                    "unreported_reason": "outside_text",
                    "evidence": {"status": "not_applicable"},
                },
            }
        ],
    }
    record = sidecar.to_record(wrapped)
    assert record["groups"] == [{"local_id": "g1", "enrolled_count": 20}]
    assert record["evidence"] == [
        {"path": "groups[0].enrolled_count", "extraction_status": "extracted", "value_source": "reported", "sets": spans},
        {"path": "groups[0].age_mean", "extraction_status": "not_reported", "unreported_reason": "outside_text"},
    ]
    owned = sidecar.from_record(record)
    assert values.unown(owned)["groups"] == wrapped["groups"]
    group = owned["groups"][0]
    assert group["enrolled_count"] == 20 and group["age_mean"] is None
    assert group["_evidence"]["age_mean"] == {
        "extraction_status": "not_reported",
        "unreported_reason": "outside_text",
        "evidence": {"status": "not_applicable"},
    }
    assert sidecar.own(json.loads(json.dumps(wrapped)))["groups"] == owned["groups"]


def test_a_field_reads_and_writes_the_wrapper_it_was_split_from():
    group = {"local_id": "g1", "n": 3, "_evidence": {"n": {"extraction_status": "extracted"}}}
    field = values.at(group, "n")
    assert dict(field) == {"extraction_status": "extracted", "value": 3}
    field["value"] = 4
    del field["value"]
    assert group["n"] is None
    values.place(group, "n", 5)
    assert group == {"local_id": "g1", "n": 5}


def test_own_leaves_a_wrapper_in_a_slot_the_schema_does_not_wrap():
    stray = {"extraction_status": "extracted", "value": "x"}
    document = {"groups": [{"local_id": "g1", "local_id_note": dict(stray)}]}
    assert sidecar.own(document)["groups"][0]["local_id_note"] == stray
