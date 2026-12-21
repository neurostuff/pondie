"""The wrapped working record and the study record convert into each other without loss."""

import json
from pathlib import Path

import pytest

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
    back = sidecar.from_record(record)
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
    assert sidecar.from_record(record)["groups"] == wrapped["groups"]
