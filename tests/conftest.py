"""What every test file shares: the two schemas, and the example paper.

WHERE A TEST GOES. `test_<module>.py` for a module's own behaviour, and a file named for
the subject where a test deliberately spans two modules -- `test_rules.py` holds three cases
that check `fix.align_cell_levels` beside `rules.check_cell_terms`, because which of the two
owns a given input is the boundary the design turns on, and testing them apart hides it.
Two files are organised by purpose rather than by module and should stay that way:
`test_repairs.py` is the fix sequence and its ordering constraints, `test_record_defect_fixes.py`
is the five defect classes in docs/record-defects.md with the corpus count each occurred at.

There was no such rule until one file reached 2,559 lines. It was named for a review layer
that lives in another repo, so nothing said what belonged in it, and it collected tests for
nine modules -- five of which already had a file of their own.

Twelve fixtures across twelve files loaded one of these two, under three names -- `sch`,
`classes` and `schema` -- and the names did not track the schemas. `sch` was the extraction
schema in five files and the storage schema in two, so the same identifier meant a different
document depending on which file you were reading. `schema` meant storage in one file and
extraction in another, and shadowed the `pondie.schema` module in both.

The extraction schema was reached by six spellings that all resolved to one path. It is
`reader.extraction()` now, the one spelling.

Session-scoped, not module-scoped, because there is one document per path for the whole run.
That is not a speed claim -- `reader._load` is `lru_cache`d, so twelve module-scoped fixtures
already cost one parse each -- it is that a fixture rebuilt per module invites a test to
mutate it, and `Schema.attributes` returns copies precisely so that cannot happen.

The paper harness below is the other half, and it is most of why the suite had a 2,559-line
file. A record and the text its offsets address are one artefact; finding a pair that agrees
is a dozen lines of hash checking; and every test that reads a real record needs it. So the
tests that needed it all lived in the file that happened to define it. From here they can
live where they belong.

`requires_paper` and `requires_current_record` stay marks rather than becoming fixtures
because they decide at collection time. A test file takes them by name:
`from conftest import requires_paper`.
"""

from __future__ import annotations

import pytest

import json
from pathlib import Path

from pondie import paths, schema
from pondie.extraction.record import validate as validate_record
from pondie.formats import table_parse as tables, text_index
from pondie.schema import reader


@pytest.fixture(scope="session")
def extraction_schema():
    """What a model is asked for: the study record as the stages carry it, wrapped."""
    return reader.extraction()


def wrapped_slot(sch, wrapper: str):
    """The first slot written as `wrapper` (e.g. `ExtractedStringList`), for a test about the
    wrapper type rather than any one slot."""
    for class_name in sch:
        for spec in sch.attributes(class_name).values():
            if sch.wrapper_name(spec) == wrapper:
                return spec
    raise LookupError(wrapper)


@pytest.fixture(scope="session")
def storage_schema():
    """What a record is stored as, and what the validator holds a built record to."""
    return reader.load(schema.STORAGE)


#: This suite's own fixtures, and the bulk corpus `sync_texts` writes. `data/corpus` is
#: gitignored: which papers a checkout has is a property of that checkout, not of the repo.
REPO = paths.REPO
FIXTURES = Path(__file__).resolve().parent / "fixtures"
TEXTS = paths.CORPUS

#: The paper these tests run against: a record and the text it was extracted from.
#:
#: Both ship. `tests/fixtures/paper/` carries the text -- CC-BY, 27 KB -- and the record is
#: `benchmarks/gold/xevP8UDRAVh9.extraction.json`, which was already here. They are one
#: artefact and had been split across a checkout: the examples under `fixtures/examples/`
#: were built by `review-bootstrap-0.1.0` against a `text.tables.txt` that no longer exists
#: anywhere because a later pubget commit changed how tables are inlined. Seventeen tests
#: over spans, offsets and the section index could not run, and had not for a long time --
#: the skip said "sync the corpus", and syncing it did not help, because the text that comes
#: back is a different build.
#:
#: A synced corpus is still used if it happens to hold a matching pair, so a checkout with
#: real data exercises these on its own papers too. The hash is what decides: a text that is
#: merely *present* is not the text a record addresses, and gating on presence alone turned
#: five passing skips into five failures about a hash mismatch, which is not what any of
#: them tests.


def _pairs_with(record_path: Path, text_path: Path) -> bool:
    """Whether this text is THE text this record's offsets address."""
    if not (record_path.is_file() and text_path.is_file()):
        return False
    declared = (
        json.loads(record_path.read_text(encoding="utf-8"))
        .get("extraction_metadata", {})
        .get("source_text_hash")
    )
    digest = text_index.text_hash(text_index.normalize(text_path.read_text(encoding="utf-8")))
    return bool(declared) and declared == digest


def _example_paper() -> tuple[str, Path, Path]:
    """(paper, record, text) for the first pair that agrees, shipped or synced."""
    shipped = FIXTURES / "paper"
    for text in sorted(shipped.glob("*.text.tables.txt")):
        paper = text.name.removesuffix(".text.tables.txt")
        for record in (
            REPO / "benchmarks" / "gold" / f"{paper}.extraction.json",
            FIXTURES / "examples" / f"{paper}.extraction.json",
        ):
            if _pairs_with(record, text):
                return paper, record, text

    for record in sorted((FIXTURES / "examples").glob("*.extraction.json")):
        paper = record.name.removesuffix(".extraction.json")
        text = TEXTS / paper / "processed" / "local" / "text.tables.txt"
        if _pairs_with(record, text):
            return paper, record, text
    return "", Path(), Path()


PAPER, RECORD, TEXT = _example_paper()
PAYLOADS = FIXTURES / "payloads" / PAPER
IDENTIFIERS = FIXTURES / "paper" / f"{PAPER}.identifiers.json"
if not IDENTIFIERS.is_file():
    IDENTIFIERS = TEXTS / PAPER / "identifiers.json"

requires_paper = pytest.mark.skipif(
    not PAPER,
    reason=(
        "no record pairs with a text: neither the shipped fixture pair nor any synced "
        "paper has a text whose hash matches a record's `source_text_hash`"
    ),
)


def _schema_drift() -> list[str]:
    """Slots the example record carries that the schema no longer declares, at any depth.

    The extraction schema became a projection of the storage schema, which moved several
    things -- Study.terms became ModelTerm under ModelEstimation, arms and timepoints moved
    under Study.design, the per-method Analysis payloads collapsed into Analysis.details.
    Rather than migrate a record by hand and call the result extracted, the tests that read
    it skip until a fresh extraction replaces it, and light up on their own when one does.

    At any depth, which is the part this missed. It compared the record's TOP-LEVEL keys
    against `Study`, so a slot renamed three levels down was invisible: the shipped gold
    still carries `InferenceSettings.voxelwise_threshold_value` and two siblings, renamed to
    `height_threshold_*`, and the gate reported the record as current while the validator
    reported six errors.
    """

    if not RECORD.is_file():
        return ["no record"]
    validator = validate_record.Validator(reader.extraction(), None)
    validator.check_record(json.loads(RECORD.read_text(encoding="utf-8")))
    return [error for error in validator.errors if "is not declared on" in error]


_DRIFT = _schema_drift()

requires_current_record = pytest.mark.skipif(
    bool(_DRIFT),
    reason=(
        f"{PAPER}'s record predates the schema now in the tree -- "
        + "; ".join(sorted({d.split(": ", 1)[-1] for d in _DRIFT})[:2])
        + ". Re-extract the paper to re-enable"
        if PAPER
        else "no example paper to check against the schema"
    ),
)


@pytest.fixture(scope="module")
def normalized() -> str:
    return text_index.normalize(TEXT.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def record() -> dict:
    from pondie.schema import sidecar

    return sidecar.read(RECORD)


@pytest.fixture(scope="module")
def enums() -> dict:
    """The vocabularies, which `Validator` now takes from the schema by default.

    A validator built without them silently checks no vocabulary at all -- neither the
    closed ones it should reject on nor the open ones it should warn on -- so a test of
    either has to pass this.
    """

    return reader.extraction().enums


#: The three papers under `data/corpus/` that ship real coordinate tables. Anchored on
#: those rather than on invented fixtures because every defect the table tests guard
#: against was found by running the code over real tables. Here because two files need
#: them -- parsing the tables and rebuilding the text around them -- and splitting one
#: file into both duplicated the harness before this.
TABLE_PAPERS = ("4cRnHYtfSwuK", "5Rw4BhGBShSR", "HU6mqxmtySg3")

requires_tables = pytest.mark.skipif(
    not all(
        (TEXTS / paper / "processed" / "pubget" / "tables.jsonl").is_file()
        for paper in TABLE_PAPERS
    ),
    reason="the synced pubget tables are not present",
)


def _table_fixture(paper: str, table_id: str):
    """One paper's table, straight off disk.

    Attributing its rows to analyses, and rendering the result, belong to the review
    layer -- `ns-validate` owns those and tests them against its own superset of this
    module. What is left here is the parse: the grid, its header, and the markdown
    `text.py` inlines into the paper.
    """

    root = TEXTS / paper
    record = tables.read_manifest(root)[table_id]
    return tables.read_table(
        root / "source" / "pubget",
        record["data_file"],
        label=record["table_label"],
        caption=record["caption"],
    )


# ------------------------------------------------------------------------------- a coordinate parse

#: A real parse and parsed paper, for the headers a written fixture borrows.
PARSE_FIXTURE = Path(__file__).parent / "fixtures" / "coordinate_parse" / "gx2zzUbbydf9" / "parse"

#: Stage-1 spellings of a space, as tests write them, to the parse's `ReportedSpace`.
_SPACES = {"MNI": "MNI", "TAL": "TAL", "TALAIRACH": "TAL", "MNI152": "MNI"}


def _point(point: dict, space: str | None, index: int, origin: str) -> dict:
    values = point.get("values") or []
    values = values if isinstance(values, list) else [values]
    own = _SPACES.get(str(point.get("space") or "").upper())
    return {
        "coordinates": [float(c) for c in point["coordinates"]],
        "space": own if own and own != space else None,
        "row": index if origin == "table" else None,
        "column_group": 0 if origin == "table" else None,
        "text_span": {"start_char": 0, "end_char": 1} if origin == "text" else None,
        "values": [
            {"kind": v.get("kind") or "t", "value": float(v["value"])}
            for v in values
            if isinstance(v, dict) and v.get("value") is not None
        ]
        or None,
        "cluster_size": point.get("cluster_size"),
        "is_subpeak": point.get("is_subpeak"),
        "label": point.get("label"),
    }


def write_parse(study_dir: Path, entries=(), tables=None) -> list[str]:
    """Write `<study_dir>/parse/coordinate_parse.json` from stage-1-shaped entries.

    The tests describe analyses the way the legacy stage-1 file did -- `table_id`, `name`,
    `points` with `coordinates`, `space` and `values`, `withhold` / `mirror_of` for a sign
    split -- and this writes what ingestion writes: a study_schema CoordinateParse whose keys
    are the ones its content gives. `tables` (dicts with `table_id`, `number`, `label`,
    `caption`, `footer`) also writes `parse/parsed_paper.json`; without it, the entries' own
    `table_number`, `table_label`, `table_caption` and `table_footer` say what the tables are.
    Returns the keys, in order.
    """
    from study_schema.keys import key_for
    from study_schema.models.paper_parse import CoordinateParse, ParsedAnalysis

    template = json.loads((PARSE_FIXTURE / "coordinate_parse.json").read_text())
    analyses = []
    for entry in entries:
        table_id = entry.get("table_id")
        prose = table_id in (None, "text", "prose")
        origin = entry.get("source") or ("text" if prose else "table")
        points = entry.get("points") or []
        stated = [str(p.get("space") or "").upper() for p in points]
        space = _SPACES.get(str(entry.get("coordinate_space") or "").upper()) or next(
            (_SPACES[s] for s in stated if s in _SPACES), None
        )
        analysis = {
            "key": "",
            "origin": origin,
            "table_id": table_id if origin == "table" else None,
            "cells": (
                [{"row": i, "column_group": 0} for i in range(max(len(points), 1))]
                if origin == "table"
                else None
            ),
            "text_spans": [{"start_char": 0, "end_char": 1}] if origin == "text" else None,
            "name": entry.get("name") or "",
            "description": entry.get("description"),
            "coordinate_space": space,
            "role": entry.get("role") or "result",
            "statistic": entry.get("statistic"),
            "points": [_point(p, space, i, origin) for i, p in enumerate(points)],
        }
        analysis["key"] = key_for(ParsedAnalysis.model_validate(analysis))
        analyses.append(analysis)
    names = {e.get("name"): a["key"] for e, a in zip(entries, analyses) if not e.get("withhold")}
    for entry, analysis in zip(entries, analyses):
        if entry.get("withhold"):
            analysis["split"] = {
                "half": "inverse",
                "original_analysis": names.get(entry.get("mirror_of")),
                "rule": "sign_of_directional_statistic",
            }
    halves = {a["split"]["original_analysis"] for a in analyses if a.get("split")}
    for analysis in analyses:
        if analysis["key"] in halves:
            analysis["split"] = {"half": "original", "rule": "sign_of_directional_statistic"}
    doc = {
        "header": template["header"],
        "parse_id": text_index.text_hash(json.dumps(analyses, sort_keys=True)),
        "text_sha256": template["text_sha256"],
        "analyses": analyses,
    }
    CoordinateParse.model_validate(doc)
    out = study_dir / "parse"
    out.mkdir(parents=True, exist_ok=True)
    (out / "coordinate_parse.json").write_text(json.dumps(doc, indent=1))
    if tables is None:
        seen = {}
        for e in entries:
            tid = e.get("table_id")
            if tid in (None, "text", "prose") or tid in seen:
                continue
            seen[tid] = {
                "table_id": tid,
                "number": e.get("table_number"),
                "label": e.get("table_label"),
                "caption": e.get("table_caption"),
                "footer": e.get("table_footer"),
            }
        tables = list(seen.values()) or None
    if tables is not None:
        paper = json.loads((PARSE_FIXTURE / "parsed_paper.json").read_text())
        paper["tables"] = [
            {
                "table_id": str(t["table_id"]),
                "number": None if t.get("number") is None else str(t["number"]),
                "label": t.get("label"),
                "caption": t.get("caption"),
                "footer": t.get("footer"),
            }
            for t in tables
        ]
        (out / "parsed_paper.json").write_text(json.dumps(paper, indent=1))
    return [a["key"] for a in analyses]
