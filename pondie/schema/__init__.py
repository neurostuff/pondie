"""Where the schema is, and the code that reads it.

The schema itself -- the LinkML YAML and the prose the model is shown -- is authored in the
`study-schema` repository and carried here as a git submodule. It is data: pondie owns every
line of Python that reads it, so there is one implementation of "what a record is" and it is
in one place.

    pondie.schema.reader     READ the schema: classes, slots, ranges, what a slot means
    pondie.schema.working    the wrapped working schema, projected from the study record
    pondie.schema.sidecar    convert a wrapped record to the study record and back
    pondie.schema.checks     what has to hold for the record and pondie to agree
    pondie.schema.authoring  read the YAML as YAML, for the projection and the checks

study-schema 0.3 publishes one record, `RECORD` (also `STORAGE`, the name the stages use for
"the schema the record is checked against"). `EXTRACTION` is the working schema: projected
on first use into a cache directory, since nothing commits it.

`reader` is the one every consumer wants. It answers through LinkML's own `SchemaView`
rather than by walking the documents, so inheritance, `slot_usage` and `default_range` are
the language's answers and not ours. `authoring` is the narrow remainder: questions about
the marks on the source files, which only the generator and the checks ask, and which a
consumer of a record has no reason to.

`ROOT` is resolved rather than imported, because the schema is no longer a Python
distribution to anchor on. `PONDIE_SCHEMA_DIR` wins when set -- that is how a caller points at
a different checkout -- and the submodule beside this package is the default. Neither is
trusted: a directory without the study record in it is reported here, by name, rather than
as a missing-file error from whichever module happened to read first.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path


def _root() -> Path:
    override = os.environ.get("PONDIE_SCHEMA_DIR")
    candidate = (
        Path(override).expanduser().resolve()
        if override
        else Path(__file__).resolve().parents[2] / "study_schema"
    )
    linkml = candidate / "src" / "study_schema" / "linkml"
    if not (linkml / "neuroimaging-study.yaml").is_file():
        remedy = (
            "point PONDIE_SCHEMA_DIR at a study-schema checkout"
            if override
            else "run `git submodule update --init`, or set PONDIE_SCHEMA_DIR to a checkout"
        )
        source = "PONDIE_SCHEMA_DIR" if override else "the study_schema submodule"
        raise RuntimeError(f"no schema at {candidate} (from {source}); {remedy}")
    return candidate


#: The study-schema checkout: LinkML YAML, and the prose sent to the model as prompt input.
ROOT = _root()

#: The LinkML schemas live inside the checkout's package (`src/study_schema/linkml`).
LINKML = ROOT / "src" / "study_schema" / "linkml"

#: The guides sent to the model as prompt input (`extraction-readme.md`,
#: `representing-models.md`), which the wheel does not ship.
GUIDES = ROOT / "docs" / "guides"

#: The study record, which is what pondie writes and what storage holds.
RECORD = LINKML / "neuroimaging-study.yaml"
STORAGE = RECORD


def __getattr__(name: str):
    # The working schema is written on first use, not on import: importing pondie.schema
    # for `ROOT` or `RECORD` should not touch the cache.
    if name == "EXTRACTION":
        from pondie.schema import working

        return working.tree()
    raise AttributeError(name)


@lru_cache(maxsize=1)
def entity_lists() -> dict[str, str]:
    """Payload key -> the Study attribute holding that entity list, over the extraction
    schema. Cached because it parses the schema, and asked for by three layers: the payload
    merge, the prompt renderer, and the shape fixes."""
    from pondie.schema import reader

    from pondie.schema import working

    return reader.entity_lists(reader.load(working.tree()))


@lru_cache(maxsize=None)
def code_fills(class_name: str, attribute: str) -> bool:
    """Whether code fills this slot rather than a model: `deterministic` in storage, and
    not a type designator.

    The working schema keeps the ones pondie fills (`working.PONDIE_FILLS`) so a
    record can carry them, which hides the distinction there. Asking a model for one only
    produces an answer code overwrites, or, where nothing does, one in the wrong shape.

    A designator (`Acquisition.acquisition_type`) is `deterministic` in storage too, but the
    model names it, and it decides which subclass's slots an entity has. An identifier is the
    model's too: it assigns every `local_id`.
    """
    from pondie.schema import reader

    spec = (reader.load(STORAGE).attributes(class_name) or {}).get(attribute)
    return (
        spec is not None
        and "deterministic" in (spec.in_subset or [])
        and not spec.designates_type
        and not spec.identifier
    )


__all__ = ["ROOT", "LINKML", "GUIDES", "EXTRACTION", "RECORD", "STORAGE", "entity_lists", "code_fills"]
