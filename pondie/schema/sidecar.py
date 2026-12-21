"""Convert between the record pondie works on and the study record it writes (study-schema 0.3).

pondie's stages hold the record with each value bare in its slot and the rest of its
wrapper -- status, source, reason, evidence, normalization -- in the entity's
`values.EVIDENCE` map, by slot name (see `pondie.formats.values`). The study record keeps
the same entries in its root `evidence` list (and `normalized` list), keyed by the slot's
path: `analyses[0].effect.cells[1].level`. Paths are computed here, at the file boundary,
so nothing in between has to keep them right while entities move.

    own(document)        a decoded reply's wrappers split into value and entry, in place
    to_record(document)  the record pondie writes
    from_record(record)  the entries put back beside their slots
    to_working(document) a record document of either era, ready for the stages: every
                         definition list present, every extracted value with an entry
    read(path)           `to_working` of a record file
    write(path, document) the record, as every record file is written

A file written before study-schema 0.3 holds wrappers in place; `to_working` splits them
with `own`, so `read` takes one as readily as a file written since.

`from_record(to_record(r))` gives back `r` except for what the record does not carry: the
entry's `evidence.status`, which `sets` already says (`present` when there are sets,
`not_found` or `not_applicable` otherwise), and a slot left `None` with no entry.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from pondie.formats import values

#: The ten definition lists a record must state, `[]` when the paper has none.
ROOT_LISTS = (
    "groups",
    "tasks",
    "assessments",
    "measures",
    "acquisitions",
    "devices",
    "preprocessings",
    "model_estimations",
    "inference_settings",
    "regions",
)


def is_wrapped(node: Any) -> bool:
    return isinstance(node, dict) and "extraction_status" in node


def _evidence_entry(path: str, part: dict) -> dict:
    entry: dict[str, Any] = {"path": path, "extraction_status": part["extraction_status"]}
    for key in ("value_source", "unreported_reason"):
        if part.get(key) is not None:
            entry[key] = part[key]
    old = part.get("evidence") or {}
    if old.get("sets"):
        entry["sets"] = old["sets"]
    if old.get("unlocated_quotes"):
        entry["unlocated_quotes"] = old["unlocated_quotes"]
    return entry


def own(document: dict, schema=None) -> dict:
    """Split every wrapper in a slot the wrapped view wraps, in place; return `document`.

    Only those slots: a wrapper anywhere else is a model's slip -- around a reference, a
    nested entity's list, or an entity carrying wrapper keys -- and `fix.shape` repairs
    each as it always has. A payload's Study slots sit under `study`, and are split too.
    Idempotent, so it runs wherever a document enters: decoding, loading, each repair
    sequence.
    """
    from pondie.extraction.record import walk
    from pondie.schema import reader

    schema = schema or reader.extraction()
    roots = [document]
    if isinstance(document.get("study"), dict):
        roots.append(document["study"])
    for root in roots:
        for slot in list(walk.fields(root, schema)):
            raw = slot.owner.get(slot.key)
            if values.is_field(raw) and not isinstance(raw, values.Field):
                values.put(slot.owner, slot.key, raw)
    return document


def to_record(document: dict) -> dict:
    """The study record: values in place, every entry in the root lists by path.

    A wrapper still sitting anywhere -- a slip no repair settled -- is written as one was
    before entries were kept beside their slots: its entry at its path, its value in place.
    """
    evidence: list[dict] = []
    normalized: list[dict] = []

    def emit(part: dict, path: str) -> None:
        evidence.append(_evidence_entry(path, part))
        for norm in part.get("normalized") or []:
            normalized.append({"path": path, **norm})

    def walk(node: Any, path: str) -> Any:
        if is_wrapped(node):
            emit(node, path)
            if node["extraction_status"] != "extracted":
                return None
            return walk(node.get("value"), path)
        if isinstance(node, dict):
            entries = node.get(values.EVIDENCE) or {}
            out = {}
            for key, item in node.items():
                if key == values.EVIDENCE or (path == "" and key in ("evidence", "normalized")):
                    continue
                here = f"{path}.{key}" if path else key
                part = entries.get(key)
                if part is not None:
                    emit(part, here)
                    if part["extraction_status"] != "extracted":
                        continue
                converted = walk(item, here)
                if converted is not None:
                    out[key] = converted
            return out
        if isinstance(node, list):
            return [walk(item, f"{path}[{i}]") for i, item in enumerate(node)]
        return node

    record = walk(copy.deepcopy(document), "")
    for name in ROOT_LISTS:
        record.setdefault(name, [])
    record["evidence"] = evidence
    if normalized:
        record["normalized"] = normalized
    return record


def _owner(record: dict, path: str) -> tuple[dict, str]:
    """The node holding the slot at `path`, and the slot's name."""
    node: Any = record
    segments = path.split(".")
    for segment in segments[:-1]:
        name, _, index = segment.partition("[")
        node = node[name]
        if index:
            node = node[int(index.rstrip("]"))]
    return node, segments[-1]


def from_record(record: dict) -> dict:
    """The record with each root entry put back beside its slot."""
    document = copy.deepcopy(record)
    entries = document.pop("evidence", []) or []
    normalized: dict[str, list[dict]] = {}
    for item in document.pop("normalized", []) or []:
        item = dict(item)
        normalized.setdefault(item.pop("path"), []).append(item)
    for found in entries:
        sets = found.get("sets") or []
        part: dict[str, Any] = {"extraction_status": found["extraction_status"]}
        for key in ("value_source", "unreported_reason"):
            if found.get(key) is not None:
                part[key] = found[key]
        evidence: dict[str, Any] = {
            "status": (
                "present"
                if sets
                else (
                    "not_applicable"
                    if found["extraction_status"] == "not_reported"
                    else "not_found"
                )
            )
        }
        if sets:
            evidence["sets"] = sets
        if found.get("unlocated_quotes"):
            evidence["unlocated_quotes"] = found["unlocated_quotes"]
        part["evidence"] = evidence
        if found["path"] in normalized:
            part["normalized"] = normalized[found["path"]]
        owner, key = _owner(document, found["path"])
        owner.setdefault(values.EVIDENCE, {})[key] = part
        owner.setdefault(key, None)
    return document


def _wrap_bare(document: dict, schema=None) -> dict:
    """Give every bare value in a wrapped slot an entry, in place.

    The record lets a model-extracted value stand with no evidence entry: it was extracted
    and no span was found for it, which an entry says as `evidence.status: not_found`.
    `value_source` is left unstated, as the record left it.
    """
    from pondie.extraction.record import walk
    from pondie.schema import reader

    schema = schema or reader.extraction()
    for slot in list(walk.fields(document, schema)):
        if slot.value is None or values.is_field(slot.value):
            continue
        slot.owner.setdefault(values.EVIDENCE, {})[slot.key] = {
            "extraction_status": "extracted",
            "evidence": {"status": "not_found"},
        }
    return document


def to_working(document: dict, schema=None) -> dict:
    """A record document, from a file of either era, ready for the stages.

    A file written before study-schema 0.3 may leave out a definition list the paper had
    nothing for: the old compact form dropped every `[]`. The record requires the ten lists,
    so a missing one is read as `[]`, which is what the old writer meant by leaving it out.
    """
    from pondie.extraction.record import walk
    from pondie.schema import reader

    schema = schema or reader.extraction()
    document = own(from_record(document), schema)
    for name in ROOT_LISTS:
        document.setdefault(name, [])
    # A null is an absent slot. The study record's own model writes one for every slot it
    # has, the deterministic ones too, and the wrapped view does not declare those.
    for entity in list(walk.entities(document, schema)):
        declared = schema.attributes(entity.class_name) or {}
        kept = entity.node.get(values.EVIDENCE) or {}
        for key in [
            k for k, v in entity.node.items() if v is None and k not in declared and k not in kept
        ]:
            del entity.node[key]
    return _wrap_bare(document, schema)


def read(path: Path | str, schema=None) -> dict:
    """A record file, ready for the stages; see `to_working`."""
    return to_working(json.loads(Path(path).read_text(encoding="utf-8")), schema)


def write(path: Path | str, document: dict) -> None:
    """Write a document to `path` as the study record."""
    text = json.dumps(to_record(document), indent=1, ensure_ascii=False) + "\n"
    Path(path).write_text(text, encoding="utf-8")


__all__ = [
    "ROOT_LISTS",
    "own",
    "from_record",
    "is_wrapped",
    "to_working",
    "read",
    "to_record",
    "write",
]
