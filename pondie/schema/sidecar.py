"""Convert between pondie's wrapped working record and the study record (study-schema 0.3).

pondie's stages still pass records in which every model-extracted value is an
`ExtractedValue` wrapper -- `{extraction_status, value, value_source, unreported_reason,
evidence, normalized}`. The study record holds the bare value in place, and every wrapper's
remainder moves to the root `evidence` list (and `normalized` list), keyed by the slot's path:
`analyses[0].effect.cells[1].level`.

    to_record(wrapped)   the record pondie writes
    from_record(record)  the wrapped form back, for stages that still read wrappers
    read(path)           a record file as the wrapped form, whichever way it was written:
                         every value a wrapper, every definition list present
    write(path, wrapped) the record, as every record file is written

`from_record` leaves a wrapped document as it is, so `read` takes a file from before
study-schema 0.3 as readily as one after. `to_record` keeps the evidence entries a document
already has at its root and adds the wrappers' entries by path, a wrapper's replacing an
entry for the same path, so converting twice is converting once.

`from_record(to_record(r))` gives back `r` except for what the record does not carry: the
wrapper's `evidence.status`, which `sets` already says (`present` when there are sets,
`not_found` or `not_applicable` otherwise), and the wrapper of a slot that was neither
extracted nor stated `not_reported`.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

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


def _evidence_entry(path: str, wrapper: dict) -> dict:
    entry: dict[str, Any] = {"path": path, "extraction_status": wrapper["extraction_status"]}
    for key in ("value_source", "unreported_reason"):
        if wrapper.get(key) is not None:
            entry[key] = wrapper[key]
    old = wrapper.get("evidence") or {}
    if old.get("sets"):
        entry["sets"] = old["sets"]
    if old.get("unlocated_quotes"):
        entry["unlocated_quotes"] = old["unlocated_quotes"]
    return entry


def to_record(wrapped: dict) -> dict:
    """The study record for a wrapped record: values in place, evidence by path."""
    evidence: list[dict] = []
    normalized: list[dict] = []

    def walk(node: Any, path: str) -> Any:
        if is_wrapped(node):
            evidence.append(_evidence_entry(path, node))
            for item in node.get("normalized") or []:
                normalized.append({"path": path, **item})
            if node["extraction_status"] != "extracted":
                return None
            return walk(node.get("value"), path)
        if isinstance(node, dict):
            out = {}
            for key, value in node.items():
                if path == "" and key in ("evidence", "normalized"):
                    continue
                converted = walk(value, f"{path}.{key}" if path else key)
                if converted is not None:
                    out[key] = converted
            return out
        if isinstance(node, list):
            return [walk(item, f"{path}[{i}]") for i, item in enumerate(node)]
        return node

    record = walk(copy.deepcopy(wrapped), "")
    for name in ROOT_LISTS:
        record.setdefault(name, [])
    wrapped_paths = {entry["path"] for entry in evidence}
    kept = [e for e in wrapped.get("evidence") or [] if e.get("path") not in wrapped_paths]
    record["evidence"] = kept + evidence
    normalized_paths = {entry["path"] for entry in normalized}
    kept_normalized = [
        n for n in wrapped.get("normalized") or [] if n.get("path") not in normalized_paths
    ]
    if kept_normalized or normalized:
        record["normalized"] = kept_normalized + normalized
    return record


def _set(record: dict, path: str, wrapper: dict) -> None:
    """Put `wrapper` at `path`, wrapping the value there (or standing in for an absent one)."""
    node: Any = record
    segments = path.split(".")
    for depth, segment in enumerate(segments):
        name, _, index = segment.partition("[")
        last = depth == len(segments) - 1
        if last:
            if name in node:
                wrapper["value"] = node[name]
            node[name] = wrapper
            return
        node = node[name]
        if index:
            node = node[int(index.rstrip("]"))]


def from_record(record: dict) -> dict:
    """The wrapped form of a study record, for stages that still read wrappers."""
    wrapped = copy.deepcopy(record)
    entries = wrapped.pop("evidence", []) or []
    normalized: dict[str, list[dict]] = {}
    for item in wrapped.pop("normalized", []) or []:
        item = dict(item)
        normalized.setdefault(item.pop("path"), []).append(item)
    # Deepest first, so an outer wrapper never hides an inner path.
    for entry in sorted(entries, key=lambda e: -e["path"].count(".")):
        sets = entry.get("sets") or []
        wrapper: dict[str, Any] = {"extraction_status": entry["extraction_status"]}
        for key in ("value_source", "unreported_reason"):
            if entry.get(key) is not None:
                wrapper[key] = entry[key]
        evidence: dict[str, Any] = {
            "status": "present"
            if sets
            else ("not_applicable" if entry["extraction_status"] == "not_reported" else "not_found")
        }
        if sets:
            evidence["sets"] = sets
        if entry.get("unlocated_quotes"):
            evidence["unlocated_quotes"] = entry["unlocated_quotes"]
        wrapper["evidence"] = evidence
        if entry["path"] in normalized:
            wrapper["normalized"] = normalized[entry["path"]]
        _set(wrapped, entry["path"], wrapper)
    return wrapped


def wrap_bare(document: dict, schema=None) -> dict:
    """Wrap every bare value in a slot the working schema wraps, in place.

    The record lets a model-extracted value stand with no evidence entry: it was extracted
    and no span was found for it, which the wrapper says as `evidence.status: not_found`.
    `from_record` wraps only the slots that have an entry, so this finishes the job for a
    stage that reads every value as a wrapper. `value_source` is left unstated, as the
    record left it.
    """
    from pondie.extraction.record import walk
    from pondie.schema import reader, working

    schema = schema or reader.load(working.tree())
    for slot in list(walk.fields(document, schema)):
        if slot.value is None or is_wrapped(slot.value):
            continue
        slot.owner[slot.key] = {
            "extraction_status": "extracted",
            "value": slot.value,
            "evidence": {"status": "not_found"},
        }
    return document


def to_working(document: dict, schema=None) -> dict:
    """A record document, from a file of either era, as the wrapped working form.

    A file written before study-schema 0.3 may leave out a definition list the paper had
    nothing for: the old compact form dropped every `[]`. The record requires the ten lists,
    so a missing one is read as `[]`, which is what the old writer meant by leaving it out.
    """
    from pondie.extraction.record import walk
    from pondie.schema import reader, working

    schema = schema or reader.load(working.tree())
    document = from_record(document)
    for name in ROOT_LISTS:
        document.setdefault(name, [])
    # A null is an absent slot. The study record's own model writes one for every slot it
    # has, the deterministic ones too, and the working schema does not declare those.
    for entity in list(walk.entities(document, schema)):
        declared = schema.attributes(entity.class_name) or {}
        for key in [k for k, v in entity.node.items() if v is None and k not in declared]:
            del entity.node[key]
    return wrap_bare(document, schema)


def read(path: Path | str, schema=None) -> dict:
    """A record file as the wrapped working form; see `to_working`."""
    return to_working(json.loads(Path(path).read_text(encoding="utf-8")), schema)


def dumps(wrapped: dict) -> str:
    """The record text pondie writes for a wrapped record."""
    return json.dumps(to_record(wrapped), indent=1, ensure_ascii=False) + "\n"


def write(path: Path | str, wrapped: dict) -> None:
    """Write a wrapped record to `path` as the study record."""
    Path(path).write_text(dumps(wrapped), encoding="utf-8")


__all__ = [
    "ROOT_LISTS",
    "dumps",
    "from_record",
    "is_wrapped",
    "to_working",
    "read",
    "to_record",
    "wrap_bare",
    "write",
]
