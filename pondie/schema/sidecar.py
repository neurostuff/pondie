"""Convert between pondie's wrapped working record and the study record (study-schema 0.3).

pondie's stages still pass records in which every model-extracted value is an
`ExtractedValue` wrapper -- `{extraction_status, value, value_source, unreported_reason,
evidence, normalized}`. The study record holds the bare value in place, and every wrapper's
remainder moves to the root `evidence` list (and `normalized` list), keyed by the slot's path:
`analyses[0].effect.cells[1].level`.

    to_record(wrapped)   the record pondie writes
    from_record(record)  the wrapped form back, for stages that still read wrappers

`from_record(to_record(r))` gives back `r` except for what the record does not carry: the
wrapper's `evidence.status`, which `sets` already says (`present` when there are sets,
`not_found` or `not_applicable` otherwise), and the wrapper of a slot that was neither
extracted nor stated `not_reported`.
"""

from __future__ import annotations

import copy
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
    record["evidence"] = evidence
    if normalized:
        record["normalized"] = normalized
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


__all__ = ["ROOT_LISTS", "from_record", "is_wrapped", "to_record"]
