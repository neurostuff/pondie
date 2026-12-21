"""Reading records: iteration, and pulling a field out by a dotted path.

Value access goes through `formats.values.value_of`, which takes the wrapper and the
slot's declared shape from the LinkML schema. Why: docs/normalization-rationale.md, "_records".
"""

from __future__ import annotations

import glob as globlib
import json
from pathlib import Path
from typing import Iterator

#: `schema_utils` is the reader that knows a slot's declared shape. It ships in the
#: `study-schema` distribution, which is this repository's submodule installed rather than
#: appended to the path, so the import resolves the same from anywhere.
from pondie import paths
from pondie.formats.values import NOT_REPORTED, value_of
from pondie.schema import sidecar
from pondie.formats import values

__all__ = ["NOT_REPORTED", "edit_records", "iter_records", "strings_at", "value_of"]

DEFAULT = (str(paths.RUNS / "*" / "records" / "*.extraction.json"),)


def iter_records(patterns: tuple[str, ...] = DEFAULT) -> Iterator[tuple[str, dict]]:
    """(study id, record body) for every readable record the patterns reach."""
    for path in sorted({p for pattern in patterns for p in globlib.glob(pattern)}):
        if path.endswith(".raw.json"):
            continue
        try:
            body = json.loads(Path(path).read_text())
        except Exception:  # noqa: BLE001 -- a truncated record is not a reason to stop
            continue
        body = body.get("study") or body
        if isinstance(body, dict):
            yield Path(path).name.split(".")[0], sidecar.to_working(body)


def edit_records(patterns: tuple[str, ...] = DEFAULT) -> Iterator[tuple[str, dict]]:
    """`iter_records`, writing each record back once the caller has edited its body.

    Written as `build` writes a record, so an edit is the only difference on disk.
    """
    for path in sorted({p for pattern in patterns for p in globlib.glob(pattern)}):
        if path.endswith(".raw.json"):
            continue
        try:
            document = json.loads(Path(path).read_text())
        except Exception:  # noqa: BLE001 -- a truncated record is not a reason to stop
            continue
        nested = "study" in document
        body = document["study"] if nested else document
        if not isinstance(body, dict):
            continue
        body = sidecar.to_working(body)
        yield Path(path).name.split(".")[0], body
        if nested:
            document["study"] = sidecar.to_record(body)
            Path(path).write_text(json.dumps(document, indent=1, ensure_ascii=False) + "\n")
        else:
            sidecar.write(path, body)


def strings_at(body: dict, path: str) -> list[str]:
    """Every string a dotted path reaches, descending through lists as it goes.

    `groups.medication_status` and `groups.sex_distribution.category` are both one path.
    """
    nodes: list[object] = [body]
    for step in path.split("."):
        nxt: list[object] = []
        for node in nodes:
            nxt.extend(_descend(node, step))
        nodes = nxt
    return [s for s in (value_of(n) for n in nodes) if isinstance(s, str) and s.strip()]


def _listed(value: object) -> list:
    if value is NOT_REPORTED or value is None:
        return []
    return list(value) if isinstance(value, list) else [value]


def _descend(node: object, step: str) -> list:
    """One step of the walk, telling a wrapped value from a nested entity.

    Why the distinction matters: docs/normalization-rationale.md, "_records".
    """
    if not isinstance(node, dict):
        return []
    child = values.at(node, step)
    if isinstance(child, dict) and "value" not in child and "extraction_status" not in child:
        return [child]
    return _listed(value_of(child, True))
