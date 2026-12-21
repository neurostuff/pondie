"""Reading a corpus of records from disk, in the in-memory form (`values`, `schema.sidecar`)."""

from __future__ import annotations

import glob as globlib
import json
from pathlib import Path
from typing import Iterator

from pondie import paths
from pondie.schema import sidecar

__all__ = ["DEFAULT", "edit_records", "iter_records"]

#: Every run's records.
DEFAULT = (str(paths.RUNS / "*" / "records" / "*.extraction.json"),)


def _paths(patterns: tuple[str, ...]) -> list[str]:
    return [p for p in sorted({p for pattern in patterns for p in globlib.glob(pattern)})
            if not p.endswith(".raw.json")]


def iter_records(patterns: tuple[str, ...] = DEFAULT) -> Iterator[tuple[str, dict]]:
    """(study id, record body) for every readable record the patterns reach."""
    for path in _paths(patterns):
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
    for path in _paths(patterns):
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
