"""The link from a record's analyses to the coordinate parse: `CoordinateSet.analyses`.

A coordinate set is keyed by its parse key (`CoordinateSet.local_id`) and lists every analysis
read from it or using it. Many-to-many: a table section the parse keeps as one set lists each
analysis it holds, and an analysis appears in every set it reports or uses. An analysis's
coordinates are those of the sets that list it (`analysis_keys`).

Two operations keep the link right:

    convert  a record in the earlier form (`Analysis.source_table_analysis`, and a set's single
             `analysis`) into this one, once, where such a record enters
    revise   a record's set keys carried through a revised parse's old key -> new keys map
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from typing import Any

from pondie.formats import parse_keys, values

#: The earlier form's slot, read only by `convert`.
OLD_LINK = "source_table_analysis"


def analysis_keys(analysis: Mapping[str, Any], record: Mapping[str, Any]) -> list[str]:
    """The parse keys of `analysis`: the `local_id`s of `record`'s coordinate sets that list it,
    in record order."""
    owner = analysis.get("local_id")
    if not isinstance(owner, str):
        return []
    return [
        str(coordinate_set["local_id"])
        for coordinate_set in record.get("coordinate_sets") or []
        if isinstance(coordinate_set, Mapping)
        and owner in (coordinate_set.get("analyses") or [])
        and coordinate_set.get("local_id")
    ]


def convert(record: dict[str, Any], entries: Iterable[Mapping[str, Any]]) -> list[str]:
    """Move `record`'s links into `CoordinateSet.analyses`, in place; one line per change.

    `entries` are the parse analyses the record was made against (`key`, `role`). Per analysis
    with a `source_table_analysis` key K:

    - K not a key of the parse: dropped;
    - a set on a key of the parse already lists the analysis: if it is not K, the sets win
      and K is dropped (where the two disagree the set is the more often right);
    - otherwise the analysis is added to set K's `analyses`, which is created when the record
      has none, with the parse entry's role, `generated`: several analyses read from one
      entry all list under it.

    A set's single `analysis` becomes `analyses` first. The old slot is then gone.
    """
    roles = {str(e.get("key")): e.get("role") for e in entries if e.get("key")}
    notes: list[str] = []
    sets = [c for c in record.get("coordinate_sets") or [] if isinstance(c, dict)]
    for coordinate_set in sets:
        if "analysis" in coordinate_set:
            owner = coordinate_set.pop("analysis")
            listed = list(coordinate_set.get("analyses") or [])
            if isinstance(owner, str) and owner and owner not in listed:
                listed.append(owner)
            coordinate_set["analyses"] = listed
    for index, analysis in enumerate(record.get("analyses") or []):
        if not isinstance(analysis, dict) or OLD_LINK not in analysis:
            continue
        key = parse_keys.canonical(values.read(analysis.pop(OLD_LINK)))
        owner = analysis.get("local_id")
        path = f"analyses[{index}].{OLD_LINK}"
        if not isinstance(key, str) or not key or not isinstance(owner, str):
            continue
        if key not in roles:
            notes.append(f"{path}: {key!r} dropped: not a key of the parse")
            continue
        own = [k for k in analysis_keys(analysis, record) if k in roles]
        if own:
            if key not in own:
                notes.append(f"{path}: {key!r} dropped: its coordinate sets {own} win")
            continue
        if list_under(record, key, owner, roles[key]):
            notes.append(f"coordinate_sets[{key!r}]: created for {owner!r}")
        else:
            notes.append(f"coordinate_sets[{key!r}].analyses: added {owner!r}")
    return notes


def list_under(record: dict[str, Any], key: str, owner: str, role: str | None) -> bool:
    """List analysis `owner` under `record`'s set `key`, creating the set (with `role`,
    `generated`, when given) if the record has none; whether it was created."""
    sets = record.setdefault("coordinate_sets", [])
    found = next((c for c in sets if isinstance(c, dict) and c.get("local_id") == key), None)
    created = found is None
    if created:
        found = {"local_id": key, "analyses": []}
        if role:
            values.put(found, "role", values.wrap(role, source="generated", evidence="not_found"))
        sets.append(found)
    listed = found.setdefault("analyses", [])
    if owner not in listed:
        listed.append(owner)
    return created


def revise(
    record: dict[str, Any], key_map: Mapping[str, Collection[str]], known: Collection[str]
) -> list[str]:
    """Carry `record`'s coordinate sets through a parse revision, in place; one line per change.

    `key_map` is old key -> the keys that replace it (one for an accepted or edited analysis,
    several for a split, none for an omitted one); `known` is the revised parse's keys. A set on
    a replaced key becomes one set per new key, each with its analyses; sets that land on one
    key are merged. A set whose key the parse lacks and the map does not carry is dropped, with
    the reason, since no key of the revised parse holds its coordinates.
    """
    known = set(known)
    kept: dict[str, dict[str, Any]] = {}
    notes: list[str] = []
    for coordinate_set in record.get("coordinate_sets") or []:
        if not isinstance(coordinate_set, dict):
            continue
        old = coordinate_set.get("local_id")
        if old in known:
            targets = [old]
        elif old in key_map:
            targets = [k for k in key_map[old] if k in known]
            if not targets:
                notes.append(f"coordinate_sets[{old!r}]: dropped: the revision omits it")
                continue
            notes.append(f"coordinate_sets[{old!r}] -> {targets}")
        else:
            notes.append(f"coordinate_sets[{old!r}]: dropped: no key of the parse or its revision")
            continue
        for key in targets:
            if key not in kept:
                kept[key] = {**coordinate_set, "local_id": key}
                if "analyses" in coordinate_set:
                    kept[key]["analyses"] = list(coordinate_set["analyses"])
            elif coordinate_set.get("analyses"):
                listed = kept[key].setdefault("analyses", [])
                listed += [a for a in coordinate_set["analyses"] if a not in listed]
    if "coordinate_sets" in record:
        record["coordinate_sets"] = list(kept.values())
    return notes
