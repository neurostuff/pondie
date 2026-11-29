"""Filling a slot from something the record or the parse already says.

The second kind of fix. Nothing here reads the paper: every value is computed from another
field, from the coordinate parse, or from the join between two entities the record declares. That
is what makes them deterministic, and it is why `Table.purpose`, `Cell.direction` and
`CategoryDistribution.denominator` are not asked of a model -- measured, a model shown eight
kinds of non-analysis and no way to say "it is an analysis" answered with the nearest one and
was wrong on 16 of 18 tables.

Each of these is a `Repair` in `fix.build_sequence`, which holds the order and the reason
each one sits where it does.
"""

from __future__ import annotations

from collections import Counter

from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from pondie import schema
from pondie.extraction.record import direction
from pondie.extraction.record import spans as span_tools
from pondie.extraction.record import walk
from pondie.formats import coordinate_parse, parse_keys, values
from pondie.normalization import search_volume
from pondie.normalization.coordinate_space import normalize as normalize_space
from pondie.schema import reader
from pondie.schema.reader import Schema
from study_schema.keys import normalize_name
from typing import Any
import json
import re


#: (class, slot) pairs whose value is a conclusion about the record's own structure rather
#: than anything a paper can be quoted saying. Deliberately short.
#:
#: `check_value_source_honesty` warns on `value_source: reported` with
#: `evidence.status: not_found`, and over 1,817 records it fires 43,772 times in 98.6% of
#: papers -- so nobody reads it, including on the four genuinely wrong values it was written
#: for (`family = electrophysiology` on a BOLD study, `spatial_scope = roi` nobody stated).
#: Most of the flood is these five slots: `ModelTerm.type` 3,037 of 3,041 (100%),
#: `Effect.kind` 464 of 467 (99%), `Cell.direction` 3,095 of 3,364 (92%), `FactorLevel.order`
#: 3,694 of 5,575 (66%).
#:
#: The test for membership is that `reported` is impossible **in principle**, not merely
#: unevidenced. No paper writes down that a term is continuous, that a level is the second
#: one, or that an effect's kind is a between-subject contrast -- `direction.py` and
#: `derive_effect_kind` and `derive_denominators` compute those. A slot a paper *could* have
#: stated and did not is the case the warning exists for and stays out: `tfce_used` at 57%,
#: `CategoryDistribution.percentage` at 67% and `Statistic.family` at 31% are all things a
#: results section prints, so an unevidenced one is worth a reviewer's eye rather than a
#: relabel.
CONCLUSION_SLOTS: frozenset[tuple[str, str]] = frozenset(
    {
        ("ModelTerm", "type"),
        ("Effect", "kind"),
        ("Cell", "direction"),
        ("FactorLevel", "order"),
        ("CategoryDistribution", "denominator"),
    }
)


@lru_cache(maxsize=1)
def modality_subclasses() -> dict[str, str]:
    """Modality value -> the Acquisition subclass it instantiates.

    Read out of the `Modality` enum rather than written down, so a new permissible value
    arrives with its own subclass already attached. Shared with `repair.guard`, which mints
    acquisitions and owes them the same type the builder derives here.
    """
    modality_enum = reader.load(schema.EXTRACTION).enums.get("Modality")
    modality = (modality_enum.permissible_values or {}) if modality_enum else {}
    return {
        name: str(spec["instantiates"][0]).split(":")[-1]
        for name, spec in modality.items()
        if spec.instantiates
    }


#: Where a modality outside the vocabulary lands. Not a guess: `OtherModality` is described
#: as "an acquisition whose modality has no class of its own ... this is where a modality the
#: schema does not name keeps its parameters", and the vocabulary's own `other` instantiates
#: it. It declares nothing modality-specific, so the fallback asserts nothing the source did
#: not say -- unlike defaulting to MRI, which would declare a field strength and a TR.
#:
#: A fallback is needed at all because `acquisition_type` is required and `designates_type`,
#: so an unset one is a validation error rather than a missing convenience. Opening the
#: `modality` vocabulary is what made an unmapped value reachable.
UNNAMED_MODALITY_CLASS = "OtherModality"


def acquisition_subclass(modality: Any) -> str | None:
    """The Acquisition subclass a modality names, or the fallback for one outside the list.

    None only where there is no modality to read: that is the required-slot finding, and
    inventing a class for it would hide it.
    """
    if modality in (None, "", []):
        return None
    return modality_subclasses().get(str(modality), UNNAMED_MODALITY_CLASS)


def derive_acquisition_types(body: dict[str, Any]) -> list[str]:
    """Fill `Acquisition.acquisition_type` from each record's modality.

    The schema says of this slot: "Derived by the mapper from the modality value's
    `instantiates`, never extracted" (`acquisition.yaml`) -- so the builder owes it, and
    an extraction that leaves it out is not wrong, it is being taken at its word. Without
    it the record resolves only to the base `Acquisition`, where every modality-specific
    parameter the model *did* extract is undeclared: one omission, seven errors.

    A modality outside the vocabulary lands on `OtherModality`, whose required
    `modality_label` is "the source's own name for the modality ... verbatim" -- which is
    exactly what such a value is. Filling it here rather than leaving it empty swaps one
    required-slot error for none; `rules.check_acquisition_subclass` still reports the
    acquisition, because a fallback class is not the same claim as a named one.
    """
    filled: list[str] = []
    for index, acquisition in enumerate(body.get("acquisitions") or []):
        if not isinstance(acquisition, dict) or acquisition.get("acquisition_type"):
            continue
        value = acquisition.get("modality")
        if isinstance(value, Mapping):
            value = value.get("value")
        target = acquisition_subclass(value)
        if not target:
            continue
        acquisition["acquisition_type"] = target
        filled.append(f"acquisitions[{index}]: {value} -> {target}")
        if str(value) in modality_subclasses() or acquisition.get("modality_label"):
            continue
        # Only where the fallback fired. `MEG` and `SPECT` name `OtherModality` from inside
        # the vocabulary, and their `modality_label` is a slot a model fills with what the
        # source actually printed -- "306-channel MEG". Filling those from the bare enum
        # token would replace a missing-required-slot finding with a worse answer.
        #
        # `generated` and `not_found`: the record copied its own field across and read no
        # sentence to do it, which is the pairing `guard._wrap` documents.
        acquisition["modality_label"] = values.wrap(
            str(value), source="generated", evidence="not_found"
        )
        filled.append(f"acquisitions[{index}]: modality_label <- {value!r}")
    return filled


def derive_table_effects(body: dict[str, Any]) -> list[str]:
    """Mark a table an analysis cites as reporting that analysis's effect.

    `Table.purpose` says what a table's rows are *when they are not the foci of
    a reported effect*, and absence used to mean both "it reports results" and "nothing
    decided". A model shown eight kinds of non-analysis and no way to say "it is an
    analysis" answers with the nearest one: over twelve papers a repair pass marked 18 of 19
    tables, and 16 of those 18 were cited by an analysis, which makes the mark wrong by the
    slot's own definition.

    The join settles it without a model. A table named in `Analysis.tables` reports that
    analysis's result, so it takes `reported_effect` and the eight other kinds cannot apply.
    `generated`, because the record states this and the paper does not.
    """
    cited: set[str] = set()
    for analysis in body.get("analyses") or []:
        if not isinstance(analysis, dict):
            continue
        for target in analysis.get("tables") or []:
            if isinstance(target, str):
                cited.add(target)

    filled: list[str] = []
    for index, table in enumerate(body.get("tables") or []):
        if not isinstance(table, dict):
            continue
        local_id = str(values.read(table.get("local_id")) or "")
        if local_id not in cited:
            continue
        held = values.read(table.get("purpose"))
        if held == "reported_effect":
            continue
        # An analysis cites it, so any other kind contradicts the record rather than
        # describing it -- which is the contradiction `check_table_content` reports.
        table["purpose"] = values.wrap(
            "reported_effect", source="generated", evidence="not_found"
        )
        filled.append(f"tables[{index}].purpose" + (f": was {held!r}" if held else ""))
    return filled


def derive_denominators(body: dict[str, Any]) -> list[str]:
    """Fill `CategoryDistribution.denominator` from the count and the percentage.

    The slot records the base the paper divided by, which is often not the group's `n`: a
    handedness figure may cover only those who answered, and a race breakdown may be of the
    analysed sample after exclusions. That is why it exists, and why the count check reads
    it rather than guessing -- but it is populated in none of 200 records, so nothing
    checked anything.

    Where a paper writes "12 male (60%)" the base is stated twice over and needs no model:
    12 / 0.60 is 20. Filled only when the division lands within a tenth of a whole number
    and every entry of the distribution agrees on the same base, because a rounded
    percentage on a small sample is ambiguous -- 1 of 3 prints as 33% and implies 3.03.
    `value_source` is `generated`, since the paper stated a percentage and not this.
    """
    filled: list[str] = []
    for owner in ("groups",):
        for index, group in enumerate(body.get(owner) or []):
            if not isinstance(group, dict):
                continue
            for slot in ("sex_distribution", "race_distribution", "handedness_distribution"):
                entries = [e for e in (group.get(slot) or []) if isinstance(e, dict)]
                bases: list[float] = []
                for entry in entries:
                    if values.read(entry.get("denominator")) is not None:
                        bases = []
                        break
                    count = values.read(entry.get("count"))
                    share = values.read(entry.get("percentage"))
                    if not isinstance(count, (int, float)) or not isinstance(share, (int, float)):
                        continue
                    if not 0 < float(share) <= 100:
                        continue
                    implied = float(count) / (float(share) / 100.0)
                    if abs(implied - round(implied)) > 0.1:
                        continue
                    bases.append(round(implied))
                if not bases or len(set(bases)) != 1 or len(bases) != len(entries):
                    continue
                base = bases[0]
                # The base has to reproduce every percentage the paper printed. This is a
                # stronger condition than the division landing near a whole number, and it
                # is what separates a base the paper implies from one arithmetic invented:
                # 1 of 3 prints as 33% and 2 of 3 as 67%, and only 3 gives back both.
                if base <= 0 or any(
                    round(float(values.read(entry.get("count"))) / base * 100)
                    != round(float(values.read(entry.get("percentage"))))
                    for entry in entries
                ):
                    continue
                for entry in entries:
                    entry["denominator"] = {
                        "extraction_status": "extracted",
                        "value": int(base),
                        "value_source": "generated",
                        "evidence": {"status": "not_found"},
                    }
                filled.append(f"{owner}[{index}].{slot}.denominator = {int(base)}")
    return filled


def derive_coordinate_spaces(
    body: dict[str, Any], parse: Path | None, table_map: Mapping[str, str] | None
) -> list[str]:
    """Fill `Analysis.coordinate_space` from the space the parse read off the table.

    The parse reads a space for every coordinate it extracts and is right about it: across
    ten papers it returned MNI for all 197 points and disagreed with itself on none. The
    stage-3 prompt already injects that space, but as a hint "to confirm, not values to
    copy" -- and the model declines to confirm, leaving the slot unreported on 50 of 57
    analyses. A fact this deterministic should not be routed through a model that has been
    told to distrust it, any more than `Table.caption` is.

    Only fills what the model left empty, and only when every point behind the analysis
    agrees, so a genuinely mixed-space paper still reaches a human.
    """

    if not (parse and parse.is_file()) or table_map is None:
        return []

    parsed = parse_keys.load(parse)
    mapping = table_map

    # Read through the same lexicon `coordinate_space.resolve` reads with, rather than
    # comparing the parser's raw tokens. Stage 1 writes "MNI" for one sentence and "MNI152"
    # for the next, and a set of the raw strings calls two spellings of one space a mixed
    # paper and declines to fill it. A token no rule matches fills nothing: an unrecognised
    # space written into the authoritative slot is a wrong answer, not a missing one.
    spaces_by_table: dict[str, set[str]] = {}
    for analysis in parsed:
        local = mapping.get(analysis.get("table_id"))
        if not local:
            continue
        read = (normalize_space(p.get("space")) for p in analysis.get("points") or [])
        spaces_by_table.setdefault(local, set()).update(
            d.value for d in read if d and d.reason != "unmatched"
        )

    filled: list[str] = []
    for index, analysis in enumerate(body.get("analyses") or []):
        slot = analysis.get("coordinate_space")
        if isinstance(slot, Mapping) and slot.get("extraction_status") == "extracted":
            continue
        spaces = set()
        for table in analysis.get("tables") or []:
            spaces |= spaces_by_table.get(table, set())
        if len(spaces) != 1:
            continue
        space = spaces.pop()
        # `not_found` and not `not_applicable`, which is the state this used to synthesise.
        # An extracted field claiming `not_applicable` is one of the shape errors
        # `_resolve_field` repairs, so the walk rewrote every one of these to `not_found`
        # anyway -- and counted it in `report.downgraded`, which meant that number was
        # dominated by the builder's own output and could not be thresholded on. There is no
        # quote to find for a value read off the table parse, so `not_found` is simply true.
        analysis["coordinate_space"] = values.wrap(space, source="reported", evidence="not_found")
        filled.append(f"analyses[{index}] -> {space}")
    return filled


def fill_directions(body: dict[str, Any]) -> list[str]:
    """Give a cell its direction from the contrast's own name, where the model gave none.

    Only fills `absent` and only where the name states a comparison the level appears on
    one side of. Measured over 328 reviewed cells: it answers 17% of them at 98%, and in
    every case where it disagreed with the extraction pass the pass had said `absent` --
    it recovered five and lost none. See docs/deterministic-direction.md.

    It never overrides a direction the model committed to, including a `not_reported` one
    with a reason (10526199's `ambiguous`). A rule that answers a sixth of the cells has no
    standing to overturn the pass on the rest, and a silent overwrite would hide a
    disagreement worth reading.
    """

    filled: list[str] = []
    for analysis in body.get("analyses") or []:
        if not isinstance(analysis, Mapping):
            continue
        contrast = " . ".join(
            filter(
                None,
                [
                    str(values.read(analysis.get("name")) or ""),
                    str(values.read(analysis.get("definition")) or ""),
                ],
            )
        )
        if not contrast:
            continue
        for cell in (analysis.get("effect") or {}).get("cells") or []:
            if not isinstance(cell, Mapping):
                continue
            node = cell.get("direction")
            current = values.read(node)
            if current not in (None, "", "absent"):
                continue
            # Open (`values.settled`), or plain silence about a sign the name states. A
            # reason other than `OPEN` -- `ambiguous`, `outside_text` -- is the pass's answer.
            if values.settled(node) and isinstance(node, Mapping) and node.get(
                "unreported_reason"
            ):
                continue
            level = str(values.read(cell.get("level")) or "")
            derived = direction.direction_of(level, contrast)
            if derived is None:
                continue
            cell["direction"] = values.wrap(derived, source="generated", evidence="not_found")
            filled.append(
                f"{values.read(analysis.get('local_id'))}: "
                f"{level or '(unnamed level)'} -> {derived}"
            )
    return filled


def mirror_withheld(body: dict[str, Any], parse: Path | None) -> list[str]:
    """Rebuild the reversed half of every sign-split contrast, from the corrected record.

    `sign_split.split_opposite_signs` hands the extraction pass only the half the paper
    describes and marks the other `withhold`. This runs last, on the assembled record, so
    the mirror is taken from the contrast the model actually settled on -- including
    whatever the wrapper repairs, level alignment and direction fill changed about it.
    Mirroring the raw payload would copy mistakes the builder had already fixed.
    """

    if not (parse and parse.is_file()):
        return []
    parsed = parse_keys.load(parse)
    # Keyed alongside the parse so each withheld entry carries the address of its own row
    # group -- the mirrored analysis's only route to the rows it is about.
    keyed = list(zip(parse_keys.parse_keys(parsed), parsed))
    withheld = [(key, a) for key, a in keyed if a.get("withhold") and a.get("mirror_of")]
    if not withheld:
        return []

    analyses = body.setdefault("analyses", [])

    # Joined on the parse key, not on the name. `entry["mirror_of"]` is the *parse's* name
    # for the described half, and the record's name for that analysis is whatever the model
    # wrote -- which the prompt actively tells it to change: "Each part is its own entry,
    # named `<given name> (<level>)`". The most common case, a SPLIT, was therefore the
    # case the join could not survive, and the reversed half of a mixed-sign table was
    # silently never built. A trailing space did it too.
    #
    # `source_links` is repair 13 and this is repair 16, so every analysis that can carry a
    # key already does. A SPLIT leaves several record analyses sharing one key; each is a
    # contrast in its own right and each gets its mirror, which is the right semantics
    # rather than a tie to break.
    # Keyed on `(table_id, name)`, because a name alone is not unique and `listing_block`
    # says so: "the same analysis name recurs across tables in the same paper (an ROI table
    # and a whole-brain table reporting one contrast), and the table is the only thing that
    # tells those apart." Keyed on the name alone this was last-wins, and the failure was
    # silent in three directions at once -- the earlier table's half was never mirrored and
    # no MISSING note fired because *a* described half had been found; the mirror carried
    # one table's cells against the other's coordinates; and both mirrors were minted with
    # the same `local_id`.
    #
    # The pair is exact rather than a heuristic: `split_opposite_signs` emits the two halves
    # of one entry consecutively, so they always share a `table_id`.
    described_key = {
        (a.get("table_id"), str(a.get("name") or "")): key
        for key, a in keyed
        if not a.get("withhold")
    }
    known = {key for key, _ in keyed}
    by_key: dict[str, list[Mapping[str, Any]]] = {}
    for analysis in analyses:
        if isinstance(analysis, Mapping):
            for key in parse_keys.analysis_keys(analysis, body, known):
                by_key.setdefault(key, []).append(analysis)

    # The fallback, for the analyses that carry no key at all -- `derive_analysis_ids`
    # measures that at about a quarter of them. Joined on `normalize_name`, as
    # `resolve_source_table_analysis` does; the raw `==`
    # this replaced lost a match to a trailing space.
    by_folded_name: dict[str, list[Mapping[str, Any]]] = {}
    for analysis in analyses:
        if isinstance(analysis, Mapping):
            name = normalize_name(str(values.read(analysis.get("name")) or ""))
            if name:
                by_folded_name.setdefault(name, []).append(analysis)

    made: list[str] = []
    for parse_key, entry in withheld:
        target = described_key.get((entry.get("table_id"), entry["mirror_of"]))
        described = by_key.get(target or "", [])
        route = "parse key"
        if not described:
            described = by_folded_name.get(normalize_name(str(entry["mirror_of"])), [])
            route = "name"
        if not described:
            made.append(
                f"MISSING {entry['mirror_of']}: no analysis carries the described half's "
                f"parse key ({target or 'unknown'}) and none matches its name, so its "
                f"reversal cannot be built"
            )
            continue
        for half in described:
            mirrored = direction.mirror_analysis(half, entry, parse_key)
            analyses.append(mirrored)
            made.append(
                f"{entry['mirror_of']} -> {mirrored.get('local_id')} "
                f"(rows at {parse_key}, signs negated, joined on {route})"
            )
    return made


def relabel_conclusions(body: dict[str, Any], sch: Schema) -> list[str]:
    """Say `generated` where the record claims a conclusion was `reported`.

    Only where no sentence was found. A conclusion slot that *does* carry evidence keeps
    `reported`, because then the paper did say it -- "the interaction was negative" is a
    direction read off prose, and relabelling it would throw away the one case where the
    label is earned.

    The point is not tidiness. `reported` and `generated` license different downstream
    actions, and while 98.6% of papers carry the warning there is no way to see the record
    that says `spatial_scope = roi` on no evidence -- which is what cost 17133391 its
    inclusion.
    """

    fixed: list[str] = []
    for slot in walk.fields(body, sch):
        if (slot.owner_class, slot.key) not in CONCLUSION_SLOTS:
            continue
        if not values.is_field(slot.value) or slot.value.get("value_source") != "reported":
            continue
        if (slot.value.get("evidence") or {}).get("status") != "not_found":
            continue
        slot.value["value_source"] = "generated"
        fixed.append(f"{slot.path}: reported -> generated")
    return fixed


def respell_text_keys(body: dict[str, Any]) -> list[str]:
    """Rewrite a `prose#N` parse key as `text#N`, the spelling `parse_keys` now mints.

    In `Analysis.source_table_analysis` and `CoordinateSet.local_id`, the two slots that
    hold one; nothing references a coordinate set by id. A record written before the respelling otherwise names keys the parse
    no longer has, and `resolve_source_table_analysis` drops them as names of no row group.
    """
    notes: list[str] = []
    for index, analysis in enumerate(body.get("analyses") or []):
        if not isinstance(analysis, dict):
            continue
        node = analysis.get("source_table_analysis")
        old = values.read(node)
        new = parse_keys.canonical(old)
        if new == old:
            continue
        if values.is_field(node):
            node["value"] = new
        else:
            analysis["source_table_analysis"] = new
        notes.append(f"analyses[{index}].source_table_analysis: {old!r} -> {new!r}")

    for coordinate_set in body.get("coordinate_sets") or []:
        if not isinstance(coordinate_set, dict):
            continue
        old = coordinate_set.get("local_id")
        new = parse_keys.canonical(old)
        if new != old:
            coordinate_set["local_id"] = new
            notes.append(f"coordinate_sets[{old!r}] -> {new!r}")
    return notes


def map_legacy_keys(body: dict[str, Any], parse: Path | None) -> list[str]:
    """Rewrite each positional stage-1 key to the parse's key; see `_map_legacy_keys`."""
    return _map_legacy_keys(body, parse)[0]


def _map_legacy_keys(
    body: dict[str, Any], parse: Path | None
) -> tuple[list[str], dict[str, str]]:
    """Rewrite each positional stage-1 key the record holds to the CoordinateParse's key.

    Only where the paper has a parse and the stage-1 document the record was keyed
    against is still beside it; `coordinate_parse.match_legacy_keys` decides which keys
    map. A key that does not map, or whose parse key another analysis or coordinate set
    of the record already holds, is reported and left for `source_links` to judge. Returns
    the notes, and each key left with the reason.
    """
    if not coordinate_parse.is_coordinate_parse(parse) or not parse.is_file():
        return [], {}
    current = parse_keys.load(parse)
    known = set(parse_keys.parse_keys(current))

    def legacy(key: Any) -> bool:
        return isinstance(key, str) and "#" in key and key not in known

    analyses = [a for a in body.get("analyses") or [] if isinstance(a, dict)]
    sets = [c for c in body.get("coordinate_sets") or [] if isinstance(c, dict)]
    linked = [values.read(a.get("source_table_analysis")) for a in analyses]
    held = sorted({k for k in linked + [c.get("local_id") for c in sets] if legacy(k)})
    if not held:
        return [], {}
    stage1 = coordinate_parse.legacy_stage1(parse)
    if not stage1.is_file():
        reason = "not a key of the parse, and no stage1/analyses.json"
        return [f"{key!r}: {reason}" for key in held], dict.fromkeys(held, reason)
    match = coordinate_parse.match_legacy_keys(parse_keys.load(stage1), current)

    # A parse key the record already holds, under its own name, belongs to that analysis or
    # set; giving it to a second would make two of the paper's analyses one.
    taken = {k for k in linked + [c.get("local_id") for c in sets] if k in known}
    mapping: dict[str, str] = {}
    refused: dict[str, str] = {}
    for old in held:
        new = match.mapping.get(old)
        if new is None:
            refused[old] = match.unmapped.get(old, "not a key of the stage-1 document")
        elif new in taken:
            refused[old] = f"ambiguous: its parse key {new!r} is already held in the record"
        else:
            mapping[old] = new

    notes: list[str] = []
    for index, analysis in enumerate(body.get("analyses") or []):
        if not isinstance(analysis, dict):
            continue
        node = analysis.get("source_table_analysis")
        old = values.read(node)
        if not legacy(old):
            continue
        path = f"analyses[{index}].source_table_analysis"
        if old in refused:
            notes.append(f"{path}: stage-1 key {old!r} left: {refused[old]}")
            continue
        if values.is_field(node):
            node["value"] = mapping[old]
        else:
            analysis["source_table_analysis"] = mapping[old]
        notes.append(f"{path}: stage-1 key {old!r} -> parse key {mapping[old]!r}")
    before = Counter(c.get("local_id") for c in sets)
    for coordinate_set in sets:
        old = coordinate_set.get("local_id")
        if not legacy(old):
            continue
        if old in refused:
            notes.append(f"coordinate_sets[{old!r}]: left: {refused[old]}")
            continue
        coordinate_set["local_id"] = mapping[old]
        notes.append(f"coordinate_sets[{old!r}] -> {mapping[old]!r}, the parse's key")
    after = Counter(c.get("local_id") for c in sets)
    made = {k for k, n in after.items() if n > 1 and n > before.get(k, 0)}
    assert not made, f"map_legacy_keys gave coordinate sets one local_id: {sorted(made)}"
    return notes, refused


def legacy_id_map(record: Mapping[str, Any], parse: Path, sch: Schema) -> dict[str, Any]:
    """Old key -> new key and old analysis id -> new id, for a record keyed against stage 1.

    What a review layer addressing an analysis by `local_id` rewrites its answers through
    once the paper is re-extracted on its CoordinateParse. Taken by running the two repairs
    that decide the ids, `legacy_keys` then `derived_ids`, on a copy of the old record, so
    the map is what a re-extraction derives and not a second account of it. An analysis
    whose key does not map is listed with the reason and gets no new id.
    """
    import copy

    body = copy.deepcopy(dict(record.get("study") or record))
    analyses = [a for a in body.get("analyses") or [] if isinstance(a, dict)]
    old_ids = [a.get("local_id") for a in analyses]
    old_keys = [values.read(a.get("source_table_analysis")) for a in analyses]
    _, refused = _map_legacy_keys(body, parse)
    known = set(parse_keys.parse_keys(parse_keys.load(parse)))
    keys: dict[str, str] = {}
    unmapped: dict[str, str] = {}
    for old, analysis in zip(old_keys, analyses):
        new = values.read(analysis.get("source_table_analysis"))
        if not isinstance(old, str) or "#" not in old or old in known:
            continue
        if new in known:
            keys[old] = new
        else:
            unmapped[old] = refused.get(old, "not mapped")
    derive_analysis_ids(body, sch)
    ids = {
        old: analysis.get("local_id")
        for old, key, analysis in zip(old_ids, old_keys, analyses)
        if isinstance(old, str) and key in keys and analysis.get("local_id") != old
    }
    return {"keys": keys, "ids": ids, "unmapped": unmapped}


def resolve_source_table_analysis(body: dict[str, Any], parse: Path | None) -> list[str]:
    """Verify, or deterministically fill, each analysis's link to its parsed row group.

    `Analysis.source_table_analysis` is an exact route from an analysis to its
    coordinates (`CoordinateSet.analysis` is the same join from the other side).
    `tables` cannot stand in for it: a table usually reports several contrasts and
    several analyses usually cite the same table.

    Not left to the model. A key it invents resolves to nothing, and a key it omits
    leaves the join to a later string match -- which is what this slot exists to replace.
    A present key is checked against the parse and dropped if it names no row group,
    and an absent one is filled when exactly one parsed entry under the cited tables
    carries the same name. Where neither holds, the slot stays empty and the analysis is
    honestly unjoinable rather than joined to a guess.
    """

    if not (parse and parse.is_file()):
        return []
    parsed = parse_keys.load(parse)
    if not parsed:
        return []

    # The same keying the prompt prints, from the same function, so the two cannot drift.
    keys = dict(zip(parse_keys.parse_keys(parsed), parsed))

    def fold(text: Any) -> str:
        # Keeps `<` and `>`: "PO > Sil" and "PO < Sil" are opposite contrasts.
        return normalize_name(str(text or ""))

    notes: list[str] = []
    for index, analysis in enumerate(body.get("analyses") or []):
        if not isinstance(analysis, Mapping):
            continue
        node = analysis.get("source_table_analysis")
        claimed = values.read(node)
        path = f"analyses[{index}].source_table_analysis"

        if isinstance(claimed, str) and claimed in keys:
            continue
        if isinstance(claimed, str) and claimed:
            analysis.pop("source_table_analysis", None)
            notes.append(f"{path}: {claimed!r} names no parsed row group -- dropped")

        cited = [t for t in (values.read(analysis.get("tables")) or []) if isinstance(t, str)]
        wanted = fold(values.read(analysis.get("name")))
        same = [
            key
            for key, entry in keys.items()
            if fold(entry.get("name")) == wanted
            and (not cited or str(entry.get("table_id")) in cited)
        ]
        if len(same) == 1 and wanted:
            analysis["source_table_analysis"] = values.wrap(
                same[0], source="generated", evidence="not_found"
            )
            notes.append(
                f"{path}: filled {same[0]!r} from the parsed analysis of the " f"same name"
            )
    return notes


def derive_analysis_ids(body: dict[str, Any], sch: Schema) -> list[str]:
    """Rename each analysis to an id the parse determines, not one the model chose.

    A model-chosen `local_id` is unstable. Over the same sixteen papers extracted twice,
    only four produced identical analysis ids: `a_ic25/a_ic30/a_ic35` one run against
    `a_independent_component_spatial_maps` the next, `a_fa_group` against `a_fa`. That
    matters outside the record -- the review layer addresses an analysis as
    `paper|value|Analysis|<local_id>|<path>`, so a re-extraction orphans every answer a
    reviewer gave.

    `source_table_analysis` is already a deterministic paper-scoped key, so the id is
    derived from it: `a_<table id>_<ordinal>`, and every reference to the analysis follows.

    An analysis with no key keeps the model's id. That is 25% of them and it is the
    honest outcome: the parse does not determine an id for a row group it cannot identify,
    and inventing a stable-looking one would claim otherwise.

    Idempotent, and collision-safe: a SPLIT emits several analyses against one listing
    entry, so they share a key and are numbered apart in the order they appear.
    """

    renamed: dict[str, str] = {}
    used: set[str] = set()
    notes: list[str] = []

    for analysis in body.get("analyses") or []:
        if isinstance(analysis, Mapping) and isinstance(analysis.get("local_id"), str):
            used.add(analysis["local_id"])

    seen: dict[str, int] = {}
    for analysis in body.get("analyses") or []:
        if not isinstance(analysis, Mapping):
            continue
        key = values.read(analysis.get("source_table_analysis"))
        if not isinstance(key, str) or "#" not in key:
            continue
        table_id, ordinal = parse_keys.split(key)
        stem = f"a_{re.sub(r'[^A-Za-z0-9]+', '_', table_id).strip('_')}_{ordinal}"
        seen[stem] = seen.get(stem, 0) + 1
        derived = stem if seen[stem] == 1 else f"{stem}_{seen[stem]}"
        old = analysis.get("local_id")
        if old == derived:
            continue
        if derived in used and derived != old:
            # Another analysis already answers to this. Leave both alone rather than
            # collapse two analyses into one id.
            notes.append(f"{old!r}: derived id {derived!r} is already taken -- left as is")
            continue
        analysis["local_id"] = derived
        used.discard(old)
        used.add(derived)
        if isinstance(old, str):
            renamed[old] = derived
        notes.append(f"{old!r} -> {derived!r} (from {key!r})")

    if renamed:
        walk.repoint(body, sch, renamed, target="Analysis")
    return notes


def rekey_coordinate_sets(
    body: dict[str, Any], parse: Path | None, table_map: Mapping[str, str] | None
) -> list[str]:
    """Key a coordinate set by its parse key where it was keyed by its table's `local_id`.

    A `CoordinateSet.local_id` is the parse key, `<table id>#<ordinal>`, the same key
    `Analysis.source_table_analysis` holds. 13 of 78 sets in the 55-paper PTSD run used the
    Table entity's id instead (`tbltable2#1` for parse key `823#1`), while their analyses
    carried the right key. `table_map` says which parse table each Table came from, so the
    key is rewritten, and only to a key the parse has.
    """
    if not (parse and parse.is_file()) or table_map is None:
        return []
    parsed = parse_keys.load(parse)
    keys = set(parse_keys.parse_keys(parsed))
    parse_table = {local: source for source, local in table_map.items()}
    taken = {
        entry.get("local_id")
        for entry in body.get("coordinate_sets") or []
        if isinstance(entry, Mapping)
    }
    fixed: list[str] = []
    for coordinate_set in body.get("coordinate_sets") or []:
        if not isinstance(coordinate_set, dict):
            continue
        key = coordinate_set.get("local_id")
        if not isinstance(key, str) or key in keys or "#" not in key:
            continue
        table, ordinal = parse_keys.split(key)
        rekeyed = f"{parse_table.get(table)}#{ordinal}"
        if table in parse_table and rekeyed in keys and rekeyed not in taken:
            coordinate_set["local_id"] = rekeyed
            taken.add(rekeyed)
            fixed.append(f"coordinate_sets[{key!r}] -> {rekeyed!r}, its table's parse key")
    return fixed


def reconcile_coordinate_set_links(body: dict[str, Any], parse: Path | None) -> list[str]:
    """Make `CoordinateSet.analysis` and `Analysis.source_table_analysis` agree where one
    settles the other, and report each disagreement left.

    Both fields link an analysis to parse keys, and `parse_keys.analysis_keys` reads them with
    the sets first. Here, in this order:

    - a set on a key the parse no longer has, the only set of its analysis, takes the key of
      the analysis's `source_table_analysis` when the parse has it and no other set holds it.
      `source_links` re-resolves an analysis to a revised parse's key and the set is left
      on the old one;
    - a result set naming no analysis is given the one analysis whose
      `source_table_analysis` is its key, when that analysis has no set;
    - an analysis with no `source_table_analysis` takes the key of its one result set.

    The fills are `generated`: no sentence of the paper states a parse key. A set on a key
    the parse lacks that nothing settles, and an analysis whose two fields name different
    keys the parse has, are reported and left as they are.
    """
    if not (parse and parse.is_file()):
        return []
    known = set(parse_keys.parse_keys(parse_keys.load(parse)))
    if not known:
        return []
    analyses = [a for a in body.get("analyses") or [] if isinstance(a, dict)]
    sets = [c for c in body.get("coordinate_sets") or [] if isinstance(c, dict)]

    def linked(analysis: Mapping[str, Any]) -> str | None:
        key = parse_keys.canonical(values.read(analysis.get("source_table_analysis")))
        return key if isinstance(key, str) else None

    def sets_of(local_id: Any) -> list[dict[str, Any]]:
        return [c for c in sets if isinstance(local_id, str) and c.get("analysis") == local_id]

    def is_result(coordinate_set: Mapping[str, Any]) -> bool:
        return values.read(coordinate_set.get("role")) == "result"

    notes: list[str] = []
    held = {c.get("local_id") for c in sets}
    for analysis in analyses:
        own = sets_of(analysis.get("local_id"))
        stale = [c for c in own if c.get("local_id") not in known]
        key = linked(analysis)
        if len(own) == 1 and stale and key in known and key not in held:
            old = stale[0]["local_id"]
            stale[0]["local_id"] = key
            held.add(key)
            notes.append(
                f"coordinate_sets[{old!r}] -> {key!r}: not a key of the parse; its analysis "
                f"{analysis.get('local_id')!r} names {key!r}"
            )

    claimed: dict[str | None, list[dict[str, Any]]] = {}
    for analysis in analyses:
        claimed.setdefault(linked(analysis), []).append(analysis)
    for coordinate_set in sets:
        key = coordinate_set.get("local_id")
        if coordinate_set.get("analysis") or not is_result(coordinate_set) or key not in known:
            continue
        claimants = claimed.get(key, [])
        if len(claimants) > 1:
            names = [a.get("local_id") for a in claimants]
            notes.append(f"coordinate_sets[{key!r}].analysis: left: {names} all name {key!r}")
        elif claimants and not sets_of(claimants[0].get("local_id")):
            coordinate_set["analysis"] = claimants[0].get("local_id")
            notes.append(
                f"coordinate_sets[{key!r}].analysis: filled {coordinate_set['analysis']!r}, "
                f"whose source_table_analysis names it"
            )

    for index, analysis in enumerate(body.get("analyses") or []):
        if not isinstance(analysis, dict):
            continue
        path = f"analyses[{index}].source_table_analysis"
        mine = [c for c in sets_of(analysis.get("local_id")) if c.get("local_id") in known]
        own = [c["local_id"] for c in mine]
        results = [c["local_id"] for c in mine if is_result(c)]
        key = linked(analysis)
        if key not in known and len(results) == 1:
            analysis["source_table_analysis"] = values.wrap(
                results[0], source="generated", evidence="not_found"
            )
            notes.append(f"{path}: filled {results[0]!r} from its one result set")
        elif key in known and own and key not in own:
            notes.append(f"{path}: {key!r} disagrees with its coordinate sets {own}, which win")

    for key in [c.get("local_id") for c in sets if c.get("local_id") not in known]:
        notes.append(f"coordinate_sets[{key!r}]: not a key of the parse")
    return notes


@lru_cache(maxsize=1)
def _tissue_mask() -> re.Pattern[str] | None:
    """The schema's own "bare tissue class" name pattern (storage `Region` rule)."""
    for rule in reader.load(schema.STORAGE).definition("Region").rules or []:
        conditions = (rule.preconditions.slot_conditions or {}) if rule.preconditions else {}
        name = conditions.get("name")
        if name is not None and name.pattern:
            return re.compile(name.pattern)
    return None


def rescope_tissue_masks(body: dict[str, Any]) -> list[str]:
    """Apply the schema's prescription for a tissue mask recorded as a region: "Record the
    mask as InferenceSettings.search_volume and leave the analysis whole-brain."

    A grey-matter mask is the tissue modelled, not a region inference was restricted to.
    18165464's smokers-vs-never-smokers VBM, explicitly masked to AAL grey matter, came out
    `roi` over a region named "gray matter regions", so the whole-brain criterion failed a
    gold paper. Only where every region the analysis (or correction) names is a mask, and
    only where an inference setting holds or takes the mask, so nothing is lost.
    """
    pattern = _tissue_mask()
    if pattern is None:
        return []
    masks = {
        region["local_id"]: str(values.read(region.get("name")))
        for region in body.get("regions") or []
        if isinstance(region, Mapping)
        and isinstance(region.get("local_id"), str)
        and pattern.match(str(values.read(region.get("name")) or ""))
    }
    if not masks:
        return []
    settings = {
        entry["local_id"]: entry
        for entry in body.get("inference_settings") or []
        if isinstance(entry, dict) and isinstance(entry.get("local_id"), str)
    }
    fixed: list[str] = []
    users: dict[str, list[dict]] = {}
    for analysis in body.get("analyses") or []:
        if isinstance(analysis, dict):
            for sid in walk.ids_of(analysis.get("inference_settings")):
                users.setdefault(sid, []).append(analysis)

    def masked_only(analysis: dict) -> bool:
        named = walk.ids_of(analysis.get("regions"))
        return bool(named) and all(n in masks for n in named)

    def keep_mask(targets: list[dict], named: list[str]) -> bool:
        """Whether every inference setting holds the mask, or can take it without saying
        it of an analysis that was not masked (a setting shared with a real ROI analysis)."""
        if not targets:
            return False
        writes = []
        for target in targets:
            held = str(values.read(target.get("search_volume")) or "")
            if held:
                # `search_volume.normalize` is what reads this slot everywhere else; an
                # "amygdala mask" is REGIONS there, not the tissue modelled.
                if search_volume.normalize(held).value not in (
                    search_volume.COMPARTMENT, search_volume.WHOLE_BRAIN
                ):
                    return False  # it says something else; the mask would go unrecorded
                continue
            if any(not masked_only(a) for a in users.get(target.get("local_id"), [])):
                return False
            writes.append(target)
        for target in writes:
            target["search_volume"] = values.wrap(
                ", ".join(masks[n] for n in named), source="generated", evidence="not_found"
            )
        return True

    for entity, scope_slot, region_slot, targets in [
        *(
            (a, "spatial_scope", "regions",
             [settings[s] for s in walk.ids_of(a.get("inference_settings")) if s in settings])
            for a in body.get("analyses") or []
            if isinstance(a, dict)
        ),
        *((s, "correction_scope", "correction_regions", [s]) for s in settings.values()),
    ]:
        named = walk.ids_of(entity.get(region_slot))
        if not named or not all(n in masks for n in named):
            continue
        if values.read(entity.get(scope_slot)) != "roi" or not keep_mask(targets, named):
            continue
        entity[scope_slot] = values.wrap("whole_brain", source="generated", evidence="not_found")
        entity[region_slot] = []
        fixed.append(
            f"{entity.get('local_id')}.{scope_slot}: roi over {[masks[n] for n in named]} "
            f"-> whole_brain, the mask kept as search_volume"
        )
    return fixed


def derive_correction_regions(body: dict[str, Any]) -> list[str]:
    """Name an ROI correction's regions from the analyses that used it.

    `correction_scope: roi` with no `correction_regions` says the correction was
    restricted and not to what. When every analysis using that scheme names the same
    regions, those are what it was restricted to; analyses that disagree, or name none,
    leave it for the adjudicator.
    """
    fixed: list[str] = []
    for index, scheme in enumerate(body.get("inference_settings") or []):
        if not isinstance(scheme, dict) or scheme.get("correction_regions"):
            continue
        if str(values.read(scheme.get("correction_scope")) or "").strip().lower() != "roi":
            continue
        users = [
            analysis
            for analysis in body.get("analyses") or []
            if isinstance(analysis, Mapping)
            and scheme.get("local_id")
            in (
                analysis.get("inference_settings")
                if isinstance(analysis.get("inference_settings"), list)
                else [analysis.get("inference_settings")]
            )
        ]
        named = {tuple(analysis.get("regions") or []) for analysis in users}
        if len(named) != 1 or () in named:
            continue
        scheme["correction_regions"] = list(named.pop())
        fixed.append(
            f"inference_settings[{index}].correction_regions: the regions its "
            f"{len(users)} analysis(es) ran over"
        )
    return fixed

