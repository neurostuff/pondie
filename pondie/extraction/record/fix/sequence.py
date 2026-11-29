"""The order the fixes run in, as data, with the constraint that binds each one.

Each entry names its fix by kind -- `shape.repair_wrappers`, `derive.derive_denominators`,
`link.repair_references` -- so the one place a reader wants to know which of the three kinds
a fix is says so in the call.

`build` performs nine of these and its ordering carries real constraints -- the
direction fill matches a level against a contrast name and so must run after levels are
aligned; the mirror is taken from the corrected record and so must run last. Those
constraints lived in comments beside consecutive statements, which is a fine place to
state them and a bad place to enforce them: nothing stopped a tenth repair being inserted
in the wrong place, and nothing could report which ones fired without parsing a summary
line.

Here the sequence is data. Each repair carries what it does, why it runs where it does,
and what it changed on this record, so `RepairLog.explain()` answers "what did the builder
do to this paper" without a log.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping
import logging

from pondie.extraction.record import walk
from pondie.extraction.record.fix import derive, link, reachable, shape
from pondie.schema.reader import Schema

_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Context:
    """What a repair may need beyond the record itself."""

    schema: Schema
    #: The paper's coordinate parse.
    parse: Path | None = None
    #: Source `table_id` -> Table `local_id` (`stages.table_ids`); None before `tables` ran.
    table_map: Mapping[str, str] | None = None
    #: The paper, for a repair that needs its own definitions (its abbreviations).
    text: str = ""


#: A repair reports what it changed, one line per change, and mutates the record in
#: place. An empty list means it found nothing to do, which is different from not running.
Apply = Callable[[dict, Context], "list[str]"]


@dataclass(frozen=True)
class Repair:
    """One named deterministic fix, and why it sits where it does in the order."""

    name: str
    what: str
    apply: Apply
    #: Empty when the repair may run anywhere. Stated when it may not, because an
    #: ordering constraint that is only a comment is one an edit can silently break.
    after: str = ""
    #: The earliest payload that holds everything this repair reads, so it can run there
    #: rather than waiting for the merge. `demands` and `satisfy` name a single payload;
    #: `merged` means it needs analyses, entities and tables together.
    #:
    #: The point is `fill`, which runs between `satisfy` and the merge and asks a model
    #: about open slots. Measured over 15 papers, 215 of the 1,774 slots it offered were
    #: ones a repair fills later -- 100 of them `source_table_analysis`, a join key read
    #: off the parse that a model can only guess at. Running a repair where its
    #: inputs are ready takes those off the ask.
    stage: str = "merged"


@dataclass
class RepairLog:
    """What each repair did to one record."""

    entries: list[tuple[str, list[str]]] = field(default_factory=list)
    #: Repair name -> the references it left naming nothing (`apply_all` checks each one).
    introduced: dict[str, list[str]] = field(default_factory=dict)

    def record(self, name: str, changes: list[str]) -> None:
        self.entries.append((name, changes))

    def changes(self, name: str) -> list[str]:
        return [line for entry, lines in self.entries if entry == name for line in lines]

    @property
    def total(self) -> int:
        return sum(len(lines) for _name, lines in self.entries)

    def fired(self) -> list[str]:
        return [name for name, lines in self.entries if lines]

    def explain(self) -> str:
        if not self.total and not self.introduced:
            return "no repairs fired"
        lines = [
            f"{name} introduced dangling reference(s): {', '.join(found)}"
            for name, found in self.introduced.items()
        ]
        for name, changed in self.entries:
            if not changed:
                continue
            lines.append(f"{name} ({len(changed)}):")
            lines += [f"    {line}" for line in changed[:5]]
            if len(changed) > 5:
                lines.append(f"    ... and {len(changed) - 5} more")
        return "\n".join(lines)


def build_sequence() -> tuple[Repair, ...]:
    """The order, with each constraint stated next to the repair it binds."""

    return (
        Repair(
            "impossible_keys",
            "drop a key no slot could have, debris from a malformed reply",
            lambda body, ctx: shape.drop_impossible_keys(body),
            stage="shape",
        ),
        Repair(
            "keyed_entities",
            "move an entity written as a key named after its id into its list",
            lambda body, ctx: shape.rehome_keyed_entities(body, ctx.schema),
            # Before `wrappers`, so a moved entity's fields are repaired with the rest.
            after="impossible_keys",
            stage="shape",
        ),
        Repair(
            "wrappers",
            "put a malformed ExtractedValue back into wrapper shape",
            lambda body, ctx: shape.repair_wrappers(body),
            stage="shape",
        ),
        Repair(
            "misnested",
            "move a parent's slot out of a child; lift an object out of its own slot",
            lambda body, ctx: shape.lift_misnested(body, ctx.schema),
            after="wrappers",
            stage="shape",
        ),
        Repair(
            "wrapped_entities",
            "strip wrapper keys from an entity written as if it were a value",
            lambda body, ctx: shape.unwrap_entities(body, ctx.schema),
            after="wrappers",
            stage="shape",
        ),
        Repair(
            "code_filled",
            "drop a model's value for a slot code fills",
            lambda body, ctx: shape.drop_code_filled(body, ctx.schema),
            after="misnested",
            stage="shape",
        ),
        Repair(
            "slot_name_strings",
            "drop a bare string naming a slot from a list of objects",
            lambda body, ctx: shape.drop_stray_slot_names(body, ctx.schema),
            after="wrappers",
            stage="shape",
        ),
        Repair(
            "status_as_value",
            "turn a value that is the word not_reported into a not_reported field",
            lambda body, ctx: shape.status_as_value(body, ctx.schema),
            after="wrappers",
            stage="shape",
        ),
        Repair(
            "vacuous_objects",
            "drop an optional object that says nothing, as null would",
            lambda body, ctx: shape.drop_vacuous_objects(body, ctx.schema),
            # After `status_as_value`, so a status word is already a field that says nothing.
            after="status_as_value",
            stage="shape",
        ),
        Repair(
            "unwrapped",
            "unwrap a wrapper the model put in a bare-scalar slot",
            lambda body, ctx: shape.unwrap_plain_slots(body, ctx.schema),
            after="wrappers",
            stage="merged",
        ),
        Repair(
            "text_keys",
            "respell a `prose#N` parse key as the schema's `text#N`",
            lambda body, ctx: derive.respell_text_keys(body),
            # Before anything that joins a key to the parse: `coordinate_space`,
            # `source_links`, `coordinate_set_keys`, `derived_ids`, `mirrored`.
            stage="demands",
        ),
        Repair(
            "legacy_keys",
            "map a positional stage-1 key to the CoordinateParse's key for the same analysis",
            lambda body, ctx: derive.map_legacy_keys(body, ctx.parse),
            # After `text_keys`, whose `text#N` spelling the stage-1 keys are matched in, and
            # before everything `text_keys` precedes.
            after="text_keys",
            stage="demands",
        ),
        Repair(
            "legacy_keys_at_merge",
            "map a positional stage-1 key a stored payload holds to the CoordinateParse's key",
            lambda body, ctx: derive.map_legacy_keys(body, ctx.parse),
            # A payload written against stage 1 and still fresh reaches the merge without
            # passing `legacy_keys` again. Idempotent: a mapped key is the parse's own.
            after="legacy_keys",
            stage="merged",
        ),
        Repair(
            "correction_regions",
            "name an ROI correction's regions from the analyses that used it",
            lambda body, ctx: derive.derive_correction_regions(body),
            stage="merged",
        ),
        Repair(
            "tissue_masks",
            "leave a tissue-masked analysis whole-brain, the mask as its search volume",
            lambda body, ctx: derive.rescope_tissue_masks(body),
            stage="merged",
        ),
        Repair(
            "denominators",
            "fill a distribution's denominator from its count and percentage",
            lambda body, ctx: derive.derive_denominators(body),
            stage="satisfy",
        ),
        Repair(
            "numbers",
            "turn a numeric string into the number its slot declares",
            lambda body, ctx: shape.coerce_numeric_values(body, ctx.schema),
            after="unwrapped",
            stage="merged",
        ),
        Repair(
            "acquisition_type",
            "fill an acquisition's type from its own modality",
            lambda body, ctx: derive.derive_acquisition_types(body),
            stage="satisfy",
        ),
        Repair(
            "listified",
            "unwrap a nested slot the model wrote as an object",
            lambda body, ctx: shape.listify_nested(body, ctx.schema),
            stage="shape",
        ),
        Repair(
            "unwrap_singletons",
            "unwrap a one-item list in a wrapper whose value is declared scalar",
            lambda body, ctx: shape.unwrap_singleton_lists(body, ctx.schema),
            after="listified",
            stage="shape",
        ),
        Repair(
            "listified_scalars",
            "wrap a lone scalar the slot declares multivalued",
            lambda body, ctx: shape.listify_scalars(body, ctx.schema),
            after="listified",
            stage="shape",
        ),
        Repair(
            "missing_models",
            "point an analysis with no model at the one model declaring its cells' terms",
            lambda body, ctx: link.infer_missing_models(body),
            after="listified",
            stage="merged",
        ),
        Repair(
            "empty_models",
            "copy into a model with no terms the terms its analyses borrow from another",
            lambda body, ctx: link.fill_empty_models(body, ctx.schema),
            after="listified",
            stage="merged",
        ),
        Repair(
            "cell_terms",
            "repoint a cell at the same-named term its model reaches",
            lambda body, ctx: link.repoint_out_of_scope_terms(body),
            after="listified",
            stage="merged",
        ),
        Repair(
            "partial_models",
            "copy into a model the terms its analyses cell and it lacks, from their declarer",
            lambda body, ctx: link.complete_partial_models(body, ctx.schema),
            # After `cell_terms`: a cell naming another model's `trm_group` where its own
            # model declares a `group` term of its own is repointed, not given a copy.
            after="cell_terms",
            stage="merged",
        ),
        Repair(
            "cell_levels",
            "rewrite a cell's level to the declared level it folds to",
            lambda body, ctx: link.align_cell_levels(body, ctx.text),
            after="listified",
            stage="merged",
        ),
        Repair(
            "condition_levels",
            "declare a condition factor's level a cell names and the term left out",
            lambda body, ctx: link.complete_condition_levels(body),
            # After `cell_levels`, so a level that is a spelling of a declared one is aligned,
            # not declared a second time.
            after="cell_levels",
            stage="merged",
        ),
        Repair(
            "scoped_terms",
            "scope two models' identically-named terms by their model",
            lambda body, ctx: link.scope_duplicate_terms(body, ctx.schema),
            # At the merge, after the models are filled: inside `single` an analysis on a
            # model with no terms yet names the bare id, which cannot be scoped, so the
            # rename was reverted and the duplicate reached the record (17825801).
            after="partial_models",
            stage="merged",
        ),
        Repair(
            "restated_terms",
            "drop a term a model restates from a stage below it, citing the lower one",
            lambda body, ctx: link.merge_restated_terms(body, ctx.schema),
            # After `scoped_terms`, so a scoped id is the one repointed to; at the merge,
            # because `inputs_from` and the lower stage's terms are in different payloads.
            after="scoped_terms",
            stage="merged",
        ),
        Repair(
            "references",
            "repoint a dangling reference where the choice is forced",
            lambda body, ctx: link.repair_references(body, ctx.schema),
            after="restated_terms",
            stage="merged",
        ),
        Repair(
            "table_references",
            "repoint a reference to an undeclared table by its number, or drop it",
            lambda body, ctx: link.settle_table_references(body, ctx.schema, ctx.table_map),
            # After `references`, which repairs a transcription slip of a declared id.
            after="references",
            stage="merged",
        ),
        Repair(
            "table_effects",
            "mark a table an analysis cites as reporting that analysis's effect",
            lambda body, ctx: derive.derive_table_effects(body),
            # After `table_references`: a reference repointed `table2 -> tbltable2` is
            # one this reads.
            after="table_references",
            stage="merged",
        ),
        Repair(
            "coordinate_space",
            "fill the space the parse already read off the table",
            lambda body, ctx: derive.derive_coordinate_spaces(body, ctx.parse, ctx.table_map),
            # After `table_references`: a reference repointed `table2 -> tbltable2` is
            # one this reads.
            after="table_references",
            stage="merged",
        ),
        Repair(
            "vacuous_demands",
            "drop a declared entity whose every identifying field is blank",
            lambda body, ctx: shape.drop_vacuous_demands(body),
            stage="demands",
        ),
        Repair(
            "source_links",
            "verify or fill each analysis's link to its parsed rows",
            lambda body, ctx: derive.resolve_source_table_analysis(body, ctx.parse),
            stage="demands",
        ),
        Repair(
            "coordinate_set_keys",
            "key a coordinate set by its parse key, not its table's local_id",
            lambda body, ctx: derive.rekey_coordinate_sets(body, ctx.parse, ctx.table_map),
            stage="demands",
        ),
        Repair(
            "coordinate_set_links",
            "make coordinate sets and source_table_analysis name the same parse keys",
            lambda body, ctx: derive.reconcile_coordinate_set_links(body, ctx.parse),
            # After `coordinate_set_keys`: a set it rekeys to the parse's key is no longer
            # stale. `source_links` runs before both, so a key is one the parse has.
            after="coordinate_set_keys",
            stage="demands",
        ),
        Repair(
            "derived_ids",
            "rename each analysis to an id the parse determines",
            lambda body, ctx: derive.derive_analysis_ids(body, ctx.schema),
            after="source_links",
            stage="demands",
        ),
        Repair(
            "name_links",
            "write a reference where a name settles which declared entity it means",
            lambda body, ctx: link.link_entities_by_name(body, ctx.schema),
            # After `cell_levels`, which rewrites a level to the declared form: matching on
            # the pre-aligned string would look up a name the record does not use. And
            # after `derived_ids`, so a link is written to the id the record keeps.
            after="derived_ids",
            stage="merged",
        ),
        Repair(
            "directions",
            "fill a cell's direction from the contrast's own name",
            lambda body, ctx: derive.fill_directions(body),
            after="cell_levels",
            stage="merged",
        ),
        Repair(
            "crossed_products",
            "rewrite a signed cell on a product of two factors as their crossed cells",
            lambda body, ctx: link.cross_products_of_factors(body),
            after="directions",
            stage="merged",
        ),
        Repair(
            "redundant_levels",
            "drop a cell level a continuous term cannot have and that says nothing new",
            lambda body, ctx: link.drop_redundant_cell_levels(body),
            # After `directions`, which is what fills the slot this compares against: run
            # first and a cell whose direction was about to be written reads as having none.
            after="directions",
            stage="merged",
        ),
        Repair(
            "conclusions",
            "say `generated` where the record claims a conclusion was `reported`",
            lambda body, ctx: derive.relabel_conclusions(body, ctx.schema),
            # After `directions`, which writes some of these: relabelling first would leave
            # the ones it then wrote still saying `reported`.
            after="directions",
            stage="merged",
        ),
        Repair(
            "mirrored",
            "rebuild the reversed half of every sign-split contrast",
            lambda body, ctx: derive.mirror_withheld(body, ctx.parse),
            after="directions",
            stage="merged",
        ),
        # LAST at the merge, because it judges the whole assembled record and because
        # `mirrored` ADDS analyses -- reachability measured before it would call the
        # entities only a mirrored analysis reaches orphans.
        #
        # Also run after the repair sweep, in `repair.stage`, since that pass creates
        # entities of its own: over 126 papers 111 of 128 orphans came from there and 17
        # from `satisfy`. Running it in both places is what makes "every entity reaches an
        # analysis" a property of the record rather than of whichever stages happened to
        # run -- `--stages` can omit repair, and then this is the only pass that looks.
        Repair(
            "unreachable",
            "drop entities no analysis reaches, by any path in either direction",
            lambda body, ctx: reachable.drop_unreachable(body),
            after="mirrored",
            stage="merged",
        ),
    )


#: What runs where. `shape` is the normalisation that can only make a slot more settled --
#: a bare scalar becomes a wrapper, a lone scalar becomes a list -- so running it before
#: `fill` is what stops the loop reading an answer in the wrong shape as no answer.
#:
#: `unwrapped` is the opposite direction and stays at the merge. It strips a wrapper from a
#: slot storage declares plain, and a `not_reported` wrapper carries no `value` to strip, so
#: the slot empties: five settled slots on 84rGLhCbUJTh became open, which is work handed to
#: a model rather than taken from it. `numbers` is constrained after it and follows it there.
#:
#: `shape` runs after every pass that writes, including `fill`; the others run once, at the
#: earliest payload holding their inputs. Names a group rather than open-coding a set at
#: each call site, so adding a
#: repair means choosing a stage and nothing else.
AFTER_DEMANDS = ("shape", "demands")
AFTER_SATISFY = ("shape", "satisfy")
AFTER_FILL = ("shape",)
#: `shape` again, deliberately. It runs beside each pass that writes, which is what lets
#: `fill` see wrappers rather than bare scalars -- but a payload that reached the merge
#: without passing one of those, `tables.json` or anything a resumed run wrote before this
#: split existed, would arrive unnormalised. Idempotent, so the second run costs nothing
#: and the guarantee holds for every payload rather than for the ones with a producer.
AT_MERGE = ("shape", "merged")


def check_order(sequence: tuple[Repair, ...]) -> list[str]:
    """Every declared `after` is satisfied by the sequence as written."""
    seen: set[str] = set()
    problems = []
    for repair in sequence:
        if repair.after and repair.after not in seen:
            problems.append(f"{repair.name} must run after {repair.after}, and does not")
        seen.add(repair.name)
    return problems


def apply_all(
    body: dict,
    ctx: Context,
    sequence: tuple[Repair, ...] | None = None,
    stage: str | None = None,
) -> RepairLog:
    """Run the sequence in order, recording what each one changed.

    `stage` runs only the repairs whose inputs that payload holds. The order within a stage
    is the registry's, and the constraint check runs over the whole sequence rather than the
    slice -- a repair whose `after` sits in another stage is an ordering error even though
    no single call would notice.
    """
    sequence = build_sequence() if sequence is None else sequence
    broken = check_order(sequence)
    if broken:
        raise ValueError("; ".join(broken))
    wanted = ({stage} if isinstance(stage, str) else set(stage)) if stage is not None else None
    log = RepairLog()
    for repair in sequence:
        if wanted is not None and repair.stage not in wanted:
            continue
        before = walk.dangling(body, ctx.schema)
        log.record(repair.name, list(repair.apply(body, ctx)))
        # A repair that breaks a reference is otherwise seen far downstream, as a fault the
        # record appears to have been born with.
        new = walk.dangling(body, ctx.schema) - before
        if new:
            found = [f"{name!r} ({n} reference{'s' * (n > 1)})" for name, n in sorted(new.items())]
            log.introduced[repair.name] = found
            _log.warning("repair %s introduced dangling reference(s): %s", repair.name,
                         ", ".join(found))
    return log
