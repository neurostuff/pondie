"""Read the LinkML schema, through LinkML.

The schema is authored as an entrypoint plus a directory of modules, and answering "what
attributes does `Analysis` have" means following the imports, walking `is_a`, and applying
`slot_usage` on the way down. LinkML's own `SchemaView` does all three, and applies the
schema's `default_range` as well.

What LinkML cannot answer is what a slot MEANS here, because that is this project's
convention rather than the language's:

    nested vs reference   a reference slot holds only the target's `local_id`. LinkML has
                          no such concept; `classify` is the rule and it stays ours.
    evidence              a slot a model fills, which a reply and the stages carry as an
                          `ExtractedValue` wrapper: the value and the span that warrants it.

`extraction()` is the record as pondie's stages see it. It hides what code fills, the slots
the record calls `deterministic` (except `PONDIE_FILLS`) and the root `evidence` and
`normalized` sidecar lists, and it reads every slot a model fills as wrapped. A multivalued
wrapped slot is one wrapper holding a list, so the slot itself is single-valued here and
`value_slot` says what the wrapper holds. A `recommended` slot is required: the wrapper is
how a reply says `not_reported`. The wrapper's own shape is `pondie.formats.values`.

This class is therefore a reader with a vocabulary, not a wrapper. It answers the questions this
codebase asks, and delegates the ones LinkML already answers.
"""

from __future__ import annotations

import functools
from copy import copy
from pathlib import Path
from types import MappingProxyType
from typing import Iterator, Literal, Mapping

import yaml
from linkml_runtime.linkml_model.meta import ClassDefinition, EnumDefinition, SlotDefinition
from linkml_runtime.utils.schemaview import SchemaView

from pondie.formats import values

#: The generated document-local identifier, which is never a cross-reference.
LOCAL_ID = "local_id"

#: How a reviewer must treat one slot. See `Schema.classify`.
SlotKind = Literal["identifier", "evidence", "nested", "reference", "native"]

#: A wrapped scalar's wrapper name, by its type; anything else is `ExtractedString`.
_SCALAR_WRAPPERS = {"integer": "ExtractedInteger", "float": "ExtractedNumber",
                    "double": "ExtractedNumber", "decimal": "ExtractedNumber",
                    "boolean": "ExtractedBoolean"}

#: The subsets saying how a slot is filled.
MODEL_EXTRACTED = "model_extracted"
DETERMINISTIC = "deterministic"

#: Slots the record marks `deterministic` that pondie fills on the wrapped form, so the
#: stages carry them although no pass extracts them. `mirror_of` is rebuilt by
#: `build_record.mirror_withheld`, `is_healthy` derived from `medical_condition` by
#: `pondie.normalization.is_healthy`, and `other_characteristics` written by
#: `pondie.normalization.population_characteristics`. Hidden, the validator reported each as
#: an unknown attribute: 36 findings for `mirror_of`, 4,133 groups for `is_healthy`.
PONDIE_FILLS = frozenset({("Analysis", "mirror_of"), ("Group", "is_healthy"),
                          ("Group", "other_characteristics")})

#: The record's root sidecar lists. The stages carry evidence and normalization inside each
#: wrapper instead, so the wrapped view hides these.
SIDECAR_SLOTS = frozenset({"evidence", "normalized"})

#: Classes whose record shape is keyed by path, and which the wrapped view reads without it:
#: an `Evidence` or `Normalization` inside a wrapper belongs to the slot it sits in.
PATH_KEYED = frozenset({"Normalization"})


class Schema:
    """One schema, loaded once, answering the questions this codebase asks of it.

    Loading is not cheap -- `SchemaView` materialises the whole tree, about 0.6s for the
    record -- so an instance is built per path and cached. Every method is a
    read; nothing here mutates the schema, which is what makes the cache safe.
    """

    def __init__(self, path: Path | str, wrapped: bool = False) -> None:
        self.path = Path(path)
        self.wrapped = wrapped
        self.view = SchemaView(str(self.path))
        # Wrapped view only: each wrapped slot's copy, keyed by `id`, to the record slot it
        # copies -- which is what the wrapper's `value` holds.
        self._value_slots: dict[int, SlotDefinition] = {}
        # Per instance, not `@lru_cache` on the method. A method-level cache keys on `self`
        # and, at `maxsize=None`, holds it forever -- every `Schema` ever built stays alive
        # with a materialised `SchemaView` behind it. These die with the instance.
        self._attributes: dict[str, Mapping[str, SlotDefinition]] = {}
        self._subclasses: dict[str, frozenset[str]] = {}
        self._designator: dict[str, str | None] = {}

    # -- what is in the schema ---------------------------------------------------------

    @functools.cached_property
    def _defined(self) -> dict[str, ClassDefinition]:
        return dict(self.view.all_classes())

    @functools.cached_property
    def classes(self) -> dict[str, ClassDefinition]:
        """Every class; in the wrapped view, only those a stage can meet.

        That is what the root reaches through the slots the view shows, and the sidecar's
        `Evidence` and `Normalization`, which each wrapper carries. A class only code fills
        (`Bibliography`, `Author`) is hidden with the slot holding it.
        """
        if not self.wrapped:
            return self._defined
        root = next(n for n, c in self._defined.items() if c.tree_root)
        seen: list[str] = []
        todo = [root] + [r for n in SIDECAR_SLOTS for r in self.ranges(self.view.induced_slot(n, root))]
        while todo:
            name = todo.pop(0)
            if name in seen or name not in self._defined:
                continue
            seen.append(name)
            todo += sorted(self.view.class_descendants(name))
            for slot in self.attributes(name).values():
                todo += [r for r in self.ranges(slot) if r in self._defined]
        return {n: c for n, c in self._defined.items() if n in seen}

    @functools.cached_property
    def enums(self) -> dict[str, EnumDefinition]:
        return dict(self.view.all_enums())

    @functools.cached_property
    def declaration_order(self) -> tuple[str, ...]:
        """Class names in the order the YAML declares them, imports first.

        LinkML does not reproduce this and should not be asked to: none of its four
        `OrderedBy` modes matches, because the order is a property of how *this* schema is
        split across files rather than of the language. It is load-bearing anyway -- the
        prompt renders one block per class in this order so a reader comparing prompt to
        schema meets them in the same sequence, and the gateway caches whole prompts, so a
        reordering that changed nothing semantically would still cost a full re-cache.

        Only the ordering is read from the YAML here. Every value comes from `SchemaView`.
        """

        order: list[str] = []
        seen_files: set[Path] = set()

        def visit(path: Path) -> None:
            path = path.resolve()
            if path in seen_files:
                return
            seen_files.add(path)
            document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            for name in document.get("imports") or ():
                if not isinstance(name, str) or ":" in name:
                    continue
                target = path.parent / name
                if target.suffix != ".yaml":
                    target = target.with_suffix(".yaml")
                if target.is_file():
                    visit(target)
            for name in document.get("classes") or ():
                if name not in order:
                    order.append(name)

        visit(self.path)
        # Anything SchemaView knows about that no local file declared -- imported from the
        # LinkML metamodel, say -- goes last rather than being dropped.
        classes = self.classes
        return tuple(n for n in order if n in classes) + tuple(n for n in classes if n not in set(order))

    def __contains__(self, class_name: str) -> bool:
        return class_name in self.classes

    def __iter__(self) -> Iterator[str]:
        """Class names, in the order the schema declares them."""
        return iter(self.declaration_order)

    def definition(self, class_name: str) -> ClassDefinition | None:
        return self.classes.get(class_name)

    # -- what a class holds ------------------------------------------------------------

    def attributes(self, class_name: str) -> Mapping[str, SlotDefinition]:
        """Every slot of `class_name`, inherited and narrowed ones included.

        `class_induced_slots` is what makes this one line rather than thirty: it walks
        `is_a` and applies `slot_usage`, which is how `ExtractedString` narrows `value` to
        a string on top of the `Any` it inherits.
        """
        if class_name not in self._defined:
            return {}
        if class_name in self._attributes:
            return self._attributes[class_name]
        induced = {slot.name: slot for slot in self.view.class_induced_slots(class_name)}

        # Root-first, and LinkML is not: `class_induced_slots` puts a subclass's own slots
        # ahead of the ones it inherits, so `MRI` would lead with
        # `magnetic_field_strength_tesla` and reach `modality` twelve lines later. The
        # prompt renders these in order, and reading "what every Acquisition has, then what
        # an MRI adds" is the order that matches how the schema is written. Ordering only --
        # every slot itself is LinkML's, `slot_usage` and all.
        order: list[str] = []
        ancestry: list[str] = []
        current: str | None = class_name
        while current:
            ancestry.append(current)
            parent = self._defined[current].is_a if current in self._defined else None
            current = parent if isinstance(parent, str) and parent in self._defined else None
        for ancestor in reversed(ancestry):
            for name in self._defined[ancestor].attributes or {}:
                if name in induced and name not in order:
                    order.append(name)
        rest = [name for name in induced if name not in order]
        if self.wrapped:
            # Provenance reads first, as replies have always been decoded: the sidecar
            # mixin's slots (`extraction_metadata`), then shared ones (`stable_id`).
            mixed = {n for m in self._defined[class_name].mixins or () for n in self._defined[m].attributes or {}}
            order = sorted(rest, key=lambda n: n not in mixed) + order
            induced = self._as_wrapped(class_name, induced)
            order = [name for name in order if name in induced]
        else:
            order += rest
        # Read-only, because this is shared: a caller that filtered the returned dict in
        # place -- and two callers build filtered copies of it today -- would corrupt the
        # schema for every later reader in the process.
        self._attributes[class_name] = MappingProxyType({n: induced[n] for n in order})
        return self._attributes[class_name]

    def _as_wrapped(
        self, class_name: str, induced: Mapping[str, SlotDefinition]
    ) -> dict[str, SlotDefinition]:
        """`induced` as the stages carry it: see the module docstring."""
        out: dict[str, SlotDefinition] = {}
        root = self._defined[class_name].tree_root is True
        for name, slot in induced.items():
            marks = set(slot.in_subset or ())
            filled_by_pondie = any(
                self.resolves_to(class_name, owner) and name == slot_name
                for owner, slot_name in PONDIE_FILLS
            )
            structural = bool(slot.identifier or slot.designates_type or name == LOCAL_ID)
            if DETERMINISTIC in marks and not (filled_by_pondie or structural):
                continue
            if root and name in SIDECAR_SLOTS:
                continue
            if class_name in PATH_KEYED and name == "path":
                continue
            asked = MODEL_EXTRACTED in marks or filled_by_pondie
            if not asked or structural or self._holds_class(slot):
                out[name] = slot
                continue
            outer = copy(slot)
            outer.multivalued = False
            outer.required = bool(slot.required or slot.recommended)
            outer.recommended = None
            inner = copy(slot)
            inner.required = None
            inner.recommended = None
            self._value_slots[id(outer)] = inner
            out[name] = outer
        return out

    def _holds_class(self, slot: SlotDefinition) -> bool:
        return any(r in self._defined for r in self.ranges(slot))

    def value_slot(self, slot: SlotDefinition) -> SlotDefinition | None:
        """What a wrapped slot's wrapper holds in `value`, or None for an unwrapped slot."""
        return self._value_slots.get(id(slot))

    def wrapper_name(self, slot: SlotDefinition) -> str | None:
        """The wrapper type a wrapped slot is written as, e.g. `ExtractedModality`, or None.

        A name only: the prompt states it on each slot's line and the validator's messages
        use it, and both read as they did when each wrapper was a class. A vocabulary names
        its own (`Extracted<Enum>`), a scalar its type; a list adds `List`.
        """
        inner = self.value_slot(slot)
        if inner is None:
            return None
        ranges = self.ranges(inner)
        suffix = "List" if inner.multivalued else ""
        enum = next((r for r in ranges if r in self.enums), None)
        if enum is not None:
            return f"Extracted{enum}{suffix}"
        scalar = _SCALAR_WRAPPERS.get(ranges[0]) if len(ranges) == 1 else None
        return f"{scalar or 'ExtractedString'}{suffix}"

    def containers(self) -> Mapping[str, str]:
        """Class -> the top-level list of `Study` its instances live in.

        Derived, not listed. A thirteenth entity list added to the schema appears here the
        day it is added; a hand-kept table is one a new list is silently missing from, and
        anything keyed on it -- a recall sweep, a reference resolver -- then skips it without
        saying so.
        """
        out: dict[str, str] = {}
        for name, slot in self.attributes("Study").items():
            if isinstance(slot.range, str) and slot.range in self._defined and slot.multivalued:
                out[slot.range] = name
        return out

    def classes_by_container(self) -> Mapping[str, str]:
        """Top-level list of `Study` -> the class whose instances live in it.

        The inverse of `containers()`. Three call sites had each written the same dict
        comprehension to build it, which is three places to miss a renamed list.
        """
        return {key: name for name, key in self.containers().items()}

    def class_of(self, container: str) -> str | None:
        """The class held by one top-level list, or None if the schema has no such list."""
        return self.classes_by_container().get(container)

    def subclasses(self, class_name: str) -> frozenset[str]:
        """Every class inheriting from `class_name`, directly or transitively.

        A slot whose range is an abstract class holds an instance of one of its subclasses,
        so anything walking ranges has to follow this edge: `Analysis.details` ranges on the
        abstract `AnalysisDetails` and never on `AnalysisDetails` itself.
        """
        if class_name not in self._defined:
            return frozenset()
        if class_name not in self._subclasses:
            self._subclasses[class_name] = frozenset(self.view.class_descendants(class_name)) - {
                class_name
            }
        return self._subclasses[class_name]

    def resolves_to(self, class_name: str, ancestor: str) -> bool:
        """Whether `class_name` is, or inherits from, `ancestor`."""
        if class_name not in self._defined:
            return class_name == ancestor
        return ancestor in self.view.class_ancestors(class_name)

    # -- what a slot means -------------------------------------------------------------

    @staticmethod
    def ranges(slot: SlotDefinition) -> list[str]:
        """Every class or type this slot may hold.

        `any_of` as well as `range`, because a slot that keeps an escape hatch --
        `any_of: [SomeEnum, string]` -- ranges over both, and a consumer that reads only
        `range` silently treats the open vocabulary as closed.

        The `any_of` options come first, in their order: such a slot declares no `range`
        of its own, and the one `SchemaView` reports is the schema's `default_range`.
        """
        out = [option.range for option in (slot.any_of or []) if option.range]
        out += [slot.range] if slot.range else []
        seen: dict[str, None] = {}
        for name in out:
            seen.setdefault(str(name), None)
        return list(seen)

    def value_ranges(self, slot: SlotDefinition) -> list[str]:
        """`ranges`, with any `ExtractedValue` wrapper resolved to what it wraps.

        Every field on every class declares a wrapper -- `Group.is_healthy` is
        `ExtractedBoolean` -- so a consumer reading `range` sees a class and concludes
        "reference". Two did, independently, and each failed in its own way: `nu_type`
        offered the model nothing but `local_id` for every class, and `cast` skipped the
        coercion branch its own docstring names, writing "31" into an integer slot.
        """
        inner = self.value_slot(slot)
        return self.ranges(inner if inner is not None else slot) or ["string"]

    def is_multivalued(self, class_name: str, slot: str) -> bool:
        """Whether this slot holds several values, read through its wrapper.

        A storage-schema slot says so on the attribute. An extraction-schema slot says it in
        the range name -- `ExtractedStringList` -- and its own `multivalued` is False, so
        reading the attribute raw makes a list slot look single-valued. `values.shape` did
        exactly that and wrote bare strings into `medications`, `medical_condition`,
        `response_mode` and `preprocessings[].software`: four of the five findings one repair
        pass introduced on 18823721.

        The same resolution `value_ranges` performs, for the same reason.
        """
        attribute = self.attributes(class_name).get(slot)
        if attribute is None:
            return False
        inner = self.value_slot(attribute)
        return bool((inner if inner is not None else attribute).multivalued)

    def classify(self, name: str, slot: SlotDefinition) -> SlotKind:
        """Classify one slot by how a reviewer must treat it.

        identifier -- the generated `local_id`; not reviewable.
        evidence   -- a slot a model fills, carried wrapped (value + evidence); the
                      wrapped view (`extraction()`) only.
        nested     -- range is another class the record OWNS; recurse into it.
        reference  -- range is another class the record only points AT, carried as that
                      class's `local_id`. Reviewable, but the schema records no evidence.
        native     -- a plain scalar that is not source-derived, e.g. the
                      `ExtractionMetadata` and `PaperSection` pipeline fields.

        Ownership separates nested from reference, and this reads the schema's own
        `inlined` / `inlined_as_list` rather than LinkML's *inference* of them -- which is
        the opposite answer for every reference here. `SchemaView.is_inlined` returns True
        for 38 slots this calls references, because LinkML inlines a class range whose
        target declares no `identifier` slot, and `local_id` is deliberately not one: it is
        a document-local address, unique within a record and meaningless outside it, which
        is a different thing from a LinkML identifier.

        The distinction therefore rests on a schema property that nothing else states and
        the failure mode is quiet: adding `inlined_as_list: true` to `Analysis.tables` -- a
        plausible edit to satisfy a generator -- reclassifies it `nested`, and the prompt
        then asks the model for whole Table records where a list of id strings belongs.
        `tests/test_schema_reader.py` pins the reference set so that edit is a red test.

        It used to be read off the *description*, because the hand-written extraction schema
        declared every cross-reference as `range: string` and only the prose ("local_id of
        the Task record...") told `Analysis.tasks` apart from
        `ExtractionMetadata.extractor_model`. Since the extraction schema became a projection
        of storage, a reference keeps its real range and the prose is no longer load-bearing.
        """
        if name == LOCAL_ID:
            return "identifier"
        if self.value_slot(slot) is not None:
            return "evidence"

        slot_range = slot.range
        if not isinstance(slot_range, str):
            return "native"
        if slot_range not in self._defined:
            return "native"
        if slot.inlined or slot.inlined_as_list:
            return "nested"
        return "reference"

    def iter_slots(self, class_name: str) -> Iterator[tuple[str, SlotDefinition, SlotKind]]:
        """Every slot of a class with its kind, which is what most callers actually want."""
        for name, slot in self.attributes(class_name).items():
            yield name, slot, self.classify(name, slot)

    # -- self-naming payloads ----------------------------------------------------------

    def type_designator(self, class_name: str) -> str | None:
        """The slot naming the concrete subclass, for a class with a self-naming payload.

        Read off LinkML's own `designates_type` rather than from a list here, so a third
        such family costs nothing to support.
        """
        if class_name not in self._designator:
            self._designator[class_name] = next(
                (n for n, slot in self.attributes(class_name).items() if slot.designates_type),
                None,
            )
        return self._designator[class_name]

    def designated_type(self, node: Mapping[str, object], class_name: str) -> str:
        """The concrete class `node` says it is, or `class_name` when it says nothing.

        The record states its own variant because nothing downstream could infer it: an
        `AnalysisDetails` payload is only a `DecodingDetails` because it says so.
        """
        designator = self.type_designator(class_name)
        if not designator:
            return class_name
        stated = values.read(node.get(designator)) if isinstance(node, Mapping) else None
        if isinstance(stated, str) and self.resolves_to(stated, class_name):
            return stated
        return class_name


def extraction() -> Schema:
    """The study record as pondie's stages carry it, wrapped. Loaded once per process."""
    from pondie.schema import RECORD

    return _load(str(Path(RECORD).resolve()), True)


def load(path: Path | str) -> Schema:
    """The schema at `path`, loaded once per process.

    Resolved before the cache is consulted: keyed on the raw argument, `load(Path(p))` and
    `load(str(p))` are two entries and two `SchemaView`s, which is the 0.6s this cache
    exists to spend once.
    """
    return _load(str(Path(path).expanduser().resolve()), False)


@functools.lru_cache(maxsize=4)
def _load(resolved: str, wrapped: bool) -> Schema:
    return Schema(resolved, wrapped)

def entity_lists(schema: "Schema") -> dict[str, str]:
    """Payload key -> dotted path to the Study attribute holding the inlined list.

    A schema question, so it lives with the schema reader. It sat in `builder` as a
    private function and was reached from `prompt.render` as `builder._entity_lists()`,
    which made the prompt renderer import the record builder for a fact neither of them
    owns -- and, because the result was cached in a module-level constant, made importing
    the builder load and parse the LinkML schema as a side effect.

    Derived rather than written out, because a hardcoded list silently drops whatever it
    has not caught up with: `arms` and `timepoints` were added to Study and every
    intervention and longitudinal paper's payload lost them, reported only as an
    "unexpected payload key" note.

    An extractor emits one file per entity kind, so the payload key is a bare entity name
    however deep the schema puts the list. Most sit directly on Study and the mapping is
    the identity; `arms` and `timepoints` sit one level down under `design`, so a single
    level of inlined singleton is followed. Deeper nesting is not: the payload would need
    a path of its own to be unambiguous.
    """

    study = schema.attributes("Study")

    def lists_on(attributes: Mapping[str, SlotDefinition], prefix: str = "") -> dict[str, str]:
        return {
            name: f"{prefix}{name}"
            for name, attribute in attributes.items()
            if attribute is not None and attribute.multivalued
        }

    found = lists_on(study)
    for name, attribute in study.items():
        if attribute is None or attribute.multivalued:
            continue
        if attribute.inlined is not True:
            continue
        nested = attribute.range
        if nested not in schema:
            continue
        for key, path in lists_on(schema.attributes(nested), f"{name}.").items():
            found.setdefault(key, path)
    return found
