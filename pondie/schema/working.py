"""Project the study record into pondie's working schema, the one its stages read and write.

study-schema publishes one record (`neuroimaging-study.yaml`): values in place, evidence in a
root list keyed by slot path. pondie's stages still pass a wrapped form, where every
model-extracted value is an `ExtractedValue` carrying its own evidence, and that form is this
projection. It is pondie's, not a contract: `pondie.schema.sidecar` converts it to the record
pondie writes and back.

The projection is mechanical:

  * attributes marked `model_extracted` are kept; `deterministic` ones are dropped,
    because code fills them -- an API lookup, a derivation, a generated identifier
  * a scalar or enum range becomes the matching `ExtractedValue` subtype. The enum
    wrappers are generated here, one per vocabulary, and keep the record's range exactly:
    a bare enum stays closed, an `any_of: [<Enum>, string]` keeps its escape hatch
  * a multivalued scalar becomes one wrapper holding a list, not a list of wrappers --
    the list usually comes from one sentence and one evidence record covers it
  * a `recommended` slot -- answered with a value or `not_reported` -- is required here:
    the wrapper is how this form says `not_reported`
  * a class range is left alone. Inlined stays inlined and recurses; a plain reference
    resolves through the `local_id`
  * the record's evidence sidecar is not projected, since the wrapper carries evidence
    here; its run provenance (`extraction_metadata`, with `ExtractionMetadata` and
    `PaperSection`) and the shared `stable_id` slot are copied as they are
  * scalar constraints, rules, and unique keys do not survive the wrapper and are reported

Two things are pondie's own: `extraction-evidence.yaml` beside this file, the wrapper types,
and `PONDIE_FILLS`, the three slots the record calls deterministic that pondie fills on the
wrapped form, so they have to exist in it.

Nothing is committed. `tree()` writes the projection into a cache directory named by a hash
of its inputs and returns it, so every process reads the same files and a change to the
record or to these files makes a new one:

    python -m pondie.schema.working [DIRECTORY]   # write it somewhere to read it
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path

import yaml

from pondie.schema import LINKML, RECORD
from pondie.schema.authoring import (
    load_yaml,
    IN_SUBSET,
    LOCAL_ID,
    attribute_ranges,
    is_marked,
    is_structural,
    load_imported_classes,
    own_attributes,
    subclasses_of,
)

SOURCE_ENTRYPOINT = RECORD
SOURCE_MODULES = LINKML / "neuroimaging-study"
SOURCE_STEM = "neuroimaging-study"
TARGET_STEM = "neuroimaging-study-extraction"
HERE = Path(__file__).resolve().parent
EVIDENCE_SCHEMA = HERE / "extraction-evidence.yaml"

#: The record's evidence module: the sidecar, run provenance and the shared `stable_id`.
RECORD_EVIDENCE = LINKML / "evidence.yaml"

#: What the projection copies from it: run provenance and the section index, into `study`.
PROVENANCE_CLASSES = ("ExtractionMetadata", "PaperSection")
PROVENANCE_MODULE = "study"
PROVENANCE_SLOT = "extraction_metadata"
SIDECAR_MIXIN = "ExtractedRecord"

#: Slots the record marks `deterministic` that pondie fills on the wrapped form, so the
#: working schema keeps them although no pass extracts them. `mirror_of` is rebuilt by
#: `build_record.mirror_withheld`, `is_healthy` derived from `medical_condition` by
#: `pondie.normalization.is_healthy`, and `other_characteristics` written by
#: `pondie.normalization.population_characteristics`. Undeclared, the validator reported
#: each of them as an unknown attribute: 36 findings for `mirror_of`, 4,133 groups for
#: `is_healthy`.
PONDIE_FILLS = frozenset({"Analysis.mirror_of", "Group.is_healthy", "Group.other_characteristics"})

#: The working schema's own header: the record's describes a record, not this form.
HEADER = {
    "version": "0.6.0",
    "description": "Immutable, evidence-first structured output from extracting a neuroimaging publication.\nThis is pondie's working schema, projected at run time from study-schema's study record (neuroimaging-study) by pondie.schema.working; the record pondie writes is converted from it by pondie.schema.sidecar. It has the same classes with the same slots in the same nesting; what differs is that every source-derived value is wrapped. An ExtractedValue records whether a value was found (extraction_status), the value itself when it was, how it relates to the source (value_source), why there is none when there is not (unreported_reason), and the exact supporting spans (evidence). A slot needing a scalar uses a typed subtype -- ExtractedString, ExtractedInteger, ExtractedNumber, ExtractedBoolean. Storage's vocabularies come across whole, each field keeping the range storage gives it: a closed enum takes a permissible value and nothing else, and an open one takes a permissible value or, when none fits, the source's own wording. Identifiers, type designators, and pipeline provenance use native LinkML types, because nothing in the paper supplies them.\nEvidence is present when one or more independently sufficient EvidenceSets were found, or not_found when a value was extracted but no span supports it. For a not_reported attribute, omit value and set evidence.status to not_applicable. Entities refer to each other by document-local local_id; ingestion resolves them and mints the storage identifiers. Do not manually correct an extraction record: create a new extraction version or a separate correction record.\nRules this schema cannot state -- which papers are skipped before extraction, how a multivalued extracted fact is shaped, which invariants the structural validator enforces, and what a paper may report that no field holds -- are in extraction-readme.md.",
    "see_also": ['https://github.com/neurostuff/study_schema/issues/3', 'https://github.com/neurostuff/study_schema/issues/5', 'https://github.com/neurostuff/study_schema/issues/6', 'https://github.com/neurostuff/study_schema/issues/9'],
}

#: The subset naming attributes a language model reads out of the paper.
EXTRACTED_SUBSET = "model_extracted"

#: Declares the subsets themselves, so it is never projected.
SUBSETS_MODULE = "subsets"

#: Scalar range -> the ExtractedValue subtype that wraps it, declared in
#: extraction-evidence.yaml. Anything not listed wraps as text.
SCALAR_WRAPPERS = {
    "integer": "ExtractedInteger",
    "float": "ExtractedNumber",
    "double": "ExtractedNumber",
    "decimal": "ExtractedNumber",
    "boolean": "ExtractedBoolean",
}
DEFAULT_WRAPPER = "ExtractedString"

#: Suffix for the variant whose `value` is a list. A multivalued fact is one wrapper over
#: a list rather than a list of wrappers, so the cardinality moves inside the wrapper.
LIST_SUFFIX = "List"

#: The schema's own prefix, renamed by the projection. CURIEs in the body follow it.
SOURCE_PREFIX = "neurostudy"
TARGET_PREFIX = "neurostudy_ex"

#: Prefix for the generated per-vocabulary wrappers, e.g. Modality -> ExtractedModality.
ENUM_WRAPPER_PREFIX = "Extracted"

#: Attribute keys that constrain a scalar and cannot reach through the wrapper.
UNWRAPPABLE_CONSTRAINTS = ("minimum_value", "maximum_value", "pattern", "equals_string")

#: Class keys that constrain slot values and so meet the same fate.
UNWRAPPABLE_CLASS_KEYS = ("rules", "unique_keys")

#: Class keys that bring in the record's own machinery: the evidence mixin (`evidence`,
#: `normalized`, `extraction_metadata` at the root) and shared slots (`stable_id`). Neither
#: is projected as a key; `project_class` copies what the working schema keeps of them.
RECORD_ONLY_CLASS_KEYS = ("mixins", "slots")

BANNER = """\
# GENERATED BY pondie.schema.working FROM {source} -- NOT COMMITTED, NOT A CONTRACT.
#
"""


# --------------------------------------------------------------------------------------
# YAML output
# --------------------------------------------------------------------------------------


class _Dumper(yaml.SafeDumper):
    """SafeDumper that keeps long prose readable instead of one long quoted line."""

    def increase_indent(self, flow: bool = False, indentless: bool = False):
        return super().increase_indent(flow, False)


def _represent_str(dumper: yaml.SafeDumper, data: str):
    blockable = (
        len(data) > 88
        and " " in data
        and data.strip() == data
        and not data.startswith(("&", "*", "!", "%", "@", "`", "-", "?", ":", "#"))
    )
    if blockable:
        style = "|" if "\n" in data else ">"
        return dumper.represent_scalar("tag:yaml.org,2002:str", data, style=style)
    return dumper.represent_scalar("tag:yaml.org,2002:str", data)


_Dumper.add_representer(str, _represent_str)


def dump_schema(document: Mapping[str, object], source: str) -> str:
    """Serialize a schema document, verifying the result reads back unchanged."""

    body = yaml.dump(
        document,
        Dumper=_Dumper,
        sort_keys=False,
        default_flow_style=False,
        width=88,
        allow_unicode=True,
    )
    text = BANNER.format(source=source) + body
    if yaml.safe_load(text) != document:
        raise AssertionError(f"dump of {source} does not round-trip; refusing to write it")
    return text


# --------------------------------------------------------------------------------------
# Selection
# --------------------------------------------------------------------------------------


def is_kept(attribute: Mapping[str, object], path: str = "") -> bool:
    """Whether an attribute survives the projection.

    Identifiers and type designators are structural: a record cannot be assembled without
    them and no subset decision applies. Everything else has to be marked
    `model_extracted` -- a `deterministic` field is filled by code and has nothing for a
    model to read -- or be one of `PONDIE_FILLS`.
    """

    return (
        is_structural(attribute)
        or is_marked(attribute, EXTRACTED_SUBSET)
        or path in PONDIE_FILLS
    )


def tree_root_of(classes: Mapping[str, object]) -> str:
    roots = [
        name
        for name, definition in classes.items()
        if isinstance(definition, Mapping) and definition.get("tree_root") is True
    ]
    if len(roots) != 1:
        raise ValueError(f"expected exactly one tree_root class, found {roots}")
    return roots[0]


def kept_own_attributes(classes: Mapping[str, object], class_name: str) -> dict[str, Mapping]:
    return {
        name: attribute
        for name, attribute in own_attributes(classes, class_name).items()
        if is_kept(attribute, f"{class_name}.{name}")
    }


def reachable_classes(classes: Mapping[str, object]) -> set[str]:
    """Every class reachable from the tree root through kept attributes.

    A class with no kept attribute other than its identifier still survives if something
    points at it: the projection is not deciding what to represent, only how to represent
    it. Dropping a class here would mean the working schema cannot express a record the
    record schema accepts.
    """

    seen: set[str] = set()
    queue = [tree_root_of(classes)]
    while queue:
        class_name = queue.pop()
        if class_name in seen or class_name not in classes:
            continue
        seen.add(class_name)

        definition = classes[class_name]
        parent = definition.get("is_a") if isinstance(definition, Mapping) else None
        if isinstance(parent, str):
            queue.append(parent)

        for attribute in kept_own_attributes(classes, class_name).values():
            for attribute_range in attribute_ranges(attribute):
                if attribute_range not in classes:
                    continue
                queue.append(attribute_range)
                # A slot may hold any subclass of its declared range, so the variants
                # come along too: an Acquisition is an MRI, EEG, PET, FNIRS or
                # OtherModality, and a record that cannot say which one is useless.
                queue.extend(subclasses_of(classes, attribute_range))
    return seen


# --------------------------------------------------------------------------------------
# Projection
# --------------------------------------------------------------------------------------


class Report:
    """What the projection could not carry across, gathered for the run summary."""

    def __init__(self) -> None:
        self.dropped_deterministic: list[str] = []
        self.dropped_constraints: list[str] = []
        self.dropped_class_keys: list[str] = []
        self.dropped_enums: list[str] = []
        self.wrapped: dict[str, int] = {}
        self.references: list[str] = []
        self.copied: list[str] = []


def naturalize(node: object) -> object:
    """Strip storage-only annotation from a projected definition, recursively.

    Two things do not survive the move. `in_subset` marks membership of subsets the
    extraction schema does not declare -- and it is not a subset of anything, it is a
    projection of the whole. CURIEs against the `neurostudy` prefix have to follow the
    prefix rename, or `instantiates: neurostudy:MRI` on a Modality value points at a
    namespace this schema does not define.

    The CURIE rewrite is a substring replace rather than a prefix match, because the
    prefix is named in prose as well as in values -- Modality's own description explains
    what `neurostudy:MRI` resolves to. Every occurrence is a self-reference, so every
    occurrence has to follow the rename.
    """

    if isinstance(node, Mapping):
        return {key: naturalize(value) for key, value in node.items() if key != IN_SUBSET}
    if isinstance(node, list):
        return [naturalize(item) for item in node]
    if isinstance(node, str):
        return node.replace(f"{SOURCE_PREFIX}:", f"{TARGET_PREFIX}:")
    return node


def enum_wrapper_name(enum_name: str, multivalued: bool) -> str:
    return f"{ENUM_WRAPPER_PREFIX}{enum_name}{LIST_SUFFIX if multivalued else ''}"


def wrapper_for(
    classes: Mapping[str, object],
    enums: Mapping[str, object],
    attribute: Mapping[str, object],
) -> str | None:
    """The ExtractedValue subtype for an attribute, or None if its range is a class.

    A slot declaring `any_of: [{range: SpatialScope}, {range: string}]` -- a closed
    vocabulary with an escape hatch -- has no `range` of its own. It still wraps as that
    vocabulary's wrapper; the escape hatch is carried inside, on the wrapper's `value`.
    """

    ranges = attribute_ranges(attribute)
    if any(item in classes for item in ranges):
        return None

    multivalued = attribute.get("multivalued") is True
    enum_ranges = [item for item in ranges if item in enums]
    if enum_ranges:
        return enum_wrapper_name(enum_ranges[0], multivalued)

    scalar = SCALAR_WRAPPERS.get(ranges[0]) if len(ranges) == 1 else None
    base = scalar or DEFAULT_WRAPPER
    return f"{base}{LIST_SUFFIX}" if multivalued else base


def build_enum_wrappers(
    storage: Mapping[str, object],
    enums: Mapping[str, object],
    extraction: Mapping[str, object],
) -> dict[str, dict]:
    """One wrapper class per vocabulary an extracted field reaches.

    The wrapper's `value` keeps the storage slot's range verbatim -- the bare enum where
    storage is closed, the `any_of` where it left an escape hatch -- so the projection
    cannot quietly open or close a vocabulary. That fidelity is the whole point: a field
    storage will only accept a permissible value for is a field the extractor should be
    constrained to, and a field storage lets fall through to text is one where the
    paper's own wording is the honest answer.
    """

    wanted: dict[tuple[str, bool], object] = {}
    for class_name in storage:
        if class_name not in extraction:
            continue
        for name, attribute in own_attributes(storage, class_name).items():
            if not is_kept(attribute, f"{class_name}.{name}") or is_structural(attribute):
                continue
            ranges = attribute_ranges(attribute)
            enum_ranges = [item for item in ranges if item in enums]
            if not enum_ranges:
                continue
            key = (enum_ranges[0], attribute.get("multivalued") is True)
            # The value declaration is copied, not rebuilt, so an `any_of` gains nothing
            # and loses nothing in translation.
            wanted[key] = (
                {"any_of": attribute["any_of"]}
                if "any_of" in attribute
                else {"range": enum_ranges[0]}
            )

    wrappers: dict[str, dict] = {}
    for (enum_name, multivalued), value in sorted(wanted.items()):
        closed = "range" in value
        value_slot = dict(value)
        if multivalued:
            value_slot["multivalued"] = True
        wrappers[enum_wrapper_name(enum_name, multivalued)] = {
            "is_a": "ExtractedValue",
            "description": (
                "An ExtractedValue whose value is "
                + ("a list of " if multivalued else "")
                + enum_name
                + (
                    "."
                    if closed
                    else ", or the source's own wording when the vocabulary does not " "cover it."
                )
            ),
            "slot_usage": {"value": value_slot},
        }
    return wrappers


def project_attribute(
    classes: Mapping[str, object],
    enums: Mapping[str, object],
    class_name: str,
    attribute_name: str,
    attribute: Mapping[str, object],
    report: Report,
) -> tuple[str, dict]:
    """Rewrite one storage attribute into its extraction counterpart."""

    path = f"{class_name}.{attribute_name}"
    output: dict = {}

    for key, value in attribute.items():
        if key == IN_SUBSET:
            continue
        if key in UNWRAPPABLE_CONSTRAINTS:
            report.dropped_constraints.append(f"{path}: {key}: {value!r}")
            continue
        if key in ("range", "any_of"):
            continue
        if key == "recommended":
            # Answered with a value or `not_reported`, and here the wrapper says which.
            output["required"] = True
            continue
        output[key] = naturalize(value)

    if attribute.get("identifier") is True:
        # Storage mints the identifier at ingestion; extraction assigns a key that is
        # only meaningful inside the one document, so the name changes with the meaning.
        # It is not an extracted value: nothing in the paper supplies it. It stays the
        # class's `identifier`: a bare reference to the class resolves through it.
        attribute_name = LOCAL_ID
        output["range"] = "string"
        output["required"] = True
    elif attribute.get("designates_type") is True:
        # The discriminator of an inlined union: how the record says which variant it is.
        # A model can state that, and nothing downstream can guess it.
        output["range"] = "string"
    else:
        wrapper = wrapper_for(classes, enums, attribute)
        if wrapper is None:
            # A class range is carried through unchanged. Inlined means the parent owns
            # the child and the child is projected too; a bare reference resolves through
            # the target's identifier, which is its local_id.
            class_ranges = [item for item in attribute_ranges(attribute) if item in classes]
            output["range"] = class_ranges[0]
            if not (attribute.get("inlined") or attribute.get("inlined_as_list")):
                report.references.append(f"{path} -> {class_ranges[0]}")
        else:
            output["range"] = wrapper
            report.wrapped[wrapper] = report.wrapped.get(wrapper, 0) + 1
            if attribute.get("multivalued") is True:
                # The cardinality moved inside the wrapper: one ExtractedValue holding a
                # list, under one evidence record.
                output.pop("multivalued", None)

    ordered = {}
    for key in ("range", "multivalued", "required", "inlined", "inlined_as_list"):
        if key in output:
            ordered[key] = output.pop(key)
    ordered.update(output)
    return attribute_name, ordered


def project_class(
    classes: Mapping[str, object],
    enums: Mapping[str, object],
    class_name: str,
    report: Report,
    shared_slots: Mapping[str, Mapping] = {},
) -> dict:
    definition = classes[class_name]
    assert isinstance(definition, Mapping)

    output: dict = {}
    for key, value in definition.items():
        if key == IN_SUBSET:
            continue
        if key in UNWRAPPABLE_CLASS_KEYS:
            report.dropped_class_keys.append(f"{class_name}: {key}")
            continue
        if key in RECORD_ONLY_CLASS_KEYS:
            continue
        if key == "attributes":
            continue
        output[key] = naturalize(value)

    # Shared slots read first, as provenance does. Copied, not wrapped: `stable_id` is
    # minted by the store, and nothing in the paper supplies it.
    attributes: dict[str, dict] = {}
    for slot_name in definition.get("slots") or ():
        attributes[slot_name] = naturalize(shared_slots[slot_name])
        report.copied.append(f"{class_name}.{slot_name}")
    for attribute_name, attribute in own_attributes(classes, class_name).items():
        if not is_kept(attribute, f"{class_name}.{attribute_name}"):
            if not is_structural(attribute):
                report.dropped_deterministic.append(f"{class_name}.{attribute_name}")
            continue
        name, projected = project_attribute(
            classes, enums, class_name, attribute_name, attribute, report
        )
        attributes[name] = projected
    output["attributes"] = attributes
    return output


# --------------------------------------------------------------------------------------
# Run provenance
# --------------------------------------------------------------------------------------


def add_provenance(
    module_classes: dict[str, dict], evidence: Mapping[str, object], report: Report
) -> None:
    """Copy the record's run provenance into the working schema, unwrapped.

    `ExtractionMetadata` and `PaperSection` describe the extraction run, not the study, so
    no value in them is extracted. `extraction_metadata` comes from the record's sidecar
    mixin and reads first on `Study`, as it does in the record.
    """

    classes = evidence.get("classes") or {}
    target = module_classes[PROVENANCE_MODULE]
    for name in PROVENANCE_CLASSES:
        target[name] = naturalize(classes[name])
        report.copied.append(name)
    root = tree_root_of(target)
    slot = classes[SIDECAR_MIXIN]["attributes"][PROVENANCE_SLOT]
    target[root]["attributes"] = {PROVENANCE_SLOT: naturalize(slot), **target[root]["attributes"]}
    report.copied.append(f"{root}.{PROVENANCE_SLOT}")


# --------------------------------------------------------------------------------------
# Emission
# --------------------------------------------------------------------------------------


def rewrite_header(document: Mapping[str, object]) -> dict:
    """Re-point a storage schema header at the extraction tree, preserving key order."""

    header: dict = {}
    for key, value in document.items():
        if key in ("classes", "enums", "subsets", "slots", "types", "imports"):
            continue
        if key in ("id", "name") and isinstance(value, str):
            value = value.replace(SOURCE_STEM, TARGET_STEM)
        elif key == "title" and isinstance(value, str):
            value = value.replace("Storage", "Extraction")
        elif key == "prefixes" and isinstance(value, Mapping):
            value = {
                (TARGET_PREFIX if prefix == SOURCE_PREFIX else prefix): (
                    uri.replace(SOURCE_STEM, TARGET_STEM) if isinstance(uri, str) else uri
                )
                for prefix, uri in value.items()
            }
        elif key == "default_prefix" and value == SOURCE_PREFIX:
            value = TARGET_PREFIX
        header[key] = value
    return header


def load_source() -> tuple[dict, dict[str, dict], dict]:
    """Return the entrypoint, its module documents in import order, and merged classes."""

    entrypoint = load_yaml(SOURCE_ENTRYPOINT)
    modules: dict[str, dict] = {}
    for item in entrypoint.get("imports") or ():
        if not isinstance(item, str) or ":" in item or not item.startswith(f"{SOURCE_STEM}/"):
            continue
        module_name = Path(item).name
        if module_name == SUBSETS_MODULE:
            continue
        modules[module_name] = load_yaml(SOURCE_MODULES / f"{module_name}.yaml")
    return entrypoint, modules, load_imported_classes(SOURCE_ENTRYPOINT)


def local_imports(document: Mapping[str, object]) -> list[str]:
    """The sibling module names a storage module imports, stripped of their directory."""

    return [
        Path(item).name
        for item in document.get("imports") or ()
        if isinstance(item, str) and ":" not in item
    ]


def build_output() -> tuple[dict[str, dict], Report]:
    entrypoint, modules, classes = load_source()
    report = Report()
    survivors = reachable_classes(classes)
    enums = load_imported_classes(SOURCE_ENTRYPOINT, key="enums")

    evidence = load_yaml(RECORD_EVIDENCE)
    shared_slots = evidence.get("slots") or {}
    module_classes: dict[str, dict] = {}
    for module_name, document in modules.items():
        projected = {}
        for class_name in document.get("classes") or {}:
            if class_name in survivors:
                projected[class_name] = project_class(
                    classes, enums, class_name, report, shared_slots
                )
        module_classes[module_name] = projected

    # The wrappers go in the module that defines their vocabulary, so anything that can
    # already see the enum can see its wrapper without a new import edge.
    wrappers = build_enum_wrappers(classes, enums, {name: True for name in survivors})
    module_enums: dict[str, dict] = {}
    for module_name, document in modules.items():
        declared = document.get("enums") or {}
        used = {
            name: naturalize(definition)
            for name, definition in declared.items()
            if any(
                key.startswith(f"{ENUM_WRAPPER_PREFIX}{name}")
                and key[len(ENUM_WRAPPER_PREFIX) + len(name) :] in ("", LIST_SUFFIX)
                for key in wrappers
            )
        }
        module_enums[module_name] = used
        for name in used:
            for suffix in ("", LIST_SUFFIX):
                key = f"{ENUM_WRAPPER_PREFIX}{name}{suffix}"
                if key in wrappers:
                    module_classes[module_name][key] = wrappers[key]
    report.dropped_enums = sorted(set(enums) - {e for m in module_enums.values() for e in m})

    add_provenance(module_classes, evidence, report)

    live_modules = [name for name in module_classes if module_classes[name] or module_enums[name]]

    documents: dict[str, dict] = {}
    for module_name in live_modules:
        document = rewrite_header(modules[module_name])
        document["imports"] = ["linkml:types", "../extraction-evidence"] + [
            name for name in local_imports(modules[module_name]) if name in live_modules
        ]
        if module_enums[module_name]:
            document["enums"] = module_enums[module_name]
        if module_classes[module_name]:
            document["classes"] = module_classes[module_name]
        documents[f"{TARGET_STEM}/{module_name}.yaml"] = document

    root_document = {**rewrite_header(entrypoint), **HEADER}
    root_document["imports"] = ["linkml:types", "extraction-evidence"] + [
        f"{TARGET_STEM}/{name}" for name in live_modules
    ]
    documents[f"{TARGET_STEM}.yaml"] = root_document
    return documents, report


# --------------------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------------------


def describe(documents: Mapping[str, dict], report: Report) -> list[str]:
    lines: list[str] = []
    total_classes = total_fields = 0
    for path, document in documents.items():
        emitted = document.get("classes") or {}
        if not emitted:
            continue
        fields = sum(len(c.get("attributes") or {}) for c in emitted.values())
        total_classes += len(emitted)
        total_fields += fields
        lines.append(f"  {path}: {len(emitted)} classes, {fields} fields")
    lines.insert(0, f"Projected {total_classes} classes, {total_fields} fields.")

    wrapped = ", ".join(f"{name}: {count}" for name, count in sorted(report.wrapped.items()))
    lines.append(f"  wrapped values -- {wrapped}")
    lines.append(f"  local_id references kept as class ranges: {len(report.references)}")
    lines.append(
        f"  dropped as deterministic ({len(report.dropped_deterministic)}): "
        + ", ".join(report.dropped_deterministic)
    )
    if report.dropped_enums:
        lines.append(
            f"  enums no extracted field reaches ({len(report.dropped_enums)}): "
            + ", ".join(report.dropped_enums)
        )
    if report.dropped_constraints:
        lines.append(
            f"  scalar constraints the wrapper hides ({len(report.dropped_constraints)}):"
        )
        lines.extend(f"    - {item}" for item in report.dropped_constraints)
    if report.dropped_class_keys:
        lines.append("  class constructs that constrain slot values:")
        lines.extend(f"    - {item}" for item in report.dropped_class_keys)
    lines.append(f"  copied from the record unwrapped: {', '.join(report.copied)}")
    lines.append(f"  kept although deterministic (pondie fills them): {', '.join(sorted(PONDIE_FILLS))}")
    return lines


# --------------------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------------------


def render() -> dict[str, str]:
    """The working schema as `relative path -> YAML text`, wrapper module included."""
    documents, _ = build_output()
    texts = {path: dump_schema(document, SOURCE_ENTRYPOINT.name) for path, document in documents.items()}
    texts["extraction-evidence.yaml"] = EVIDENCE_SCHEMA.read_text(encoding="utf-8")
    return texts


def _fingerprint() -> str:
    """A hash of every input the projection reads, so a cached tree is never stale."""
    digest = hashlib.sha256()
    inputs = [SOURCE_ENTRYPOINT, *sorted(SOURCE_MODULES.glob("*.yaml")), RECORD_EVIDENCE, EVIDENCE_SCHEMA, Path(__file__)]
    for path in inputs:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def cache_root() -> Path:
    override = os.environ.get("PONDIE_CACHE_DIR")
    base = Path(override) if override else Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "pondie"
    return base / "working-schema"


def write(directory: Path) -> Path:
    """Write the working schema into `directory`; returns its entry point."""
    directory.mkdir(parents=True, exist_ok=True)
    for path, text in render().items():
        target = directory / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    return directory / f"{TARGET_STEM}.yaml"


@lru_cache(maxsize=1)
def tree() -> Path:
    """The working schema's entry point, written to the cache on first use.

    Written into a temporary sibling and renamed, so a process reading the cache never
    sees a half-written tree.
    """
    directory = cache_root() / _fingerprint()
    entry = directory / f"{TARGET_STEM}.yaml"
    if entry.is_file():
        return entry
    directory.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(dir=directory.parent, prefix=".partial-"))
    write(staging)
    try:
        staging.rename(directory)
    except OSError:
        # Another process finished first; its tree is the same bytes.
        shutil.rmtree(staging, ignore_errors=True)
    return entry


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directory", nargs="?", type=Path, help="Write the tree here instead of the cache.")
    parser.add_argument("--quiet", action="store_true", help="Suppress the projection report.")
    arguments = parser.parse_args(argv)
    if not arguments.quiet:
        documents, report = build_output()
        print("\n".join(describe(documents, report)))
    entry = write(arguments.directory) if arguments.directory else tree()
    print(entry)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
