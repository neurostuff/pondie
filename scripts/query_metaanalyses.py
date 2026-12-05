#!/usr/bin/env python3
"""Can the records answer the queries a meta-analyst actually runs?

Each published meta-analysis in neurometabench states its inclusion and exclusion criteria in
prose. This decomposes them into deterministic predicates over the extraction schema, runs
them against the records, and scores the result against the benchmark's own included set.

    python scripts/query_metaanalyses.py --records '<dir>/*/*.extraction.json' \
        --bench <neurometabench>/data

THE POINT IS THE THIRD ANSWER. A predicate returns True, False, or **None for "this record
cannot answer"**, and the difference between the last two is the whole measurement: a paper
excluded because it used an ROI is a correct exclusion, and a paper excluded because no
analysis says what its scope was is a hole in the record. Collapsed into a boolean -- which
is what a SQL `WHERE` clause does -- the two are one number and the schema looks like it
works.

Criteria are quoted from `meta_datasets.csv` in the docstring of each query so a reader can
check the translation rather than trust it.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable

from pondie import paths
from pondie.formats import record_links
from pondie.formats.coordinate_parse import publication_facts

UNANSWERABLE = None

#: Spelled-out names are the half a short regex misses. `18801475` says "Montreal
#: Neurological Institute" and was read as a third space; `pondie.normalization
#: .coordinate_space` has the lexicon, including `ICBM`, `Colin27` and the transpositions.
MNI_TALAIRACH = re.compile(r"mni|talairach|tal\b|icbm|mni152|asym", re.I)
ROI_WORDS = re.compile(r"\broi\b|region of interest|small volume|\bsvc\b", re.I)
#: What a cohort is called when it is the comparison and its condition was never read.
HEALTHY_NAME = re.compile(r"\bhealthy|\bcontrols?\b|\bHC\b|comparison", re.I)


def read(node: object) -> object:
    """Unwrap an ExtractedValue the way a consumer would, without importing pondie.

    Twice where the record wrapped it twice. 30 cells in two records hold
    `{"value": "positive"}` with no `extraction_status` -- a wrapper missing its status --
    and a reader that hands that dict back loses the value: it cost `22076160`, a gold
    paper, its between-group contrast test.
    """
    if not isinstance(node, dict):
        return node
    if "extraction_status" not in node:
        return read(node["value"]) if set(node) == {"value"} else node
    if node.get("extraction_status") != "extracted":
        return UNANSWERABLE
    return read(node.get("value")) if isinstance(node.get("value"), dict) else node.get("value")


#: Set by --literal. A query written against the schema compares a SCALAR slot to a string;
#: flattening a one-item list is a kindness this harness does and a `WHERE` clause does not.
#: Toggling it measures what the enum-list defect costs a real query.
#:
#: Applied only where the storage schema declares the slot scalar. A list in
#: `Group.medical_condition` is the slot working as declared, and treating it as broken
#: would attribute a defect to a field that has none -- which an earlier version of this
#: harness did, making every dementia query unanswerable for the wrong reason.
LITERAL = False
_SCALAR_SLOTS: set[str] = set()


def strings(node: object, slot: str = "") -> list[str]:
    value = read(node)
    if value is UNANSWERABLE or value is None:
        return []
    if LITERAL and isinstance(value, list) and slot in _SCALAR_SLOTS:
        # A scalar slot holding a list matches nothing, which is the defect, not an error.
        return []
    items = value if isinstance(value, list) else [value]
    return [str(x) for x in items if isinstance(x, (str, int, float)) and str(x).strip()]


def scalar_slots() -> set[str]:
    """`Class.slot` names the storage schema declares single-valued."""
    from pondie import schema
    from pondie.schema import reader

    storage = reader.load(schema.STORAGE)
    out = set()
    for cls in ("Analysis", "Acquisition", "MRI", "PET", "EEG", "Task", "Group", "Measure",
                "InferenceSettings", "ModelEstimation", "Cell", "ModelTerm", "Region"):
        for name, attribute in (storage.attributes(cls) or {}).items():
            if not attribute.multivalued:
                out.add(f"{cls}.{name}")
                out.add(name)
    return out


def number(node: object) -> float | None:
    value = read(node)
    if isinstance(value, list):
        value = value[0] if value else None
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


# ---------------------------------------------------------------- predicates

def any_modality(record: dict, pattern: str) -> bool | None:
    """`modality: fMRI` / `Structural` / `PET`. Reads `Acquisition.modality`."""
    seen = [s for a in record.get("acquisitions") or [] if isinstance(a, dict)
            for s in strings(a.get("modality"), "modality")]
    if not seen:
        return UNANSWERABLE
    return any(re.search(pattern, s, re.I) for s in seen)


def whole_brain(record: dict) -> bool | None:
    """"only studies reporting whole-brain analysis outcomes ... as ROI analyses violate the
    ALE null-hypothesis" -- every meta-analysis here states it. `Analysis.spatial_scope`."""
    seen = [s for a in record.get("analyses") or [] if isinstance(a, dict)
            for s in strings(a.get("spatial_scope"), "spatial_scope")]
    if not seen:
        return UNANSWERABLE
    return any(s.lower() == "whole_brain" for s in seen)


def standard_space(record: dict) -> bool | None:
    """"reporting foci as 3D coordinates (X, Y, Z) in Talairach or Montreal Neurological
    Institute (MNI) stereotaxic space". `Analysis.coordinate_space`."""
    from pondie.normalization.coordinate_space import MNI, TAL, normalize

    seen = [s for a in record.get("analyses") or [] if isinstance(a, dict)
            for s in strings(a.get("coordinate_space"), "coordinate_space")]
    if not seen:
        return UNANSWERABLE
    return any(normalize(s).value in (MNI, TAL) for s in seen)


def between_group(record: dict) -> bool | None:
    """"a between-subjects contrast comparing smokers to matched nonsmoking participants".

    Two cohorts on one term's levels, which is the only encoding a query can traverse.
    """
    answerable = False
    for model in record.get("model_estimations") or []:
        if not isinstance(model, dict):
            continue
        for term in model.get("terms") or []:
            if not isinstance(term, dict):
                continue
            levels = [lv for lv in (term.get("levels") or []) if isinstance(lv, dict)]
            if len(levels) < 2:
                continue
            answerable = True
            if sum(1 for lv in levels if strings(lv.get("groups"))) >= 2:
                return True
    return False if answerable else UNANSWERABLE


def group_condition(record: dict, pattern: str) -> bool | None:
    """"included clinically diagnosed bvFTD patients" / "substance users and controls".
    `Group.medical_condition`.

    Through `names_cohort`, because a control group is named after the condition it does
    not have -- "nonsmoking control subjects", "no history of alcohol misuse" -- and a
    criterion asking for a cohort is not satisfied by a paper that only has its negation.

    `name` as well as `medical_condition`, because a cohort's identity is written in both
    and not always in both at once: re-extracting 15607838 today gives its case cohort the
    name "marijuana group" and an empty `medical_condition`, and a criterion about
    marijuana users then reads the paper as having none.

    THE NAME MAY ONLY SAY YES. A cohort field that names the condition settles it; a name
    that does not is weak evidence of absence, because a name is a label and not a
    diagnosis. Letting it say no contradicted two gold papers whose cohorts are
    "successful quitters" and "all participants" -- both nicotine studies, neither naming
    a substance anywhere a query can read. The asymmetry is `phrases.absent`'s: a weaker
    source can add an assertion and never remove one.
    """
    from query_contrasts import names_cohort

    conditions = [s for g in record.get("groups") or [] if isinstance(g, dict)
                  for s in strings(g.get("medical_condition"))]
    names = [s for g in record.get("groups") or [] if isinstance(g, dict)
             for s in strings(g.get("name"))]
    if any(names_cohort(s, pattern) for s in conditions + names):
        return True
    return False if conditions else UNANSWERABLE


def has_control_group(record: dict) -> bool | None:
    """"2) No Control" excluded -- the dementia review pools bvFTD against controls.

    The same reading as `a_healthy_cohort`, including the name where the condition slot is
    empty, and stated as its own criterion because the review states it as one.
    """
    return a_healthy_cohort(record)


def a_healthy_cohort(record: dict) -> bool | None:
    """"healthy adults with no prior report of neurological, medical, or psychiatric
    disorders ... Articles including patients were only selected if they reported results
    for a control group separately, and only the latter group was included here."

    ANY cohort, not every cohort. An earlier version of this predicate required all of them
    and vetoed 16 of emotion regulation's 87 gold papers -- a mistranslation, not a record
    defect: the criterion explicitly admits a paper with patients so long as a healthy group
    is reported separately, which is most of this literature. Derived from
    `medical_condition` by `pondie.normalization.is_healthy`.
    """
    from pondie.normalization.is_healthy import derive

    groups = [g for g in record.get("groups") or [] if isinstance(g, dict)]
    if not groups:
        return UNANSWERABLE
    verdicts = [derive(g) for g in groups]
    if any(v is True for v in verdicts):
        return True
    # A cohort whose `medical_condition` nobody read and whose NAME is what the literature
    # calls the other side. 102 groups in this project are named healthy or control with
    # the condition slot empty, and `is_healthy` reads only the condition, so the criterion
    # that admits "a control group reported separately" could not see them. The name may
    # only say yes, for the reason it may only say yes in `group_condition`: a label is
    # weaker evidence than a diagnosis, so it can add an assertion and never remove one.
    if any(v is None and HEALTHY_NAME.search(" ".join(strings(g.get("name"))))
           for g, v in zip(groups, verdicts)):
        return True
    return UNANSWERABLE if all(v is None for v in verdicts) else False


def adults(record: dict, floor: float = 18.0) -> bool | None:
    """"age 18-60" / "studies in children/adolescent (<18 y)" excluded.
    `Group.age_minimum`, falling back to `age_mean`."""
    answered = []
    for group in record.get("groups") or []:
        if not isinstance(group, dict):
            continue
        low = number(group.get("age_minimum"))
        if low is None:
            low = number(group.get("age_mean"))
        if low is not None:
            answered.append(low >= floor)
    if not answered:
        return UNANSWERABLE
    return all(answered)


def min_group_size(record: dict, floor: int) -> bool | None:
    """"included at least six participants in either the patient or healthy group" /
    "studies with less than seven subjects" excluded. `Group.acquired_count`."""
    counts = [number(g.get("acquired_count")) for g in record.get("groups") or []
              if isinstance(g, dict)]
    counts = [c for c in counts if c is not None]
    if not counts:
        return UNANSWERABLE
    return max(counts) >= floor


def visual_stimuli(record: dict) -> bool | None:
    """"cue-reactivity using visual stimuli ... other sensory cues (e.g., gustatory,
    olfactory, tactile) were not considered". `Task.stimulus_modality` where present,
    otherwise the prose in `Task.stimuli`."""
    modalities = [s for t in record.get("tasks") or [] if isinstance(t, dict)
                  for s in strings(t.get("stimulus_modality"))]
    if modalities:
        return any(re.search(r"visual", s, re.I) for s in modalities)
    prose = [s for t in record.get("tasks") or [] if isinstance(t, dict)
             for s in strings(t.get("stimuli")) + strings(t.get("description"))]
    if not prose:
        return UNANSWERABLE
    joined = " ".join(prose)
    # The criterion excludes gustatory, olfactory and tactile cues by name, so those are
    # what disqualifies a task -- not the absence of the word "visual". Written words on a
    # screen are a visual cue: 14667419 presents "alcohol-related and neutral words" and
    # was dropped with nine other gold papers because the pattern did not admit text.
    if re.search(r"gustator|olfact|taste|tasting|odour|odor|smell|tactile|haptic", joined, re.I):
        if not re.search(r"visual|image|picture|photograph|video|film", joined, re.I):
            return False
    return bool(re.search(r"visual|image|picture|photograph|video|film|word|text|written|"
                          r"sentence|letter|face|scene|cue", joined, re.I))


def morphometry_unspecified(record: dict) -> bool:
    """A morphometric measure whose quantity nobody wrote down.

    `structural_morphometry` is a family, not a quantity: a record carrying it with no
    type, or with `structural_morphometry_other`, has not said whether it measured grey
    matter. Reading that as "not grey matter" contradicted gold papers for something the
    record never denied.
    """
    types = {s.lower() for m in record.get("measures") or [] if isinstance(m, dict)
             for s in strings(m.get("type"), "type")}
    families = {s.lower() for m in record.get("measures") or [] if isinstance(m, dict)
                for s in strings(m.get("family"), "family")}
    named = {t for t in types if t and t != "structural_morphometry_other"}
    return not named and "structural_morphometry" in families


def measures(record: dict, pattern: str) -> bool | None:
    """"assessing GM volume differences" / "focused on gray matter structural differences".

    `Measure.type`, and it is the predicate whose absence produced most of the strict
    query's false positives. Without it a criterion naming grey-matter *volume* admits any
    structural study: 32977211 measures only `diffusion_metric`, 28971228 and 26507433
    measure `cortical_thickness`, and all three were selected because the modality predicate
    saw "structural MRI" and stopped there.
    """
    seen = [s for m in record.get("measures") or [] if isinstance(m, dict)
            for s in strings(m.get("type"), "type") + strings(m.get("family"), "family")]
    if not seen:
        return UNANSWERABLE
    if any(re.search(pattern, s, re.I) for s in seen):
        return True
    return UNANSWERABLE if morphometry_unspecified(record) else False


def group_contrast(record: dict) -> bool | None:
    """"a between-subjects contrast comparing smokers to matched nonsmoking participants".

    Stricter than `between_group`, which asks only that two cohorts sit on one term's
    levels. This also asks that the effect is a *contrast* rather than a regression or an
    interaction, because a criterion naming a group difference does not admit a correlation
    with a continuous exposure: 26947584 is a `cross_subject_regression` on AUDIT score and
    20424827 contrasts a cessation *outcome*, and both were selected without it.
    """
    kinds = [s for a in record.get("analyses") or [] if isinstance(a, dict)
             for s in strings((a.get("effect") or {}).get("kind"), "kind")]
    if not kinds:
        return UNANSWERABLE
    if not any(s.lower() == "contrast" for s in kinds):
        return False
    return between_group(record)


def has_direction(record: dict) -> bool | None:
    """"users < non-users ; users > non-users" / "bvFTD < HC" -- the contrast has a sign.
    `Cell.direction`."""
    seen = [s for a in record.get("analyses") or [] if isinstance(a, dict)
            for c in ((a.get("effect") or {}).get("cells") or []) if isinstance(c, dict)
            for s in strings(c.get("direction"), "direction")]
    if not seen:
        return UNANSWERABLE
    return any(s.lower() in ("positive", "negative") for s in seen)


def english(record: dict) -> bool | None:
    """"only empirical English language MRI studies" / "written in the English language".

    `main` joins `bibliography.language` from the paper's parsed paper onto the record. Stated
    by at least six of the sixteen; a paper without a parsed paper cannot say.
    """
    codes = [str(c).lower() for c in (record.get("language") or [])]
    if not codes:
        return UNANSWERABLE
    return any(c.startswith("en") for c in codes)


def no_drug_administered(record: dict) -> bool | None:
    """"presence of pharmacological manipulations" excluded. `Arm.arm_kind`.

    The question is whether the study ADMINISTERED A DRUG, and `arm_kind` is the only
    field that says a drug: `allocation` and `Timepoint.relation_to_intervention` say
    something was administered without saying what, and a named `Arm.agent` is as often a
    behavioural or stimulation arm -- tDCS, CBT, gastric bypass -- as a drug.

    Read off the arm's own kind, which has a value for exactly this criterion:
    `pharmacological`, "an administered drug or other agent", and `placebo`, its inert
    comparator. Two earlier readings were wrong and each was measured. Arm PRESENCE vetoed
    7 of substance use's gold against 12 non-gold, because the records declare arms for
    diagnostic cohorts. `allocation in {not_applicable, single_arm}` vetoed 46 of its 76
    gold and 105 non-gold, because an observational cohort study is recorded
    `non_randomized` -- the defect `AssignmentStructure.observational_cohorts` was added
    for. Five arms in the whole 244-record project are `pharmacological`, which is what a
    VBM literature should look like.
    """
    design = record.get("design") or {}
    kinds = {s.lower() for a in (design.get("arms") or []) if isinstance(a, dict)
             for s in strings(a.get("arm_kind"), "arm_kind")}
    if kinds & {"pharmacological", "placebo"}:
        return False
    if kinds:
        # Arms are declared and none of them is a drug: a tDCS or a CBT arm is an
        # administration and not a pharmacological one, and this criterion names drugs.
        return True

    # No arm. Three things the design can still say, and they are not the same thing.
    said = {s.lower() for s in strings(design.get("allocation"), "allocation")
            + strings(design.get("assignment_structure"), "assignment_structure")}
    if said & {"not_applicable", "observational_cohorts"}:
        # "Nothing was administered, so allocation does not apply", and "not assigned to
        # anything ... and nothing was administered". The criterion in the schema's words.
        return True
    timing = {s.lower() for t in (design.get("timepoints") or []) if isinstance(t, dict)
              for s in strings(t.get("relation_to_intervention"), "relation_to_intervention")}
    if said & {"randomized", "non_randomized", "single_arm"} or timing & {
            "pre_intervention", "post_intervention", "during_intervention"}:
        # Something was administered and the record does not say what. `single_arm` is
        # glossed "an open-label pre-post drug study is single-arm", so reading it as
        # "nothing was given" -- which an earlier version of this predicate did, on 295
        # records -- inverts it. Not False either: a behavioural or stimulation trial is
        # administered and is not a pharmacological manipulation.
        return UNANSWERABLE
    return UNANSWERABLE


#: What criterion (1) of the dementia review excludes from the bvFTD cohort itself.
COMORBID = re.compile(
    r"alzheimer|\bAD\b|parkinson|\bMCI\b|mild cognitive|lewy|huntington|"
    r"amyotrophic|\bALS\b|depress|bipolar|schizophren|psychosis|psychiatric|"
    r"alcohol|substance abuse|substance use disorder",
    re.I,
)


def cohort_without_comorbidity(record: dict, pattern: str) -> bool | None:
    """"included clinically diagnosed bvFTD patients with no concurrent psychiatric
    diagnosis (e.g., major depressive disorder and bipolar mood disorder), other forms of
    dementia or neurological symptoms, and no history of alcohol and substance abuse".

    The exclusion is about the PATIENTS, not about the study: a paper comparing bvFTD
    against Alzheimer's has an Alzheimer's cohort and its bvFTD cohort is still clean, and
    25 of the review's own 73 gold papers are that shape. Only the cohort matching
    `pattern` is tested, and only against what it says about itself.
    """
    from query_contrasts import names_cohort

    cohorts = [" ".join(strings(g.get("name")) + strings(g.get("medical_condition")))
               for g in record.get("groups") or [] if isinstance(g, dict)]
    named = [t for t in cohorts if names_cohort(t, pattern)]
    if not named:
        return UNANSWERABLE if not any(t.strip() for t in cohorts) else False
    return not any(COMORBID.search(t) for t in named)


def whole_brain_or_svc(record: dict) -> bool | None:
    """"experiments reporting coordinates from whole-brain or small-volume corrected
    analyses ... were included (studies involving regions of interest [ROIs] derived from a
    brain parcellation scheme were excluded given the absence of coordinates)".

    Cue reactivity's spatial criterion, and it is NOT the whole-brain-only one the other
    three state. It admits SVC explicitly, and the only ROI it excludes is the parcellation
    kind, excluded *because it reports no coordinates*. So an ROI analysis that reaches a
    parsed row group satisfies the criterion as written.

    Read against the criterion rather than against the other projects' -- the predicate
    here used to be `Analysis.spatial_scope == whole_brain` plus a second test on
    `InferenceSettings.correction_scope` that rejected SVC outright, which inverts the
    sentence above and contradicted 20 of the 140 gold papers.
    """
    scopes = [(a, [s.lower() for s in strings(a.get("spatial_scope"), "spatial_scope")])
              for a in record.get("analyses") or [] if isinstance(a, dict)]
    stated = [(a, ss) for a, ss in scopes if ss]
    if not stated:
        return UNANSWERABLE
    if any("whole_brain" in ss for _a, ss in stated):
        return True
    reaches_coordinates = any(
        record_links.analysis_keys(a, record) or read(a.get("tables"))
        for a, _ss in stated)
    return bool(reaches_coordinates)


Predicate = Callable[[dict], "bool | None"]

#: meta_pmid -> (project directory, [(name, predicate)]). The criteria each one is
#: translated from are quoted in the predicate docstrings above.
QUERIES: dict[str, tuple[str, list[tuple[str, Predicate]]]] = {
    "36100907": ("vbm_of_ptsd", [
        ("English language", english),
        ("structural modality", lambda r: any_modality(r, r"structural|vbm|smri|\bMRI\b|T1")),
        ("whole brain", whole_brain),
        ("standard space", standard_space),
        ("gray matter measure", lambda r: measures(r, r"gray_matter|grey_matter|morphometry")),
        ("PTSD cohort", lambda r: group_condition(r, r"PTSD|post.?traumatic")),
        ("between-group contrast", group_contrast),
        ("adults", lambda r: adults(r, 18)),
        ("signed contrast", has_direction),
    ]),
    "35664889": ("dementia", [
        ("fMRI, structural or PET", lambda r: any_modality(r, r"fMRI|structural|VBM|PET|MRI")),
        ("whole brain", whole_brain),
        ("standard space", standard_space),
        ("bvFTD cohort", lambda r: cohort_without_comorbidity(
            r, r"bvFTD|frontotemporal|FTD")),
        ("a group of at least six", lambda r: min_group_size(r, 6)),
        ("a healthy control group", has_control_group),
        ("between-group contrast", between_group),
        ("signed contrast", has_direction),
    ]),
    "34400176": ("cue_reactivity", [
        ("English language", english),
        ("fMRI", lambda r: any_modality(r, r"fMRI|functional")),
        # Not `whole_brain`: this meta-analysis includes small-volume corrected
        # experiments, and says so. See the predicate.
        ("whole brain or SVC", whole_brain_or_svc),
        ("standard space", standard_space),
        ("visual cues", visual_stimuli),
    ]),
    "36115222": ("vbm_of_substance_use", [
        ("English language", english),
        # No modality test. "only empirical English language MRI studies assessing GM
        # volume differences" -- the second half entails the first, since nothing but MRI
        # measures grey-matter volume, and the test's own errors were records that list
        # an fMRI acquisition for a paper that also ran VBM. Dropping it is worth 3.9
        # points of recall for 2.5 of precision.
        ("whole brain", whole_brain),
        ("standard space", standard_space),
        # `marijuana`, `amphetamine` and `stimulant` were missing and each is a gold
        # paper: 15607838 is a "marijuana group", 20817105 an "amphetamine-type stimulant
        # use" cohort, 21310189 "Heavy marijuana use". The per-drug contrast specs in
        # query_contrasts.py already carried them, so the two halves of the same query
        # disagreed about what a substance is.
        ("substance-use cohort", lambda r: group_condition(
            r, r"alcohol|nicotine|tobacco|smok|cocaine|cannabis|marijuana|marihuana|"
               r"opioid|opiate|heroin|methamphetamine|amphetamine|stimulant|"
               r"substance|depend|abuse|addict")),
        # `gray_matter` and not `gray_matter_volume`. VBM measures density or
        # concentration and the criterion says "volume": 11822992 is "voxel based
        # morphometry ... gray and white matter concentration", its record correctly says
        # `gray_matter_density`, and the narrow pattern dropped it along with 18 other gold
        # papers. The distinction the criterion draws is grey matter against cortical
        # thickness and diffusion, which this keeps.
        ("gray matter measure", lambda r: measures(r, r"gray_matter|grey_matter")),
        ("between-group contrast", group_contrast),
        ("no drug administered", no_drug_administered),
    ]),
    "35413444": ("emotion_regulation_2022", [
        ("fMRI", lambda r: any_modality(r, r"fMRI|functional")),
        ("whole brain", whole_brain),
        ("standard space", standard_space),
        ("a healthy cohort", a_healthy_cohort),
        ("adults", lambda r: adults(r, 18)),
    ]),
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--records", required=True)
    ap.add_argument("--bench", required=True, type=Path)
    ap.add_argument("--corpus", type=Path, default=paths.CORPUS,
                    help="where each paper's <study id>/parse/parsed_paper.json is")
    ap.add_argument("--repair", action="store_true",
                    help="apply the deterministic repairs first, to measure what they buy "
                         "a query rather than what they buy a check")
    ap.add_argument("--literal", action="store_true",
                    help="compare an enum slot as a scalar, the way a SQL WHERE clause "
                         "would, instead of flattening a one-item list")
    args = ap.parse_args()

    global LITERAL, _SCALAR_SLOTS
    LITERAL = args.literal
    if LITERAL:
        _SCALAR_SLOTS = scalar_slots()

    gold: dict[str, set[str]] = defaultdict(set)
    with (args.bench / "included_studies.csv").open() as fh:
        for row in csv.DictReader(fh):
            gold[row["meta_pmid"]].add(row["study_pmid"])

    records: dict[str, dict[str, dict]] = defaultdict(dict)
    for path in sorted(glob.glob(args.records)):
        body = json.loads(Path(path).read_text())
        body = body.get("study") or body
        if args.repair:
            from pondie import schema
            from pondie.extraction.record import builder as br, fix
            from pondie.schema import reader
            global _SCH
            try:
                _SCH
            except NameError:
                _SCH = reader.load(schema.EXTRACTION)
            fix.unwrap_singleton_lists(body, _SCH)
            fix.link_entities_by_name(body, _SCH)
            fix.drop_redundant_cell_levels(body)
        body.update(publication_facts(body["local_id"], args.corpus))
        records[Path(path).parent.name][Path(path).name.split(".")[0]] = body

    for meta_pmid, (project, predicates) in QUERIES.items():
        here = records.get(project) or {}
        if not here:
            continue
        want = gold[meta_pmid] & set(here)
        print("=" * 84)
        print(f"{project}  (meta {meta_pmid})   {len(here)} records screened, "
              f"{len(want)} of the benchmark's {len(gold[meta_pmid])} included studies present")
        print(f"\n  {'predicate':28} {'true':>6} {'false':>6} {'CANNOT SAY':>11}   "
              f"{'true on gold':>13} {'unanswerable on gold':>21}")
        verdicts: dict[str, dict[str, bool | None]] = {}
        for name, predicate in predicates:
            counts: Counter = Counter()
            per_record = {}
            for pmid, body in here.items():
                try:
                    answer = predicate(body)
                except Exception:
                    answer = UNANSWERABLE
                per_record[pmid] = answer
                counts[answer] += 1
            verdicts[name] = per_record
            on_gold = [per_record[p] for p in want]
            print(f"  {name:28} {counts[True]:6d} {counts[False]:6d} "
                  f"{counts[UNANSWERABLE]:11d}   {sum(1 for a in on_gold if a is True):13d} "
                  f"{sum(1 for a in on_gold if a is UNANSWERABLE):21d}")

        # The query as a meta-analyst would write it, three ways.
        for label, treat_unknown in (("strict (unanswerable excludes)", False),
                                     ("permissive (unanswerable passes)", True)):
            selected = {
                pmid for pmid in here
                if all(
                    (verdicts[name][pmid] is True)
                    or (treat_unknown and verdicts[name][pmid] is UNANSWERABLE)
                    for name, _p in predicates
                )
            }
            hit = len(selected & want)
            recall = hit / len(want) if want else 0.0
            precision = hit / len(selected) if selected else 0.0
            print(f"\n  {label:34} selects {len(selected):4d}   recall {recall:5.1%}   "
                  f"precision {precision:5.1%}")
        lost = {
            pmid for pmid in want
            if any(verdicts[name][pmid] is UNANSWERABLE for name, _p in predicates)
        }
        wrong = {
            pmid for pmid in want
            if any(verdicts[name][pmid] is False for name, _p in predicates)
        } - lost
        print(f"  gold papers the record cannot answer for: {len(lost)}/{len(want)}"
              f"   contradicted by the record: {len(wrong)}/{len(want)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
