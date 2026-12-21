"""`reader.extraction()`: the study record as pondie's stages carry it, wrapped."""

from pondie import schema
from pondie.schema import reader


def _record():
    from linkml_runtime.utils.schemaview import SchemaView

    return SchemaView(str(schema.RECORD))


def test_every_class_keeps_local_id_as_its_identifier(extraction_schema):
    with_local_id = [
        extraction_schema.attributes(name)["local_id"]
        for name in extraction_schema
        if "local_id" in extraction_schema.attributes(name)
    ]
    assert len(with_local_id) > 20
    assert all(slot.identifier for slot in with_local_id)


def test_a_recommended_slot_is_required(extraction_schema):
    """The wrapper is how a reply says `not_reported`, so it is always there."""
    record = _record()
    recommended = [
        (cls, name)
        for cls in record.all_classes()
        for name in record.class_slots(cls)
        if record.induced_slot(name, cls).recommended
    ]
    assert recommended
    assert all(extraction_schema.attributes(cls)[name].required for cls, name in recommended)


def test_code_filled_slots_are_hidden_except_the_ones_pondie_fills(extraction_schema):
    record = _record()
    hidden = []
    for cls in extraction_schema:
        shown = extraction_schema.attributes(cls)
        for name in record.class_slots(cls):
            slot = record.induced_slot(name, cls)
            if "deterministic" in (slot.in_subset or []) and not slot.designates_type:
                hidden.append(name not in shown or (cls, name) in reader.PONDIE_FILLS)
    assert hidden and all(hidden)
    for cls, name in reader.PONDIE_FILLS:
        assert name in extraction_schema.attributes(cls)
    assert "acquisition_type" in extraction_schema.attributes("MRI")


def test_the_root_sidecar_lists_are_not_slots_here(extraction_schema):
    study = extraction_schema.attributes("Study")
    assert "evidence" not in study and "normalized" not in study
    assert list(study)[:2] == ["extraction_metadata", "stable_id"]


def test_a_list_valued_slot_is_one_wrapper_holding_a_list(extraction_schema):
    spec = extraction_schema.attributes("Group")["medical_condition"]
    assert extraction_schema.classify("medical_condition", spec) == "evidence"
    assert not spec.multivalued
    assert extraction_schema.is_multivalued("Group", "medical_condition")
    assert extraction_schema.wrapper_name(spec) == "ExtractedStringList"


def test_a_wrapper_is_named_for_what_it_holds(extraction_schema):
    names = {
        (cls, name): extraction_schema.wrapper_name(extraction_schema.attributes(cls)[name])
        for cls, name in [("Group", "is_healthy"), ("Acquisition", "modality"),
                          ("Group", "acquired_count"), ("Region", "name"), ("Analysis", "tasks")]
    }
    assert names == {
        ("Group", "is_healthy"): "ExtractedBoolean",
        ("Acquisition", "modality"): "ExtractedModality",
        ("Group", "acquired_count"): "ExtractedInteger",
        ("Region", "name"): "ExtractedString",
        ("Analysis", "tasks"): None,
    }


def test_every_slot_here_is_a_record_slot(extraction_schema):
    record = _record()
    unknown = [
        f"{cls}.{name}"
        for cls in extraction_schema
        for name in extraction_schema.attributes(cls)
        if name not in record.class_slots(cls)
    ]
    assert unknown == []
