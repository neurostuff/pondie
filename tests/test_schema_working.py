"""The projection keeps what makes a `local_id` resolvable."""

from pondie.schema import working


def test_every_projected_class_keeps_local_id_as_its_identifier():
    documents, _ = working.build_output()
    classes = {
        name: body
        for document in documents.values()
        for name, body in (document.get("classes") or {}).items()
    }
    with_local_id = {
        name: body["attributes"]["local_id"]
        for name, body in classes.items()
        if "local_id" in (body.get("attributes") or {})
    }
    assert with_local_id
    assert all(slot.get("identifier") is True for slot in with_local_id.values())


def _view(path):
    from linkml_runtime.utils.schemaview import SchemaView

    return SchemaView(str(path))


def test_the_working_tree_is_cached_by_its_inputs(tmp_path, monkeypatch):
    monkeypatch.setenv("PONDIE_CACHE_DIR", str(tmp_path))
    working.tree.cache_clear()
    try:
        entry = working.tree()
        assert entry.is_relative_to(tmp_path)
        assert entry.parent.name == working._fingerprint()
        assert (entry.parent / "extraction-evidence.yaml").is_file()
    finally:
        working.tree.cache_clear()


def test_a_recommended_slot_is_required_in_the_working_schema():
    """The wrapper is how the working form says `not_reported`, so it is always there."""
    from pondie import schema

    record, work = _view(schema.RECORD), _view(working.tree())
    recommended = [
        (cls, name)
        for cls in record.all_classes()
        for name in record.class_slots(cls)
        if record.induced_slot(name, cls).recommended
    ]
    assert recommended
    assert all(work.induced_slot(name, cls).required for cls, name in recommended)


def test_every_working_slot_is_a_record_slot_or_one_pondie_adds():
    """The projection only drops and wraps; anything else is in additions.yaml, by name."""
    from pondie import schema

    record, work = _view(schema.RECORD), _view(working.tree())
    added = {"extraction_metadata", "stable_id", "mirror_of", "is_healthy", "other_characteristics"}
    # The wrapper module's `Evidence` and `Normalization` are the old per-value types, not
    # the record's path-keyed ones of the same name.
    shared = [
        cls
        for cls in work.all_classes()
        if cls in record.all_classes() and record.in_schema(cls) != "extraction-evidence"
    ]
    unknown = [
        f"{cls}.{name}"
        for cls in shared
        for name in work.class_slots(cls)
        if name not in record.class_slots(cls) and name not in added
    ]
    assert unknown == []
