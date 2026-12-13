import pytest

from planted_ml.fetch import fetch_commands
from planted_ml.sources import Source, UnshippableDataError, assert_shippable, load_sources


def src(id, **kw):
    base = dict(
        id=id, models=("disease",), url="https://example.com", license="CC BY 4.0",
        license_quote="q", checked_on="2026-12-06", ship_ok=True, role="lab",
        fetch="manual", mapping=None,
    )
    base.update(kw)
    return Source(**base)


def write(tmp_path, body):
    p = tmp_path / "sources.toml"
    p.write_text(body, encoding="utf-8")
    return p


ENTRY = '''
[[sources]]
id = "{id}"
models = {models}
url = "https://example.com"
license = "{license}"
license_quote = "{quote}"
checked_on = "{checked}"
ship_ok = {ship}
role = "{role}"
fetch = "manual"
'''


def entry(id="a", models='["disease"]', license="CC BY 4.0", quote="q", checked="2026-12-06", ship="true", role="lab"):
    return ENTRY.format(id=id, models=models, license=license, quote=quote, checked=checked, ship=ship, role=role)


def test_ship_ok_without_quote_is_refused_at_load(tmp_path):
    p = write(tmp_path, entry(id="bad-one", quote="", checked=""))
    with pytest.raises(ValueError, match="bad-one"):
        load_sources(p, "disease")


def test_ship_not_ok_without_quote_loads(tmp_path):
    p = write(tmp_path, entry(license="unknown", quote="", checked="", ship="false"))
    assert load_sources(p, "disease")["a"].ship_ok is False


def test_assert_shippable_names_every_blocked_source():
    srcs = {s.id: s for s in [src("a", ship_ok=True), src("b", ship_ok=False), src("c", ship_ok=False)]}
    with pytest.raises(UnshippableDataError, match="b.*c"):
        assert_shippable(["a", "b", "c"], srcs)
    assert_shippable(["a"], srcs)


def test_assert_shippable_unknown_source(tmp_path):
    with pytest.raises(UnshippableDataError, match="ghost"):
        assert_shippable(["ghost"], {})


def test_load_filters_by_model(tmp_path):
    p = write(tmp_path, entry(id="a", models='["disease"]') + entry(id="b", models='["fruit", "disease"]'))
    assert set(load_sources(p, "fruit")) == {"b"}
    assert set(load_sources(p, "disease")) == {"a", "b"}


def test_empty_registry(tmp_path):
    assert load_sources(write(tmp_path, "sources = []\n"), "fruit") == {}


def test_unknown_role_duplicate_id_unknown_key(tmp_path):
    with pytest.raises(ValueError, match="role"):
        load_sources(write(tmp_path, entry(role="weird")), "disease")
    with pytest.raises(ValueError, match="duplicate"):
        load_sources(write(tmp_path, entry() + entry()), "disease")
    with pytest.raises(ValueError, match="bogus"):
        load_sources(write(tmp_path, entry() + 'bogus = 1\n'), "disease")


def test_fetch_commands(tmp_path):
    assert fetch_commands(src("x", fetch="kaggle:owner/ds"), tmp_path) == \
        [["kaggle", "datasets", "download", "-d", "owner/ds", "-p", str(tmp_path / "x"), "--unzip"]]
    assert fetch_commands(src("y", fetch="git:https://github.com/o/r"), tmp_path) == \
        [["git", "clone", "--depth", "1", "https://github.com/o/r", str(tmp_path / "y")]]
    assert fetch_commands(src("z", fetch="manual"), tmp_path) is None
    assert fetch_commands(src("u", fetch="url:https://e.com/f.zip"), tmp_path) == \
        [["curl", "-L", "--fail", "-o", str(tmp_path / "u" / "download"), "https://e.com/f.zip"]]
    with pytest.raises(ValueError):
        fetch_commands(src("w", fetch="ftp:foo"), tmp_path)


def test_git_fetch_with_a_path_is_a_sparse_shallow_clone(tmp_path):
    dest = tmp_path / "pv.partial"
    cmds = fetch_commands(src("pv", fetch="git:https://github.com/o/r#raw/color"), tmp_path, dest)
    assert cmds == [
        ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", "https://github.com/o/r", str(dest)],
        ["git", "-C", str(dest), "sparse-checkout", "set", "raw/color"],
    ]


@pytest.mark.parametrize("bad", ["git:https://github.com/o/r#", "git:https://github.com/o/r#/abs",
                                 "git:https://github.com/o/r#a/../b", "git:#raw"])
def test_git_fetch_refuses_bad_sparse_paths(tmp_path, bad):
    with pytest.raises(ValueError, match="w"):
        fetch_commands(src("w", fetch=bad), tmp_path)


def test_plantvillage_fetches_only_the_mapped_color_folder():
    from planted_ml.adapters import load_mapping

    pv = load_sources(REGISTRY, "disease")["plantvillage"]
    url, _, path = pv.fetch.removeprefix("git:").partition("#")
    assert url == "https://github.com/spMohanty/PlantVillage-Dataset"
    assert [path] == load_mapping(MAPPINGS / pv.mapping)[0]


def test_remove_git_dir_deletes_read_only_git_files(tmp_path):
    import os
    import stat

    from planted_ml.fetch import remove_git_dir

    pack = tmp_path / ".git" / "objects" / "pack" / "p.pack"
    pack.parent.mkdir(parents=True)
    pack.write_bytes(b"x")
    os.chmod(pack, stat.S_IREAD)  # git writes packs read-only
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "a.jpg").write_bytes(b"y")
    remove_git_dir(tmp_path)
    assert not (tmp_path / ".git").exists() and (tmp_path / "raw" / "a.jpg").exists()
    remove_git_dir(tmp_path)  # no .git: nothing to do


def test_wrong_types_are_refused(tmp_path):
    with pytest.raises(ValueError, match="bad-one.*ship_ok"):
        load_sources(write(tmp_path, entry(id="bad-one", ship="\"false\"")), "disease")
    with pytest.raises(ValueError, match="bad-one.*checked_on"):
        load_sources(write(tmp_path, entry(id="bad-one", checked="X").replace('checked_on = "X"', "checked_on = 2026-12-06")), "disease")
    with pytest.raises(ValueError, match="bad-one.*models"):
        load_sources(write(tmp_path, entry(id="bad-one", models='"disease"')), "disease")


def _zip(path, members):
    import zipfile

    with zipfile.ZipFile(path, "w") as z:
        for name, data in members.items():
            z.writestr(name, data)


def test_unpack_extracts_zip_and_removes_download(tmp_path):
    from planted_ml.fetch import unpack

    _zip(tmp_path / "download", {"top/healthy/a.jpg": b"x", "top/sick/b.jpg": b"y"})
    unpack(tmp_path)
    assert (tmp_path / "top" / "healthy" / "a.jpg").read_bytes() == b"x"
    assert (tmp_path / "top" / "sick" / "b.jpg").exists()
    assert not (tmp_path / "download").exists()


def test_unpack_extracts_tgz(tmp_path):
    import io
    import tarfile

    from planted_ml.fetch import unpack

    with tarfile.open(tmp_path / "download", "w:gz") as t:
        info = tarfile.TarInfo("flower_photos/daisy/a.jpg")
        info.size = 1
        t.addfile(info, io.BytesIO(b"x"))
    unpack(tmp_path)
    assert (tmp_path / "flower_photos" / "daisy" / "a.jpg").read_bytes() == b"x"
    assert not (tmp_path / "download").exists()


def test_unpack_ignores_a_missing_download_and_refuses_non_archives(tmp_path):
    from planted_ml.fetch import unpack

    unpack(tmp_path)  # nothing downloaded: no error
    (tmp_path / "download").write_bytes(b"<html>not found</html>")
    with pytest.raises(ValueError, match="not a zip or tar"):
        unpack(tmp_path)


def test_unpack_refuses_zip_member_outside_dest(tmp_path):
    from planted_ml.fetch import unpack

    dest = tmp_path / "dest"
    dest.mkdir()
    _zip(dest / "download", {"../evil.txt": b"x"})
    with pytest.raises(ValueError, match="evil"):
        unpack(dest)
    assert not (tmp_path / "evil.txt").exists()


def _tar_with(path, info, data=b""):
    import io
    import tarfile

    with tarfile.open(path, "w") as t:
        info.size = len(data)
        t.addfile(info, io.BytesIO(data) if data else None)


def test_unpack_never_writes_a_tar_absolute_path_outside_dest(tmp_path):
    import tarfile

    from planted_ml.fetch import unpack

    dest = tmp_path / "dest"
    dest.mkdir()
    target = tmp_path / "abs.txt"  # absolute on this OS
    _tar_with(dest / "download", tarfile.TarInfo(target.as_posix()), b"x")
    # The "data" filter refuses the member on some systems and strips the leading "/" on
    # others (Linux); both are safe as long as nothing lands at the absolute target.
    try:
        unpack(dest)
    except ValueError:
        pass
    else:
        inside = [p for p in dest.rglob("abs.txt") if p.is_file()]
        assert inside and all(p.resolve().is_relative_to(dest.resolve()) for p in inside)
    assert not target.exists()


def test_unpack_refuses_tar_escaping_symlink(tmp_path):
    import tarfile

    from planted_ml.fetch import unpack

    dest = tmp_path / "dest"
    dest.mkdir()
    link = tarfile.TarInfo("escape")
    link.type = tarfile.SYMTYPE
    link.linkname = "../../outside"
    _tar_with(dest / "download", link)
    with pytest.raises(ValueError):
        unpack(dest)
    assert not (dest / "escape").exists()


def test_unpack_turns_corrupt_zip_data_into_value_error(tmp_path):
    import zipfile

    from planted_ml.fetch import unpack

    with zipfile.ZipFile(tmp_path / "download", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("a/b.jpg", b"y" * 5000)
    data = bytearray((tmp_path / "download").read_bytes())
    start = data.index(b"a/b.jpg") + len(b"a/b.jpg")
    data[start:start + 20] = bytes([0xFF]) * 20  # corrupt the compressed bytes
    (tmp_path / "download").write_bytes(bytes(data))
    with pytest.raises(ValueError):
        unpack(tmp_path)


def test_unpack_refuses_paths_outside_dest(tmp_path):
    import io
    import tarfile

    from planted_ml.fetch import unpack

    dest = tmp_path / "dest"
    dest.mkdir()
    with tarfile.open(dest / "download", "w") as t:
        info = tarfile.TarInfo("../evil.txt")
        info.size = 1
        t.addfile(info, io.BytesIO(b"x"))
    with pytest.raises(ValueError, match="evil"):
        unpack(dest)
    assert not (tmp_path / "evil.txt").exists()


# ---- the real registry, mappings and disease class list ----

from planted_ml.adapters import SKIP, SORT, load_mapping  # noqa: E402
from planted_ml.config import REPO_ROOT, load_config  # noqa: E402
from planted_ml.taxonomy import load_taxonomy  # noqa: E402

REGISTRY = REPO_ROOT / "ml" / "sources" / "sources.toml"
MAPPINGS = REPO_ROOT / "ml" / "sources" / "mappings"
# Disease crop ids that are not a content/crops file, each with the reason.
NON_CONTENT_CROPS = {
    "citrus": "datasets don't say which citrus; the app maps it to orange, grapefruit, lemon, key-lime, sour-orange",
}


def _disease_sources():
    return load_sources(REGISTRY, "disease")


def _disease_taxonomy():
    return load_taxonomy(load_config(REPO_ROOT / "ml" / "configs" / "disease.toml"))


def _disease_mapping_values():
    out = {}
    for s in _disease_sources().values():
        if s.mapping is not None:
            for name, label in load_mapping(MAPPINGS / s.mapping)[1].items():
                out.setdefault(label, []).append(f"{s.id}:{name}")
    return out


def test_every_registered_mapping_loads():
    for model in ("disease", "fruit"):
        for s in load_sources(REGISTRY, model).values():
            if s.mapping is not None:
                roots, classes = load_mapping(MAPPINGS / s.mapping)
                assert roots and classes, s.id


def test_every_disease_source_has_a_mapping_file():
    for s in _disease_sources().values():
        if s.role != "yard":
            assert s.mapping is not None, f"{s.id} has no mapping"
            assert (MAPPINGS / s.mapping).is_file(), f"{s.id}: {s.mapping} is missing"


def test_disease_mappings_use_known_labels():
    taxonomy = _disease_taxonomy()
    unknown = {l: where for l, where in _disease_mapping_values().items() if l != SKIP and l not in taxonomy}
    assert not unknown, unknown


def test_every_disease_crop_has_healthy():
    taxonomy = _disease_taxonomy()
    fed = _disease_mapping_values()
    crops = {i.crop for i in taxonomy.values() if i.crop}
    assert crops
    for crop in sorted(crops):
        assert f"{crop}__healthy" in taxonomy, f"{crop} has no healthy class"
        assert f"{crop}__healthy" in fed, f"no mapping feeds {crop}__healthy"


def test_every_disease_label_is_fed_by_a_mapping():
    fed = _disease_mapping_values()
    assert [l for l in _disease_taxonomy() if l not in fed] == []


def test_disease_has_a_negative_source_mapped_to_unsupported():
    negatives = [s for s in _disease_sources().values() if s.role == "negative"]
    assert negatives
    for s in negatives:
        assert set(load_mapping(MAPPINGS / s.mapping)[1].values()) <= {"unsupported", SKIP}


def test_disease_crop_ids_are_content_crops():
    content = {p.stem for p in (REPO_ROOT / "content" / "crops").glob("*.json")}
    crops = {i.crop for i in _disease_taxonomy().values() if i.crop}
    assert sorted(crops - content - set(NON_CONTENT_CROPS)) == []


def test_noncommercial_defaults_false_and_must_be_bool(tmp_path):
    assert load_sources(write(tmp_path, entry()), "disease")["a"].noncommercial is False
    nc = load_sources(write(tmp_path, entry() + "noncommercial = true\n"), "disease")
    assert nc["a"].noncommercial is True
    with pytest.raises(ValueError, match="bad-one.*noncommercial"):
        load_sources(write(tmp_path, entry(id="bad-one") + 'noncommercial = "yes"\n'), "disease")


@pytest.mark.parametrize(
    "lic",
    ["CC BY-NC 3.0", "CC-BY-NC-SA-4.0", "cc-by-nc-4.0", "cc-by-nc-sa-3.0", "Non-commercial use only", "noncommercial"],
)
def test_ship_ok_nc_license_needs_noncommercial_flag(tmp_path, lic):
    with pytest.raises(ValueError, match="bad-one.*noncommercial"):
        load_sources(write(tmp_path, entry(id="bad-one", license=lic)), "disease")
    ok = load_sources(write(tmp_path, entry(license=lic) + "noncommercial = true\n"), "disease")
    assert ok["a"].noncommercial is True
    # not cleared to ship: no flag needed; "NC" inside a word is not the token
    assert load_sources(write(tmp_path, entry(license=lic, ship="false")), "disease")["a"].ship_ok is False
    for fine in ("SYNC license", "sync license", "Acme Inc. license"):
        assert load_sources(write(tmp_path, entry(license=fine)), "disease")["a"].ship_ok is True


@pytest.mark.parametrize(
    "lic,want",
    [("CC BY-SA 3.0", True), ("CC-BY-SA-4.0", True), ("cc-by-nc-sa-3.0", True),
     ("Creative Commons Attribution-ShareAlike 4.0", True), ("share-alike", True),
     ("CC BY 4.0", False), ("CC BY-NC 3.0", False), ("USA public domain", False),
     ("Salsa license", False), ("user's own photos", False)],
)
def test_looks_share_alike(lic, want):
    from planted_ml.sources import looks_share_alike

    assert looks_share_alike(lic) is want


def test_real_plantvillage_license_is_share_alike():
    from planted_ml.sources import looks_share_alike

    assert looks_share_alike(load_sources(REGISTRY, "disease")["plantvillage"].license)


# ---- the real fruit registry and mappings ----

FRUIT_TRACKER = "fruit-tracker"


def _fruit_sources():
    return load_sources(REGISTRY, "fruit")


def _fruit_mapping_values():
    out = {}
    for s in _fruit_sources().values():
        if s.mapping is not None:
            for name, label in load_mapping(MAPPINGS / s.mapping)[1].items():
                out.setdefault(label, []).append(f"{s.id}:{name}")
    return out


def test_fruit_tracker_source_is_registered_as_briefed():
    s = _fruit_sources()[FRUIT_TRACKER]
    assert (s.role, s.fetch, s.mapping, s.ship_ok) == ("yard", "manual", None, True)
    assert s.license == "user's own photos"
    assert s.license_quote == "Photos taken and exported by the Planted user for this model."


def test_every_fruit_source_has_a_mapping_file():
    srcs = _fruit_sources()
    assert set(srcs) - {FRUIT_TRACKER}, "no public fruit sources registered"
    for s in srcs.values():
        if s.id != FRUIT_TRACKER:
            assert s.mapping is not None, f"{s.id} has no mapping"
            assert (MAPPINGS / s.mapping).is_file(), f"{s.id}: {s.mapping} is missing"


def test_fruit_mappings_use_known_labels():
    taxonomy = load_taxonomy(load_config(REPO_ROOT / "ml" / "configs" / "fruit.toml"))
    unknown = {l: where for l, where in _fruit_mapping_values().items() if l not in (SKIP, SORT) and l not in taxonomy}
    assert not unknown, unknown


def test_hand_sorted_labels_in_the_repo_are_known_labels():
    from planted_ml.sorting import load_sorted

    known = set()
    for name in ("fruit", "disease"):
        known |= set(load_taxonomy(load_config(REPO_ROOT / "ml" / "configs" / f"{name}.toml")))
    labels = set(load_sorted(REPO_ROOT / "ml" / "sources" / "sorted").values())
    assert sorted(labels - known - {SKIP}) == []


def test_fruit_has_a_negative_source_mapped_to_not_a_supported_fruit():
    cfg = load_config(REPO_ROOT / "ml" / "configs" / "fruit.toml")
    negatives = [s for s in _fruit_sources().values() if s.role == "negative"]
    assert negatives
    for s in negatives:
        assert set(load_mapping(MAPPINGS / s.mapping)[1].values()) <= {cfg.unsupported_label, SKIP}
    assert cfg.unsupported_label in _fruit_mapping_values()


def test_fruit_lab_sources_never_reach_the_test_split():
    cfg = load_config(REPO_ROOT / "ml" / "configs" / "fruit.toml")
    assert set(cfg.test_roles) == {"yard", "negative"}
    assert all(s.role != "yard" for s in _fruit_sources().values() if s.id != FRUIT_TRACKER)


def test_fruit_crop_ids_are_content_crops():
    content = {p.stem for p in (REPO_ROOT / "content" / "crops").glob("*.json")}
    crops = {l.split("__")[0] for l in _fruit_mapping_values() if "__" in l}
    assert crops and sorted(crops - content) == []
