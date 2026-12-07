import pytest

from planted_ml.fetch import fetch_command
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
    assert fetch_command(src("x", fetch="kaggle:owner/ds"), tmp_path) == \
        ["kaggle", "datasets", "download", "-d", "owner/ds", "-p", str(tmp_path / "x"), "--unzip"]
    assert fetch_command(src("y", fetch="git:https://github.com/o/r"), tmp_path) == \
        ["git", "clone", "--depth", "1", "https://github.com/o/r", str(tmp_path / "y")]
    assert fetch_command(src("z", fetch="manual"), tmp_path) is None
    assert fetch_command(src("u", fetch="url:https://e.com/f.zip"), tmp_path) == \
        ["curl", "-L", "-o", str(tmp_path / "u" / "download"), "https://e.com/f.zip"]
    with pytest.raises(ValueError):
        fetch_command(src("w", fetch="ftp:foo"), tmp_path)


def test_wrong_types_are_refused(tmp_path):
    with pytest.raises(ValueError, match="bad-one.*ship_ok"):
        load_sources(write(tmp_path, entry(id="bad-one", ship="\"false\"")), "disease")
    with pytest.raises(ValueError, match="bad-one.*checked_on"):
        load_sources(write(tmp_path, entry(id="bad-one", checked="X").replace('checked_on = "X"', "checked_on = 2026-12-06")), "disease")
    with pytest.raises(ValueError, match="bad-one.*models"):
        load_sources(write(tmp_path, entry(id="bad-one", models='"disease"')), "disease")
