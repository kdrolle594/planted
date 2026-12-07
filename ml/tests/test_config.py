import pytest

from planted_ml.config import REPO_ROOT, load_config


def test_disease_config_loads():
    cfg = load_config(REPO_ROOT / "ml/configs/disease.toml")
    assert cfg.name == "disease" and cfg.unsupported_label == "unsupported"
    assert cfg.test_roles == ("field", "negative") and cfg.gate_top3 == 0.85
    assert cfg.input_size == 224 and cfg.mean == (0.485, 0.456, 0.406)


def test_fruit_config_loads():
    cfg = load_config(REPO_ROOT / "ml/configs/fruit.toml")
    assert cfg.unsupported_label == "not_a_supported_fruit"
    assert cfg.test_roles == ("yard", "negative") and cfg.gate_top3 is None


def test_unknown_key_is_refused(tmp_path):
    # a typo in a config must fail loudly, not be ignored
    bad = tmp_path / "bad.toml"
    bad.write_text((REPO_ROOT / "ml/configs/fruit.toml").read_text() + "\nepohcs = 3\n")
    with pytest.raises(ValueError, match="epohcs"):
        load_config(bad)
