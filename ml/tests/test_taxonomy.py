import json
from pathlib import Path

import pytest

from planted_ml.config import REPO_ROOT, load_config
from planted_ml.taxonomy import LabelInfo, disease_taxonomy, fruit_taxonomy, load_taxonomy


def first_stage_id(crop_id: str) -> str:
    data = json.loads((REPO_ROOT / "content/crops" / f"{crop_id}.json").read_text(encoding="utf-8"))
    return data["fruitStages"][0]["id"]


def _labels_file(tmp_path: Path, body: str) -> Path:
    p = tmp_path / "labels.toml"
    p.write_text(body, encoding="utf-8")
    return p


def _entry(id_: str, kind: str) -> str:
    return f'[[labels]]\nid = "{id_}"\nkind = "{kind}"\n'


def test_fruit_labels_come_from_content():
    tax = fruit_taxonomy(REPO_ROOT / "content/crops", "not_a_supported_fruit")
    assert tax["papaya__mature_green"] == LabelInfo("papaya__mature_green", "stage", "papaya", "mature_green", True)
    assert tax["hot-pepper__" + first_stage_id("hot-pepper")].crop == "hot-pepper"
    assert tax["not_a_supported_fruit"].kind == "unsupported"
    assert tax["not_a_supported_fruit"].crop is None


def test_fruit_crop_without_stages_adds_nothing_and_duplicates_fail(tmp_path):
    (tmp_path / "a.json").write_text(json.dumps({"id": "a", "name": "A"}), encoding="utf-8")
    (tmp_path / "b.json").write_text(
        json.dumps({"id": "b", "fruitStages": [{"id": "s", "readyToPick": False}]}), encoding="utf-8"
    )
    tax = fruit_taxonomy(tmp_path, "unsup")
    assert set(tax) == {"b__s", "unsup"}
    assert tax["b__s"].ready_to_pick is False
    (tmp_path / "c.json").write_text(
        json.dumps({"id": "b", "fruitStages": [{"id": "s", "readyToPick": True}]}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="b__s"):
        fruit_taxonomy(tmp_path, "unsup")


def test_disease_labels_parse(tmp_path):
    body = (
        _entry("tomato__early_blight", "disease")
        + _entry("tomato__healthy", "healthy")
        + _entry("pest__whitefly", "pest")
    )
    tax = disease_taxonomy(_labels_file(tmp_path, body), "unsupported")
    assert tax["tomato__early_blight"] == LabelInfo("tomato__early_blight", "disease", "tomato", "early_blight", None)
    assert tax["tomato__healthy"].kind == "healthy"
    assert tax["pest__whitefly"] == LabelInfo("pest__whitefly", "pest", None, "whitefly", None)
    assert tax["unsupported"] == LabelInfo("unsupported", "unsupported", None, None, None)


def test_empty_disease_file_has_only_unsupported(tmp_path):
    tax = disease_taxonomy(_labels_file(tmp_path, "labels = []\n"), "unsupported")
    assert list(tax) == ["unsupported"]


@pytest.mark.parametrize(
    "body, bad",
    [
        (_entry("tomato__a", "disease") * 2, "tomato__a"),
        (_entry("tomato__a", "virus"), "tomato__a"),
        (_entry("pest__x", "disease"), "pest__x"),
        (_entry("tomato__x", "pest"), "tomato__x"),
        (_entry("tomato__healthy", "disease"), "tomato__healthy"),
        (_entry("tomato__a", "healthy"), "tomato__a"),
        (_entry("Tomato__a", "disease"), "Tomato__a"),
        (_entry("tomato_a", "disease"), "tomato_a"),
        (_entry("unsupported", "disease"), "unsupported"),
        ('[[labels]]\nid = "tomato__a"\nkind = "disease"\nextra = 1\n', "tomato__a"),
        ('[[labels]]\nid = "tomato__a"\n', "tomato__a"),
        ('[[labels]]\nid = "tomato__a"\nkind = 3\n', "tomato__a"),
    ],
)
def test_disease_label_errors(tmp_path, body, bad):
    with pytest.raises(ValueError, match=bad):
        disease_taxonomy(_labels_file(tmp_path, body), "unsupported")


def test_load_taxonomy_picks_by_config_name():
    fruit = load_taxonomy(load_config(REPO_ROOT / "ml/configs/fruit.toml"))
    assert "papaya__mature_green" in fruit
    disease = load_taxonomy(load_config(REPO_ROOT / "ml/configs/disease.toml"))
    assert disease[load_config(REPO_ROOT / "ml/configs/disease.toml").unsupported_label].kind == "unsupported"
