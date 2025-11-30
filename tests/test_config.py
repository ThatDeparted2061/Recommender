from pathlib import Path

from recsys.utils.config import DotDict, load_config


def test_dotdict_nested_access():
    d = DotDict({"a": {"b": {"c": 1}}})
    assert d.a.b.c == 1


def test_load_config_has_expected_sections():
    cfg = load_config(Path("configs"))
    assert cfg.seed == 42
    assert cfg.model["two_tower"]["embedding_dim"] == 64
    assert "user_features" in cfg.features
    assert cfg.data.dataset == "ml-25m"
