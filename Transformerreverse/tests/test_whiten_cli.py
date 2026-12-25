"""Synthetic tests for fitting and publishing frozen whitening statistics."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src import whiten
from src.data import RouteSet
from src.model import RouteEncoder, fit_whitening, load_checkpoint, save_checkpoint
from src.utils import sha256_file


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(whiten.C, "MODELS", tmp_path / "models")
    monkeypatch.setattr(whiten, "get_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(whiten, "log_run", lambda *_: None)
    return tmp_path / "development.pt"


def write_source(path, metadata, **extra_stats):
    encoder = RouteEncoder(n_feat=3, emb_dim=2, d_model=8, n_heads=2, n_layers=1, d_ff=16)
    save_checkpoint(path, encoder, {"mean": np.zeros(3), "std": np.ones(3), **extra_stats}, metadata)


def test_whiten_cli_fits_training_subset_only(checkpoint, monkeypatch, capsys):
    write_source(checkpoint, {"final": False, "strict_games": True, "selection": 0.72})
    meta = pd.DataFrame({
        "split": ["train", "val", "train", "train"],
        "source": ["game"] * 4,
        "nfl_id": [1, 99, 1, 2],
        "offset": [0, 1, 2, 3],
        "n": [1] * 4,
        "onset": [0] * 4,
    })
    routes = RouteSet(meta, np.zeros((4, 2)))
    embeddings = np.array([[1, 0], [0, 1], [-1, 0]], dtype=np.float32)
    monkeypatch.setattr(whiten.validation.D, "load_game_population_set", lambda: routes)

    def strict_split(rs):
        assert rs is routes
        return rs.subset([0, 1, 3])

    def embed(model, rs, rows, stats, device):
        assert rs.meta["offset"].tolist() == [0, 3]
        np.testing.assert_array_equal(rows, [0, 1])
        return embeddings[[0, 2]]

    monkeypatch.setattr(whiten.validation.D, "disjoint_games", strict_split)
    monkeypatch.setattr(whiten, "embed_routes", embed)
    whiten.main(["--checkpoint", str(checkpoint)])
    target = Path(capsys.readouterr().out.strip())
    assert target == whiten.C.MODELS / "whitened_development.pt"
    model, ck = load_checkpoint(target, torch.device("cpu"))
    source_model, source = load_checkpoint(checkpoint, torch.device("cpu"))
    assert model.cfg == source_model.cfg
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, source_model.state_dict()[name])
    expected = {**source["stats"], **fit_whitening(embeddings[[0, 2]], meta.iloc[[0, 3]])}
    assert ck["stats"].keys() == expected.keys()
    for key, value in expected.items():
        np.testing.assert_array_equal(ck["stats"][key], value)
    assert ck["meta"]["final"] is False
    assert ck["meta"]["strict_games"] is True
    assert ck["meta"]["source_checkpoint"] == checkpoint.name
    assert ck["meta"]["source_checkpoint_sha256"] == sha256_file(checkpoint)
    assert "selection" not in ck["meta"]
    before = target.read_bytes()
    with pytest.raises(FileExistsError):
        whiten.run(checkpoint)
    assert target.read_bytes() == before


@pytest.mark.parametrize("metadata", [{"final": True}, {}])
def test_whiten_refuses_unverified_development_split(checkpoint, monkeypatch, metadata):
    write_source(checkpoint, metadata)
    monkeypatch.setattr(whiten.validation.D, "load_game_population_set",
                        lambda: pytest.fail("Rejected checkpoint must not load routes"))
    with pytest.raises(ValueError, match="development checkpoint"):
        whiten.run(checkpoint)


def test_whiten_refuses_existing_whitening(checkpoint):
    write_source(checkpoint, {"final": False}, whitener=np.eye(2), embedding_mean=np.zeros(2))
    with pytest.raises(ValueError, match="already contains"):
        whiten.run(checkpoint)


def test_whiten_refuses_empty_training_split(checkpoint, monkeypatch):
    write_source(checkpoint, {"final": False})
    routes = RouteSet(pd.DataFrame({
        "split": ["val"], "source": ["game"], "offset": [0], "n": [1], "onset": [0],
    }), np.zeros((1, 2)))
    monkeypatch.setattr(whiten.validation.D, "load_game_population_set", lambda: routes)
    with pytest.raises(ValueError, match="No game training routes"):
        whiten.run(checkpoint)


def test_whiten_cli_final_fits_all_game_routes(checkpoint, monkeypatch, capsys):
    write_source(checkpoint, {"final": True, "tag": "final_seed0", "epoch": 32})
    meta = pd.DataFrame({
        "split": ["train", "val", "train", "val"],
        "source": ["game"] * 4,
        "nfl_id": [1, 1, 2, 3],
        "offset": [0, 1, 2, 3],
        "n": [1] * 4,
        "onset": [0] * 4,
    })
    routes = RouteSet(meta, np.zeros((4, 2)))
    embeddings = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]], dtype=np.float32)
    monkeypatch.setattr(whiten.D, "load_game_population_set", lambda: routes)
    monkeypatch.setattr(whiten, "embed_routes", lambda m, rs, rows, st, dev: embeddings)
    whiten.main(["--checkpoint", str(checkpoint), "--final"])
    target = Path(capsys.readouterr().out.strip())
    _, ck = load_checkpoint(target, torch.device("cpu"))
    assert ck["meta"]["final"] is True
    assert ck["meta"]["whitening_train_routes"] == 4
    expected = fit_whitening(embeddings, meta.assign(split="train"))
    for key, value in expected.items():
        np.testing.assert_array_equal(ck["stats"][key], value)


def test_whiten_final_refuses_dev_checkpoint(checkpoint):
    write_source(checkpoint, {"final": False, "selection": 0.72})
    with pytest.raises(ValueError, match="--final requires"):
        whiten.run(checkpoint, allow_final=True)
