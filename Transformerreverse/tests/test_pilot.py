"""Tiny synthetic game-only development runs. Never touch real checkpoints or tracking files."""
import json

import numpy as np
import pandas as pd
import pytest
import torch

from src import data as D
from src import pilot
from src.kinematic import GameMetric, movement_features
from src.model import bundle_proxy_loss, proxy_loss
from .test_model_metrics import _synthetic_routeset


def _games():
    rs = _synthetic_routeset(n_players=12, per_type=12)
    m = rs.meta
    m["source"], m["draft_year"], m["nfl_position"] = "game", 2024, "WR"
    m["game_id"] = m.groupby(["nfl_id", "route_ran"]).cumcount()
    m["snap_ms"] = m.game_id * 1000
    m["play_id"] = np.arange(len(m))
    return D.RouteSet(D.add_split(m), rs.xy)


def test_nested_purge_excludes_all_original_probe_games_and_inner_shared_games():
    rs = _games()
    # One player's earlier career end makes game 9 a probe for some but not others.
    early = (rs.meta.nfl_id == 100) & (rs.meta.game_id >= 9)
    rs = D.RouteSet(D.add_split(rs.meta.loc[~early].drop(columns="split")), rs.xy)
    inner = D.inner_development_set(rs)
    m = inner.meta
    fit, probe = m[m.split == "train"], m[m.split == "val"]
    outer_probe = rs.meta[rs.meta.split == "val"]
    assert len(fit) and len(probe)
    assert set(m.game_id).isdisjoint(outer_probe.game_id)
    assert set(fit.game_id).isdisjoint(probe.game_id)
    assert (fit.groupby("nfl_id").snap_ms.max() < probe.groupby("nfl_id").snap_ms.min()).all()
    assert set(m.offset).issubset(rs.meta[rs.meta.split == "train"].offset)
    assert np.shares_memory(inner.xy, rs.xy)


def test_bundle_proxy_uses_shuffled_groups_and_all_player_negatives():
    z = torch.tensor([[1., 0], [0., 1], [0., 1], [0.6, 0.8]], requires_grad=True)
    proxies = torch.randn(5, 2, requires_grad=True)
    labels = torch.tensor([1, 4, 1, 4])
    loss = bundle_proxy_loss(z, labels, proxies, 0.1)
    bundles = torch.nn.functional.normalize(z[:2] + z[2:], dim=1)
    expected = (proxy_loss(z, labels, proxies, 0.1) + proxy_loss(bundles, labels[:2], proxies, 0.1)) / 2
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert torch.isfinite(z.grad).all() and torch.isfinite(proxies.grad).all()


def test_metric_uses_training_games_only_and_downweights_nonrepeatable_signal():
    meta = pd.DataFrame({"nfl_id": np.repeat([4, 6], 4), "game_id": [1, 1, 2, 2] * 2,
                         "source": "game", "split": "train"})
    features = np.column_stack([np.repeat([-1, 1], 4), [1, 1, -1, -1] * 2])
    metric = GameMetric.fit(features, meta)
    assert metric.projection.shape == (2, 1)
    np.testing.assert_allclose(metric.transform(features)[0], metric.transform(features)[2])
    with pytest.raises(ValueError, match="training rows only"):
        GameMetric.fit(features, meta.assign(split="val"))
    with pytest.raises(ValueError, match="multiple training games"):
        GameMetric.fit(features, meta.assign(game_id=1))
    rs = _games()
    for n in (15, 30):
        a = movement_features(rs.example(0)[:n])
        b = movement_features(rs.example(0, mirror=True)[:n])
        assert np.isfinite(a).all()
        np.testing.assert_allclose(a, b)


def test_pilot_on_synthetic_games(monkeypatch):
    monkeypatch.setattr(pilot.C, "P_PLAYERS", 8)
    monkeypatch.setattr(pilot, "STEPS", 2)
    monkeypatch.setattr(pilot, "WARMUP", 1)
    monkeypatch.setattr(pilot, "SEEDS", (0,))
    rs = D.inner_development_set(_games())
    result = pilot.compare(rs, torch.device("cpu"))
    json.dumps(result, allow_nan=False)
    assert set(result["results"]) == {"baseline_0", "temporal_0", "kinematic8", "cross_game"}
    assert all(r["overall"]["n_players"] == 12 for r in result["results"].values())
    rs.meta["game_id"] = 1
    with pytest.raises(ValueError, match="Shared game"):
        pilot.compare(rs, torch.device("cpu"))


def test_paired_resampling_treats_repeats_and_seeds_as_dependent():
    control = [{0: np.zeros((5, 3)), 1: np.zeros((7, 3))}] * 2
    treatment = [{k: v + change for k, v in run.items()} for run, change in zip(control, (0.2, 0.4))]
    delta = pilot.paired_change(control, treatment)
    for metric in delta.values():
        assert metric["delta"] == pytest.approx(0.3)
        assert metric["conditional_ci95"] == pytest.approx([0.3, 0.3])


def test_development_checkpoints_preserve_split_and_block_full_fits(monkeypatch):
    from src.validation import development_routes

    rs = _games()
    rs.meta.loc[0, "split"] = "val"
    monkeypatch.setattr(D, "load_game_population_set", lambda: rs)
    for meta in ({"final": True}, {"tag": "final_seed0", "epoch": 32}, {}):
        with pytest.raises(ValueError, match="development checkpoint"):
            development_routes({"meta": meta})
    assert development_routes({"meta": {"selection": 0.6}}) is rs
    clean = development_routes({"meta": {"final": False, "strict_games": True}})
    train_games = clean.meta.loc[clean.meta.split == "train", "game_id"]
    assert set(train_games).isdisjoint(clean.meta.loc[clean.meta.split == "val", "game_id"])


def test_full_training_cli_and_diagnostics_on_synthetic_data(tmp_path, monkeypatch):
    from src import accuracy, config as C, train

    rs = _games()
    players = rs.meta.drop_duplicates("nfl_id").set_index("nfl_id").rename(columns={"nfl_position": "pos_group"})
    monkeypatch.setattr(D, "load_game_population_set", lambda: rs)
    monkeypatch.setattr(D, "load_players", lambda: players)
    for name in ("MODELS", "RUNS", "RESULTS", "RUN_LOG"):
        monkeypatch.setattr(C, name, tmp_path / name)
    monkeypatch.setattr(train, "get_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(accuracy, "get_device", lambda: torch.device("cpu"))
    kw = dict(layers=1, max_epochs=1, temporal=True, balanced=True, bundles=True, strict_games=True, tag="tiny")
    run = train.run(**kw)
    path = C.MODELS / f"{run['tag']}.pt"
    assert path.exists() and not run["final"]
    assert not list(C.RUNS.glob("tune_*.json"))
    with pytest.raises(FileExistsError):
        train.run(**kw)
    accuracy.main(["--checkpoint", str(path), "--diagnostics"])
    result = json.loads(next(C.RESULTS.glob("diagnostics_*.json")).read_text())
    assert result["strict_games"] and result["overall"]["n_players"] == 12
    assert accuracy.topk(np.ones((1, 4)), [2], 1) == pytest.approx(0.25)


def test_whitening_uses_only_inner_fits_and_one_fresh_encoder(monkeypatch):
    rs = D.inner_development_set(_games())
    deeper = D.inner_development_set(rs)
    earlier_train = rs.meta.loc[rs.meta.split == "train", "game_id"]
    assert set(deeper.meta.game_id) <= set(earlier_train)
    called = []

    def fake_fit(data, rows, stats, seed, candidate, device):
        assert data.meta.iloc[rows].split.eq("train").all()
        called.append((seed, candidate))
        z = np.random.default_rng(0).normal(size=(len(data), 10))
        return z / np.linalg.norm(z, axis=1, keepdims=True)

    monkeypatch.setattr(pilot, "fit_short", fake_fit)
    report = pilot.compare(deeper, torch.device("cpu"), whitening=True)
    assert called == [(2, False)]
    assert set(report["results"]) == {"baseline_2", "whitened_2"}
    json.dumps(report, allow_nan=False)


def test_custom_checkpoint_evaluation_is_game_only_and_preserves_gates(tmp_path, monkeypatch):
    from src import dev_eval

    monkeypatch.setattr(dev_eval.C, "RESULTS", tmp_path)
    monkeypatch.setattr(dev_eval, "g1", lambda: pytest.fail("Unexpected combine access"))
    monkeypatch.setattr(dev_eval, "g2", lambda path: ({"within_auc": 0.8, "teammate_auc": 0.7}, True))
    monkeypatch.setattr(dev_eval, "log_run", lambda *args: None)
    official = tmp_path / "dev_results.json"
    official.write_text("original")
    dev_eval.main(["--checkpoint", "experiment.pt"])
    assert official.read_text() == "original"
    result = json.loads(next(tmp_path.glob("game_eval_*.json")).read_text())
    assert result["checkpoint"] == "experiment.pt" and "g1" not in result
