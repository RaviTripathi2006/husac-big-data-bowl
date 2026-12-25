"""Synthetic checks for the training-only route embedding transform."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from src.model import embed_routes, fit_whitening, whiten


def _gallery():
    tall, short = np.sqrt(0.99), 0.1
    embeddings = np.array([[tall, short], [tall, -short],
                           [-tall, short], [-tall, -short]], dtype=np.float32)
    meta = pd.DataFrame({"source": "game", "split": "train", "nfl_id": [1, 1, 2, 3]})
    return embeddings, meta


@pytest.mark.parametrize("change", [dict(source="combine"), dict(split="val")])
def test_fit_rejects_foreign_rows(change):
    embeddings, meta = _gallery()
    for column, value in change.items():
        meta.loc[0, column] = value
    with pytest.raises(ValueError, match="aligned game training"):
        fit_whitening(embeddings, meta)


def test_fit_rejects_misalignment_and_degenerate_embeddings():
    embeddings, meta = _gallery()
    with pytest.raises(ValueError, match="aligned game training"):
        fit_whitening(embeddings[:-1], meta)
    with pytest.raises(ValueError, match="collapsed or nonfinite"):
        fit_whitening(np.repeat(embeddings[:1], len(embeddings), axis=0), meta)
    embeddings[0, 0] = np.nan
    with pytest.raises(ValueError, match="collapsed or nonfinite"):
        fit_whitening(embeddings, meta)


def test_equal_player_weighting_despite_replicated_routes():
    embeddings, meta = _gallery()
    fit = fit_whitening(embeddings, meta)
    replicated = np.r_[np.tile([0, 1], 150), [2, 3]]
    fit_replicated = fit_whitening(embeddings[replicated], meta.iloc[replicated])
    expected_mean = (embeddings[:2].mean(axis=0) + embeddings[2] + embeddings[3]) / 3
    np.testing.assert_allclose(fit["embedding_mean"], expected_mean, atol=1e-7)
    for key in fit:
        np.testing.assert_allclose(fit[key], fit_replicated[key], atol=1e-7)


def test_whitening_reduces_anisotropy_and_is_probe_independent():
    embeddings, meta = _gallery()
    fit = fit_whitening(embeddings, meta.assign(nfl_id=np.arange(len(meta))))
    transformed = whiten(embeddings, fit)
    before = np.linalg.cond(np.cov(embeddings.T))
    after = np.linalg.cond(np.cov(transformed.T))
    assert after < before / 10
    np.testing.assert_allclose(np.linalg.norm(transformed, axis=1), 1, atol=1e-7)
    np.testing.assert_allclose(whiten(embeddings[[1]], fit)[0], transformed[1], atol=1e-7)
    with pytest.raises(ValueError, match="Invalid whitened embedding"):
        whiten(fit["embedding_mean"][None, :], fit)


def test_embed_routes_applies_frozen_transform():
    class FirstFrameEncoder(torch.nn.Module):
        cfg = {"emb_dim": 2}

        def forward(self, x, mask):
            return x[:, 0]

    embeddings, meta = _gallery()
    features = embeddings[:, None, :]
    route_set = SimpleNamespace(
        deterministic=lambda mirrored: (features, np.ones(len(embeddings), dtype=int))
    )
    model = FirstFrameEncoder()
    stats = {"mean": [0, 0], "std": [1, 1]}
    fit = fit_whitening(embeddings, meta)
    rows = [3, 0, 1]
    raw = embed_routes(model, route_set, rows, stats, "cpu", bs=2)
    transformed = embed_routes(model, route_set, rows, {**stats, **fit}, "cpu", bs=2)
    np.testing.assert_allclose(raw, embeddings[rows], atol=1e-7)
    np.testing.assert_allclose(transformed, whiten(raw, fit), atol=1e-7)
