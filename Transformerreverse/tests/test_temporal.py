"""Synthetic coverage for the optional temporal route encoder."""
import numpy as np
import pytest
import torch

from src.model import RouteEncoder, load_checkpoint, save_checkpoint


def make_encoder(temporal=True):
    return RouteEncoder(n_feat=3, d_model=8, n_layers=1, n_heads=2,
                        d_ff=16, dropout=0, emb_dim=4, max_len=8, temporal=temporal)


def test_temporal_padding_invariance():
    encoder = make_encoder().eval()
    frames = torch.randn(2, 5, 3)
    mask = torch.tensor([[True, True, False, True, True],
                         [True, False, False, False, False]])
    padded_mask = torch.cat([mask, torch.zeros(2, 3, dtype=torch.bool)], dim=1)
    padded_frames = torch.cat([frames, torch.zeros(2, 3, 3)], dim=1)
    padded_frames = padded_frames.masked_fill(~padded_mask.unsqueeze(-1), float("nan"))
    with torch.no_grad():
        expected = encoder(frames, mask)
        actual = encoder(padded_frames, padded_mask)
        short = encoder(frames[1:, :1], mask[1:, :1])
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(short, expected[1:])
    torch.testing.assert_close(actual.norm(dim=-1), torch.ones(2))


def test_temporal_training_gradients():
    encoder = make_encoder().train()
    frames = torch.randn(3, 5, 3, requires_grad=True)
    mask = torch.arange(5).unsqueeze(0) < torch.tensor([[5], [1], [0]])
    encoder(frames, mask)[:, 0].sum().backward()
    for parameter in encoder.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
    assert encoder.temporal_stem.weight.grad.abs().sum() > 0
    assert torch.isfinite(frames.grad).all()
    assert torch.count_nonzero(frames.grad[~mask]) == 0


@pytest.mark.parametrize("temporal", [False, True])
def test_temporal_checkpoint_roundtrip(tmp_path, temporal):
    encoder = make_encoder(temporal).eval()
    if not temporal:
        # Old checkpoint configs did not include the temporal flag.
        encoder.cfg.pop("temporal")
    path = tmp_path / "route.pt"
    save_checkpoint(path, encoder, {"mean": np.zeros(3)}, {"seed": 7})
    restored, checkpoint = load_checkpoint(path, torch.device("cpu"))
    assert restored.cfg["temporal"] is temporal
    assert checkpoint["meta"] == {"seed": 7}
    np.testing.assert_array_equal(checkpoint["stats"]["mean"], np.zeros(3))
    frames = torch.randn(1, 5, 3)
    mask = torch.arange(5).unsqueeze(0) < 3
    with torch.no_grad():
        torch.testing.assert_close(restored(frames, mask), encoder(frames, mask))
