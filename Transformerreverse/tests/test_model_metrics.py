"""Synthetic-data tests for the model, loss, sampler and statistics. No real data is read."""
import numpy as np
import pandas as pd
import torch

from src import config as C
from src import data as D
from src import metrics as M
from src.model import RouteEncoder, supcon_loss

from .test_features import synth_route


def test_encoder_shapes_norm_and_padding_invariance():
    torch.manual_seed(0)
    m = RouteEncoder(n_layers=2).eval()
    x = torch.randn(3, C.WINDOW, C.N_FEAT)
    mask = torch.ones(3, C.WINDOW, dtype=torch.bool)
    mask[1, 20:] = False
    z = m(x, mask)
    assert z.shape == (3, C.EMB_DIM)
    assert torch.allclose(z.norm(dim=1), torch.ones(3), atol=1e-5)
    x2 = x.clone()
    x2[1, 20:] = 99.0  # garbage in padded frames must not change the output
    assert torch.allclose(m(x2, mask)[1], z[1], atol=1e-5)
    assert sum(p.numel() for p in RouteEncoder().parameters()) < 1_200_000


def test_supcon_prefers_clustered_embeddings():
    labels = torch.tensor([0, 0, 1, 1, 2, 2])
    centers = torch.nn.functional.normalize(torch.randn(3, 16), dim=1)
    good = torch.nn.functional.normalize(centers[labels] + 0.01 * torch.randn(6, 16), dim=1)
    bad = torch.nn.functional.normalize(torch.randn(6, 16), dim=1)
    assert supcon_loss(good, labels, 0.1) < supcon_loss(bad, labels, 0.1)


def test_proxy_loss_has_no_collapse_fixed_point():
    from src.model import proxy_loss
    torch.manual_seed(0)
    proxies = torch.randn(4, 16)
    target = torch.tensor([0, 1, 2, 3, 0, 1])
    collapsed = torch.nn.functional.normalize(torch.ones(6, 16), dim=1).requires_grad_()
    loss = proxy_loss(collapsed, target, proxies, 0.1)
    loss.backward()
    assert collapsed.grad.abs().sum() > 1e-3  # a constant embedding still gets a gradient (SupCon's would be ~0)
    good = torch.nn.functional.normalize(proxies[target] + 0.01 * torch.randn(6, 16), dim=1)
    assert proxy_loss(good, target, proxies, 0.1) < loss


def test_rank_matrix_and_auc():
    S = np.array([[0.9, 0.1, 0.2], [0.3, 0.8, 0.1], [0.5, 0.6, 0.4]])
    R = M.rank_matrix(S)
    assert np.allclose(np.diag(R), [0.0, 0.0, 1.0])
    auc, _ = M.pooled_auc([S])
    assert np.isclose(auc, 1 - 1 / 3)


def test_permutation_test_null_and_signal():
    rng = np.random.default_rng(0)
    null_blocks = [rng.normal(size=(n, n)) for n in (37, 30, 29)]
    _, p_null, _ = M.permutation_test(null_blocks, n_perm=2000)
    sig_blocks = [b + 3 * np.eye(len(b)) for b in null_blocks]
    auc, p_sig, _ = M.permutation_test(sig_blocks, n_perm=2000)
    assert p_null > 0.01 and p_sig < 0.001 and auc > 0.95
    ci = M.bootstrap(sig_blocks, n_boot=500)
    assert ci["ci95"][0] <= auc <= ci["ci95"][1]


def test_decision_rule():
    assert M.decision(0.62, 0.001).startswith("SIGNAL")
    assert M.decision(0.51, 0.40).startswith("NO DETECTABLE SIGNAL")
    assert M.decision(0.55, 0.06).startswith("NO DETECTABLE SIGNAL")


def _synthetic_routeset(n_players=12, per_type=4, seed=0):
    rng = np.random.default_rng(seed)
    rows, xys, off = [], [], 0
    for p in range(n_players):
        for rt in ("GO", "SLANT", "OUT"):
            for k in range(per_type):
                xy, _ = synth_route(theta=rng.uniform(-3, 3), seed=int(rng.integers(1e9)))
                rows.append({"nfl_id": 100 + p, "route_ran": rt, "team_abbr": f"T{p // 3}", "season": 2024,
                             "offset": off, "n": len(xy), "onset": 11, "split": "train"})
                xys.append(xy.astype(np.float32))
                off += len(xy)
    return D.RouteSet(pd.DataFrame(rows), np.concatenate(xys))


def test_pk_sampler_structure():
    rs = _synthetic_routeset()
    s = D.PKSampler(rs.meta, np.arange(len(rs)), np.random.default_rng(0), P=8, K=2)
    idx, lab = s.sample()
    assert len(idx) == 8 * 4 and len(set(lab)) == 8
    meta = rs.meta.iloc[idx]
    per = meta.groupby("nfl_id").route_ran.value_counts()
    assert (per == 2).all() and meta.route_ran.nunique() == 2  # 2 types, 2 routes each, per player
    teams = meta.drop_duplicates("nfl_id").team_abbr.value_counts()
    assert (teams >= 2).sum() >= 1  # at least one teammate group present


def test_one_training_step_end_to_end():
    rs = _synthetic_routeset()
    rng = np.random.default_rng(0)
    stats = D.compute_stats(rs, np.arange(len(rs)))
    s = D.PKSampler(rs.meta, np.arange(len(rs)), rng, P=8, K=2)
    model = RouteEncoder(n_layers=2)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    idx, lab = s.sample()
    X, L = D.stack_examples([rs.example(i, rng=rng, augment=True) for i in idx])
    Xs, Mk = D.standardize(X, L, stats)
    loss = supcon_loss(model(torch.from_numpy(Xs), torch.from_numpy(Mk)), torch.as_tensor(lab), 0.1)
    loss.backward()
    opt.step()
    assert torch.isfinite(loss)
    from src.model import embed_routes
    E = embed_routes(model, rs, np.arange(10), stats, torch.device("cpu"))
    assert E.shape == (10, C.EMB_DIM) and np.allclose(np.linalg.norm(E, axis=1), 1, atol=1e-5)


def test_ecapa_shapes_padding_invariance_and_checkpoint(tmp_path):
    from src.model import ECAPARouteNet, load_checkpoint, save_checkpoint
    torch.manual_seed(0)
    m = ECAPARouteNet().eval()
    assert sum(p.numel() for p in m.parameters()) < 1_000_000
    x = torch.randn(3, C.WINDOW, C.N_FEAT_JERK)
    mask = torch.ones(3, C.WINDOW, dtype=torch.bool)
    mask[1, 18:] = False
    z = m(x, mask)
    assert z.shape == (3, C.EMB_DIM)
    assert torch.allclose(z.norm(dim=1), torch.ones(3), atol=1e-5)
    x2 = x.clone()
    x2[1, 18:] = 99.0
    assert torch.allclose(m(x2, mask)[1], z[1], atol=1e-5)
    ckpt = tmp_path / "ecapa.pt"
    save_checkpoint(ckpt, m, {"mean": np.zeros(C.N_FEAT_JERK), "std": np.ones(C.N_FEAT_JERK)}, {"tag": "ecapa"})
    m2, _ = load_checkpoint(ckpt, torch.device("cpu"))
    assert isinstance(m2, ECAPARouteNet)
    assert torch.allclose(m2(x, mask), z, atol=1e-6)


def test_pos_stratified_pk_sampler():
    rs = _synthetic_routeset(n_players=16, per_type=4)
    rs.meta["nfl_position"] = np.where(rs.meta["nfl_id"] < 108, "WR", "TE")
    rs.meta["game_id"] = np.arange(len(rs.meta))
    s = D.PosStratifiedPKSampler(rs.meta, np.arange(len(rs)), np.random.default_rng(0), P=8, K=2, balanced=True)
    for _ in range(5):
        idx, _ = s.sample()
        assert rs.meta.iloc[idx]["nfl_position"].nunique() == 1


def test_sinkhorn_permutation_equivariant_and_topk():
    rng = np.random.default_rng(0)
    S = rng.normal(size=(10, 10))
    p = rng.permutation(10)
    q = rng.permutation(10)
    np.testing.assert_allclose(M.sinkhorn(S[np.ix_(p, q)]), M.sinkhorn(S)[np.ix_(p, q)], atol=1e-6)
    pe = np.array([[1.0, 0.0], [0.0, 1.0]])
    ge = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
    assert np.isclose(M.top_k_similarity(pe, ge, k=1), 1.0)
