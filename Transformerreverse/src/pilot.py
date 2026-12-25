"""Bounded game-only comparison. No checkpoint input, selection, or weight writes.

    python -m src.pilot
    python -m src.pilot --whitening

The fixed protocols and limits are recorded in idea.md, D7 and D8.
"""
import argparse
from collections import Counter
import json

import numpy as np
import torch

from . import config as C
from . import data as D
from .kinematic import GameMetric, movement_features
from .model import RouteEncoder, embed_routes, fit_whitening, get_device, whiten
from .slices import diagnostics
from .train import init_optimizer, train_step
from .utils import git_sha, log_run, now, sha256_file

STEPS, WARMUP, SEEDS = 128, 12, (0, 1)
SMALL = dict(n_layers=2, d_model=64, d_ff=128)
REPEATS = 10


def sampling_audit(meta, balanced, seed=0):
    """Replay one sampler epoch without augmentation or fitting anything."""
    rows = np.flatnonzero(meta.split == "train")
    sampler = D.PKSampler(meta, rows, np.random.default_rng(seed), balanced=balanced)
    counts = meta.iloc[rows].groupby("nfl_id").size()
    exposure, seen = Counter(), set()
    for idx, labels in sampler:
        exposure.update(set(labels))
        seen.update(idx)
    uses = np.array([exposure[p] for p in counts.index])
    return {"seed": seed, "batches": len(sampler), "unique_routes": len(seen),
            "unseen_players": int((uses == 0).sum()),
            "mean_batches": {label: float(uses[mask].mean()) if mask.any() else None
                             for label, mask in (("<100", counts < 100), ("100-299", counts.between(100, 299)),
                                                 (">=300", counts >= 300))}}


def fit_short(rs, rows, stats, seed, candidate, device):
    """Fit once to a fixed budget. Probe data plays no role in optimization."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    ids = np.sort(rs.meta.nfl_id.iloc[rows].unique())
    sampler = D.PKSampler(rs.meta, rows, rng, P=C.P_PLAYERS, balanced=candidate)
    if min(map(len, sampler.pair_players.values())) < C.P_PLAYERS:
        raise ValueError("Pilot requires enough players for full batches across all route pairs")
    model = RouteEncoder(**SMALL, temporal=candidate).to(device)
    optimizer = init_optimizer(model, len(ids), C.LR, STEPS, WARMUP)
    model.train()
    for _ in range(STEPS):
        idx, lab = sampler.sample()
        loss = train_step(model, optimizer, rs, stats, ids, idx, lab, rng, bundles=candidate)
        if not np.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss")
    return embed_routes(model, rs, np.arange(len(rs)), stats, device)


def linear_embeddings(rs, rows):
    X, lengths = rs.deterministic()
    features = np.stack([movement_features(x[:n]) for x, n in zip(X, lengths)])
    train = features[rows]
    baseline = (features[:, :8] - train[:, :8].mean(0)) / train[:, :8].std(0).clip(min=1e-6)
    metric = GameMetric.fit(train, rs.meta.iloc[rows])
    for name, z in (("kinematic8", baseline), ("cross_game", metric.transform(features))):
        yield name, z / np.linalg.norm(z, axis=1, keepdims=True)


def paired_change(baseline, candidate, draws=2000):
    """Conditional, descriptive player bootstrap. Draws and seeds stay paired.

    Input is one mapping of block -> player scores per seed, in the same order
    for all runs. Hold galleries, fitted models and centering offsets fixed.
    """
    rng = np.random.default_rng(C.VAL_PROBE_SEED + 1)
    changes, replicates = [], []
    for key in baseline[0]:
        delta = np.mean([b[key] - a[key] for a, b in zip(baseline, candidate, strict=True)], axis=0)
        changes.append(delta)
        idx = rng.integers(len(delta), size=(draws, len(delta)))
        replicates.append(delta[idx].sum(axis=1))
    all_changes = np.vstack(changes)
    boot = np.sum(replicates, axis=0) / len(all_changes)
    return {key: {"delta": float(all_changes[:, i].mean()),
                  "conditional_ci95": np.quantile(boot[:, i], [0.025, 0.975]).tolist()}
            for i, key in enumerate(("auc", "top1", "top5"))}


def compare(rs, device, *, whitening=False):
    rows = np.flatnonzero(rs.meta.split == "train")
    probes = np.flatnonzero(rs.meta.split == "val")
    if not len(rows) or not len(probes) or not rs.meta.source.eq("game").all():
        raise ValueError("Expected nonempty game training and probe sets")
    if set(rs.meta.game_id.iloc[rows]) & set(rs.meta.game_id.iloc[probes]):
        raise ValueError("Shared game across gallery and probes")
    stats = D.compute_stats(rs, rows)
    results, scores = {}, {}

    def evaluate(name, embeddings):
        report, blocks = diagnostics(rs.meta, embeddings, repeats=REPEATS, return_scores=True)
        if not blocks:
            raise ValueError("No eligible within-class probe groups")
        results[name], scores[name] = report, blocks
        print(name, report["overall"], flush=True)

    if whitening:
        z = fit_short(rs, rows, stats, 2, False, device)
        transform = fit_whitening(z[rows], rs.meta.iloc[rows])
        evaluate("baseline_2", z)
        evaluate("whitened_2", whiten(z, transform))
        changes = {"whitened_minus_baseline": paired_change([scores["baseline_2"]], [scores["whitened_2"]])}
    else:
        for name, z in linear_embeddings(rs, rows):
            evaluate(name, z)
        for seed in SEEDS:
            for candidate, arm in ((False, "baseline"), (True, "temporal")):
                evaluate(f"{arm}_{seed}", fit_short(rs, rows, stats, seed, candidate, device))
        changes = {
            "temporal_minus_baseline": paired_change(
                [scores[f"baseline_{s}"] for s in SEEDS], [scores[f"temporal_{s}"] for s in SEEDS]),
            "cross_game_minus_kinematic8": paired_change([scores["kinematic8"]], [scores["cross_game"]]),
        }

    return {"partition": {"fit_routes": len(rows), "probe_routes": len(probes),
                          "fit_games": rs.meta.game_id.iloc[rows].nunique(),
                          "probe_games": rs.meta.game_id.iloc[probes].nunique()},
            "results": results, "changes": changes}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--whitening", action="store_true", help="D8 sensitivity check inside D7 training games")
    args = ap.parse_args(argv)
    device = get_device()
    outer = D.load_game_population_set()
    rs = D.inner_development_set(outer)
    if args.whitening:
        rs = D.inner_development_set(rs)
        protocol, seeds = "D8", (2,)
    else:
        protocol, seeds = "D7", SEEDS
    print(f"{protocol} nested game-only pilot on {device}, {STEPS} steps per model per seed", flush=True)
    scripts = ("pilot", "config", "data", "features", "kinematic", "model", "slices", "train")
    hashes = {name: sha256_file(C.ROOT / "src" / f"{name}.py") for name in scripts}
    report = {"when": now(), "git": git_sha(), "code_sha256": hashes, "device": str(device),
              "steps": STEPS, "routes_per_fit": STEPS * C.P_PLAYERS * 2 * C.K_PER_TYPE, "protocol": protocol,
              "warmup": WARMUP, "seeds": seeds, "model": SMALL, **compare(rs, device, whitening=args.whitening)}
    if not args.whitening:
        report["outer_train_sampler"] = {name: sampling_audit(outer.meta, balanced)
                                         for name, balanced in (("baseline", False), ("balanced", True))}
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    path = C.RESULTS / f"pilot_{protocol}_{now().replace(':', '')}.json"
    with path.open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False)
    aucs = " ".join(f"{name}={r['overall']['auc']:.4f}" for name, r in report["results"].items())
    log_run("pilot", f"{path.name} nested game training only, {STEPS} updates per fit, AUC {aucs}")
    print(path, report["changes"])


if __name__ == "__main__":
    main()
