"""Plain-language report: how often does the model name the right route runner?

  python -m src.accuracy --checkpoint work/models/recognizer.pt

Uses held-out games only (the chronologically last 20% of each player's games, never trained on).
"""
import argparse

import numpy as np

from . import config as C
from . import data as D
from .model import embed_routes, get_device, load_checkpoint


def topk(scores, true_idx, k):
    return float(np.mean([t in np.argsort(-s)[:k] for s, t in zip(scores, true_idx)]))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(C.MODELS / "recognizer.pt"))
    ap.add_argument("--bundle", type=int, default=10)
    a = ap.parse_args(argv)

    device = get_device()
    model, ck = load_checkpoint(a.checkpoint, device)
    rs = D.load_game_population_set()
    pid = rs.meta["nfl_id"].to_numpy()
    split = rs.meta["split"].to_numpy()
    tr, va = np.flatnonzero(split == "train"), np.flatnonzero(split == "val")

    protos = D.player_means(embed_routes(model, rs, tr, ck["stats"], device), pid[tr])  # each player's "profile"
    ids = np.array(sorted(protos))
    G = np.stack([protos[p] for p in ids])
    E = embed_routes(model, rs, va, ck["stats"], device)
    n = len(ids)

    # one route at a time
    S1 = E @ G.T
    t1 = np.searchsorted(ids, pid[va])
    # bundles of N routes from the same player (like a player's set of combine reps)
    rng = np.random.default_rng(0)
    bundles, tb = [], []
    for k, p in enumerate(ids):
        rows = np.flatnonzero(pid[va] == p)
        if len(rows) >= a.bundle:
            for _ in range(20):
                v = E[rng.choice(rows, a.bundle, replace=False)].mean(0)
                bundles.append(v / np.linalg.norm(v))
                tb.append(k)
    SB = np.stack(bundles) @ G.T

    print(f"\nHeld-out games. The model picks among all {n} players.\n")
    print(f"{'':<28}{'right player is #1':>20}{'right player in top 5':>24}")
    print(f"{'guessing':<28}{1 / n:>20.1%}{5 / n:>24.1%}")
    print(f"{'from 1 route':<28}{topk(S1, t1, 1):>20.1%}{topk(S1, t1, 5):>24.1%}")
    print(f"{f'from {a.bundle} routes':<28}{topk(SB, tb, 1):>20.1%}{topk(SB, tb, 5):>24.1%}")
    print(f"\n({len(va):,} held-out routes; {len(bundles):,} bundles of {a.bundle} from {len(set(tb))} players)")


if __name__ == "__main__":
    main()
