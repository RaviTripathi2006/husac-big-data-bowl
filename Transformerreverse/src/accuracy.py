"""Plain-language report: how often does the model name the right route runner?

  python -m src.accuracy --checkpoint work/models/recognizer.pt

Uses the checkpoint's per-player holdout. Strict fits also exclude those games for other players.
"""
import argparse
import json

import numpy as np

from . import config as C
from . import data as D
from .model import embed_routes, get_device, load_checkpoint
from .slices import diagnostics
from .utils import log_run, now
from .validation import development_routes


def topk(scores, true_idx, k):
    truth = scores[np.arange(len(scores)), true_idx, None]
    above = (scores > truth).sum(1)
    tied = (scores == truth).sum(1)
    return float(np.clip((k - above) / tied, 0, 1).mean())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(C.MODELS / "recognizer.pt"))
    ap.add_argument("--bundle", type=int, default=10)
    ap.add_argument("--diagnostics", action="store_true",
                    help="Use the fixed within-class bias and retrieval report instead of all-player accuracy")
    a = ap.parse_args(argv)
    if a.bundle < 1 or (a.diagnostics and a.bundle != C.VAL_PROBE_ROUTES):
        ap.error("Use a positive bundle size. Diagnostics use the fixed validation bundle size.")

    device = get_device()
    model, ck = load_checkpoint(a.checkpoint, device)
    rs = development_routes(ck)
    if a.diagnostics:
        embeddings = embed_routes(model, rs, np.arange(len(rs)), ck["stats"], device)
        report = diagnostics(rs.meta, embeddings)
        report.update(checkpoint=a.checkpoint, strict_games=ck["meta"].get("strict_games", False))
        C.RESULTS.mkdir(parents=True, exist_ok=True)
        path = C.RESULTS / f"diagnostics_{now().replace(':', '')}.json"
        with path.open("x") as out:
            json.dump(report, out, indent=2, allow_nan=False)
        log_run("diagnostics", f"{path.name} {a.checkpoint} {report['overall']}")
        print(path, report["overall"])
        return
    pid = rs.meta["nfl_id"].to_numpy()
    split = rs.meta["split"].to_numpy()
    tr, va = np.flatnonzero(split == "train"), np.flatnonzero(split == "val")

    protos = D.player_means(embed_routes(model, rs, tr, ck["stats"], device), pid[tr])  # each player's "profile"
    ids = np.array(sorted(protos))
    # Purging whole games can leave some players without any training routes.
    va = va[np.isin(pid[va], ids)]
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
    if not bundles:
        raise ValueError("No player has enough held-out routes for this bundle size")
    SB = np.stack(bundles) @ G.T

    print(f"\nHeld-out games. The model picks among all {n} players.\n")
    print(f"{'':<28}{'right player is #1':>20}{'right player in top 5':>24}")
    print(f"{'guessing':<28}{1 / n:>20.1%}{min(5 / n, 1):>24.1%}")
    print(f"{'from 1 route':<28}{topk(S1, t1, 1):>20.1%}{topk(S1, t1, 5):>24.1%}")
    print(f"{f'from {a.bundle} routes':<28}{topk(SB, tb, 1):>20.1%}{topk(SB, tb, 5):>24.1%}")
    print(f"\n({len(va):,} held-out routes; {len(bundles):,} bundles of {a.bundle} from {len(set(tb))} players)")


if __name__ == "__main__":
    main()
