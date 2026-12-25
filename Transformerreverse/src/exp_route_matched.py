"""Experiment (idea 1): route-type-matched profiles vs one blended profile per player.

  python -m src.exp_route_matched --checkpoint work/models/recognizer.pt [--te]

Game part: held-out games only. --te also scores the TE combine practice set (never WR).
"""
import argparse
from collections import defaultdict

import numpy as np

from . import config as C
from . import data as D
from . import metrics as M
from . import prep_combine
from .model import embed_routes, get_device, load_checkpoint
from .utils import log_run
from .validation import development_routes

MIN_TYPE_ROUTES = 5
# TE combine drill -> closest game route_ran label (fixed before looking at TE results)
TE_DRILL_TO_ROUTE = {"CORNER_ROUTE": "CORNER", "END_ZONE_FADE_RIGHT": "GO", "FLAT_ROUTE_LEFT": "FLAT",
                     "HOOK_ROUTE_RIGHT": "HITCH", "IN_ROUTE_LEFT": "IN", "WHEEL_ROUTE_LEFT": "WHEEL"}


def unit(v):
    return v / np.linalg.norm(v)


def profiles(E, pid, rt):
    """overall[p] and typed[p][route_type] (only when the player has >= MIN_TYPE_ROUTES of that type)."""
    overall, typed = D.player_means(E, pid), defaultdict(dict)
    for p in np.unique(pid):
        for r in np.unique(rt[pid == p]):
            m = (pid == p) & (rt == r)
            if m.sum() >= MIN_TYPE_ROUTES:
                typed[int(p)][r] = unit(E[m].mean(0))
    return overall, typed


def score_blocks(probes, overall, typed, groups):
    """probes[p] = (route embeddings (k, d), route types (k,)). Returns blended and matched score blocks."""
    blended, matched = [], []
    for ps in groups:
        if len(ps) < 2:
            continue
        Sb, Sm = np.zeros((len(ps), len(ps))), np.zeros((len(ps), len(ps)))
        for i, p in enumerate(ps):
            Ep, rp = probes[p]
            for j, q in enumerate(ps):
                Sb[i, j] = unit(Ep.mean(0)) @ overall[q]                       # current method
                Sm[i, j] = np.mean([e @ typed[q].get(r, overall[q]) for e, r in zip(Ep, rp)])  # like-with-like
        blended.append(M.column_center(Sb))
        matched.append(M.column_center(Sm))
    return blended, matched


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(C.MODELS / "recognizer.pt"))
    ap.add_argument("--te", action="store_true")
    a = ap.parse_args(argv)
    device = get_device()
    model, ck = load_checkpoint(a.checkpoint, device)
    players = D.load_players()
    rs = development_routes(ck)
    pid, rt, split = (rs.meta[c].to_numpy() for c in ("nfl_id", "route_ran", "split"))
    tr, va = np.flatnonzero(split == "train"), np.flatnonzero(split == "val")
    E_tr = embed_routes(model, rs, tr, ck["stats"], device)
    E_va = embed_routes(model, rs, va, ck["stats"], device)

    # ---- games: same probe selection as validation.py (10 held-out routes, same seed)
    overall, typed = profiles(E_tr, pid[tr], rt[tr])
    rng = np.random.default_rng(C.VAL_PROBE_SEED)
    probes = {}
    for p in np.unique(pid[va]):
        rows = np.flatnonzero(pid[va] == p)
        if len(rows) >= C.VAL_MIN_PROBE_ROUTES and int(p) in overall:
            pick = rng.choice(rows, min(C.VAL_PROBE_ROUTES, len(rows)), replace=False)
            probes[int(p)] = (E_va[pick], rt[va][pick])
    groups = defaultdict(list)
    for p in sorted(probes):
        groups[(int(players.loc[p, "draft_year"]), players.loc[p, "pos_group"])].append(p)
    b, m = score_blocks(probes, overall, typed, groups.values())
    gb, gm = M.pooled_auc(b)[0], M.pooled_auc(m)[0]
    cover = np.mean([r in typed[p] for p, (_, rr) in probes.items() for r in rr])
    print("GAMES (held-out), ranks right player vs random classmate:")
    print(f"  one blended profile (current)   {gb:.3f}")
    print(f"  route-type-matched profiles     {gm:.3f}   ({cover:.0%} of probe routes had a same-type profile)")
    log_run("exp_route_matched", f"games within AUC blended={gb:.3f} matched={gm:.3f} (coverage {cover:.0%})")

    if a.te:
        comb, _ = prep_combine.prepare("TE")
        if ck["meta"].get("strict_games"):
            # The separate rehearsal always uses the full gallery of eligible game routes.
            rs = D.load_game_population_set()
            pid, rt = (rs.meta[c].to_numpy() for c in ("nfl_id", "route_ran"))
        g_all = np.arange(len(rs))
        E_all = embed_routes(model, rs, g_all, ck["stats"], device)
        ov_all, ty_all = profiles(E_all, pid, rt)
        Ec = embed_routes(model, comb, np.arange(len(comb)), ck["stats"], device)
        cp, cd = comb.meta["nfl_id"].to_numpy(), comb.meta["drill_name"].to_numpy()
        crt = np.array([TE_DRILL_TO_ROUTE.get(d, "") for d in cd])
        probes = {int(p): (Ec[cp == p], crt[cp == p]) for p in np.unique(cp) if int(p) in ov_all}
        groups = defaultdict(list)
        for p in sorted(probes):
            groups[int(players.loc[p, "draft_year"])].append(p)
        b, m = score_blocks(probes, ov_all, ty_all, groups.values())
        (tb, pb, _), (tm, pm, _) = M.permutation_test(b), M.permutation_test(m)
        cover = np.mean([r in ty_all[p] for p, (_, rr) in probes.items() for r in rr])
        print(f"\nTE COMBINE PRACTICE ({sum(len(g) for g in groups.values())} TEs):")
        print(f"  one blended profile (current)   {tb:.3f}  (p = {pb:.3f})")
        print(f"  route-type-matched profiles     {tm:.3f}  (p = {pm:.3f})   ({cover:.0%} of reps had a same-type profile)")
        log_run("exp_route_matched", f"TE combine AUC blended={tb:.3f} (p={pb:.3f}) matched={tm:.3f} (p={pm:.3f})")


if __name__ == "__main__":
    main()
