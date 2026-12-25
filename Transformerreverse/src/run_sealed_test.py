"""The test (§7) and pre-declared secondaries (§8).

  python -m src.run_sealed_test --set TE                       # dress rehearsal - repeatable, logged
  python -m src.run_sealed_test --set WR --confirm-one-shot    # THE test - runs once, after the freeze

TE and WR go through this identical code path; only the drill filter differs.
"""
import argparse
import json
from collections import defaultdict

import numpy as np

from . import config as C
from . import data as D
from . import features as F
from . import metrics as M
from . import prep_combine
from .model import embed_routes, get_device, load_checkpoint
from .utils import jsonable, log_run, now, write_json


def _square_blocks(probes, protos, by_class):
    return {c: np.stack([probes[p] for p in ps]) @ np.stack([protos[p] for p in ps]).T for c, ps in by_class.items()}


def _top_k_blocks(Ec, c_pid, Eg, g_pid, by_class, k=C.GALLERY_TOP_K):
    out = {}
    for c, ps in by_class.items():
        n = len(ps)
        S = np.zeros((n, n), dtype=np.float64)
        p_embs = [Ec[c_pid == p] for p in ps]
        g_embs = [Eg[g_pid == p] for p in ps]
        for i, pe in enumerate(p_embs):
            for j, ge in enumerate(g_embs):
                S[i, j] = M.top_k_similarity(pe, ge, k=k)
        out[c] = S
    return out


def _test(blocks):
    blocks = list(blocks)
    auc, p, _ = M.permutation_test(blocks)
    return {"auc": auc, "p": p, **M.bootstrap(blocks)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=["TE", "WR"])
    ap.add_argument("--confirm-one-shot", action="store_true")
    ap.add_argument("--checkpoints", nargs="+", help="TE practice only: model files to use instead of the final ensemble")
    a = ap.parse_args(argv)
    set_name, freeze = a.set, None
    if a.checkpoints and set_name == "WR":
        raise SystemExit("The WR test always uses the frozen final models; --checkpoints is for TE practice only.")
    if a.checkpoints:
        family_ckpts = {"custom": [C.ROOT / p if not str(p).startswith("/") else p for p in a.checkpoints]}
    else:
        family_ckpts = {pref: [C.MODELS / f"{pref}{s}.pt" for s in C.FINAL_SEEDS] for pref in C.ENSEMBLE_PREFIXES}
    ckpt_paths = [p for ps in family_ckpts.values() for p in ps]
    out_path = C.RESULTS / f"results_{set_name}.json"

    if set_name == "WR":
        if not a.confirm_one_shot:
            raise SystemExit("This is the one-shot WR test. Re-run with --confirm-one-shot.")
        if out_path.exists():
            raise SystemExit(f"{out_path} exists: the WR test has already been run. It is not re-run.")
        # No freeze required (user decision 2026-11-14). Record exactly what code + models produced the result.
        from .freeze import FROZEN_FILES
        from .utils import git_dirty, git_sha, sha256_file
        freeze = {"frozen_on": now(), "git_sha": git_sha() + (" (uncommitted changes)" if git_dirty() else ""),
                  "hashes": {f: sha256_file(C.ROOT / f) for f in FROZEN_FILES} |
                            {str(p): sha256_file(p) for p in ckpt_paths}}

    dev_p = C.RESULTS / "dev_results.json"
    dev = json.loads(dev_p.read_text()) if dev_p.exists() else {}
    gates_passed = bool(dev.get("g1_pass")) and bool(dev.get("g2_pass"))

    # ---- data: probes from combine, gallery from game (provenance asserted)
    comb, drops = prep_combine.prepare(set_name, _allow_wr=(set_name == "WR"))
    game = D.load_game_population_set()
    assert (comb.meta["source"] == "combine").all() and (game.meta["source"] == "game").all()
    players = D.load_players()
    pids = sorted(set(comb.meta.nfl_id.astype(int)) & set(game.meta.nfl_id.astype(int)))
    by_class = defaultdict(list)
    for p in pids:
        by_class[int(players.loc[p, "draft_year"])].append(p)
    by_class = {c: ps for c, ps in sorted(by_class.items()) if len(ps) >= 2}
    pids = [p for ps in by_class.values() for p in ps]
    g_rows = np.flatnonzero(game.meta.nfl_id.isin(pids).to_numpy())
    c_rows = np.flatnonzero(comb.meta.nfl_id.isin(pids).to_numpy())
    g_pid = game.meta.nfl_id.to_numpy()[g_rows]
    c_pid = comb.meta.nfl_id.to_numpy()[c_rows]
    c_drill = comb.meta.drill_name.to_numpy()[c_rows]
    rookie = game.meta.season.to_numpy()[g_rows] == players.loc[g_pid, "draft_year"].to_numpy()
    n_rookie = {int(p): int(n) for p, n in zip(*np.unique(g_pid[rookie], return_counts=True))}
    by_class_s5 = {c: [p for p in ps if n_rookie.get(p, 0) >= C.S5_MIN_ROOKIE_ROUTES] for c, ps in by_class.items()}
    by_class_s5 = {c: ps for c, ps in by_class_s5.items() if len(ps) >= 2}
    print(f"[{set_name}] players per class: { {c: len(ps) for c, ps in by_class.items()} }  "
          f"combine reps={len(c_rows)}  gallery routes={len(g_rows)}")

    # ---- embeddings, 2-family ensemble with top-k set matching + Sinkhorn (D11)
    device = get_device()
    fam_S, fam_S5, seed_S, seed_drill = {}, {}, [], []
    for fam, paths in family_ckpts.items():
        f_S, f_S5 = [], []
        for path in paths:
            model, ck = load_checkpoint(path, device)
            Eg = embed_routes(model, game, g_rows, ck["stats"], device)
            Ec = embed_routes(model, comb, c_rows, ck["stats"], device)
            blk = _top_k_blocks(Ec, c_pid, Eg, g_pid, by_class)
            f_S.append(blk)
            seed_S.append(blk)
            f_S5.append(_top_k_blocks(Ec, c_pid, Eg[rookie], g_pid[rookie], by_class_s5))
            drill = {}
            for d in np.unique(c_drill):
                dm = c_drill == d
                drill[d] = {}
                for c, ps in by_class.items():
                    present = [p for p in ps if np.any(c_pid[dm] == p)]
                    if not present:
                        continue
                    Sd = np.zeros((len(present), len(ps)), dtype=np.float64)
                    for i, p in enumerate(present):
                        pe = Ec[dm & (c_pid == p)]
                        for j, q in enumerate(ps):
                            Sd[i, j] = M.top_k_similarity(pe, Eg[g_pid == q])
                    drill[d][c] = (Sd, [ps.index(p) for p in present])
            seed_drill.append(drill)
        fam_S[fam] = {c: np.mean([sd[c] for sd in f_S], axis=0) for c in by_class}
        fam_S5[fam] = {c: np.mean([sd[c] for sd in f_S5], axis=0) for c in by_class_s5}

    S = {c: np.mean([M.z_score_matrix(fam_S[f][c]) for f in fam_S], axis=0) for c in by_class}
    blocks = {c: M.sinkhorn(S[c]) for c in by_class}

    # ---- §7 primary
    prim = _test(blocks.values())
    prim["decision"] = M.decision(prim["auc"], prim["p"], prim["upper95_one_sided"], gates_passed)

    # ---- §8 secondaries
    s1 = {c: _test([b]) for c, b in blocks.items()}
    s2 = M.retrieval_stats(list(blocks.values()))
    s3 = {}
    for d in seed_drill[0]:
        ranks = []
        for c in seed_drill[0][d]:
            Sd = M.column_center(np.mean([M.z_score_matrix(sd[d][c][0]) for sd in seed_drill], axis=0))
            ranks.append(M.truth_ranks(Sd, seed_drill[0][d][c][1]))
        r = np.concatenate(ranks)
        s3[d] = {"auc": float(1 - r.mean()), "n": len(r)}
    Xg, Lg = game.deterministic(False)
    Xc, Lc = comb.deterministic(False)
    kg = np.stack([F.kinematic_summary(Xg[i, :Lg[i]]) for i in g_rows])
    kc = np.stack([F.kinematic_summary(Xc[i, :Lc[i]]) for i in c_rows])
    mu, sd_ = kg.mean(0), kg.std(0) + 1e-9
    kp, kq = D.player_means((kg - mu) / sd_, g_pid), D.player_means((kc - mu) / sd_, c_pid)
    s4 = _test(M.column_center(b) for b in _square_blocks(kq, kp, by_class).values())
    S5 = {c: np.mean([M.z_score_matrix(fam_S5[f][c]) for f in fam_S5], axis=0) for c in by_class_s5}
    s5 = _test(M.sinkhorn(b) for b in S5.values()) if S5 else None
    s6 = [float(M.pooled_auc([M.sinkhorn(sd[c]) for c in by_class])[0]) for sd in seed_S]
    s7 = {k: dev.get("g2", {}).get(k) for k in ("switcher_auc", "n_switchers")}

    res = {"set": set_name, "when": now(), "freeze": freeze,
           "gates_passed": gates_passed, "n_players": len(pids),
           "players_per_class": {c: len(ps) for c, ps in by_class.items()}, "combine_rep_drops": drops,
           "primary": prim, "S1_per_class": s1, "S2_retrieval": s2, "S3_per_drill": s3,
           "S4_kinematic_baseline": s4, "S5_rookie_gallery": s5, "S6_per_seed_auc": s6, "S7_team_switchers": s7}

    C.RESULTS.mkdir(parents=True, exist_ok=True)
    np.savez(C.RESULTS / f"scores_{set_name}.npz",
             **{f"S_{c}": S[c] for c in by_class}, **{f"pids_{c}": np.array(ps) for c, ps in by_class.items()})
    if set_name == "WR":
        with open(out_path, "x") as f:  # exclusive create: the WR result is written exactly once
            f.write(json.dumps(jsonable(res), indent=2))
    else:
        write_json(out_path, res)
        write_json(C.RESULTS / f"results_TE_{now().replace(':', '')}.json", res)
    log_run(f"sealed_test {set_name}", f"AUC={prim['auc']:.3f} p={prim['p']:.4f} "
                                       f"CI95=({prim['ci95'][0]:.3f},{prim['ci95'][1]:.3f}) -> {prim['decision']}")
    print(json.dumps(jsonable(res), indent=2))


if __name__ == "__main__":
    main()
