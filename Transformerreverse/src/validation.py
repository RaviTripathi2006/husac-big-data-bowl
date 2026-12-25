"""Game-only validation metrics (§6.2 selection metric, §6.3 G2 / G2b). Never touches combine data."""
from collections import defaultdict

import numpy as np

from . import config as C
from . import data as D
from . import metrics as M
from .model import embed_routes


def development_routes(checkpoint):
    """Recreate the checkpoint's game split and reject fits that saw the probe routes.

    Legacy development checkpoints recorded the selection metric, whereas
    legacy full-data fits only recorded tag and epoch.
    """
    meta = checkpoint.get("meta", {})
    if meta.get("final", "selection" not in meta):
        raise ValueError("Held-out game evaluation requires a development checkpoint, not a full-data fit")
    rs = D.load_game_population_set()
    return D.disjoint_games(rs) if meta.get("strict_games") else rs


def _unit(v):
    return v / np.linalg.norm(v)


def game_val_metrics(model, rs, stats, device, players):
    meta = rs.meta
    split = meta["split"].to_numpy()
    pid = meta["nfl_id"].to_numpy()
    team = meta["team_abbr"].to_numpy()
    tr, va = np.flatnonzero(split == "train"), np.flatnonzero(split == "val")
    E_tr = embed_routes(model, rs, tr, stats, device)
    E_va = embed_routes(model, rs, va, stats, device)
    protos = D.player_means(E_tr, pid[tr])
    va_pid, va_team = pid[va], team[va]
    key = {p: (int(players.loc[p, "draft_year"]), players.loc[p, "pos_group"]) for p in protos}

    # probes: mean of up to 10 held-out routes (≈ the ~11 combine reps per WR)
    rng = np.random.default_rng(C.VAL_PROBE_SEED)
    probes = {}
    for p in np.unique(va_pid):
        rows = np.flatnonzero(va_pid == p)
        if len(rows) >= C.VAL_MIN_PROBE_ROUTES and int(p) in protos:
            pick = rng.choice(rows, min(C.VAL_PROBE_ROUTES, len(rows)), replace=False)
            probes[int(p)] = _unit(E_va[pick].mean(0))

    # (a) within draft class AND position group, column-centered - mirrors the test
    groups = defaultdict(list)
    for p in sorted(probes):
        groups[key[p]].append(p)
    blocks = []
    for ps in groups.values():
        if len(ps) >= 2:
            P = np.stack([probes[p] for p in ps])
            G = np.stack([protos[p] for p in ps])
            blocks.append(M.column_center(P @ G.T))
    within = M.pooled_auc(blocks)[0] if blocks else np.nan

    # (b) teammate AUC: true prototype vs each same-position teammate's (same team + season + pos_group), raw cosine
    pairs = set()
    for ids in meta.groupby(["team_abbr", "season"])["nfl_id"].unique():
        ids = [int(i) for i in ids if int(i) in probes]
        pairs.update((a, b) for a in ids for b in ids if a != b and key[a][1] == key[b][1])
    wins = []
    for a, b in pairs:
        sa, sb = probes[a] @ protos[a], probes[a] @ protos[b]
        wins.append(1.0 if sa > sb else 0.5 if sa == sb else 0.0)
    teammate = float(np.mean(wins)) if wins else np.nan

    # (G2b) team switchers: probe = held-out routes with a team other than their modal training team
    tr_meta = meta.iloc[tr]
    sw_ranks = []
    for p, n_teams in meta.groupby("nfl_id")["team_abbr"].nunique().items():
        p = int(p)
        if n_teams < 2 or p not in protos:
            continue
        modal = tr_meta.loc[tr_meta.nfl_id == p, "team_abbr"].mode()
        rows = np.flatnonzero((va_pid == p) & (va_team != modal.iloc[0])) if len(modal) else []
        if len(rows) < 1:
            continue
        rows = rng.choice(rows, min(C.VAL_PROBE_ROUTES, len(rows)), replace=False)
        cands = [q for q in protos if key[q] == key[p]]
        if len(cands) < 2:
            continue
        s = np.array([_unit(E_va[rows].mean(0)) @ protos[q] for q in cands])
        t = cands.index(p)
        sw_ranks.append(((s > s[t]).sum() + 0.5 * ((s == s[t]).sum() - 1)) / (len(cands) - 1))
    switcher = 1.0 - float(np.mean(sw_ranks)) if sw_ranks else np.nan

    # collapse diagnostic: mean pairwise cosine of held-out route embeddings (1.0 = everything identical)
    sub = E_va[np.random.default_rng(0).choice(len(E_va), min(2000, len(E_va)), replace=False)]
    G = sub @ sub.T
    emb_mean_cos = float((G.sum() - np.trace(G)) / (len(sub) * (len(sub) - 1)))

    selection = within if np.isnan(teammate) else (within + teammate) / 2
    return {"within_auc": float(within), "teammate_auc": teammate, "emb_mean_cos": emb_mean_cos,
            "n_teammate_pairs": len(pairs),
            "switcher_auc": switcher, "n_switchers": len(sw_ranks), "n_probe_players": len(probes),
            "selection": float(selection)}
