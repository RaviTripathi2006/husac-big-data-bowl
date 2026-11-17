"""Route sets on disk, eligibility, chronological split, and the route-type-balanced PK sampler (§5.3, §6.1)."""
from collections import defaultdict
from itertools import combinations

import numpy as np
import pandas as pd

from . import config as C
from . import features as F


# ---------------------------------------------------------------- storage
def set_paths(name):
    return C.INTERIM / f"meta_{name}.parquet", C.INTERIM / f"xy_{name}.npy"


def save_set(name, meta, xy):
    C.INTERIM.mkdir(parents=True, exist_ok=True)
    mp, xp = set_paths(name)
    meta.to_parquet(mp, index=False)
    np.save(xp, np.asarray(xy, dtype=np.float32))


def load_set(name, kept_only=True):
    mp, xp = set_paths(name)
    if not mp.exists():
        raise SystemExit(f"{mp} missing - run the prep step for '{name}' first (see src/README.md).")
    meta = pd.read_parquet(mp)
    if kept_only:
        meta = meta[meta["drop_reason"].isna()]
    return RouteSet(meta, np.load(xp))


def load_players():
    p = pd.read_csv(C.RAW / "players.csv", na_values="NA")
    p["pos_group"] = np.where(p.nfl_position == "WR", "WR", np.where(p.nfl_position == "TE", "TE", "OTHER"))
    return p.set_index("nfl_id")


class RouteSet:
    """Kept routes/reps: metadata + one flat (frames, 2) array of raw x, y."""

    def __init__(self, meta, xy):
        self.meta = meta.reset_index(drop=True)
        self.xy = xy
        self.off = self.meta["offset"].to_numpy(np.int64)
        self.n = self.meta["n"].to_numpy(np.int64)
        self.onset = self.meta["onset"].to_numpy(np.int64)
        self._cache = {}

    def __len__(self):
        return len(self.meta)

    def subset(self, rows):
        return RouteSet(self.meta.iloc[rows], self.xy)

    def raw(self, i):
        return self.xy[self.off[i]:self.off[i] + self.n[i]]

    def example(self, i, rng=None, augment=False, mirror=False):
        f = F.make_example(self.raw(i), self.onset[i], rng=rng, augment=augment, mirror=mirror)
        if f is None:  # augmentation pushed the window into an unrotatable state: fall back
            f = F.make_example(self.raw(i), self.onset[i], mirror=mirror)
        return f

    def deterministic(self, mirror=False):
        """Cached un-augmented features (N, WINDOW, N_FEAT) + lengths, for evaluation."""
        if mirror not in self._cache:
            X = np.zeros((len(self), C.WINDOW, C.N_FEAT), np.float32)
            L = np.zeros(len(self), np.int64)
            for i in range(len(self)):
                f = self.example(i, mirror=mirror)
                X[i, :len(f)] = f
                L[i] = len(f)
            self._cache[mirror] = (X, L)
        return self._cache[mirror]


# ---------------------------------------------------------------- tensors
def compute_stats(rs, rows):
    X, L = rs.deterministic(False)
    valid = np.arange(C.WINDOW)[None, :] < L[rows, None]
    vals = X[rows][valid]
    return {"mean": vals.mean(0).astype(np.float32), "std": np.maximum(vals.std(0), 1e-6).astype(np.float32)}


def standardize(X, L, stats):
    mask = np.arange(X.shape[1])[None, :] < L[:, None]
    Z = (X - np.asarray(stats["mean"], np.float32)) / np.asarray(stats["std"], np.float32)
    return (Z * mask[..., None]).astype(np.float32), mask


def stack_examples(feats):
    X = np.zeros((len(feats), C.WINDOW, C.N_FEAT), np.float32)
    L = np.zeros(len(feats), np.int64)
    for b, f in enumerate(feats):
        X[b, :len(f)] = f
        L[b] = len(f)
    return X, L


# ---------------------------------------------------------------- eligibility + split
def game_population(meta):
    counts = meta.groupby("nfl_id").size()
    return set(int(p) for p in counts[counts >= C.MIN_GAME_ROUTES].index)


def add_split(meta):
    """Per player, the chronologically last VAL_FRAC of their games (whole games) -> 'val'."""
    meta = meta.copy()
    g = meta.groupby(["nfl_id", "game_id"], as_index=False)["snap_ms"].min()
    g["n_games"] = g.groupby("nfl_id")["game_id"].transform("size")
    g["rank_from_end"] = g.groupby("nfl_id")["snap_ms"].rank(ascending=False, method="first")
    k = np.maximum(1, np.round(C.VAL_FRAC * g["n_games"]))
    g["is_val"] = (g["n_games"] >= C.VAL_MIN_GAMES) & (g["rank_from_end"] <= k)
    meta = meta.merge(g[["nfl_id", "game_id", "is_val"]], on=["nfl_id", "game_id"], how="left")
    meta["split"] = np.where(meta["is_val"], "val", "train")
    return meta.drop(columns="is_val")


def load_game_population_set():
    """All kept game routes of players with >= MIN_GAME_ROUTES kept routes, with a 'split' column."""
    rs = load_set("game")
    pop = game_population(rs.meta)
    meta = rs.meta[rs.meta.nfl_id.isin(pop)]
    return RouteSet(add_split(meta), rs.xy)


def player_means(E, pids):
    """Mean embedding per player, renormalized -> {nfl_id: unit vector}."""
    pids = np.asarray(pids)
    out = {}
    for p in np.unique(pids):
        v = E[pids == p].mean(0)
        out[int(p)] = v / np.linalg.norm(v)
    return out


# ---------------------------------------------------------------- §5.3 sampler
class PKSampler:
    """Route-type-balanced PK batches with teammate hard negatives.

    Each batch: 2 route types A, B; P players who each have >= K routes of both; K of each per player.
    Positives (same player) span route types, negatives share them, and >= TEAMMATE_FRAC of the
    players come in teammate groups (same team, same season).
    """

    def __init__(self, meta, rows, rng, P=C.P_PLAYERS, K=C.K_PER_TYPE, teammate_frac=C.TEAMMATE_FRAC):
        self.rng, self.P, self.K = rng, P, K
        self.n_tm = int(round(teammate_frac * P))
        rows = np.asarray(rows)
        sub = meta.iloc[rows]
        df = pd.DataFrame({"p": sub.nfl_id.to_numpy(), "rt": sub.route_ran.to_numpy(), "row": rows})
        self.by = defaultdict(dict)
        for (p, rt), g in df[df.rt.isin(C.STRATA_ROUTES)].groupby(["p", "rt"]):
            self.by[int(p)][rt] = g.row.to_numpy()
        self.pairs, self.pair_players = [], {}
        for a, b in combinations(C.STRATA_ROUTES, 2):
            ps = sorted(p for p, d in self.by.items() if len(d.get(a, ())) >= K and len(d.get(b, ())) >= K)
            if len(ps) >= C.MIN_PAIR_PLAYERS:
                self.pairs.append((a, b))
                self.pair_players[(a, b)] = ps
        if not self.pairs:
            raise ValueError("No route-type pair has enough players for PK sampling.")
        groups = sub.groupby(["team_abbr", "season"]).nfl_id.unique()
        self.team_groups = [sorted(int(p) for p in g) for g in groups if len(g) >= 2]
        self.n_batches = max(1, len(rows) // (P * 2 * K))

    def __len__(self):
        return self.n_batches

    def __iter__(self):
        for _ in range(self.n_batches):
            yield self.sample()

    def sample(self):
        rng = self.rng
        a, b = self.pairs[rng.integers(len(self.pairs))]
        elig = self.pair_players[(a, b)]
        elig_set = set(elig)
        chosen, seen = [], set()
        for gi in rng.permutation(len(self.team_groups)):
            if len(chosen) >= self.n_tm:
                break
            members = [p for p in self.team_groups[gi] if p in elig_set and p not in seen]
            if len(members) >= 2:
                chosen.extend(members)
                seen.update(members)
        rest = [p for p in elig if p not in seen]
        for j in rng.permutation(len(rest)):
            if len(chosen) >= self.P:
                break
            chosen.append(rest[j])
        chosen = chosen[:self.P]
        idx, lab = [], []
        for p in chosen:
            for rt in (a, b):
                idx.extend(rng.choice(self.by[p][rt], self.K, replace=False).tolist())
            lab.extend([p] * (2 * self.K))
        return np.asarray(idx), np.asarray(lab)
