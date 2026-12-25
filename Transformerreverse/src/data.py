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

    def __init__(self, meta, xy, jerk=False):
        self.meta = meta.reset_index(drop=True)
        self.xy = xy
        self.jerk = bool(jerk)
        self.off = self.meta["offset"].to_numpy(np.int64)
        self.n = self.meta["n"].to_numpy(np.int64)
        self.onset = self.meta["onset"].to_numpy(np.int64)
        self._cache = {}

    def __len__(self):
        return len(self.meta)

    def subset(self, rows):
        return RouteSet(self.meta.iloc[rows], self.xy, jerk=self.jerk)

    def raw(self, i):
        return self.xy[self.off[i]:self.off[i] + self.n[i]]

    def example(self, i, rng=None, augment=False, mirror=False, jerk=None):
        use_jerk = self.jerk if jerk is None else bool(jerk)
        f = F.make_example(self.raw(i), self.onset[i], rng=rng, augment=augment, mirror=mirror, jerk=use_jerk)
        if f is None:  # augmentation pushed the window into an unrotatable state: fall back
            f = F.make_example(self.raw(i), self.onset[i], mirror=mirror, jerk=use_jerk)
        return f

    def deterministic(self, mirror=False, jerk=None):
        """Cached un-augmented features (N, WINDOW, n_feat) + lengths, for evaluation."""
        use_jerk = self.jerk if jerk is None else bool(jerk)
        key = (bool(mirror), use_jerk)
        if key not in self._cache:
            n_feat = C.N_FEAT_JERK if use_jerk else C.N_FEAT
            X = np.zeros((len(self), C.WINDOW, n_feat), np.float32)
            L = np.zeros(len(self), np.int64)
            for i in range(len(self)):
                f = self.example(i, mirror=mirror, jerk=use_jerk)
                X[i, :len(f)] = f
                L[i] = len(f)
            self._cache[key] = (X, L)
        return self._cache[key]


# ---------------------------------------------------------------- tensors
def compute_stats(rs, rows, jerk=None):
    X, L = rs.deterministic(False, jerk=jerk)
    valid = np.arange(C.WINDOW)[None, :] < L[rows, None]
    vals = X[rows][valid]
    return {"mean": vals.mean(0).astype(np.float32), "std": np.maximum(vals.std(0), 1e-6).astype(np.float32)}


def standardize(X, L, stats):
    mask = np.arange(X.shape[1])[None, :] < L[:, None]
    Z = (X - np.asarray(stats["mean"], np.float32)) / np.asarray(stats["std"], np.float32)
    return (Z * mask[..., None]).astype(np.float32), mask


def stack_examples(feats):
    n_feat = feats[0].shape[1] if feats else C.N_FEAT
    X = np.zeros((len(feats), C.WINDOW, n_feat), np.float32)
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


def disjoint_games(rs):
    """Keep each player's chronological probes, purge *all* training rows from probe games."""
    meta = rs.meta
    if not meta.source.eq("game").all() or not meta.split.isin(["train", "val"]).all():
        raise ValueError("Expected game routes split into train and val")
    probe = meta.split.eq("val")
    keep = probe | ~meta.game_id.isin(meta.loc[probe, "game_id"])
    return rs.subset(np.flatnonzero(keep))


def inner_development_set(rs):
    """Nest the chronological split entirely inside game training, excluding shared games twice."""
    outer = disjoint_games(rs)
    training = outer.meta.loc[outer.meta.split == "train"].drop(columns="split")
    if training.duplicated(["game_id", "play_id", "nfl_id"]).any():
        raise ValueError("Duplicate game route")
    return disjoint_games(RouteSet(add_split(training), rs.xy))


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

    def __init__(self, meta, rows, rng, P=C.P_PLAYERS, K=C.K_PER_TYPE, teammate_frac=C.TEAMMATE_FRAC,
                 *, balanced=False):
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
        self.balanced = balanced
        if balanced:
            players = sorted(self.by)
            self.player_slot = {p: i for i, p in enumerate(players)}
            self.player_uses = np.zeros(len(players), dtype=np.int64)
            self.pair_slots = [np.array([self.player_slot[p] for p in self.pair_players[pair]])
                               for pair in self.pairs]
            self.pair_uses = np.zeros(len(self.pairs), dtype=np.int64)
            self.pair_groups = []
            for pair in self.pairs:
                eligible = set(self.pair_players[pair])
                groups = [eligible.intersection(g) for g in self.team_groups]
                self.pair_groups.append([g for g in groups if len(g) >= 2])
            self.games = dict(zip(rows, sub.game_id.to_numpy()))
            self.route_uses = dict.fromkeys(rows, 0)

    def __len__(self):
        return self.n_batches

    def __iter__(self):
        for _ in range(self.n_batches):
            yield self.sample()

    def sample(self):
        if self.balanced:
            return self._sample_balanced()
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

    def _sample_balanced(self):
        # Score each pair by the least-exposed roster it can offer. Random ties
        # keep the order seed-dependent even when the counts agree.
        def pair_priority(i):
            uses = self.player_uses[self.pair_slots[i]]
            size = min(self.P, len(uses))
            return np.partition(uses, size - 1)[:size].mean(), self.pair_uses[i]

        i = min(self.rng.permutation(len(self.pairs)), key=pair_priority)
        self.pair_uses[i] += 1
        pair = self.pairs[i]
        eligible = self.pair_players[pair]
        size = min(self.P, len(eligible))
        tie = dict(zip(eligible, self.rng.random(len(eligible))))

        def priority(p):
            return self.player_uses[self.player_slot[p]], tie[p]

        chosen = []
        available = set(eligible)
        quota = min(self.n_tm, size)
        while len(chosen) < quota:
            remaining = size - len(chosen)
            desired = quota - len(chosen)
            # Select small groups so players from large teams cannot take over
            # a batch. Take three when possible if two would leave one spot.
            group_size = min(remaining, 3 if desired == 3 else 2)
            groups = []
            for team in self.pair_groups[i]:
                members = sorted(team & available, key=priority)[:group_size]
                if len(members) >= 2 or (members and team.difference(available)):
                    groups.append(members)
            if not groups:
                break
            group = min(groups, key=lambda g: (
                len(g) < group_size, np.mean([priority(p)[0] for p in g]), tie[g[0]]))
            chosen.extend(group)
            available.difference_update(group)
        chosen.extend(sorted(available, key=priority)[:size - len(chosen)])

        idx = []
        for p in chosen:
            self.player_uses[self.player_slot[p]] += 1
            for rt in pair:
                idx.extend(self._diverse_routes(self.by[p][rt]))
        return np.asarray(idx), np.repeat(chosen, 2 * self.K)

    def _diverse_routes(self, rows):
        ordered = sorted(self.rng.permutation(rows), key=self.route_uses.__getitem__)
        selected, repeats = [], []
        games = set()
        for row in ordered:
            game = self.games[row]
            if game in games:
                repeats.append(row)
            else:
                selected.append(row)
                games.add(game)
                if len(selected) == self.K:
                    break
        selected.extend(repeats[:self.K - len(selected)])
        for row in selected:
            self.route_uses[row] += 1
        return selected


class PosStratifiedPKSampler:
    """Position-stratified PK sampler: every batch contains only WRs or only TEs (D10)."""

    def __init__(self, meta, rows, rng, P=C.P_PLAYERS, K=C.K_PER_TYPE, teammate_frac=C.TEAMMATE_FRAC,
                 *, balanced=True):
        self.rng = rng
        rows = np.asarray(rows)
        sub = meta.iloc[rows]
        self.samplers, self.weights = [], []
        for pos in ("WR", "TE"):
            pos_rows = rows[sub["nfl_position"].to_numpy() == pos]
            n_pos = sub.loc[sub["nfl_position"] == pos, "nfl_id"].nunique()
            if n_pos < C.MIN_PAIR_PLAYERS:
                continue
            try:
                sp = PKSampler(meta, pos_rows, rng, P=min(P, n_pos), K=K,
                               teammate_frac=teammate_frac, balanced=balanced)
                self.samplers.append(sp)
                self.weights.append(len(pos_rows))
            except ValueError:
                pass
        if not self.samplers:
            raise ValueError("No position group has enough players for position-stratified PK sampling.")
        w = np.asarray(self.weights, dtype=np.float64)
        self.probs = w / w.sum()
        self.n_batches = max(1, len(rows) // (P * 2 * K))

    def __len__(self):
        return self.n_batches

    def __iter__(self):
        for _ in range(self.n_batches):
            yield self.sample()

    def sample(self):
        i = int(self.rng.choice(len(self.samplers), p=self.probs))
        return self.samplers[i].sample()
