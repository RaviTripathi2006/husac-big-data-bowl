"""Game-only identification diagnostics with one vote per eligible player."""
from collections import defaultdict

import numpy as np

from . import config as C


def _unit_mean(rows):
    mean = rows.mean(axis=0)
    norm = np.linalg.norm(mean)
    return mean / norm if norm else mean


def _player_scores(scores, truth):
    """Pairwise win fraction and expected hit rates under uniform tie-breaking."""
    target = scores[np.arange(len(scores)), truth, None]
    above = (scores > target).sum(axis=1)
    tied = (scores == target).sum(axis=1)
    n = scores.shape[1]
    return np.column_stack((
        1 - (above + 0.5 * (tied - 1)) / (n - 1),
        np.clip((1 - above) / tied, 0, 1),
        np.clip((5 - above) / tied, 0, 1),
        np.full(len(scores), 1 / n),
        np.full(len(scores), min(5, n) / n),
    ))


def _summarize(rows):
    keys = ("auc", "top1", "top5", "chance_top1", "chance_top5")
    values = np.mean(rows, axis=0).tolist() if len(rows) else [None] * len(keys)
    return {"n_players": len(rows), "chance_auc": 0.5 if len(rows) else None,
            **dict(zip(keys, values))}


def _team_shift(train, val):
    counts = train["team_abbr"].value_counts()
    if counts.empty or val["team_abbr"].isna().any():
        return "unknown"
    modal = sorted(counts.index[counts == counts.max()])[0]
    shifted = val["team_abbr"] != modal
    if shifted.all():
        return "all_different"
    if shifted.any():
        return "mixed"
    return "all_same"


def diagnostics(meta, embeddings, seed=C.VAL_PROBE_SEED, repeats=10, *, return_scores=False):
    """Score held-out routes against same-year, same-position player prototypes.

    Gallery prototypes average all training routes of a player. As in validation,
    block candidates are the players who also have at least five held-out routes.
    Each repeat uses up to ten routes per eligible player for a unit-mean probe
    and fits column offsets across all probe players in the block. A zero mean
    vector remains zero. Callers must provide game-only metadata and embeddings.

    Single-route difficulty uses the same candidate set with single-route column
    offsets, weighting players equally before averaging within each route type.
    return_scores also returns one row of metrics per player (sorted by ID
    within each block) for paired comparisons on identical metadata.
    Team labels compare all held-out routes against the player's modal training
    team (alphabetical tie break). Missing held-out team labels yield "unknown".
    Hubness counts each probe's highest-scoring impostor, including for correct
    matches, splitting ties uniformly. Its largest share is reported per block.
    """
    required = {"split", "nfl_id", "draft_year", "nfl_position", "team_abbr",
                "season", "game_id", "route_ran"}
    missing = required.difference(meta.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if not isinstance(repeats, (int, np.integer)) or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    if not meta["split"].isin(["train", "val"]).all():
        raise ValueError("split must contain only train and val")
    if "source" in meta and not meta.source.eq("game").all():
        raise ValueError("Expected game data only")
    if meta[["nfl_id", "draft_year", "nfl_position", "game_id", "route_ran"]].isna().any().any():
        raise ValueError("Player, block, game and route identifiers must be present")
    if (meta.groupby(["nfl_id", "game_id"])["split"].nunique() > 1).any():
        raise ValueError("A player's game cannot appear in both splits")

    vectors = np.asarray(embeddings, dtype=np.float64)
    if vectors.ndim != 2 or vectors.shape[0] != len(meta) or vectors.shape[1] == 0:
        raise ValueError("embeddings must be a nonempty-width matrix aligned to metadata")
    if not np.isfinite(vectors).all() or not np.allclose(
        np.linalg.norm(vectors, axis=1), 1, atol=1e-5
    ):
        raise ValueError("embeddings must contain finite unit vectors")

    groups = defaultdict(list)
    for _, rows in meta.groupby("nfl_id", sort=True).indices.items():
        player = meta.iloc[rows]
        block = player[["draft_year", "nfl_position"]].drop_duplicates()
        if len(block) != 1:
            raise ValueError("Each player must have one draft year and position")
        train = rows[player["split"].to_numpy() == "train"]
        val = rows[player["split"].to_numpy() == "val"]
        if len(train) and len(val) >= C.VAL_MIN_PROBE_ROUTES:
            year, position = block.iloc[0]
            groups[(int(year), str(position))].append((train, val))

    rng = np.random.default_rng(seed)
    overall, hubness = [], []
    block_scores = {}
    by_position, by_route = defaultdict(list), defaultdict(list)
    by_exposure = {band: [] for band in ("<100", "100-299", ">=300")}
    by_team = {status: [] for status in ("all_same", "mixed", "all_different", "unknown")}
    for (year, position), players in sorted(groups.items()):
        n = len(players)
        if n < 2:
            continue
        gallery = np.stack([_unit_mean(vectors[train]) for train, _ in players])
        truth = np.arange(n)
        metric_sum = np.zeros((n, 5))
        impostor_mass = np.zeros(n)
        for _ in range(repeats):
            probes = np.stack([
                _unit_mean(vectors[rng.choice(val, min(len(val), C.VAL_PROBE_ROUTES),
                                             replace=False)])
                for _, val in players
            ])
            scores = probes @ gallery.T
            scores -= scores.mean(axis=0)
            metric_sum += _player_scores(scores, truth)
            np.fill_diagonal(scores, -np.inf)
            winners = scores == scores.max(axis=1, keepdims=True)
            impostor_mass += (winners / winners.sum(axis=1, keepdims=True)).sum(axis=0)
        hubness.append({
            "draft_year": year, "nfl_position": position, "n_players": n,
            "max_impostor_top1_share": float(impostor_mass.max() / (n * repeats)),
            "uniform_share": 1 / n,
        })
        block_scores[year, position] = metric_sum[:, :3] / repeats
        single_offset = np.mean([vectors[val].mean(0) for _, val in players], axis=0) @ gallery.T
        for i, ((train, val), metrics) in enumerate(zip(players, metric_sum / repeats)):
            overall.append(metrics)
            by_position[position].append(metrics)
            band = "<100" if len(train) < 100 else "100-299" if len(train) < 300 else ">=300"
            by_exposure[band].append(metrics)
            by_team[_team_shift(meta.iloc[train], meta.iloc[val])].append(metrics)
            singles = vectors[val] @ gallery.T - single_offset
            route_metrics = _player_scores(singles, np.full(len(val), i))
            for route, rows in meta.iloc[val].groupby("route_ran").indices.items():
                by_route[str(route)].append(route_metrics[rows].mean(axis=0))

    report = {
        "seed": int(seed),
        "repeats": int(repeats),
        "overall": _summarize(overall),
        "by_position": {key: _summarize(rows) for key, rows in by_position.items()},
        "by_training_exposure": {key: _summarize(rows) for key, rows in by_exposure.items()},
        "by_team_shift": {key: _summarize(rows) for key, rows in by_team.items()},
        "by_route_type": {key: _summarize(rows) for key, rows in sorted(by_route.items())},
        "hubness_by_block": hubness,
    }
    return (report, block_scores) if return_scores else report
