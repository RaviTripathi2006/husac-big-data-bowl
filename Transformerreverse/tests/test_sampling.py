from collections import Counter

import numpy as np
import pandas as pd

from src.data import PKSampler


def imbalanced_routes():
    records = []
    for player in range(16):
        route_types = ("GO", "HITCH", "CROSS", "IN") if player < 8 else ("GO", "HITCH")
        for route_type in route_types:
            for game in [0] * (12 if player < 8 else 2) + [1, 2]:
                records.append((player, route_type, player // 2, 2025, game, True))
            records.append((player, route_type, player // 2, 2025, 3, False))
    return pd.DataFrame(records, columns=[
        "nfl_id", "route_ran", "team_abbr", "season", "game_id", "eligible",
    ])


def test_balanced_sampler_improves_player_exposure_and_preserves_batch_constraints():
    meta = imbalanced_routes()
    rows = np.flatnonzero(meta.eligible)
    baseline = PKSampler(meta, rows, np.random.default_rng(0), P=8, K=2)
    sampler = PKSampler(meta, rows, np.random.default_rng(0), P=8, K=2, balanced=True)
    exposure, baseline_exposure = Counter(), Counter()
    for _ in range(180):
        _, old_labels = baseline.sample()
        baseline_exposure.update(set(old_labels))
        idx, labels = sampler.sample()
        assert len(idx) == len(set(idx)) == 32
        sampled = meta.iloc[idx]
        assert sampled.eligible.all()
        assert np.array_equal(sampled.nfl_id.to_numpy(), labels)
        assert sorted(sampled.route_ran.value_counts()) == [16, 16]
        assert (sampled.groupby(["nfl_id", "route_ran"]).size() == 2).all()
        assert (sampled.groupby(["nfl_id", "route_ran"]).game_id.nunique() == 2).all()
        players_per_team = sampled.groupby(["team_abbr", "season"]).nfl_id.nunique()
        assert players_per_team[players_per_team >= 2].sum() >= 4
        exposure.update(set(labels))
    assert len(exposure) == 16
    assert max(exposure.values()) - min(exposure.values()) <= 4
    assert min(exposure.values()) > 2 * min(baseline_exposure.values())


def test_balanced_sampler_is_reproducible_and_cycles_through_repeated_game_routes():
    meta = imbalanced_routes()
    rows = np.flatnonzero(meta.eligible)
    first, second = [
        PKSampler(meta, rows, np.random.default_rng(12), P=8, K=2, balanced=True)
        for _ in range(2)
    ]
    seen = set()
    for _ in range(180):
        idx, labels = first.sample()
        other_idx, other_labels = second.sample()
        np.testing.assert_array_equal(idx, other_idx)
        np.testing.assert_array_equal(labels, other_labels)
        seen.update(idx)
    common_rows = rows[meta.iloc[rows].route_ran.isin(["GO", "HITCH"])]
    assert set(common_rows) <= seen


def test_balanced_sampler_fills_batches_when_routes_share_a_game():
    meta = imbalanced_routes()
    meta["game_id"] = 0
    rows = np.flatnonzero(meta.eligible)
    sampler = PKSampler(meta, rows, np.random.default_rng(12), P=8, K=3, balanced=True)

    idx, labels = sampler.sample()

    assert len(idx) == len(set(idx)) == 48
    assert sorted(Counter(labels).values()) == [6] * 8
