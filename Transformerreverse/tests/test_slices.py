import json

import numpy as np
import pandas as pd
import pytest

from src.slices import diagnostics


def _fixture():
    rows, vectors = [], []
    for player, exposure in enumerate([5, 100, 300, 5, 5, 5, 5]):
        position = "WR" if player < 6 else "TE"
        year = 2024 if player != 5 else 2025
        for split, count in (("train", exposure), ("val", 12 if player == 0 else 5)):
            for route in range(count):
                team = "B" if split == "val" and (player == 1 or player == 2 and route == 0) else "A"
                rows.append({
                    "nfl_id": player, "split": split, "draft_year": year,
                    "nfl_position": position, "team_abbr": team, "season": 2024,
                    "game_id": 1 if split == "train" else 2,
                    "route_ran": "GO" if player in (0, 1) else "OUT",
                })
                # The second player has off-target individual probes.
                target = 0 if split == "val" and player == 1 else player
                vectors.append(np.eye(7)[target])
    return pd.DataFrame(rows), np.stack(vectors)


def test_slices_group_players_and_weight_routes_within_player():
    meta, vectors = _fixture()
    result = diagnostics(meta, vectors, repeats=3)
    assert result == diagnostics(meta, vectors, repeats=3)
    json.dumps(result, allow_nan=False)
    assert result["overall"]["n_players"] == 5
    assert result["overall"]["chance_top1"] == pytest.approx(0.2)
    assert result["overall"]["top5"] == 1
    assert set(result["by_position"]) == {"WR"}
    assert [item["n_players"] for item in result["by_training_exposure"].values()] == [3, 1, 1]
    assert [item["n_players"] for item in result["by_team_shift"].values()] == [3, 1, 1, 0]
    assert result["by_route_type"]["GO"]["n_players"] == 2
    assert result["by_route_type"]["GO"]["top1"] == 0.5


def test_uniform_ties_match_chance_and_distribute_impostor_mass():
    meta, vectors = _fixture()
    meta["draft_year"] = 2024
    meta["nfl_position"] = "WR"
    vectors[:] = vectors[0]
    result = diagnostics(meta, vectors)
    assert result["overall"]["auc"] == 0.5
    assert result["overall"]["top1"] == pytest.approx(1 / 7)
    assert result["overall"]["top5"] == pytest.approx(5 / 7)
    assert result["hubness_by_block"][0]["max_impostor_top1_share"] == pytest.approx(1 / 7)


def test_ineligible_players_do_not_enter_gallery():
    meta, vectors = _fixture()
    keep = ~((meta.nfl_id == 0) & (meta.split == "val"))
    result = diagnostics(meta[keep], vectors[keep])
    assert result["overall"]["n_players"] == 4
    assert result["overall"]["chance_top1"] == 0.25
    assert result["by_route_type"]["GO"]["n_players"] == 1


def test_rejects_foreign_splits_and_player_game_overlap():
    meta, vectors = _fixture()
    invalid = meta.copy()
    invalid.loc[0, "split"] = "test"
    with pytest.raises(ValueError, match="only train and val"):
        diagnostics(invalid, vectors)
    invalid.loc[0, "split"] = "val"
    with pytest.raises(ValueError, match="game cannot appear"):
        diagnostics(invalid, vectors)
