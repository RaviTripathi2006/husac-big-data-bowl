"""Extract eligible game routes (§2.2, §5.1) with DuckDB -> work/interim/{meta,xy}_game.*

Eligible = has route_ran, not SCREEN, not in motion at snap. Only x, y, time, event are read; the
provided s/a/dis/dir/o are never used. Memory-safe on an 8 GB machine (DuckDB with a memory limit).
"""
import duckdb
import numpy as np
import pandas as pd

from . import config as C
from . import data as D
from . import features as F
from .utils import log_run, write_json

TRACK_TYPES = {"game_id": "BIGINT", "play_id": "INTEGER", "nfl_id": "INTEGER", "time": "TIMESTAMP",
               "x": "DOUBLE", "y": "DOUBLE", "s": "DOUBLE", "a": "DOUBLE", "dis": "DOUBLE", "o": "DOUBLE",
               "dir": "DOUBLE", "event": "VARCHAR"}


def _struct(d):
    return "{" + ", ".join(f"'{k}': '{v}'" for k, v in d.items()) + "}"


ELIG_SQL = f"""
CREATE OR REPLACE TABLE elig AS
SELECT pp.game_id, pp.play_id, pp.nfl_id, pp.route_ran, pp.team_abbr, pp.play_direction,
       g.season, g.season_type, g.week, pl.nfl_position, pl.draft_year
FROM read_csv('{C.RAW / "player_play.csv"}', header=true, nullstr='NA', sample_size=-1) pp
JOIN read_csv('{C.RAW / "games.csv"}', header=true, nullstr='NA') g USING (game_id)
JOIN read_csv('{C.RAW / "players.csv"}', header=true, nullstr='NA') pl USING (nfl_id)
WHERE pp.route_ran IS NOT NULL
  AND pp.route_ran NOT IN ({", ".join(repr(r) for r in C.EXCLUDED_ROUTES)})
  AND NOT coalesce(TRY_CAST(pp.in_motion_at_ball_snap AS BOOLEAN), false)
"""


def analyze_game_route(xy, t_ms):
    """F.analyze with the game onset-search window (snap - 0.5 s ... snap + 2 s). t_ms is relative to the snap."""
    ss = int(np.searchsorted(t_ms, C.GAME_SEARCH_START_MS))
    se = int(np.searchsorted(t_ms, C.GAME_RELEASE_END_MS, side="right")) - 1
    return F.analyze(xy, t_ms, ss, se) if ss < se else {"drop_reason": "no_snap_window"}


def _season(con, season, keys="elig"):
    """Snap-relative frames for the (game_id, play_id, nfl_id) rows of table `keys` in one season file."""
    f = C.RAW / f"game_tracking_{season}.csv"
    con.execute(f"""
        CREATE OR REPLACE TABLE tr AS
        SELECT t.game_id, t.play_id, t.nfl_id, epoch_ms(t.time) AS ms, t.x, t.y, t.event
        FROM read_csv('{f}', header=true, nullstr='NA', columns={_struct(TRACK_TYPES)}) t
        SEMI JOIN {keys} e ON t.game_id = e.game_id AND t.play_id = e.play_id AND t.nfl_id = e.nfl_id""")
    con.execute("""
        CREATE OR REPLACE TABLE sn AS
        SELECT game_id, play_id, nfl_id,
               min(ms) FILTER (WHERE event = 'ball_snap') AS snap_ms,
               min(ms) FILTER (WHERE event = 'pass_forward') AS pf_ms
        FROM tr GROUP BY ALL""")
    frames = con.execute(f"""
        SELECT tr.game_id, tr.play_id, tr.nfl_id, tr.ms - sn.snap_ms AS t_ms, tr.x, tr.y
        FROM tr JOIN sn USING (game_id, play_id, nfl_id)
        WHERE sn.snap_ms IS NOT NULL
          AND tr.ms BETWEEN sn.snap_ms - {C.GAME_PRE_SNAP_MS} AND sn.snap_ms + {C.GAME_POST_SNAP_MS}
        ORDER BY tr.game_id, tr.play_id, tr.nfl_id, t_ms""").df()
    snaps = con.execute("SELECT * FROM sn").df()
    return frames, snaps


def main():
    C.INTERIM.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{C.DUCKDB_MEMORY}'")
    con.execute(f"SET temp_directory='{C.INTERIM / 'duckdb_tmp'}'")
    con.execute(ELIG_SQL)
    elig = con.execute("SELECT * FROM elig").df()
    print(f"eligible route labels: {len(elig):,}")

    records, xys, snap_tables, offset, summary = [], [], [], 0, {}
    for season in C.SEASONS:
        frames, snaps = _season(con, season)
        key = frames[["game_id", "play_id", "nfl_id"]].to_numpy()
        t_all = frames["t_ms"].to_numpy(np.float64)
        xy_all = frames[["x", "y"]].to_numpy(np.float64)
        starts = np.flatnonzero(np.r_[True, (key[1:] != key[:-1]).any(axis=1)]) if len(frames) else np.array([], int)
        ends = np.r_[starts[1:], len(frames)]
        for s, e in zip(starts, ends):
            tt, xy = t_all[s:e], xy_all[s:e]
            info = analyze_game_route(xy, tt)
            rec = {"game_id": key[s, 0], "play_id": key[s, 1], "nfl_id": key[s, 2], "n": e - s, "offset": -1,
                   "onset": -1, "length": -1, "release_angle": np.nan, "max_speed": np.nan, "onset_t_ms": np.nan}
            rec.update(info)
            if info["drop_reason"] is None:
                rec["offset"] = offset
                rec["onset_t_ms"] = float(tt[info["onset"]])
                xys.append(xy.astype(np.float32))
                offset += e - s
            records.append(rec)
        summary[season] = {"route_labels": int((elig.season == season).sum()), "with_tracking": int(len(starts))}
        print(f"season {season}: {summary[season]}")
        snap_tables.append(snaps)

    meta = pd.DataFrame(records)
    meta["onset"] = meta["onset"].fillna(-1).astype(np.int64)
    meta = (meta.merge(elig, on=["game_id", "play_id", "nfl_id"], how="left")
                .merge(pd.concat(snap_tables), on=["game_id", "play_id", "nfl_id"], how="left"))
    meta["source"] = "game"
    xy = np.concatenate(xys) if xys else np.zeros((0, 2), np.float32)
    D.save_set("game", meta, xy)

    drops = meta["drop_reason"].fillna("kept").value_counts().to_dict()
    kept = meta[meta.drop_reason.isna()]
    pop = D.game_population(kept)
    summary.update({"drops": drops, "kept_routes": len(kept), "players_ge_min_routes": len(pop)})
    write_json(C.RESULTS / "prep_game_summary.json", summary)
    log_run("prep_game", f"kept={len(kept)} drops={drops} players>={C.MIN_GAME_ROUTES}={len(pop)}")
    print(summary)


if __name__ == "__main__":
    main()
