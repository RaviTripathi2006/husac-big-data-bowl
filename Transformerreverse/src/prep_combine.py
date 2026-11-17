"""Prepare combine reps with the SAME preprocessing as game routes (§5.1).

  python -m src.prep_combine --set TE      # TE route drills (dress rehearsal), excluding WR-drill participants
  python -m src.prep_combine --set FORTY   # 40-yd dashes of non-WR-drill participants (G1 speed sanity only)

WR is sealed: it is prepared only inside `run_sealed_test --set WR`, after the freeze (idea.md §3).
"""
import argparse

import duckdb
import numpy as np
import pandas as pd

from . import config as C
from . import data as D
from . import features as F

WHERE = {
    "TE": f"drill_type = 'SKILL_DRILLS_TE' AND {C.ROUTE_DRILL_SQL} AND nfl_id NOT IN (SELECT nfl_id FROM wr_ids)",
    "FORTY": "drill_type = 'FORTY_YARD_DASH' AND nfl_id NOT IN (SELECT nfl_id FROM wr_ids)",
    "WR": f"drill_type = 'SKILL_DRILLS_WR' AND {C.ROUTE_DRILL_SQL}",
}


def wr_route_drill_ids():
    """IDs only (no tracking values): who ran WR route drills. Used to exclude them from dev sets."""
    con = duckdb.connect()
    return set(con.execute(f"""SELECT DISTINCT nfl_id FROM read_csv('{C.RAW / "combine_tracking.csv"}', header=true)
                               WHERE drill_type = 'SKILL_DRILLS_WR' AND {C.ROUTE_DRILL_SQL}""").df().nfl_id)


def prepare(set_name, _allow_wr=False):
    if set_name not in WHERE:
        raise ValueError(set_name)
    if set_name == "WR" and not _allow_wr:
        raise SystemExit("WR combine data is sealed. It is prepared only inside "
                         "`python -m src.run_sealed_test --set WR --confirm-one-shot` after the freeze.")
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{C.DUCKDB_MEMORY}'")
    src = C.RAW / "combine_tracking.csv"
    con.execute(f"""CREATE TABLE wr_ids AS SELECT DISTINCT nfl_id FROM read_csv('{src}', header=true)
                    WHERE drill_type = 'SKILL_DRILLS_WR' AND {C.ROUTE_DRILL_SQL}""")
    df = con.execute(f"""
        SELECT nfl_id, draft_year, event_id, drill_name, attempt, epoch_ms(time) AS ms, x, y
        FROM read_csv('{src}', header=true)
        WHERE entity_type = 'PLAYER' AND {WHERE[set_name]}
        ORDER BY nfl_id, event_id, drill_name, attempt, ms""").df()

    key = df[["nfl_id", "event_id", "drill_name", "attempt"]].astype(str).to_numpy()
    starts = np.flatnonzero(np.r_[True, (key[1:] != key[:-1]).any(axis=1)]) if len(df) else np.array([], int)
    ends = np.r_[starts[1:], len(df)]
    ms, xy_all = df["ms"].to_numpy(np.float64), df[["x", "y"]].to_numpy(np.float64)
    records, xys, offset = [], [], 0
    for s, e in zip(starts, ends):
        tt, xy = ms[s:e] - ms[s], xy_all[s:e]
        info = F.analyze(xy, tt, 0, e - s - 1)
        r = df.iloc[s]
        rec = {"nfl_id": int(r.nfl_id), "draft_year": int(r.draft_year), "event_id": r.event_id,
               "drill_name": r.drill_name, "attempt": int(r.attempt), "n": e - s, "offset": -1, "onset": -1,
               "length": -1, "release_angle": np.nan, "max_speed": np.nan}
        rec.update(info)
        if info["drop_reason"] is None:
            rec["offset"] = offset
            xys.append(xy.astype(np.float32))
            offset += e - s
        records.append(rec)
    meta = pd.DataFrame(records)
    meta["onset"] = meta["onset"].astype(np.int64)
    meta["source"] = "combine"
    meta["set"] = set_name
    D.save_set(set_name, meta, np.concatenate(xys) if xys else np.zeros((0, 2), np.float32))
    drops = meta["drop_reason"].fillna("kept").value_counts().to_dict()
    print(f"[{set_name}] reps={len(meta)} players={meta.nfl_id.nunique()} {drops}")
    return D.RouteSet(meta[meta.drop_reason.isna()], np.concatenate(xys) if xys else np.zeros((0, 2), np.float32)), drops


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=["TE", "FORTY"])
    prepare(ap.parse_args().set)
