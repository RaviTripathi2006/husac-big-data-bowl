"""Development gates (§6.3), game data + TE/FORTY combine only -> work/results/dev_results.json

  python -m src.dev_eval                       # G1 + G2/G2b using the selected tuning checkpoint
  python -m src.dev_eval --checkpoint PATH     # Game-only G2 report, separate from the official gates
"""
import argparse
import json

import numpy as np

from . import config as C
from . import data as D
from . import prep_combine
from .model import get_device, load_checkpoint
from .utils import jsonable, log_run, now, write_json
from .validation import development_routes, game_val_metrics


def _q(x, qs):
    x = np.asarray(x, float)
    return {f"p{int(q * 100):02d}": float(np.quantile(x, q)) for q in qs} if len(x) else {}


def g1():
    game = D.load_set("game", kept_only=False).meta
    kept = game[game.drop_reason.isna()]
    sign = np.where(kept.play_direction.astype(str).str.lower() == "right", 1.0, -1.0)
    agree = float(np.mean(np.cos(kept.release_angle.to_numpy()) * sign > 0))
    onset_s = kept.onset_t_ms.to_numpy() / 1000.0
    out = {"rotation_agreement": agree, "onset_minus_snap_s": _q(onset_s, (0.05, 0.5, 0.95)),
           "drops": {"game": game.drop_reason.fillna("kept").value_counts().to_dict()},
           "max_speed": {"game": _q(kept.max_speed, (0.01, 0.5, 0.99))}}
    for s in ("TE", "FORTY"):
        rs, drops = prep_combine.prepare(s)
        out["drops"][s] = drops
        out["max_speed"][s] = _q(rs.meta.max_speed, (0.01, 0.5, 0.99))
    speed_ok = all(v and v["p99"] <= 12.5 and 4.0 <= v["p50"] <= 11.0 for v in out["max_speed"].values())
    onset_ok = -0.3 <= out["onset_minus_snap_s"]["p50"] <= 0.8
    out["checks"] = {"rotation": agree >= C.G1_ROTATION_AGREEMENT, "speed_plausible": speed_ok, "onset_near_snap": onset_ok}
    return out, all(out["checks"].values())


def g2(checkpoint):
    device = get_device()
    model, ck = load_checkpoint(checkpoint, device)
    m = game_val_metrics(model, development_routes(ck), ck["stats"], device, D.load_players())
    ok = (m["within_auc"] >= C.G2_WITHIN_AUC) and (m["teammate_auc"] == m["teammate_auc"]) and (m["teammate_auc"] >= C.G2_TEAMMATE_AUC)
    return m, bool(ok)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint")
    a = ap.parse_args(argv)
    ckpt = a.checkpoint
    if ckpt is None:
        sel = json.loads((C.MODELS / "selection.json").read_text())
        ckpt = C.MODELS / f"{sel['tag']}.pt"
    g2_res, g2_ok = g2(ckpt)
    if a.checkpoint is not None:
        # A candidate checkpoint must not replace the selected model's gate results.
        res = {"when": now(), "checkpoint": str(ckpt), "g2": g2_res, "g2_pass": g2_ok}
        C.RESULTS.mkdir(parents=True, exist_ok=True)
        path = C.RESULTS / f"game_eval_{now().replace(':', '')}.json"
        with path.open("x") as out:
            json.dump(jsonable(res), out, indent=2, allow_nan=False)
        log_run("game_eval", f"{path.name} {ckpt} within={g2_res['within_auc']:.3f} "
                             f"teammate={g2_res['teammate_auc']:.3f}")
        print(json.dumps(jsonable(res), indent=2))
        return
    g1_res, g1_ok = g1()
    res = {"when": now(), "checkpoint": str(ckpt), "g1": g1_res, "g1_pass": g1_ok, "g2": g2_res, "g2_pass": g2_ok}
    write_json(C.RESULTS / "dev_results.json", res)
    log_run("dev_eval", f"G1={'PASS' if g1_ok else 'FAIL'} G2={'PASS' if g2_ok else 'FAIL'} "
                        f"within={g2_res['within_auc']:.3f} teammate={g2_res['teammate_auc']:.3f} "
                        f"switcher={g2_res['switcher_auc']:.3f} (n={g2_res['n_switchers']})")
    print(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
