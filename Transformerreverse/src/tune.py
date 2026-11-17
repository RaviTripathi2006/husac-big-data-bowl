"""Bounded tuning on game-val (§6.2), then the 5-seed final fit.

python -m src.tune grid     # <= 8 configs; resumes (skips configs already logged)
python -m src.tune select   # picks best by the pre-registered selection metric -> work/models/selection.json
python -m src.tune final    # 5 seeds on 100% of game routes with the selected config
"""
import argparse
import json
from itertools import product

from . import config as C
from .train import run
from .utils import log_run, write_json

SELECTION = C.MODELS / "selection.json"


def grid():
    for layers, tau, lr in product(C.TUNE_GRID["layers"], C.TUNE_GRID["tau"], C.TUNE_GRID["lr"]):
        tag = f"tune_L{layers}_tau{tau}_lr{lr}_s0"
        if (C.RUNS / f"{tag}.json").exists():
            print(f"skip {tag} (done)")
            continue
        run(layers, tau, lr, seed=0, tag=tag)


def select():
    runs = [json.loads(p.read_text()) for p in sorted(C.RUNS.glob("tune_*.json"))]
    if not runs:
        raise SystemExit("No tuning runs found - run `python -m src.tune grid` first.")
    # highest selection metric; ties -> fewer layers, then lower lr (simpler / more conservative)
    best = max(runs, key=lambda r: (round(r["best_selection"], 4), -r["layers"], -r["lr"]))
    sel = {k: best[k] for k in ("tag", "layers", "tau", "lr", "best_epoch", "best_selection")}
    sel["n_configs_tried"] = len(runs)
    write_json(SELECTION, sel)
    log_run("select", json.dumps(sel))
    print(json.dumps(sel, indent=2))


def final():
    sel = json.loads(SELECTION.read_text())
    for seed in C.FINAL_SEEDS:
        run(sel["layers"], sel["tau"], sel["lr"], seed=seed, final=True, stop_epoch=sel["best_epoch"],
            tag=f"final_seed{seed}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["grid", "select", "final"])
    {"grid": grid, "select": select, "final": final}[ap.parse_args().step]()
