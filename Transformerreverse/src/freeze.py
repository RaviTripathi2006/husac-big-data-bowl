"""Freeze the pre-registration (§10.4) -> Transformerreverse/FREEZE.json

  python -m src.freeze --confirm

Requires: G1 + G2 passed, TE dress rehearsal run, 5 final weights present, src/ + idea.md committed.
Records SHA-256 of the frozen code, idea.md and weights; run_sealed_test --set WR re-checks them.
"""
import argparse
import json

from . import config as C
from . import data as D
from . import prep_combine
from .utils import git_dirty, git_sha, log_run, now, sha256_file, write_json

FROZEN_FILES = ("idea.md", "src/config.py", "src/features.py", "src/data.py", "src/model.py", "src/metrics.py",
                "src/prep_combine.py", "src/run_sealed_test.py", "src/freeze.py")


def snapshot():
    paths = [C.ROOT / f for f in FROZEN_FILES] + [
        C.MODELS / f"{pref}{s}.pt" for pref in C.ENSEMBLE_PREFIXES for s in C.FINAL_SEEDS
    ]
    paths.append(C.MODELS / "selection.json")
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise SystemExit(f"Missing files for freeze: {missing}")
    return {str(p.relative_to(C.ROOT)): sha256_file(p) for p in paths}


def eligible_wr():
    """IDs only: WR route-drill participants with >= MIN_GAME_ROUTES kept game routes, per class."""
    ids = prep_combine.wr_route_drill_ids()
    pop = D.game_population(D.load_set("game").meta)
    players = D.load_players()
    el = sorted(int(p) for p in ids & pop)
    by = players.loc[el, "draft_year"].value_counts().sort_index()
    return {"n": len(el), "by_class": {int(k): int(v) for k, v in by.items()}}


def verify():
    if not C.FREEZE_FILE.exists():
        raise SystemExit("FREEZE.json not found - run `python -m src.freeze --confirm` first.")
    fr = json.loads(C.FREEZE_FILE.read_text())
    cur = snapshot()
    changed = [k for k, v in fr["hashes"].items() if cur.get(k) != v]
    if changed:
        raise SystemExit(f"Frozen files changed since the freeze: {changed}. Revert them, or re-freeze and "
                         f"record the change in idea.md 'Deviations'.")
    return fr


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm", action="store_true")
    a = ap.parse_args(argv)
    if not a.confirm:
        raise SystemExit("Freezing locks the design. Re-run with --confirm.")
    dev_p, te_p = C.RESULTS / "dev_results.json", C.RESULTS / "results_TE.json"
    if not dev_p.exists() or not te_p.exists():
        raise SystemExit("Run `src.dev_eval` and `src.run_sealed_test --set TE` before freezing.")
    dev, te = json.loads(dev_p.read_text()), json.loads(te_p.read_text())
    if not (dev["g1_pass"] and dev["g2_pass"]):
        raise SystemExit(f"Gates not passed (G1={dev['g1_pass']}, G2={dev['g2_pass']}); the WR test would be uninformative.")
    if git_dirty():
        raise SystemExit("Commit src/ and idea.md first so the freeze records a meaningful git SHA.")
    fr = {"frozen_on": now(), "git_sha": git_sha(), "hashes": snapshot(), "eligible_wr": eligible_wr(),
          "g1_pass": dev["g1_pass"], "g2": dev["g2"], "te_rehearsal": te["primary"], "public_timestamp": ""}
    write_json(C.FREEZE_FILE, fr)
    log_run("freeze", f"git={fr['git_sha'][:8]} eligible_wr={fr['eligible_wr']}")
    print(json.dumps(fr, indent=2))


if __name__ == "__main__":
    main()
