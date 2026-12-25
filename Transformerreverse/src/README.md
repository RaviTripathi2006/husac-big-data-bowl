# Run order

Design and rationale: `../idea.md`. Run everything from `Transformerreverse/`.

Environment: the `bdb` conda env (`/opt/miniconda3/envs/bdb`) has everything in `requirements.txt`.
`conda activate bdb`, then replace `.venv/bin/python` below with `python`. Elsewhere: `pip install -r requirements.txt`.

## Game-only experiments

See [the pilot report](../pilot.md) for the December comparisons and limitations. These commands use already prepared game routes. They leave the selected model, final ensemble and official gate results in place.

| Command in the bdb environment | Purpose |
|---|---|
| `python -m src.pilot` | D7. Two small baseline fits and two candidate fits, each limited to 128 updates. Also compares two inexpensive kinematic methods. |
| `python -m src.pilot --whitening` | D8. Compare one fresh 128-update fit before and after calibration using a deeper split. |
| `python -m src.whiten --checkpoint work/models/recognizer.pt` | Fit an equal-player covariance transform on game training routes only. Creates `work/models/whitened_recognizer.pt` once, with the source hash. |
| `python -m src.accuracy --diagnostics --checkpoint PATH` | Evaluate a development checkpoint on its original game validation split. Writes a timestamped report with retrieval, player groups, single routes and concentration of wrong candidates. |
| `python -m src.dev_eval --checkpoint PATH` | Evaluate G2 on game validation and save a separate timestamped report. |

The last two commands use the original validation partition. Reserve them for a planned comparison. Both reject full-game fits. Pilot runs have no checkpoint inputs, never select an epoch and only use games outside the original validation set. Reports go to `work/results/` and runs are logged in `runs.md`.

For later full training, `src.train` accepts each experimental option independently. Use `--strict-games` for **both** arms of a disjoint game comparison. It purges training routes from every game that contains a validation probe, including other players' routes. Add `--balanced` for balanced player exposure and game diversity, `--temporal` for five-frame filters and distribution pooling, and `--bundles` for the joint proxy loss. The pilot's neural candidate used all three changes together. Option names prefix experimental tags, so these runs stay outside `src.tune select`. The original training and one-shot defaults are unchanged.

## Original pipeline

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # only if not using the bdb env
.venv/bin/python -m pytest tests -q                 # synthetic data only

# --- development: game data + TE/FORTY combine only (iterate freely; everything logs to runs.md)
.venv/bin/python -m src.prep_game                   # DuckDB -> work/interim (game routes)
.venv/bin/python -m src.tune grid                   # <= 8 configs on game-val
.venv/bin/python -m src.tune select                 # pre-registered selection metric
.venv/bin/python -m src.dev_eval                    # gates G1, G2, G2b -> work/results/dev_results.json
.venv/bin/python -m src.tune final                  # 5 seeds on 100% of game routes
.venv/bin/python -m src.run_sealed_test --set TE    # dress rehearsal (identical code path)

# --- the one shot (no freeze step; commit first so the results record a clean git SHA)
.venv/bin/python -m src.run_sealed_test --set WR --confirm-one-shot
```

| File | Role |
|---|---|
| `config.py` | Every pre-registered constant |
| `features.py` | The single preprocessing function shared by game routes and combine reps |
| `data.py` | Route sets, eligibility, chronological split, route-type-balanced PK sampler |
| `model.py` | Transformer encoder, proxy and SupCon losses, mirror averaging, optional whitening |
| `pilot.py` / `kinematic.py` | Nested game-only comparisons and cross-game linear metric |
| `slices.py` / `accuracy.py` | Per-player retrieval and bias diagnostics |
| `whiten.py` | Training-only calibration of a separate development checkpoint |
| `metrics.py` | AUC, permutation test, bootstrap, decision rule |
| `validation.py` | Game-val metrics (selection metric, G2, G2b) |
| `prep_game.py` / `prep_combine.py` | Data extraction (`prep_combine` refuses WR outside the sealed test) |
| `train.py` / `tune.py` | Training, bounded grid, final 5-seed fit |
| `dev_eval.py` | Gates G1/G2 |
| `run_sealed_test.py` | The test; WR runs once and records git SHA + file hashes (`freeze.py` is optional, unused) |

Guards on the WR test: needs `--confirm-one-shot`, records git SHA + code/model hashes in the results, and refuses if
`work/results/results_WR.json` already exists (written with exclusive create).
