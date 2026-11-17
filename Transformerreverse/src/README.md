# Run order

Design and rationale: `../idea.md`. Run everything from `Transformerreverse/`.

Environment: the `bdb` conda env (`/opt/miniconda3/envs/bdb`) has everything in `requirements.txt`.
`conda activate bdb`, then replace `.venv/bin/python` below with `python`. Elsewhere: `pip install -r requirements.txt`.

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
| `model.py` | Transformer encoder, SupCon loss, mirror-TTA embedding |
| `metrics.py` | AUC, permutation test, bootstrap, decision rule |
| `validation.py` | Game-val metrics (selection metric, G2, G2b) |
| `prep_game.py` / `prep_combine.py` | Data extraction (`prep_combine` refuses WR outside the sealed test) |
| `train.py` / `tune.py` | Training, bounded grid, final 5-seed fit |
| `dev_eval.py` | Gates G1/G2 |
| `run_sealed_test.py` | The test; WR runs once and records git SHA + file hashes (`freeze.py` is optional, unused) |

Guards on the WR test: needs `--confirm-one-shot`, records git SHA + code/model hashes in the results, and refuses if
`work/results/results_WR.json` already exists (written with exclusive create).
