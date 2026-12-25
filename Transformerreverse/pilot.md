# Player identification from routes

Game-only development report, December 24, 2026

**Whitening is the most promising change to test at full scale.** A small transformer kept ranking the same few wrong players near the top. Giving less weight to movement patterns that dominate the training embeddings reduced that concentration and improved retrieval in a follow-up with 63 players. The result comes from one short fit. The selected model, final ensemble and WR test are unchanged.

## How the comparisons were isolated

The original holdout is chronological for each player. Across different players, 214 games had both fitting and validation routes. For D7, every game containing any original validation row was removed before creating a new holdout. The same last-20%-of-games rule was applied to the remaining routes, and every probe game was removed from all players' fitting rows. D8 repeated this procedure inside D7’s fitting games. The follow-up used a fresh encoder. It reused neither the D7 probe games nor any trained weights.

| Experiment | Fitting games | Fitting routes | Probe games | Probe routes before player eligibility | Scored players |
|---|---:|---:|---:|---:|---:|
| D7, initial comparison | 489 | 17,601 | 191 | 5,505 | 81 |
| D8, whitening follow-up | 351 | 11,035 | 138 | 3,631 | 63 |

The encoder saw trajectories derived from positions alone. Each fit used two layers, width 64, a 128-unit feed-forward layer and 128 updates of 128 routes each. There was no early stopping or hyperparameter search. The smallest eligible route-pair roster was 55 players for D7 and 36 for D8, enough for full 32-player batches. No combine files or original validation routes were used for fitting or scoring these comparisons.

For each draft year and position, the gallery included players with a training profile and at least five probe routes. Each player supplied one bundle of up to ten routes per draw. AUC is the fraction of other candidates the true player outranks, with ties worth half. Top-k scores split ties uniformly. All methods used the same ten draws. Players count once after averaging their draws.

As in the planned test, each candidate's mean score across the current probe group is subtracted without using the correct matches. This makes rankings depend on the other probes. The descriptive 95% intervals below resample players within each group 2,000 times, keeping each comparison paired and holding fitted models, galleries and those offsets fixed. They omit variation from new fits, games and candidate pools. Repeated draws and seeds do not multiply the player count.

## D7. Which changes helped?

| Method | AUC | Top 1 | Top 5 |
|---|---:|---:|---:|
| Chance for these candidate pools | .500 | 7.4% | 32.1% |
| Eight kinematic features | .657 | 14.6% | 48.6% |
| Linear metric fitted across different games | .654 | 12.7% | 50.9% |
| Baseline, seed 0 | .630 | 14.0% | 46.0% |
| Temporal candidate, seed 0 | .623 | 13.0% | 45.6% |
| Baseline, seed 1 | .618 | 14.1% | 44.9% |
| Temporal candidate, seed 1 | .638 | 14.3% | 46.8% |

The temporal candidate combined five-frame filters, masked mean and standard deviation pooling, balanced sampling and a proxy loss applied both to single routes and to four-route player means. The two-seed average AUC moved from .624 to .630. The paired change was +.0065 with a conditional interval of −.0033 to +.0169. Top 1 fell 0.37 percentage points and top 5 rose 0.68 points. The seeds disagreed on the direction of the AUC change, and this design cannot separate the effects of the individual changes.

The linear metric uses the repeatability of movement summaries across different games. Its AUC change against eight kinematic features was −.0030 (interval −.0428 to +.0329). Both kinematic methods normalize each route before pooling in this pilot. This differs from the original S4 calculation. The historical .724 game-validation AUC used a larger, much longer fit on different splits and candidate pools. It is a reference value only. These experiments do not measure an upper bound.

### What the failure analysis found

- **Uneven training exposure.** In a seed-0 replay of the original game training sampler, players with fewer than 100 routes averaged 51.2 batches, compared with 89.3 for those with 300 or more. Balanced sampling brought these to 69.7 and 71.4. It covered 21,339 distinct routes versus 18,279 in 37,376 draws. One of 132 players lacked two qualifying route types in both arms. More balanced exposure can also shift the frequency of route-type pairs.
- **A few wrong guesses dominated.** Across both seeds and neural variants, the most frequent wrong candidate accounted for 42–49% of highest-ranked impostors in the two large WR groups (30 and 23 players). For the eight-feature method it was about 15–16%. The statistic counts the highest-ranked *incorrect* candidate even if the true player won.
- **Weak single-route evidence.** For the baseline, single POST routes averaged .507 AUC over 68 players. SLANT averaged .558 over 66 players. These are descriptive slices with different player mixes. The model sees no route-type labels at inference.
- **Possible sensitivity to team context.** Baseline AUC averaged .637 for the 71 players whose probes all came from their most frequent training team and .541 for the six entirely on other teams. Four players had mixed probes. These small groups cannot establish a team effect.

## D8. A direct check of the repeated wrong guesses

For a new baseline fit with seed 2, the correction centered mirror-averaged embeddings and scaled them using a training-only covariance estimate. Each player contributed equal total weight. Shrinking the covariance 10% toward an equal-variance matrix limited amplification of noisy directions. The same frozen transform and unit normalization were applied to each gallery and probe route.

| Metric | Before | After | Paired change and conditional 95% interval |
|---|---:|---:|---:|
| AUC | .613 | .666 | +.0529 [+.0005, +.1077] |
| Top 1 | 11.1% | 15.9% | +4.76 points [−3.02, +12.38] |
| Top 5 | 43.2% | 51.7% | +8.57 points [−0.16, +17.62] |

| Draft year and position | Players | Most frequent wrong candidate's share before | After |
|---|---:|---:|---:|
| 2023 WR | 29 | 43.1% | 23.1% |
| 2024 WR | 16 | 43.8% | 16.3% |
| 2023 TE | 11 | 41.8% | 23.6% |
| 2024 TE | 7 | 34.3% | 34.3% |

WR AUC rose from .611 to .679 and TE AUC from .619 to .634. Several slices regressed. TE top 5 fell from 72.8% to 70.6%, single FLAT AUC fell from .549 to .514, and single HITCH AUC fell from .594 to .577. D8 had no eligible 2025 group and just two players who changed teams. It was motivated by D7 and used a smaller, related sample. Treat it as exploratory. The top-k intervals include losses, and transfer to a fully trained encoder or the combine remains unmeasured.

## Saved development checkpoint

After the pilot, I applied the same calibration procedure to the existing four-layer `work/models/recognizer.pt`. The separate `work/models/whitened_recognizer.pt` uses its original 37,392 training rows and inherits that checkpoint's per-player split, including the shared game contexts described above. All 58 encoder tensors and the input normalization statistics matched the source exactly. A check on 32 randomly chosen training routes verified that scoring routes individually or together produced the same calibrated embeddings within floating-point tolerance. The original validation routes remain unscored in this work.

## What to compare next

For the next planned full training comparison, keep the games, seed, training budget and probe draws identical. First compare the exact same encoder with and without whitening. Separately test balanced sampling, temporal pooling and the bundle loss one at a time. Keep the original holdout out of further exploratory tuning. Record any decision to change the final model before the one-shot test.

The [run instructions](src/README.md) describe each switch. Full aggregate reports are saved locally under `work/results/pilot_2026-12-24T131025.json` and `work/results/pilot_D8_2026-12-24T131350.json`. Both runs used uncommitted code based on `7d9b850`. D8 also records the source file hashes. The numerical results here apply to the short pilot fits only.
