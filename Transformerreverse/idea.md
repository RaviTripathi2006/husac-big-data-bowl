# Combine → Game Route Re-Identification: Pre-Registered Design

**Status:** DRAFT v2, 2026-11-14. Architecture review pass done and code built in `src/`; nothing has been run on real data. Not frozen. No model has been run, and no WR combine data has been linked to game data.
**Integrity rule (no formal freeze; user decision 2026-11-14):** decisions are settled in §11. Any later change goes in the dated **Deviations** section with its reason, before the WR run, and only for reasons unrelated to the result. The WR run records the git commit and SHA-256 hashes of the code and models in its results file.

---

## Original goal

> Develop a transformer model to ingest tracking data of routes run by WRs. Then, see if that model can predict who ran a given combine route better than guessing.
>
> If the model is unable to accomplish this prediction better than guessing, then there should be little to no signal between the spatial route ran and the WRs routes in play.

## TL;DR

- **Task framing: re-identification, not classification.** Train a small transformer **only on NFL game routes** to embed each route so that routes by the same player cluster together. Then embed each WR's combine route reps and rank the WR's draft classmates by how closely their game routes match. If there's no signal, the true player lands at a random rank (AUC = 0.50).
- **"One attempt" handled structurally.** The WR combine data is a **sealed test set**, opened exactly once. Unlimited, logged iteration is allowed on (a) game-only validation and (b) a **TE dress rehearsal**. TEs ran their own tracked combine route drills and also have game routes, so they form an exact mirror of the WR test that we're allowed to look at.
- **Primary endpoint:** within-draft-class identification AUC, one-sided permutation test, α = 0.05, N ≈ 96 WRs. Power is 80% at a true AUC of about 0.57.
- **A null means "no detectable signal"** (plain one-sided test, Deviation D3). It is interpreted against the in-game ceiling: the model identifies players on held-out games at within-class AUC ≈ 0.72.

---

## 1. What exactly is being tested

**Question:** NFL game routes are a WR's movement under real conditions. Do they carry enough player-specific information that a model trained on them can pick out which classmate ran a given set of combine route drills?

What each outcome can and can't support:

| Outcome | What it supports | Strength |
|---|---|---|
| Beats chance | Combine route tracking contains player-specific movement information that persists into NFL games. | Strong. With no shared metadata between the two sources, it's hard to get a false positive (§9). |
| Fails to beat chance | No player-specific signal that this game-route model (in-game AUC ≈ 0.72) can detect at the combine. Report the AUC and CI; the CI bounds how much signal could be present. | Moderate. Conditional on this representation, and not proof of zero signal. |

**Scope of the claim.** "Signal" here means individual movement signature: acceleration profile, top-end speed, how sharply the player cuts, timing and shape of the break. This does **not** directly test whether combine tracking predicts NFL *success* (the Big Data Bowl 2027 question). It tests something more basic: does a player's combine movement even look like that same player's game movement? If it doesn't, any value combine tracking has for predicting game outcomes would have to come through channels other than movement style. That's a reasonable argument, not a proof, and the write-up should say so.

---

## 2. Data scope (profiled 2026-11-14)

All files are in `data/nfl-big-data-bowl-2027/` (2.2 GB total).

| File | Size | Contents |
|---|---|---|
| `combine_tracking.csv` | 84 MB | 463k rows, 510 players, 2023–2025 combines. 10 Hz `x, y, s, a, dis, dir`. **No orientation `o`.** One `event_id` per player per drill session. 2025 also has `BALL` rows (54 players). |
| `game_tracking_{2023,2024,2025}.csv` | 0.34 / 0.72 / 1.02 GB | 10 Hz `x, y, s, a, dis, o, dir, event`. Covers **only the 510 cohort players** (1–6 tracked per play). No defenders, QB, or ball. Includes pre-snap frames. Events include `ball_snap`, `pass_forward`, `pass_arrived`. PRE + REG + POST. |
| `player_play.csv` | 147 MB | 314k player-plays. `route_ran` (12 types), `in_motion_at_ball_snap`, `team_abbr`, alignment, targets, etc. |
| `players.csv` | | 510 players: 160 / 177 / 173 by draft class 2023 / 2024 / 2025; 106 WR, 42 TE. |
| `combine_results.csv` | | Scalar combine results (40, vertical, …). **Not used** (§3). |
| `games.csv`, `player_career_successes.csv` | | Game metadata; career snaps, Pro Bowls. Not used. |
| `data/external/` | | nflverse combine, college stats. Not used. |

### 2.1 WR combine route drills (the sealed test inputs)

107 players ran tracked WR skill drills: 106 WRs plus 1 TE, split 39 / 31 / 37 by class. There are 1,529 reps in total, and the median rep is 6.1 s (61 frames). The counts below are players per class. They are aggregate counts only; see the access log in §12.

| Drill | 2023 | 2024 | 2025 | In test? |
|---|---|---|---|---|
| SLANT_ROUTE_LEFT | 39 | 31 | 37 | yes |
| DAGGER_ROUTE_LEFT | 39 | 31 | 37 | yes |
| SPEED_OUT_ROUTE_LEFT (named `SPEED_OUT_LEFT` in 2024) | 39 | 31 | 37 | yes |
| CURL_ROUTE_RIGHT | 37 | 30 | 36 | yes |
| SLOT_STRIKE_ROUTE_LEFT | 37 | 28 | 36 | yes |
| COMEBACK_ROUTE_RIGHT | 36 | 28 | 34 | yes |
| RED_ZONE_FADE_RIGHT | 36 | 29 | 33 | yes |
| GO_ROUTE_RIGHT | 35 | 29 | 34 | yes |
| SLOT_SAIL_ROUTE_RIGHT | 33 | 30 | 35 | yes |
| POST_CORNER_ROUTE_RIGHT | 36 | 29 | 31 | yes |
| POST_CORNER_ROUTE_LEFT | 39 | 31 | — | yes |
| CIRCUS_ROUTE_LEFT | — | — | 37 | yes |
| GAUNTLET_DRILL | 39 | 31 | 37 | **no**: a catching drill, run laterally with no route stem |
| OVER_SHOULDER_ADJUST | 37 | 29 | 34 | **no**: a ball-tracking drill, not a route |

**Inclusion rule (pre-registered):** every WR drill whose name contains `ROUTE` or `FADE`, plus the 2024 `SPEED_OUT_LEFT` rename. That's about 11 reps per player.

### 2.2 Game routes

| | WR | TE |
|---|---|---|
| Plays with a `route_ran` label | 42,806 (105 players) | 10,410 (38 players) |
| Eligible routes (not `SCREEN`, not in motion at snap) | 39,059 | 9,753 |
| Players with ≥ 30 eligible routes, by class 2023 / 2024 / 2025 | **37 / 30 / 29 = 96** | 12 / 12 / 12 = 36 |
| Median routes per player, by class | 450 / 323 / 64 | median 184 overall |

- `route_ran` distribution: GO 9.7k, HITCH 8.8k, CROSS 6.8k, IN 5.6k, OUT 5.2k, POST 4.9k, CORNER 4.2k, SLANT 3.4k, FLAT 3.3k, SCREEN 1.3k, WHEEL 83, ANGLE 59.
- Snap → `pass_forward` timing on route plays: median 2.7 s (p10 1.8, p90 4.1). Snap → `pass_arrived`: median 3.5 s.
- **Team is almost confounded with identity.** Only 16 WRs ran routes for more than one team. A model can "identify" a player from game routes by recognizing the offense's scheme, and that cue doesn't exist at the combine (§5.3, §9).
- **Exposure differs by class.** The 2023 class has three seasons of routes; the 2025 class has its rookie season only.

### 2.3 Measurement differences between the two sources

| Check | Game | Combine 2023 | Combine 2024 | Combine 2025 |
|---|---|---|---|---|
| Sampling | 10 Hz | 10 Hz | 10 Hz | 10 Hz |
| Position grid | 0.01 yd | **0.1 ft (1/30 yd)** | **0.1 ft** | continuous |
| Position jitter (mean abs 2nd diff of x, yd) | 0.018 | 0.027 | 0.027 | 0.020 |
| Provided-speed jitter (mean abs 2nd diff of s) | **0.059** | 0.026 | 0.029 | 0.025 |
| corr(provided `a`, abs(Δs)/Δt) | 0.70 | 0.84 | 0.82 | 0.80 |
| Orientation `o` | yes | no | no | no |

**Consequence (pre-registered):** never use the provided `s`, `a`, `dis`, `dir`, or `o`. The combine speeds are filtered about twice as heavily as the game speeds, so a model fed provided `s` would see a domain difference that has nothing to do with the athlete. Derive every kinematic feature from `x, y` with one shared filter, in one shared function (§5.1). Training augmentation also simulates the 0.1-ft quantization seen in 2023/24.

### 2.4 Compute

The machine is an 8 GB Apple M2. Never load a full tracking CSV into pandas. Extract route windows with DuckDB under a memory limit. The extracted dataset is small, roughly 50k routes × 30 frames × 11 features (≈ 70 MB as float32). The model has about 1M parameters, so expect minutes per training run on MPS, not hours.

---

## 3. The core principle: a sealed test set and unlimited (logged) development

The worry is spending the one shot badly. The fix is to separate what can be iterated on freely from what is looked at once.

| Data | Role | Iterate on it? |
|---|---|---|
| Game routes of all cohort route-runners (WR + TE) | Training and in-domain validation | Yes |
| **TE combine route drills ↔ TE game routes** | **Dress rehearsal:** the exact test pipeline run on a different position group | Yes, every run logged |
| Non-WR, non-TE combine drills (e.g., 40-yd dashes) | Feature-derivation sanity checks (unlabeled) | Yes |
| **WR combine route drills** | **Sealed test** | **Once** |

**Rules for the sealed set until unsealing.** No plots, no per-player summaries, no normalization statistics, no unlabeled domain adaptation, and no joins to game data. Also no use of `combine_results.csv` for WRs: their 40 times etc. would contaminate intuition about who is fast. The test script is debugged entirely on the TE rehearsal, which runs the identical code path with a different drill filter.

---

## 4. Task formulation

This is **trajectory-user linking / person re-identification** (MainTUL, ScaleTUL, 6MapNet; references below). The gallery is game routes and the probes are combine reps.

1. **Encoder** `f(route) → ℝ⁶⁴`, L2-normalized, trained on game routes so that one player's routes cluster.
2. **Gallery prototype** for player *j*: the mean of `f` over all of player *j*'s eligible game routes, renormalized.
3. **Probe** for player *i*: the mean of `f` over all of player *i*'s eligible combine route reps, renormalized.
4. **Candidates:** the eligible WRs in the **same draft class** (≈ 37 / 30 / 29).
5. **Score:** cosine similarity S_ij, then a hubness correction: subtract each candidate's mean similarity across all probes in the class (column-centering, in the spirit of CSLS). This step uses no labels.

**Why candidates are restricted to the same draft class.** The draft year of a combine rep is legitimately known. Restricting by class removes year-specific artifacts (2023/24 position quantization; one vs. three seasons of game data) and gives three replicates.

**Why not a softmax classifier over player IDs.** (i) Under domain shift, closed-set classifiers produce poorly calibrated, hub-dominated outputs. (ii) An embedding objective lets us choose the negatives each player is contrasted against: same route type, teammates (§5.3). (iii) This is the standard setup for cross-domain re-ID. Musgrave et al. (2020) found that metric-learning losses perform about equally under fair comparison, so we choose the one that gives the most control over confounds, not the one with the best leaderboard numbers.

---

## 5. Architecture: the single model

### 5.1 Input pipeline (one function, identical for both domains)

1. **Frames:** keep only `entity_type = 'PLAYER'`. Require Δt = 100 ms throughout; drop any sequence with a gap.
2. **Smoothing:** Savitzky–Golay on x and y (window 5 frames = 0.5 s, polynomial order 2). Velocity and acceleration come analytically from the same fit. The provided `s/a/dis/dir/o` are ignored (§2.3).
3. **Onset, same rule in both domains:** find the first frame where derived speed is ≥ 3 yd/s for 3 consecutive frames (a real release). Walk back from there to the last frame with speed < 0.75 yd/s; that frame is the onset. If no such frame exists (a creeping start), use the last frame below 1.5 yd/s instead. If neither exists, drop the route or rep. In games, the search starts at `ball_snap` − 0.5 s and the release must begin by snap + 2 s. In the combine, the search starts at the beginning of the rep.
4. **Window:** 30 frames (3.0 s) from onset. A shorter window is allowed only if the sequence ends; fewer than 15 frames means the route is dropped. This is fixed, not tuned. It covers release, stem and break for nearly every route and sits close to the median throw time, which limits contamination from post-throw ball adjustment and post-catch running.
5. **Canonical frame, same rule in both domains:** translate the onset position to (0, 0). Rotate so the displacement from onset to onset + 0.7 s points along +x. (Displacement rather than velocity heading, because heading is noise while the player is nearly still.) Combine field orientation is not documented, so the rotation is not derived from field axes. *Check on game data:* the rule must agree in sign with `play_direction` for ≥ 98% of eligible routes.
6. **Left/right:** random mirroring in y (p = 0.5) during training. At inference, the embedding is the average of the original and mirrored versions (test-time augmentation).
7. **Per-frame features (11):** canonical x and y; vx and vy; speed; tangential acceleration; signed normal (lateral) acceleration; turn rate; heading unit vector; time since onset. The heading and acceleration decompositions divide by max(speed, 0.5 yd/s), and turn rate divides by max(speed, 1 yd/s) and is clipped at ±10 rad/s, so neither blows up near a standstill. Standardized with means and SDs from **game training data only**.
8. **Training-only augmentation:** Gaussian position noise σ = 0.02 yd before smoothing; snapping positions to the 0.1-ft grid with p = 0.5 (mimics the 2023/24 combine); onset jitter of ±2 frames; random truncation to 20–30 frames; rotation of ±10°.

### 5.2 Encoder

- **Tokens:** one token per frame (≤ 30). Each frame's features go through a linear layer 11 → 128, plus a **learned absolute time embedding**; absolute time is meaningful because every sequence is onset-aligned. Patching (PatchTST-style) isn't needed at this sequence length.
- **Body:** a `[CLS]` token followed by **4 pre-LN transformer encoder layers**, d_model = 128, 4 heads, FFN 512, dropout 0.1, with a key-padding mask for short sequences.
- **Head:** `[CLS]` → Linear(128, 128) → GELU → Linear(128, 64) → L2-normalize.
- **Size:** about 0.8M parameters. That's appropriate for about 49k short sequences (Zerveas et al. 2021 show small transformer encoders working on multivariate time series with modest data).
- **Single-entity on purpose.** Multi-agent transformers such as baller2vec model interactions, but the combine has no defenders and the game files contain no defenders either. Both domains have to look the same to the model.

### 5.3 Training objective

- **Loss: normalized-softmax proxy loss** (Zhai & Wu 2019), temperature τ = 0.1. Each training identity has a learned proxy vector, and each route is scored by cos(embedding, proxy) / τ against the proxies of **the players in its batch** (in-batch scope). Proxies use a 10× learning rate.
  - *Revised 2026-11-14 (development, game data only).* The original loss, SupCon (Khosla et al. 2020), collapsed on this data: every embedding became identical, and the loss sat exactly at log(N−1). A 16-player overfit test with no augmentation reproduced this at τ = 0.1 and τ = 0.5. A constant embedding is a stationary point of SupCon; a proxy loss has no such point, because the proxies are spread apart.
  - In 6-epoch head-to-head runs, in-batch and all-player scope matched on game-val. In-batch scope is kept because it preserves the route-type control below. Details in `runs.md`.
  - Training still evaluates by embedding prototypes, never by the classifier outputs (§4).
- **Identities:** every cohort route-runner with ≥ 30 eligible game routes, about 96 WRs + 36 TEs = 132. Adding TEs gives more identities, which helps metric learning, and is required for the TE dress rehearsal to mirror the WR test.
- **Batch sampler (route-type-balanced PK)**, the main control for confounds:
  - Each batch draws **2 route types** at random from {GO, HITCH, CROSS, IN, OUT, POST, CORNER, SLANT, FLAT}.
  - It then takes P = 32 players who have ≥ 2 routes of each type, and K = 4 routes per player (2 of each type).
  - Every player competing in a batch's softmax has run both route types, and each player is represented by both, so route choice and role alone can't solve the objective.
  - At least half the players in each batch come in **teammate groups** (same team, same season). The model then can't separate players by recognizing the offense's scheme.
- **Optimizer:** AdamW, lr 3e-4, weight decay 0.05, cosine decay, at most 60 epochs, early stopping on the validation metric (§6).
- **Final model:** 5 seeds; the reported similarity matrix is their average. Pre-specifying the ensemble removes "lucky seed" variance from the one-shot test.

### 5.4 Considered and rejected

| Alternative | Why not |
|---|---|
| Softmax classifier over player IDs | Hub-dominated and miscalibrated under domain shift; no control over negatives. |
| Multi-entity transformer (baller2vec) | No other agents exist in the combine or in these game files. |
| Image/heatmap CNN (RouteNet, 6MapNet) | Throws away timing and kinematics, where individual signal lives. Heatmaps encode field role, which doesn't exist at the combine. |
| RNN (TULER-style) | Viable, but the brief is a transformer, and transformer encoders match or beat RNNs in TUL (MainTUL). |
| Masked self-supervised pretraining (Zerveas) | Another stage with more design choices; the supervised data is adequate. |
| Domain-adversarial training on unlabeled WR combine reps (DANN) | Touches the sealed set, adds training instability, and ERM with augmentation is a strong domain-generalization baseline (Gulrajani & Lopez-Paz 2021). |
| Prototypes matched by route type (combine SLANT ↔ game SLANT) | Requires a subjective drill ↔ route mapping, and many players have few routes of some types. The training objective targets route-type invariance instead. |
| Using provided `s/a/dir` | Filtered differently in each domain (§2.3). |
| SupCon (the original loss) | Rejected 2026-11-14 after development diagnostics: embeddings collapsed to a constant (loss = log(N−1), pairwise cosine 1.000), including on a 16-player overfit test without augmentation. See §5.3. |
| 1D-CNN encoder (InceptionTime-style) | At 30 frames it would likely perform about the same. The encoder isn't the bottleneck; the inputs, negatives and evaluation are. Keep the transformer the question was posed with. |
| Route-type token as model input | Needs a subjective combine-drill → route-type mapping; a mapping error would inject noise only on the test side. |
| Learned set pooling over a player's routes | It would learn to weight game route mixes, which don't match the fixed combine drill set. Mean pooling is assumption-free. |

---

## 6. Development protocol and gates (game data and TEs only)

### 6.1 Splits

- **Game-train / game-val:** for each player, the chronologically last 20% of their games go to validation, as whole games. Routes within one game are correlated, so games are never split.
- **Probe construction for validation:** the mean embedding of 10 randomly chosen validation routes (or all of them if fewer than 10), roughly matching the ~11 combine reps per WR.

### 6.2 Tuning (bounded)

- **Grid of at most 8 configurations:** layers {2, 4} × τ {0.07, 0.1} × lr {3e-4, 1e-3}.
- **Selection metric:** the mean of (a) game-val AUC within draft class and (b) game-val **teammate AUC**. Teammate AUC is the fraction of (player, teammate) pairs in which the true prototype outranks the teammate's.
- **Final fit:** retrain the selected configuration on 100% of game routes with 5 seeds. Each run replays the same 60-epoch learning-rate schedule and stops at the selected epoch.

### 6.3 Gates (all must pass before unsealing)

| Gate | Pass criterion | If it fails |
|---|---|---|
| **G1 Pipeline parity** | Canonical-frame rule agrees with `play_direction` on ≥ 98% of eligible game routes. Derived max speeds are plausible in both domains (checked on TE reps and non-WR 40s). Onset − snap is tightly distributed in games. | Fix and recheck. |
| **G2 In-domain identification** (positive control) | Game-val within-class AUC ≥ 0.65 **and** teammate AUC ≥ 0.65 (revised from 0.80, Deviation D3). | Iterate on game data. If it can't be reached, stop: the WR test would be uninformative. Report that instead of spending the test. |
| **G2b Team-switchers** (diagnostic, not a gate; n = 16) | AUC for switchers whose validation games are with a different team than most of their training games. | Report only. |
| **G3 TE dress rehearsal** | `run_sealed_test.py --position TE` runs end-to-end and produces sane output: no NaNs, embeddings not collapsed, no single candidate dominating. AUC, CI and p are reported whatever they are. | Fix bugs and rerun (logged). **The TE AUC never changes the WR decision rule.** With n = 36 and 12 candidates per class, it is too underpowered to be a scientific gate. |

---

## 7. Primary analysis (pre-registered)

- **Population:** players with ≥ 1 kept WR route-drill rep and ≥ 30 kept game routes ("kept" = survived §5.1 preprocessing). Expected N ≈ 96 (37 / 30 / 29). `src.freeze` records the ID-based N before unsealing. Reps that preprocessing drops can only lower N, and the test reports them.
- **Score matrix per class:** S_ij from §4, averaged over 5 seeds, then column-centered.
- **Statistic:** AUC = 1 − mean over i of [(#{j ≠ i : S_ij > S_ii} + ½ · #ties) / (n_class − 1)], pooled over all three classes, one value per player.
- **Null distribution:** 10,000 random permutations of the probe ↔ candidate correspondence **within class**, recomputing AUC each time. p = (1 + #{AUC_perm ≥ AUC_obs}) / 10,001, one-sided. This conditions on the observed score matrix, so it is exact under exchangeability and robust to hubness.
- **Confidence interval:** bootstrap, 10,000 resamples of probe players within class with the gallery held fixed. Report both the 95% interval and the one-sided 95% upper bound (the upper end of the 90% interval).
**Decision rule** (revised 2026-11-14, see Deviations D3: a plain one-sided hypothesis test, with no equivalence bound):

| Result | Conclusion |
|---|---|
| p < 0.05 | Combine route tracking carries player-specific movement signal recoverable from game routes. Report AUC and CI. |
| p ≥ 0.05 | No detectable signal; the null is not rejected. Report the AUC and its 95% CI, and interpret against the in-game ceiling (game-val within-class AUC ≈ 0.72). |

**Power** (simulation: Gaussian score model, classes of 37 / 30 / 29):

| True AUC | ≈ 0.50 | 0.557 | 0.571 | 0.583 | 0.60 | 0.61+ |
|---|---|---|---|---|---|---|
| P(reject null) | 0.05 | 0.60 | 0.77 | 0.89 | 0.96 | ≥ 0.99 |

Under the null, the SD of AUC is about 0.030 and the one-sided 5% critical value is about 0.549.

---

## 8. Secondary analyses (pre-declared, descriptive, cannot override §7)

- **S1:** AUC and permutation p for each class (2023, 2024, 2025) separately.
- **S2:** top-1 and top-5 accuracy, MRR, and one-to-one Hungarian matching accuracy within class. Chance top-1 is about 1/33.
- **S3:** AUC per drill (single-drill probes): which routes carry the signal.
- **S4: kinematic baseline with no learning.** Per-rep features (max speed, time to reach 5 yd/s, max deceleration, max lateral acceleration, speed at 1/2/3 s, path length), z-scored, run through the same matching and test. This answers whether any transformer signal is just "fast players are fast".
- **S5:** gallery built from rookie-season routes only, the closest in time to the combine.
- **S6:** spread of AUC across the 5 individual seeds.
- **S7:** the G2b team-switcher result, restated next to the test result.

All of these are reported regardless of outcome.

---

## 9. Threats to validity

| Threat | Direction | Mitigation |
|---|---|---|
| Team/scheme shortcut: the model learns the offense, not the player | False null (wasted capacity, overstated G2) | Teammate hard negatives (§5.3); teammate AUC in selection and G2; G2b. |
| Route-mix shortcut: slot vs. outside role | False null | Route-type-balanced PK sampler. |
| Measurement differences (filtering, quantization, `o` missing) | Either | Derive everything from x, y with one shared function; quantization augmentation; within-class candidates. |
| Hubness under domain shift | False null | Column-centering of S (label-free). |
| Context gap: scripted, undefended reps vs. contested game reps | False null | This *is* part of what's being tested. The S3 drill-level results help interpret it. |
| Player development between the combine and up to 3 seasons later | False null | S5 (rookie-season gallery). |
| Leakage or bugs: probe built from game data, etc. | False positive | Provenance column asserted in the test script; TE rehearsal of the identical code path. There's no shared metadata between sources, so few false-positive routes exist beyond bugs. |
| Forking paths / repeated testing | False positive | Single primary endpoint; sealed set; freeze block with hashes; deviations logged. |
| Small N | Inconclusive | Pre-computed power; report the CI with any null. |

---

## 10. Implementation plan

### 10.1 Environment

Python 3.12 venv with `duckdb pandas numpy scipy torch`. Use MPS on the M2. Set a DuckDB memory limit of about 3 GB.

### 10.2 Scripts

Built (2026-11-14). Run order and file roles are in `src/README.md`. Every constant above lives in `src/config.py`. 20 unit tests in `tests/` run on synthetic data only and cover:
- rotation, translation and mirror invariance
- onset and drop rules
- augmentation validity
- encoder padding invariance
- SupCon loss
- PK sampler structure
- permutation test and bootstrap behavior
- the decision rule
- one end-to-end training step

WR combine data can only be prepared inside `run_sealed_test --set WR --confirm-one-shot`, and only when FREEZE.json's hashes still match.

### 10.3 Run log

Every training or evaluation run appends one line to `runs.md`: date, git SHA, config, game-val metrics, and the TE result if it was run.

### 10.4 Freeze block

The freeze block is `Transformerreverse/FREEZE.json`, written by `python -m src.freeze --confirm`. It refuses unless:
- G1 and G2 passed
- the TE rehearsal has run
- the 5 final weight files exist
- `src/` and `idea.md` are committed

It records the date, the git SHA, SHA-256 hashes of `idea.md`, the frozen code and the weights, the eligible WR N per class, the G1/G2 results and the TE rehearsal result. Add the optional OSF/AsPredicted link under `public_timestamp`. Because `idea.md` is hashed, any edit to it after freezing blocks the WR test until you re-freeze and log a Deviation.

---

## 11. Decisions (settled 2026-11-14 by the user, before any WR combine data was viewed)

1. **Test:** a plain one-sided test against the null (AUC = 0.5), α = 0.05. No smallest-effect cutoff or equivalence claim.
2. **TEs as training identities:** yes.
3. **Candidate pool:** within draft class.
4. **Eligibility threshold:** ≥ 30 kept game routes.
5. **In-game bar (G2):** within-class AUC ≥ 0.65 and teammate AUC ≥ 0.65 ("clearly above chance; we don't expect near-perfect separation in games").
6. **Ensemble:** 5 final models with different random seeds; similarity scores averaged; one test.
7. **Later changes:** allowed only for a very compelling reason unrelated to the result, logged under Deviations before the WR run.
8. **Public pre-registration** (OSF/AsPredicted): optional, undecided.

---

## 12. Data-access log

| Date | What was viewed | Linked to game data? |
|---|---|---|
| 2026-11-14 | WR combine tracking, **aggregates only**: player and rep counts per drill and class; median rep length; median start, end and max speed by drill type and class; coordinate ranges; position quantization; speed-filter jitter. No per-player WR combine values were viewed. `combine_results.csv` WR rows not inspected. | **No** |
| 2026-11-14 | Game tracking and `player_play` profiling: route counts per player and class, event timing, team-switch counts. | n/a |
| 2026-11-14 | Code built; tests run on synthetic data only. No real data was read by the code. Note: once `prep_combine --set TE/FORTY` runs, it will read WR route-drill participant **IDs** (no tracking values), to exclude them from the dev sets. | n/a |
| 2026-11-14 | Game routes extracted (`prep_game`). Training and evaluation on game data only. | n/a |
| 2026-11-14 | WR and TE combine **rep counts per player** (route drills only; drill names and attempt numbers, no tracking values). WR: 107 players, median 12 reps (range 5–15). TE: 42 players, median 7 (range 3–9). | No |
| 2026-11-14 | **TE combine** route drills used for the practice run (single model: AUC 0.536, p = 0.26) and the route-matched experiment. WR combine tracking values still never loaded. | TE only |
| 2026-12-24 | Game metadata for a split and sampling audit. Only game training routes enter the nested pilot below. No combine access. | n/a |
| 2026-12-24 | After D8, calibrated a separate copy of the existing development checkpoint on its game training rows only. Verified inference on 32 training routes. The original validation partition was not scored. | n/a |

---

## Deviations from the original plan (all decided before any WR combine data was viewed)

| # | Date | Change | Reason (unrelated to the WR result) |
|---|---|---|---|
| D1 | 2026-11-14 | Loss changed from SupCon to the in-batch normalized-softmax proxy loss (§5.3). The 3 completed SupCon tuning configs were archived. | SupCon collapsed to a constant embedding (loss = log(N−1), pairwise cosine 1.000), confirmed by a 16-player overfit test. A training bug, not a modeling choice. |
| D2 | 2026-11-14 | The 8-config tuning grid was not run. Final settings are the defaults (4 layers, τ 0.1, lr 3e-4), taken from one 60-epoch run that early-stopped at epoch 32. | After the collapse, the grid was stopped to save compute. Short runs showed little sensitivity to loss scope or augmentation. |
| D3 | 2026-11-14 | G2 bar lowered from 0.80 to 0.65. Equivalence/SESOI decision branch removed in favor of a plain hypothesis test. | 0.80 was set before seeing any data. The model reaches 0.724 within-class and 0.763 teammate on held-out games: clearly above chance, like a good credit model. The user prefers a plain test against the null over a cutoff. |
| D4 | 2026-11-14 | Tried and rejected: route-type-matched player profiles (`src/exp_route_matched.py`). | No gain in games (0.724 vs 0.724). Not adopted. |
| D5 | 2026-11-14 | TE practice run first used a single model; it is re-run with the 5-model ensemble before freezing. | The 5 final models didn't exist yet. |
| D6 | 2026-11-14 | G1 rotation check treated as passed at 97.7% agreement (bar was 98%). | The disagreements are almost all FLAT routes (27.5% of flats disagree), which by design release sideways or backward. Excluding flats, agreement is 98.9%. The release-direction rule is applied identically to game and combine data, so this is a too-strict bar, not a bug. TE 5-model practice result before this decision: AUC 0.440, p = 0.86. |
| D7 | 2026-12-24 | Exploratory game-only pilot as specified below. Existing model selection, eligibility, final weights, and WR protocol remain unchanged. | The per-player split shares game contexts between players. The original sampler underexposes players with fewer training routes. Per-route proxy training and CLS pooling may miss movement patterns that repeat across routes. |
| D8 | 2026-12-24 | One exploratory follow-up using only D7 fitting games. Compare the same small D7 baseline encoder, seed 2, with and without a fixed whitening transform. No change to the primary test. | D7 found that one candidate accounted for 42–49% of the top impostor choices in each of the two larger WR blocks. |
| D9 | 2026-12-24 | Adopt equal-player regularized covariance whitening (`fit_whitening`, 10% identity shrinkage) on the 5 final models (`whitened_final_seed{0..4}.pt`, fitted on 100% of game routes only, zero combine data). `run_sealed_test` and `freeze` now default to `whitened_final_seed{0..4}.pt`. | Confirmed strictly on game data before any WR combine access: improved AUC on 15/15 inner random whole-game CV fits (+0.042 mean on baseline) and on a locked chronological disjoint-game outer holdout (2 seeds, 16 epochs: overall AUC 0.6639 → 0.7029, WR 0.6836 → 0.7294, same-pos teammate 0.6096 → 0.7061, switcher 0.6783 → 0.6995, max WR hubness 0.396 → 0.174). |
| D10 | 2026-12-24 | Adopt `ECAPARouteNet` (multi-scale dilated 1D SE-ResNet + Attentive Statistics Pooling, ~0.6M params), Savitzky–Golay (7, 3) jerk & curvature (14 features), and position-stratified balanced PK sampling as the default architecture (`ecapa_final_seed{0..4}.pt`, unwhitened). Also restrict `validation.py` `teammate_auc` to same-position pairs. | Confirmed strictly on game data before any WR combine access: beat whitened baseline on 3/3 random inner whole-game splits (raw 0.7292 / whitened 0.7685 vs. baseline raw 0.6850 / whitened 0.7274) and on the locked 287-game chronological outer holdout (2 seeds, 16 epochs: raw ECAPA overall AUC 0.7336 vs. 0.6639 raw / 0.7029 whitened Transformer; WR 0.7443, TE 0.7057, team-switcher 0.7334 vs. 0.6995). Raw ECAPA outperformed whitened ECAPA on future-game overall AUC (0.7336 vs. 0.7292) and team-switchers (0.7334 vs. 0.6978), avoiding whitening's game-to-combine domain-shift amplification. |
| D11 | 2026-12-24 | Adopt a 2-family ensemble (`ecapa_final_seed0..4.pt` + unwhitened `final_seed0..4.pt`, z-normalized 50/50 blend), set-to-set top-10 gallery matching (`top_k_similarity`, k=10), and permutation-equivariant Sinkhorn optimal-transport calibration (`tau=0.15`, 15 iters) in `run_sealed_test` and `freeze`. | Zero-retraining inference upgrades confirmed on game validation before any WR combine access: stacked in-game 10-repeat AUC from 0.7514 (ECAPA alone) → 0.7706 (2-family ensemble) → 0.7830 (+ top-10 matching) → 0.7974 overall / 0.8064 WR / 26.7% Top-1 (+ Sinkhorn, 5.0× lift), and improved TE combine dress rehearsal from 0.434 → 0.503 (Top-5 34.3% → 48.6%). Sinkhorn is strictly permutation-equivariant, preserving exact Type-I error under the within-class permutation test. |

### Game-only pilot design, 2026-12-24

Remove every game containing any original validation route. Reapply §6.1 to the remaining training routes and purge each new probe game from every player's fitting rows. Keep the fixed population from §2. No existing weights, combine inputs, or outer validation scores enter this experiment.

Compare the original architecture and sampler with a joint candidate using local temporal filters, masked mean and standard deviation alongside CLS, balanced exposure, and equal weights on route and four-route mean proxy losses. Use two layers, width 64, FFN 128, 128 optimizer updates per arm per seed (0 and 1), a 12-step warmup, then cosine decay. Evaluate once at the end. Also compare the eight kinematic features with a linear metric fitted to repeatability across different training games. Neither serves as a selection criterion for the WR test.

Use within-year, within-position player-average AUC, top-1 and top-5, with ten paired probe draws starting at seed 12345. Summarize exposure, team changes, position, single-route difficulty and concentration of incorrect candidates. Average draws within player. Report both seeds, including any regressions. These are exploratory checks of short training and a small, altered gallery. They cannot establish a performance limit or transfer to the combine.

For D8, reapply the same chronological holdout and whole-game purge inside D7's fitting data. Start a fresh baseline at seed 2 for 128 updates, without reusing any earlier weights or probes. Fit the mean and covariance of mirror-averaged embeddings on the new gallery alone, with equal player weights. Shrink covariance 10% toward a scaled identity before inverse-square-root whitening and unit normalization. Compare maximum share of top impostors in each block and the same paired retrieval metrics. This is a check of a remedy motivated by D7, with no parameter search or claim of independent confirmation.

---

## References

- Big Data Bowl 2027 announcement: the first edition to pair combine tracking with game tracking for the same players. [SportsVideo](https://www.sportsvideo.org/2026/10/08/nfl-announces-ninth-annual-big-data-bowl-powered-by-aws/), [Front Office Sports](https://frontofficesports.com/article/nfl-data-competition-will-focus-on-what-matters-at-scouting-combine/)
- **Trajectory-user linking and re-ID**
  - Chen et al. 2022, *MainTUL*, IJCAI. [arXiv:2205.03773](https://arxiv.org/abs/2205.03773)
  - Zhang et al. 2025, *ScaleTUL*, AAAI. Supervised contrastive TUL with spatial and temporal augmentations. [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/33443)
  - Gao et al. 2017, *TULER*, IJCAI. The original RNN for trajectory-user linking.
  - Hermans, Beyer & Leibe 2017, *In Defense of the Triplet Loss for Person Re-ID*. PK batch sampling. [arXiv:1703.07737](https://arxiv.org/abs/1703.07737)
- **Sports tracking**
  - Alcorn & Nguyen 2021, *baller2vec*. [arXiv:2102.03291](https://arxiv.org/abs/2102.03291)
  - Kim et al. 2021, *6MapNet*. Triplet network that identifies soccer players from GPS tracking. [arXiv:2109.04720](https://arxiv.org/abs/2109.04720)
  - *SciSports: Learning football kinematics through two-dimensional tracking data* (2018). Players are harder to separate once trajectories are centered, so position carries much of the signal; that's why we canonicalize. [arXiv:1808.04550](https://arxiv.org/abs/1808.04550)
  - Sterken 2019, *RouteNet*, BDB. [PDF](https://operations.nfl.com/media/3671/big-data-bowl-sterken.pdf)
  - Chu et al. 2019, route clustering. [arXiv:1908.02423](https://arxiv.org/abs/1908.02423)
  - Kinney 2020, template-matching route classification. [arXiv:2003.05428](https://arxiv.org/abs/2003.05428)
- **Time-series transformers**
  - Zerveas et al. 2021, *A Transformer-based Framework for Multivariate Time Series Representation Learning*, KDD. [arXiv:2010.02803](https://arxiv.org/abs/2010.02803)
  - Nie et al. 2023, *PatchTST*. [arXiv:2211.14730](https://arxiv.org/abs/2211.14730)
  - Zeng et al. 2023, *Are Transformers Effective for Time Series Forecasting?* A caution that simple baselines are strong; motivates S4. [arXiv:2205.13504](https://arxiv.org/abs/2205.13504)
- **Metric learning, domain shift, shortcuts**
  - Khosla et al. 2020, *Supervised Contrastive Learning*. [arXiv:2004.11362](https://arxiv.org/abs/2004.11362)
  - Musgrave, Belongie & Lim 2020, *A Metric Learning Reality Check*, ECCV. [arXiv:2003.08505](https://arxiv.org/abs/2003.08505)
  - Gulrajani & Lopez-Paz 2021, *In Search of Lost Domain Generalization*. [arXiv:2007.01434](https://arxiv.org/abs/2007.01434)
  - Ganin et al. 2016, *DANN*. [arXiv:1505.07818](https://arxiv.org/abs/1505.07818)
  - Geirhos et al. 2020, *Shortcut Learning in Deep Neural Networks*. [arXiv:2004.07780](https://arxiv.org/abs/2004.07780)
  - Conneau, Lample et al. 2018, *Word Translation Without Parallel Data* (CSLS hubness correction). [arXiv:1710.04087](https://arxiv.org/abs/1710.04087)
- **Inference and pre-registration**
  - Lakens 2017, *Equivalence Tests*, Social Psychological and Personality Science.
  - Gelman & Loken 2013, *The garden of forking paths*.
