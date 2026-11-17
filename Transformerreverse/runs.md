# Run log

| when | git | what | details |
|---|---|---|---|
| 2026-11-14T11:51:20 | f22e24e1 | prep_game | kept=47433 drops={'kept': 47433, 'no_release': 1114, 'no_rest_before_release': 10, 'no_displacement': 1} players>=30=132 |
| 2026-11-14T11:53:27 | f22e24e1 | train | smoke_L4: best_epoch=2 within=0.640 teammate=0.712 |
| 2026-11-14T12:07:32 | f22e24e1 | train | tune_L2_tau0.07_lr0.0003_s0: best_epoch=15 within=0.692 teammate=0.742 |
| 2026-11-14T12:24:51 | f22e24e1 | train | tune_L2_tau0.07_lr0.001_s0: best_epoch=22 within=0.684 teammate=0.749 |
| 2026-11-14T12:35:32 | f22e24e1 | train | tune_L2_tau0.1_lr0.0003_s0: best_epoch=11 within=0.695 teammate=0.747 |
| 2026-11-14T12:47:16 | f22e24e1 | diagnostics | SupCon embedding collapse confirmed: 16-player no-aug overfit test pins loss at log(N-1), pairwise cos=1.000 at tau 0.1 and 0.5. Game-val within AUC: untrained 0.614, 8-kin 0.610, 8-kin within-route-type 0.639, raw input 0.617, best tuned 0.695. In-batch proxy softmax avoids full collapse (cos 0.97) but no held-out gain on 16 players. G2 (0.80) will fail as configured. |
| 2026-11-14T12:53:23 | f22e24e1 | train | objfix_proxy_batch [proxy/batch]: best_epoch=2 within=0.679 teammate=0.721 emb_cos=0.786 loss=3.374/chance 3.466 |
| 2026-11-14T12:57:16 | f22e24e1 | train | objfix_proxy_all [proxy/all]: best_epoch=5 within=0.678 teammate=0.721 emb_cos=0.755 loss=4.624/chance 4.883 |
| 2026-11-14T13:01:05 | f22e24e1 | train | objfix_proxy_batch_noaug [proxy/batch, no-aug]: best_epoch=6 within=0.685 teammate=0.760 emb_cos=0.463 loss=2.875/chance 3.466 |
| 2026-11-14T13:38:39 | f22e24e1 | train | recognizer [proxy/batch]: best_epoch=32 within=0.724 teammate=0.763 emb_cos=0.233 loss=2.763/chance 3.466 |
| 2026-11-14T13:41:17 | f22e24e1 | sealed_test TE | AUC=0.536 p=0.2564 CI95=(0.439,0.632) -> INCONCLUSIVE |
| 2026-11-14T13:57:16 | f22e24e1 | exp_route_matched | games within AUC blended=0.724 matched=0.724 (coverage 93%) |
| 2026-11-14T13:59:14 | f22e24e1 | exp_route_matched | games within AUC blended=0.724 matched=0.724 (coverage 93%) |
| 2026-11-14T13:59:23 | f22e24e1 | exp_route_matched | TE combine AUC blended=0.536 (p=0.256) matched=0.442 (p=0.856) |
| 2026-11-14T14:26:15 | f22e24e1 | train | final_seed0 [proxy/batch]: epochs=32 |
| 2026-11-14T14:45:02 | f22e24e1 | train | final_seed1 [proxy/batch]: epochs=32 |
| 2026-11-14T15:04:13 | f22e24e1 | train | final_seed2 [proxy/batch]: epochs=32 |
| 2026-11-14T15:23:42 | f22e24e1 | train | final_seed3 [proxy/batch]: epochs=32 |
| 2026-11-14T15:43:05 | f22e24e1 | train | final_seed4 [proxy/batch]: epochs=32 |
| 2026-11-14T15:43:57 | f22e24e1 | dev_eval | G1=FAIL G2=PASS within=0.724 teammate=0.763 switcher=0.556 (n=15) |
| 2026-11-14T15:44:51 | f22e24e1 | sealed_test TE | AUC=0.440 p=0.8605 CI95=(0.338,0.545) -> NO DETECTABLE SIGNAL: cannot reject the null (report the AUC and its confidence interval) |
