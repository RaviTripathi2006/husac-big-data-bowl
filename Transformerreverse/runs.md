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
| 2026-12-24T13:10:25 | 7d9b850d | pilot | pilot_2026-12-24T131025.json nested game training only, 128 updates per arm/seed, AUC kinematic8=0.6568 cross_game=0.6538 baseline_0=0.6300 temporal_0=0.6228 baseline_1=0.6178 temporal_1=0.6380 |
| 2026-12-24T13:13:50 | 7d9b850d | pilot | pilot_D8_2026-12-24T131350.json nested game training only, 128 updates per fit, AUC baseline_2=0.6133 whitened_2=0.6661 |
| 2026-12-24T13:15:09 | 7d9b850d | whiten | whitened_recognizer source=recognizer.pt sha256=428c4416d5dc7eeebae2d7f25efddbac49bedbeb0af795e16ad4c7b662102eba strict_games=False train_routes=37392 |
| 2026-12-24T15:51:47 | 7d9b850d | whiten | whitened_final_seed0 source=final_seed0.pt sha256=b39ae240e486aa10f4b7a2deab4932d762d0250784a2e35768d8f393759d27f1 final=True strict_games=False train_routes=47185 |
| 2026-12-24T15:52:40 | 7d9b850d | whiten | whitened_final_seed1 source=final_seed1.pt sha256=d932b5ebddae74ea526ca7930dbf40f1949a5c8e141f9290ed37e1f6fa966f44 final=True strict_games=False train_routes=47185 |
| 2026-12-24T15:53:32 | 7d9b850d | whiten | whitened_final_seed2 source=final_seed2.pt sha256=2d3a1d4f5d516525bd29661e3ccc58dadb5f2443e385ca6c5befce1e46bff42a final=True strict_games=False train_routes=47185 |
| 2026-12-24T15:54:24 | 7d9b850d | whiten | whitened_final_seed3 source=final_seed3.pt sha256=43ed0cbb5401d2263f8d93725013320ce53b1bfb160f1da2c10186437e6c55dd final=True strict_games=False train_routes=47185 |
| 2026-12-24T15:55:14 | 7d9b850d | whiten | whitened_final_seed4 source=final_seed4.pt sha256=94f4c2c3f7ea4344b8c1ab2e32661373657b89022335fbdbe5cec16ba97115bf final=True strict_games=False train_routes=47185 |
| 2026-12-24T15:56:45 | 7d9b850d | game_eval | game_eval_2026-12-24T155645.json work/models/whitened_recognizer.pt within=0.770 teammate=0.781 |
| 2026-12-24T15:57:38 | 7d9b850d | diagnostics | diagnostics_2026-12-24T155738.json work/models/recognizer.pt {'n_players': 113, 'chance_auc': 0.5, 'auc': 0.723423040931192, 'top1': 0.15132743362831858, 'top5': 0.5477876106194691, 'chance_top1': 0.053097345132743286, 'chance_top5': 0.26548672566371645} |
| 2026-12-24T15:58:31 | 7d9b850d | diagnostics | diagnostics_2026-12-24T155831.json work/models/whitened_recognizer.pt {'n_players': 113, 'chance_auc': 0.5, 'auc': 0.7556392635293431, 'top1': 0.21858407079646017, 'top5': 0.5982300884955751, 'chance_top1': 0.053097345132743286, 'chance_top5': 0.26548672566371645} |
| 2026-12-24T15:59:26 | 7d9b850d | sealed_test TE | AUC=0.376 p=0.9873 CI95=(0.289,0.466) -> NO DETECTABLE SIGNAL: cannot reject the null (report the AUC and its confidence interval) |
| 2026-12-24T17:47:46 | 7d9b850d | train | ecapa_recognizer [proxy/batch]: best_epoch=19 within=0.790 teammate=0.658 emb_cos=0.149 loss=2.341/chance 3.466 |
| 2026-12-24T17:49:51 | 7d9b850d | diagnostics | diagnostics_2026-12-24T174951.json work/models/ecapa_recognizer.pt {'n_players': 113, 'chance_auc': 0.5, 'auc': 0.7513784013085364, 'top1': 0.19115044247787608, 'top5': 0.5946902654867255, 'chance_top1': 0.053097345132743286, 'chance_top5': 0.26548672566371645} |
| 2026-12-24T18:51:53 | 7d9b850d | train | ecapa_final_seed0 [proxy/batch]: epochs=19 |
| 2026-12-24T19:08:03 | 7d9b850d | train | ecapa_final_seed1 [proxy/batch]: epochs=19 |
| 2026-12-24T19:23:59 | 7d9b850d | train | ecapa_final_seed2 [proxy/batch]: epochs=19 |
| 2026-12-24T19:39:47 | 7d9b850d | train | ecapa_final_seed3 [proxy/batch]: epochs=19 |
| 2026-12-24T19:57:21 | 7d9b850d | train | ecapa_final_seed4 [proxy/batch]: epochs=19 |
| 2026-12-24T19:58:51 | 7d9b850d | sealed_test TE | AUC=0.434 p=0.8872 CI95=(0.338,0.531) -> NO DETECTABLE SIGNAL: cannot reject the null (report the AUC and its confidence interval) |
| 2026-12-24T23:05:10 | 7d9b850d | sealed_test TE | AUC=0.503 p=0.4792 CI95=(0.397,0.610) -> NO DETECTABLE SIGNAL: cannot reject the null (report the AUC and its confidence interval) |
