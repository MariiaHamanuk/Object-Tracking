Baseline `holdout_vjepa_best` on 240 videos: AUC 71.89, P 76.97, NP 81.22, ORR 79.8, ORR_all 65.2

| variant | AUC (d [95% CI]) | P | NP | ORR | ORR_all | videos +/-/= | sign p |
|---|---|---|---|---|---|---|---|
| holdout_dinov2_best | 71.94 (+0.05 [-0.93, +1.05]) | 76.98 (+0.02 [-1.14, +1.20]) | 81.29 (+0.06 [-1.07, +1.22]) | 78.95 (-0.87 [-3.55, +1.85]) | 64.18 (-1.04 [-4.97, +3.08]) | 30/33/177 | 0.801 |

`*` = the 95% CI excludes 0. Videos +/-/=: AUC changed by more than the tolerance up/down, or not.
