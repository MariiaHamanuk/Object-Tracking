| tracker | type | published AUC | test AUC (n=280) | dev AUC | dev ORR | dev ORR_all | holdout AUC | holdout ORR | holdout ORR_all | holdout ORR by length 1-5 / 6-30 / 31-150 / >150 |
|---|---|---|---|---|---|---|---|---|---|---|
| mcitrack_l384 | video-level, Mamba hidden-state context | 76.6 | 76.6 | 65.7 | 80.9 | 64.2 | 78.4 | 87.0 | 73.3 | 92 / 86 / 73 / 40 |
| lorat_g378 | ViT + LoRA, DINOv2 backbone | 76.2 | 76.2 | 66.0 | 82.1 | 74.0 | 77.9 | 88.5 | 77.6 | 93 / 85 / 79 / 40 |
| mcitrack_b224 | video-level, Mamba hidden-state context | 75.3 | 75.3 | 66.1 | 77.7 | 65.4 | 76.9 | 85.8 | 76.0 | 90 / 84 / 64 / 60 |
| lorat_l378 | ViT + LoRA, DINOv2 backbone | 75.1 | 75.1 | 65.3 | 79.3 | 68.7 | 76.7 | 86.3 | 73.5 | 90 / 87 / 66 / 60 |
| samurai_l | SAM 2 + motion-aware memory (zero-shot) | 74.2 | 74.2 | 62.2 | 84.6 | 73.7 | 76.2 | 92.9 | 85.9 | 95 / 91 / 88 / 80 |
| odtrack_l | video-level, temporal token propagation | 74.0 | 74.0 | 64.4 | 79.7 | 63.7 | 75.5 | 86.8 | 71.8 | 90 / 87 / 75 / 60 |
| odtrack_b | video-level, temporal token propagation | 73.2 | 73.2 | 62.4 | 75.7 | 55.8 | 75.0 | 85.6 | 73.7 | 90 / 83 / 72 / 60 |
| lorat_b | ViT + LoRA, DINOv2 backbone | 71.7 | 71.7 | 60.8 | 72.0 | 53.7 | 73.5 | 82.1 | 69.6 | 89 / 81 / 53 / 40 |
| artrackv2_b256 | autoregressive trajectory | 71.6 | 71.4 | 58.1 | 63.0 | 38.9 | 73.6 | 71.9 | 57.3 | 76 / 71 / 56 / 50 |
| ostrack384 | same, 384 px input | 71.1 | 71.1 | 59.8 | 75.1 | 58.2 | 73.0 | 82.0 | 67.7 | 84 / 82 / 76 / 60 |
| samurai_bp | SAM 2 + motion-aware memory (zero-shot) | - | 70.6 | 54.0 | 82.7 | 50.1 | 73.4 | 88.5 | 79.3 | 92 / 85 / 79 / 80 |
| ostrack256 | one-stream ViT, local search (our base) | 69.1 | 69.1 | 56.5 | 66.5 | 42.2 | 71.2 | 76.0 | 59.8 | 84 / 72 / 53 / 60 |
| tomp101 | transformer model predictor | 68.5 | 68.5 | 56.1 | 74.0 | 48.9 | 70.6 | 78.9 | 65.4 | 87 / 73 / 56 / 33 |
| keeptrack | distractor association (target candidate matching) | 67.1 | 66.5 | 54.3 | 76.5 | 51.1 | 68.6 | 82.9 | 67.7 | 88 / 81 / 68 / 50 |
| superdimp_mu | + LTMU meta-updater (long-term) | 65.8 | 64.7 | 55.5 | 77.2 | 49.6 | 66.2 | 82.7 | 65.8 | 86 / 82 / 64 / 67 |
| superdimp | online discriminative model | 63.1 | 62.6 | 46.9 | 75.5 | 33.9 | 65.2 | 80.3 | 63.8 | 85 / 80 / 54 / 33 |
| dimp_ltmu | DiMP + LTMU: meta-updater + global re-detection | 60.5 | 59.7 | 52.2 | 75.6 | 55.6 | 60.9 | 80.6 | 66.7 | 82 / 80 / 77 / 50 |
| globaltrack | pure global search, no motion prior (long-term) | 52.1 | 52.1 | 42.0 | 80.9 | 60.6 | 53.8 | 85.3 | 68.9 | 82 / 88 / 100 / 67 |
