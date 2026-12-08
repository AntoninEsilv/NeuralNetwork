# Liste de tous les taux de Dropout testés

Valeurs testées (sur le CNN de base, 3 seeds `[42, 43, 44]`, max 30 époques, patience 5) : `0`, `0.1`, `0.2`, `0.3`, `0.4`, `0.5`, `0.6`, `0.7`.

| Taux de Dropout | Identifiant JSON | Val accuracy (moy ± std) | Test accuracy (moy ± std) | Macro F1 (seed 42) | Époques (seed 42) |
|---|---|---|---|---|---|
| 0 | `exp_regularisation_dropout_0` | 85.79% ± 1.80% | 84.92% ± 1.71% | 84.41% | 16 |
| 0.1 | `exp_regularisation_dropout_01` | 87.14% ± 1.32% | 85.99% ± 0.93% | 86.01% | 18 |
| 0.2 | `exp_regularisation_dropout_02` | 87.33% ± 0.80% | 86.27% ± 1.25% | 84.72% | 16 |
| 0.3 | `exp_regularisation_dropout_03` | 87.90% ± 0.55% | 86.53% ± 0.61% | 86.19% | 18 |
| 0.4 | `exp_regularisation_dropout_04` | 88.21% ± 0.40% | 86.21% ± 0.30% | 86.14% | 29 |
| 0.5 | `exp_regularisation_dropout_05` | 88.24% ± 0.36% | 86.73% ± 0.43% | 86.42% | 22 |
| 0.6 | `exp_regularisation_dropout_06` | 88.38% ± 0.23% | 86.73% ± 0.17% | 86.68% | 26 |
| 0.7 | `exp_regularisation_dropout_07` | 88.24% ± 0.46% | 86.31% ± 0.14% | 86.33% | 23 |

Meilleur taux sur la validation : **Dropout 0.6** (validation = 88.38% ± 0.23%, test = 86.73% ± 0.17%).

Figure associée : `figures/experiments/regularisation_dropout.png`.
