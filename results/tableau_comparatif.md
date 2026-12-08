# Tableau comparatif des modèles (jeu de test : 3 000 images)

| Nom | Modèle | Framework | Accuracy test | Runs | Macro F1 (seed 42) | Paramètres | Temps d'entraînement (s) |
|---|---|---|---|---|---|---|---|
| tl_densenet121_finetune | densenet121 pré-entraîné ImageNet, fine-tuning complet, 224x224 | pytorch | 91.53% ± 0.40% | 3 | 91.94% | 6 964 106 | 316 |
| tl_densenet121_finetune_112px | densenet121 pré-entraîné ImageNet, fine-tuning complet, 112x112 | pytorch | 91.07% | 1 | 91.09% | 6 964 106 | 162 |
| tl_mobilenet_v2_finetune | mobilenet_v2 pré-entraîné ImageNet, fine-tuning complet, 224x224 | pytorch | 90.64% ± 0.35% | 3 | 90.35% | 2 236 682 | 177 |
| tl_densenet121_finetune_64px | densenet121 pré-entraîné ImageNet, fine-tuning complet, 64x64 | pytorch | 89.63% | 1 | 89.59% | 6 964 106 | 185 |
| cnn_1bloc | CNN variante : 1 bloc (32) | keras | 87.00% | 1 | 87.03% | 2 770 634 | 55 |
| cnn_large | CNN variante : Large (64-128-256) | keras | 86.73% | 1 | 86.80% | 665 994 | 64 |
| exp_optimiseurs_adam_lr_0.001 | CNN - Adam lr=0.001 | keras | 86.56% ± 0.60% | 3 | 85.93% | 241 546 | 11 |
| exp_optimiseurs_adam | CNN - Adam | keras | 86.56% ± 0.60% | 3 | 85.93% | 241 546 | 11 |
| exp_optimiseurs_adamw | CNN - AdamW | keras | 86.53% ± 1.03% | 3 | 85.34% | 241 546 | 11 |
| exp_regularisation_l2_0 | CNN - L2 0 | keras | 86.52% ± 0.44% | 3 | 86.67% | 241 546 | 6 |
| exp_augmentation_aucune | CNN avec augmentation : Aucune | keras | 86.52% ± 0.44% | 3 | 86.67% | 241 546 | 8 |
| exp_regularisation_early_stopping_oui | CNN - Early stopping | keras | 86.52% ± 0.44% | 3 | 86.67% | 241 546 | 6 |
| exp_regularisation_dropout_03 | CNN - Dropout 0.3 | keras | 86.52% ± 0.44% | 3 | 86.67% | 241 546 | 8 |
| exp_regularisation_batchnorm_non | CNN - Sans BatchNorm | keras | 86.52% ± 0.44% | 3 | 86.67% | 241 546 | 6 |
| cnn_noyau_5x5 | CNN variante : Noyau 5x5 (same) | keras | 86.47% | 1 | 86.55% | 1 061 258 | 69 |
| tl_mobilenet_v2_frozen | mobilenet_v2 pré-entraîné ImageNet, backbone gelé, 224x224 | pytorch | 86.43% | 1 | 86.32% | 2 236 682 | 52 |
| exp_regularisation_early_stopping_non | CNN - Sans early stopping | keras | 86.39% ± 0.14% | 3 | 86.39% | 241 546 | 9 |
| exp_optimiseurs_rmsprop | CNN - RMSprop | keras | 86.37% ± 0.29% | 3 | 85.97% | 241 546 | 14 |
| cnn_etroit | CNN variante : Étroit (16-32-64) | keras | 86.33% | 1 | 86.30% | 98 442 | 22 |
| exp_regularisation_l2_1e-4 | CNN - L2 1e-4 | keras | 86.29% ± 0.22% | 3 | 86.11% | 241 546 | 7 |
| cnn_2blocs | CNN variante : 2 blocs (32-64) | keras | 86.23% | 1 | 86.18% | 1 011 466 | 20 |
| exp_augmentation_flip | CNN avec augmentation : Flip horizontal | keras | 86.20% ± 0.97% | 3 | 85.18% | 241 546 | 6 |
| cnn_base | CNN 3 conv (32/64/128) + Dense 128 + Dropout 0.3 | keras | 86.10% | 1 | 86.19% | 241 546 | 32 |
| exp_regularisation_dropout_05 | CNN - Dropout 0.5 | keras | 86.07% ± 0.90% | 3 | 85.33% | 241 546 | 7 |
| exp_regularisation_l2_1e-3 | CNN - L2 1e-3 | keras | 85.94% ± 0.34% | 3 | 85.79% | 241 546 | 6 |
| tl_densenet121_frozen | densenet121 pré-entraîné ImageNet, backbone gelé, 224x224 | pytorch | 85.93% | 1 | 86.06% | 6 964 106 | 114 |
| exp_cnn_ameliore | CNN amélioré | keras | 85.82% ± 0.33% | 3 | 85.64% | 241 546 | 5 |
| exp_regularisation_batchnorm_oui | CNN - Avec BatchNorm | keras | 85.62% ± 1.14% | 3 | 85.81% | 242 218 | 10 |
| exp_augmentation_translation | CNN avec augmentation : Flip + translation | keras | 85.50% ± 1.13% | 3 | 86.61% | 241 546 | 20 |
| exp_regularisation_dropout_0 | CNN - Dropout 0 | keras | 85.39% ± 0.34% | 3 | 85.05% | 241 546 | 5 |
| exp_augmentation_zoom_rotation | CNN avec augmentation : Flip + translation + zoom + rotation | keras | 84.18% ± 0.47% | 3 | 84.15% | 241 546 | 24 |
| baseline_mlp | MLP 784-256-128-10 (pixels aplatis) | sklearn | 84.00% | 1 | 84.25% | 235 146 | 8 |
| exp_optimiseurs_adam_lr_0.0001 | CNN - Adam lr=0.0001 | keras | 83.78% ± 0.39% | 3 | 83.40% | 241 546 | 20 |
| cnn_gap | CNN variante : GlobalAvgPool (32-64-128) | keras | 83.60% | 1 | 83.64% | 93 962 | 35 |
| baseline_logreg | Régression logistique (pixels aplatis, C=0.1) | sklearn | 83.37% | 1 | 83.32% | 7 850 | 2 |
| exp_optimiseurs_adam_lr_0.01 | CNN - Adam lr=0.01 | keras | 82.86% ± 0.95% | 3 | 83.39% | 241 546 | 10 |
| exp_optimiseurs_sgd_momentum | CNN - SGD + momentum 0.9 | keras | 79.51% ± 0.46% | 3 | 78.69% | 241 546 | 19 |
| exp_optimiseurs_sgd | CNN - SGD | keras | 57.06% ± 6.23% | 3 | 47.16% | 241 546 | 18 |

Accuracy test : moyenne ± écart-type sur les seeds quand le modèle a été entraîné plusieurs fois (colonne Runs), sinon le run unique (seed 42). Macro F1 : run seed 42.
