# Tableau comparatif des modèles (jeu de test : 3 000 images)

| Nom | Modèle | Framework | Accuracy test | Macro F1 | Accuracy moyenne (seeds) | Paramètres | Temps d'entraînement (s) |
|---|---|---|---|---|---|---|---|
| exp_augmentation_flip | CNN avec augmentation : Flip horizontal | keras | 87.57% | 87.63% | 86.66% | 241 546 | 37 |
| exp_augmentation_aucune | CNN avec augmentation : Aucune | keras | 85.87% | 85.93% | 86.56% | 241 546 | 22 |
| exp_augmentation_translation | CNN avec augmentation : Flip + translation | keras | 84.37% | 84.31% | 84.39% | 241 546 | 56 |
| baseline_mlp | MLP 784-256-128-10 (pixels aplatis) | sklearn | 84.00% | 84.25% | — | 235 146 | 8 |
| baseline_logreg | Régression logistique (pixels aplatis, C=0.1) | sklearn | 83.37% | 83.32% | — | 7 850 | 2 |
| exp_augmentation_zoom_rotation | CNN avec augmentation : Flip + translation + zoom + rotation | keras | 82.37% | 82.35% | 82.19% | 241 546 | 52 |
