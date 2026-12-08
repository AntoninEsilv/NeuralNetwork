# Recherche par grille d'hyperparamètres (CNN amélioré)

Étape 1 : **32 combinaisons** évaluées sur la validation (seed 42, sans toucher au jeu de test).

## Top 5 des combinaisons confirmées sur 3 seeds (validation uniquement pour choisir)

| Rang | Combinaison | Val accuracy (moy ± std, 3 seeds) |
|---|---|---|
| 1 | `drop=0.5, l2=0.0001, Sans BN, Aug lvl3 (ajout)` | 88.86% ± 0.58% |
| 2 | `drop=0.5, l2=0, Sans BN, Aug lvl3 (ajout)` | 88.81% ± 0.30% |
| 3 | `drop=0.6, l2=0, Sans BN, Aug lvl3 (ajout)` | 88.64% ± 0.29% |
| 4 | `drop=0.6, l2=0, Sans BN, Sans aug` | 88.38% ± 0.23% |
| 5 | `drop=0.6, l2=0.0001, Sans BN, Sans aug` | 88.14% ± 0.58% |

**Combinaison retenue** : `drop=0.5, l2=0.0001, Sans BN, Aug lvl3 (ajout)` (validation = 88.86% ± 0.58%, test = 86.29% ± 0.15%).

## Toutes les combinaisons testées (étape 1, seed 42, triées par val_accuracy)

| # | Dropout | L2 | BatchNorm | Augmentation (ajout) | Val accuracy | Époques |
|---|---|---|---|---|---|---|
| 1 | 0.6 | 0 | Non | Aucune (5 600) | 88.64% | 26 |
| 2 | 0.6 | 0.0001 | Non | Aucune (5 600) | 88.64% | 26 |
| 3 | 0.5 | 0 | Non | Niveau 3 ajouté (11 200) | 88.57% | 22 |
| 4 | 0.5 | 0.0001 | Non | Niveau 3 ajouté (11 200) | 88.36% | 20 |
| 5 | 0.6 | 0 | Non | Niveau 3 ajouté (11 200) | 88.36% | 23 |
| 6 | 0.5 | 0.0001 | Non | Aucune (5 600) | 88.21% | 22 |
| 7 | 0 | 0.0001 | Oui | Aucune (5 600) | 88.14% | 30 |
| 8 | 0.3 | 0 | Non | Niveau 3 ajouté (11 200) | 87.93% | 17 |
| 9 | 0.3 | 0.0001 | Non | Niveau 3 ajouté (11 200) | 87.86% | 23 |
| 10 | 0.5 | 0 | Non | Aucune (5 600) | 87.86% | 22 |
| 11 | 0.6 | 0.0001 | Non | Niveau 3 ajouté (11 200) | 87.86% | 23 |
| 12 | 0.3 | 0.0001 | Non | Aucune (5 600) | 87.71% | 17 |
| 13 | 0 | 0 | Non | Niveau 3 ajouté (11 200) | 87.57% | 13 |
| 14 | 0.5 | 0.0001 | Oui | Niveau 3 ajouté (11 200) | 87.57% | 19 |
| 15 | 0.3 | 0 | Non | Aucune (5 600) | 87.43% | 18 |
| 16 | 0.6 | 0 | Oui | Niveau 3 ajouté (11 200) | 87.29% | 28 |
| 17 | 0 | 0 | Oui | Aucune (5 600) | 87.00% | 30 |
| 18 | 0.5 | 0.0001 | Oui | Aucune (5 600) | 87.00% | 17 |
| 19 | 0.5 | 0 | Oui | Niveau 3 ajouté (11 200) | 86.93% | 21 |
| 20 | 0 | 0.0001 | Non | Niveau 3 ajouté (11 200) | 86.86% | 14 |
| 21 | 0.3 | 0.0001 | Oui | Aucune (5 600) | 86.79% | 20 |
| 22 | 0.6 | 0 | Oui | Aucune (5 600) | 86.79% | 15 |
| 23 | 0.6 | 0.0001 | Oui | Aucune (5 600) | 86.71% | 19 |
| 24 | 0 | 0.0001 | Oui | Niveau 3 ajouté (11 200) | 86.14% | 15 |
| 25 | 0.6 | 0.0001 | Oui | Niveau 3 ajouté (11 200) | 86.14% | 12 |
| 26 | 0.5 | 0 | Oui | Aucune (5 600) | 86.07% | 17 |
| 27 | 0.3 | 0 | Oui | Niveau 3 ajouté (11 200) | 85.57% | 9 |
| 28 | 0 | 0 | Non | Aucune (5 600) | 85.50% | 16 |
| 29 | 0.3 | 0.0001 | Oui | Niveau 3 ajouté (11 200) | 85.43% | 9 |
| 30 | 0 | 0 | Oui | Niveau 3 ajouté (11 200) | 84.93% | 8 |
| 31 | 0 | 0.0001 | Non | Aucune (5 600) | 84.79% | 15 |
| 32 | 0.3 | 0 | Oui | Aucune (5 600) | 84.43% | 13 |
