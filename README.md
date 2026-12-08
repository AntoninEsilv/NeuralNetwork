# Classification Fashion-MNIST : CNN, transfer learning et expériences

Projet de deep learning (ESILV, groupe de 4) : classer automatiquement des images de vêtements
en 10 catégories, et comparer trois approches :

1. un **CNN entraîné from scratch** (Keras) ;
2. du **transfer learning** depuis ImageNet (DenseNet121 et MobileNetV2, PyTorch) ;
3. des **expériences** pour améliorer et expliquer les résultats (augmentation, régularisation,
   optimiseurs, taille des données).

Deux modèles sans convolution (régression logistique, MLP) servent de **référence** pour mesurer
ce qu'apportent les convolutions.

## Dataset

[Fashion-MNIST](https://www.kaggle.com/datasets/zalando-research/fashionmnist) (Zalando Research) :
images de vêtements de 28×28 pixels en niveaux de gris, 10 classes.

| Label | Classe | Label | Classe |
|---|---|---|---|
| 0 | T-shirt/top | 5 | Sandal |
| 1 | Trouser | 6 | Shirt |
| 2 | Pullover | 7 | Sneaker |
| 3 | Dress | 8 | Bag |
| 4 | Coat | 9 | Ankle boot |

On utilise le fichier `fashion-mnist_test.csv` de Kaggle (**10 000 images**, 1 000 par classe),
découpé une fois pour toutes, de façon identique pour tous les modèles :

| Ensemble | Images | Rôle |
|---|---|---|
| Train | 5 600 | apprentissage des poids |
| Validation | 1 400 | choix des hyperparamètres et de l'époque (early stopping) |
| Test | 3 000 | évaluation finale uniquement |

- `Separation.py` : split 70 / 30 **stratifié** (seed 42) -> `dataset_split/train.csv` et `test.csv`.
- `common.load_split()` : les 20 % finaux de `train.csv` servent de validation
  (comme `validation_split=0.20` de Keras).

Points clés de l'analyse exploratoire (`eda.py`) :

- classes parfaitement équilibrées : l'accuracy est une métrique pertinente ;
- 50 % des pixels sont du fond noir, et les objets sont centrés ;
- les hauts (**T-shirt/top, Pullover, Coat, Shirt**) ont des silhouettes moyennes très proches
  (corrélation jusqu'à 0,96 entre Coat et Shirt) : ce seront les classes difficiles ;
- aucune valeur manquante et un seul doublon exact (une image présente à la fois en validation
  et en test, sans impact mesurable).

## Structure du dépôt

```
├── common.py              # module commun : load_split(), save_results(), plot_history(), plot_confusion()
├── Separation.py          # split 70/30 stratifié du CSV
├── dataset/               # CSV source (10 000 images)
├── dataset_split/         # train.csv (7 000) / test.csv (3 000)
├── eda.py                 # analyse exploratoire
├── baseline.py            # régression logistique + MLP (sans convolution)
├── network.py             # CNN from scratch (Keras)
├── cnn_variants.py        # variantes d'architecture du CNN
├── transfer_learning.py   # DenseNet121 et MobileNetV2 (PyTorch)
├── transfer_summary.py    # synthèse du transfer learning
├── gradcam.py             # zones de l'image utilisées par le modèle
├── exp_utils.py           # outils communs aux expériences
├── exp_*.py               # expériences (augmentation, régularisation, optimiseurs, taille des données...)
├── compare_results.py     # tableau et graphiques comparatifs de tous les modèles
├── results/               # un JSON par entraînement + tableau_comparatif.md
├── figures/               # eda/ baseline/ cnn/ transfer/ experiments/ comparaison/
└── models/                # poids entraînés (non versionnés)
```

## Reproduire les résultats

Depuis la racine du dépôt, dans cet ordre :

```sh
pip install -r requirements.txt   # pour PyTorch avec GPU : voir https://pytorch.org/get-started/locally/

python Separation.py              # 1. découpage train / test
python eda.py                     # 2. analyse exploratoire        -> figures/eda/
python baseline.py                # 3. références sans convolution -> results/baseline_*.json
python network.py                 # 4. CNN from scratch            -> results/cnn_*.json
python cnn_variants.py
python transfer_learning.py       # 5. transfer learning (GPU conseillé) -> results/tl_*.json
python transfer_summary.py
python gradcam.py
python exp_augmentation.py        # 6. expériences                 -> results/exp_*.json
python exp_regularisation.py
python exp_optimiseurs.py
python exp_taille_donnees.py
python exp_cnn_ameliore.py
python compare_results.py         # 7. comparaison finale          -> results/tableau_comparatif.md
```

Toutes les graines aléatoires sont fixées à 42 (`common.set_seed()`).

## Résultats

Tableau généré par `compare_results.py` (jeu de test : 3 000 images), trié par accuracy :

| Nom | Modèle | Framework | Accuracy test | Runs | Macro F1 (seed 42) | Paramètres | Temps d'entraînement (s) |
|---|---|---|---|---|---|---|---|
| tl_densenet121_finetune | densenet121 pré-entraîné ImageNet, fine-tuning complet, 224x224 | pytorch | 91.53% ± 0.40% | 3 | 91.94% | 6 964 106 | 316 |
| tl_densenet121_finetune_112px | densenet121 pré-entraîné ImageNet, fine-tuning complet, 112x112 | pytorch | 91.07% | 1 | 91.09% | 6 964 106 | 162 |
| tl_mobilenet_v2_finetune | mobilenet_v2 pré-entraîné ImageNet, fine-tuning complet, 224x224 | pytorch | 90.64% ± 0.35% | 3 | 90.35% | 2 236 682 | 177 |
| tl_densenet121_finetune_64px | densenet121 pré-entraîné ImageNet, fine-tuning complet, 64x64 | pytorch | 89.63% | 1 | 89.59% | 6 964 106 | 185 |
| cnn_1bloc | CNN variante : 1 bloc (32) | keras | 87.00% | 1 | 87.03% | 2 770 634 | 55 |
| cnn_large | CNN variante : Large (64-128-256) | keras | 86.73% | 1 | 86.80% | 665 994 | 64 |
| exp_regularisation_dropout_06 | CNN - Dropout 0.6 | keras | 86.73% ± 0.17% | 3 | 86.68% | 241 546 | 33 |
| exp_regularisation_dropout_05 | CNN - Dropout 0.5 | keras | 86.73% ± 0.43% | 3 | 86.42% | 241 546 | 29 |
| exp_regularisation_early_stopping_non | CNN - Sans early stopping | keras | 86.71% ± 0.27% | 3 | 86.43% | 241 546 | 47 |
| exp_augmentation_zoom_rotation | CNN avec augmentation (ajout) : Flip + translation + zoom + rotation | keras | 86.56% ± 0.05% | 3 | 86.38% | 241 546 | 43 |
| exp_optimiseurs_adam | CNN - Adam | keras | 86.56% ± 0.60% | 3 | 85.93% | 241 546 | 11 |
| exp_optimiseurs_adam_lr_0.001 | CNN - Adam lr=0.001 | keras | 86.56% ± 0.60% | 3 | 85.93% | 241 546 | 11 |
| exp_augmentation_aucune | CNN avec augmentation (ajout) : Aucune | keras | 86.53% ± 0.61% | 3 | 86.19% | 241 546 | 25 |
| exp_regularisation_dropout_03 | CNN - Dropout 0.3 | keras | 86.53% ± 0.61% | 3 | 86.19% | 241 546 | 21 |
| exp_regularisation_batchnorm_non | CNN - Sans BatchNorm | keras | 86.53% ± 0.61% | 3 | 86.19% | 241 546 | 21 |
| exp_regularisation_early_stopping_oui | CNN - Early stopping | keras | 86.53% ± 0.61% | 3 | 86.19% | 241 546 | 21 |
| exp_regularisation_l2_0 | CNN - L2 0 | keras | 86.53% ± 0.61% | 3 | 86.19% | 241 546 | 21 |
| exp_optimiseurs_adamw | CNN - AdamW | keras | 86.53% ± 1.03% | 3 | 85.34% | 241 546 | 11 |
| exp_augmentation_flip_remplacement | CNN avec augmentation (remplacement) : Flip horizontal | keras | 86.48% ± 0.93% | 3 | 85.39% | 241 546 | 28 |
| cnn_noyau_5x5 | CNN variante : Noyau 5x5 (same) | keras | 86.47% | 1 | 86.55% | 1 061 258 | 69 |
| tl_mobilenet_v2_frozen | mobilenet_v2 pré-entraîné ImageNet, backbone gelé, 224x224 | pytorch | 86.43% | 1 | 86.32% | 2 236 682 | 52 |
| exp_augmentation_translation | CNN avec augmentation (ajout) : Flip + translation | keras | 86.39% ± 0.27% | 3 | 86.29% | 241 546 | 45 |
| exp_optimiseurs_rmsprop | CNN - RMSprop | keras | 86.37% ± 0.29% | 3 | 85.97% | 241 546 | 14 |
| exp_regularisation_l2_1e-4 | CNN - L2 1e-4 | keras | 86.36% ± 0.58% | 3 | 85.71% | 241 546 | 23 |
| cnn_etroit | CNN variante : Étroit (16-32-64) | keras | 86.33% | 1 | 86.30% | 98 442 | 22 |
| exp_regularisation_dropout_07 | CNN - Dropout 0.7 | keras | 86.31% ± 0.14% | 3 | 86.33% | 241 546 | 29 |
| exp_cnn_ameliore | CNN amélioré (drop=0.5, l2=0.0001, Sans BN, Aug lvl3 (ajout)) | keras | 86.29% ± 0.15% | 3 | 86.41% | 241 546 | 54 |
| exp_regularisation_dropout_02 | CNN - Dropout 0.2 | keras | 86.27% ± 1.25% | 3 | 84.72% | 241 546 | 19 |
| cnn_2blocs | CNN variante : 2 blocs (32-64) | keras | 86.23% | 1 | 86.18% | 1 011 466 | 20 |
| exp_regularisation_dropout_04 | CNN - Dropout 0.4 | keras | 86.21% ± 0.30% | 3 | 86.14% | 241 546 | 34 |
| cnn_base | CNN 3 conv (32/64/128) + Dense 128 + Dropout 0.3 | keras | 86.10% | 1 | 86.19% | 241 546 | 32 |
| exp_regularisation_dropout_01 | CNN - Dropout 0.1 | keras | 85.99% ± 0.93% | 3 | 86.01% | 241 546 | 25 |
| exp_augmentation_flip | CNN avec augmentation (ajout) : Flip horizontal | keras | 85.97% ± 0.48% | 3 | 86.32% | 241 546 | 50 |
| tl_densenet121_frozen | densenet121 pré-entraîné ImageNet, backbone gelé, 224x224 | pytorch | 85.93% | 1 | 86.06% | 6 964 106 | 114 |
| exp_regularisation_l2_1e-3 | CNN - L2 1e-3 | keras | 85.69% ± 1.03% | 3 | 86.63% | 241 546 | 42 |
| exp_regularisation_dropout_0 | CNN - Dropout 0 | keras | 84.92% ± 1.71% | 3 | 84.41% | 241 546 | 21 |
| exp_augmentation_translation_remplacement | CNN avec augmentation (remplacement) : Flip + translation | keras | 84.90% ± 0.54% | 3 | 85.47% | 241 546 | 46 |
| exp_regularisation_batchnorm_oui | CNN - Avec BatchNorm | keras | 84.82% ± 0.80% | 3 | 84.06% | 242 218 | 30 |
| baseline_mlp | MLP 784-256-128-10 (pixels aplatis) | sklearn | 84.00% | 1 | 84.25% | 235 146 | 8 |
| exp_optimiseurs_adam_lr_0.0001 | CNN - Adam lr=0.0001 | keras | 83.78% ± 0.39% | 3 | 83.40% | 241 546 | 20 |
| cnn_gap | CNN variante : GlobalAvgPool (32-64-128) | keras | 83.60% | 1 | 83.64% | 93 962 | 35 |
| baseline_logreg | Régression logistique (pixels aplatis, C=0.1) | sklearn | 83.37% | 1 | 83.32% | 7 850 | 2 |
| exp_augmentation_zoom_rotation_remplacement | CNN avec augmentation (remplacement) : Flip + translation + zoom + rotation | keras | 82.99% ± 0.22% | 3 | 82.82% | 241 546 | 52 |
| exp_optimiseurs_adam_lr_0.01 | CNN - Adam lr=0.01 | keras | 82.86% ± 0.95% | 3 | 83.39% | 241 546 | 10 |
| exp_optimiseurs_sgd_momentum | CNN - SGD + momentum 0.9 | keras | 79.51% ± 0.46% | 3 | 78.69% | 241 546 | 19 |
| exp_optimiseurs_sgd | CNN - SGD | keras | 57.06% ± 6.23% | 3 | 47.16% | 241 546 | 18 |

Accuracy test : moyenne ± écart-type sur les seeds quand le modèle a été entraîné plusieurs fois (colonne Runs), sinon le run unique (seed 42). Macro F1 : run seed 42.

Les cinq lignes à 86,53 % ± 0,61 (`exp_regularisation_dropout_03`, `_l2_0`, `_batchnorm_non`,
`_early_stopping_oui`, `exp_augmentation_aucune`) sont le même modèle : le CNN de base, qui sert de
référence à chaque expérience. Il diffère de `cnn_base` seulement par l'early stopping (30 époques max et
patience 5 au lieu de 20 et 3) et par les 3 seeds.

Les runs répétés (`_seed43`, `_seed44`) sont regroupés avec leur run principal. L'expérience sur la
taille des données (`exp_datasize_*`) est hors classement : c'est un même modèle entraîné sur
10 %, 25 %, 50 % et 100 % du train (voir `results/tableau_taille_donnees.md`) :

| Images d'entraînement | DenseNet121 fine-tuné | CNN de base | Écart |
|---|---|---|---|
| 560 (10 %) | 81,2 % ± 0,5 | 78,2 % ± 1,3 | 3,0 points |
| 1 400 (25 %) | 87,4 % ± 0,2 | 82,8 % ± 0,7 | 4,6 points |
| 2 800 (50 %) | 89,6 % ± 0,3 | 84,4 % ± 1,0 | 5,2 points |
| 5 600 (100 %) | 91,5 % ± 0,4 | 86,5 % ± 0,4 | 5,0 points |

> Pour mettre à jour : relancer `python compare_results.py` et recopier `results/tableau_comparatif.md`.

Transfer learning (détail dans [`transfer_learning.md`](transfer_learning.md) et `results/tableau_transfer.md`) :
**DenseNet121 fine-tuné : 91,5 % ± 0,4** sur 3 seeds (91,9 % avec la seed 42), MobileNetV2 fine-tuné :
90,6 % ± 0,4, et seulement 85,9 % pour DenseNet121 quand on n'entraîne que la dernière couche.

Figures de synthèse : `figures/comparaison/accuracy.png`, `f1_par_classe.png`,
`accuracy_vs_parametres.png`.

## Conclusions

- **Sans convolution**, on plafonne autour de 83-84 % (régression logistique 83,4 %, MLP 84,0 %) :
  un modèle qui reçoit l'image « à plat » ne sait pas quels pixels sont voisins.
- **Le CNN de base** (86,1 %) gagne 2 points sur le MLP, à nombre de paramètres comparable
  (~240 000). Les **variantes d'architecture** restent toutes entre 86,2 % et 87,0 % : ces écarts
  sont du même ordre que la variation d'une seed à l'autre (environ ± 0,7 point), donc
  l'architecture compte peu ici. Seule exception, le **GlobalAveragePooling** (83,6 %) : il
  résume chaque carte de caractéristiques par une moyenne et perd la position des motifs, alors
  que les objets sont toujours centrés et que la position est une information utile.
- **Le transfer learning** est le meilleur choix : DenseNet121 fine-tuné atteint 91,5 % ± 0,4,
  soit +5,4 points sur le CNN de base, malgré l'écart de domaine (photos couleur ImageNet contre
  petites images grises 28×28). Il faut en revanche ~29 fois plus de paramètres et un GPU.
  - **Le fine-tuning est indispensable** : avec le réseau gelé (seule la dernière couche
    apprend), DenseNet121 (85,9 %) et MobileNetV2 (86,4 %) ne font pas mieux que le CNN. Les
    caractéristiques apprises sur ImageNet ne suffisent pas telles quelles pour nos images.
  - **Agrandir les images aide** : 89,6 % en 64×64, 91,1 % en 112×112, 91,9 % en 224×224
    (run seed 42).
  - **Avec peu de données, il reste devant** : entraîné sur seulement 25 % du train
    (1 400 images), DenseNet121 (87,4 %) fait déjà mieux que le CNN entraîné sur 100 % (86,5 %).
    L'écart ne se referme pas quand les données augmentent : 3 points à 560 images, puis environ
    5 points à partir de 2 800.
- **Les expériences sur le CNN** (3 seeds, choix sur la validation) montrent les résultats suivants :
  - **Optimiseur** : Adam, AdamW et RMSprop font jeu égal (86,4 à 86,6 %). SGD sans momentum
    n'a pas convergé en 30 époques (57 %), et le momentum ne le remonte qu'à 79,5 %. Le learning
    rate compte davantage : 1e-3 est le bon réglage, 1e-2 oscille (82,9 %) et 1e-4 apprend trop
    lentement (83,8 %, encore en progression à la 30e époque).
  - **Régularisation et liste complète des Dropouts** (`0`, `0.1`, `0.2`, `0.3`, `0.4`, `0.5`,
    `0.6`, `0.7` dans [`results/liste_dropouts.md`](results/liste_dropouts.md) et
    `figures/experiments/regularisation_dropout.png`) : supprimer le Dropout (`0`) fait chuter
    l'accuracy à 84,9 % ± 1,7 % (surapprentissage rapide). Monter progressivement le Dropout
    améliore la validation et réduit la variance jusqu'à **0.6** (88,38 % val, **86,73 % ± 0,17 %**
    test) ; à 0.7 l'accuracy redescend légèrement (86,31 %). L2 et BatchNorm n'améliorent pas
    le CNN seul (BatchNorm à 84,82 % ± 0,80 %, instable avec Dropout). Sans early stopping, la loss
    de validation remonte mais l'accuracy reste proche (86,71 %).
  - **Augmentation (ajout vs remplacement)** : le remplacement à la volée des 5 600 images dégrade
    fortement la performance dès qu'on ajoute translation et zoom/rotation (82,99 % test), car le
    modèle ne voit plus d'images centrées comme au test. En **ajoutant** 5 600 images déformées aux
    5 600 images originales (11 200 au total), on évite cette chute et l'augmentation niveau 3
    (flip + translation + zoom + rotation) atteint **88,05 % val** et **86,56 % ± 0,05 % test**
    avec une stabilité nettement meilleure.
  - **CNN amélioré (grid search de combinaisons)** : l'exploration de **32 combinaisons**
    (`Dropout` × `L2` × `BatchNorm` × `Augmentation ajoutée`, confirmées sur 3 seeds pour le Top 5
    dans [`results/tableau_hyperparametres.md`](results/tableau_hyperparametres.md) et
    `figures/experiments/grid_search_hyperparametres.png`) sélectionne
    `drop=0.5, l2=1e-4, Sans BN, Aug lvl3 (ajout)` sur la validation (**88,86 % ± 0,58 %** vs
    87,90 % pour la base), soit **86,29 % ± 0,15 %** sur le test (macro F1 = 86,41 %, devant
    `cnn_base` à 86,10 % / 86,19 %). Sur ce petit dataset de 5 600 images, on confirme donc que les
    réglages restent dans une plage de ~86–87 % : pour franchir le cap des 91 %, il faut des
    caractéristiques pré-entraînées (transfer learning).
- Dans tous les modèles, la classe **Shirt** reste la plus difficile, confondue avec
  T-shirt/top, Pullover et Coat, ce qu'annonçait déjà l'analyse exploratoire. Même DenseNet n'en
  reconnaît que 77 % (231 sur 300).
