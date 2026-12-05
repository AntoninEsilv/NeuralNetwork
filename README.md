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
| exp_augmentation_flip | CNN avec augmentation : Flip horizontal | keras | 86.66% ± 0.82% | 3 | 87.63% | 241 546 | 37 |
| exp_augmentation_aucune | CNN avec augmentation : Aucune | keras | 86.56% ± 0.60% | 3 | 85.93% | 241 546 | 22 |
| cnn_noyau_5x5 | CNN variante : Noyau 5x5 (same) | keras | 86.47% | 1 | 86.55% | 1 061 258 | 69 |
| tl_mobilenet_v2_frozen | mobilenet_v2 pré-entraîné ImageNet, backbone gelé, 224x224 | pytorch | 86.43% | 1 | 86.32% | 2 236 682 | 52 |
| cnn_etroit | CNN variante : Étroit (16-32-64) | keras | 86.33% | 1 | 86.30% | 98 442 | 22 |
| cnn_2blocs | CNN variante : 2 blocs (32-64) | keras | 86.23% | 1 | 86.18% | 1 011 466 | 20 |
| cnn_base | CNN 3 conv (32/64/128) + Dense 128 + Dropout 0.3 | keras | 86.10% | 1 | 86.19% | 241 546 | 32 |
| tl_densenet121_frozen | densenet121 pré-entraîné ImageNet, backbone gelé, 224x224 | pytorch | 85.93% | 1 | 86.06% | 6 964 106 | 114 |
| exp_augmentation_translation | CNN avec augmentation : Flip + translation | keras | 84.39% ± 0.27% | 3 | 84.31% | 241 546 | 56 |
| baseline_mlp | MLP 784-256-128-10 (pixels aplatis) | sklearn | 84.00% | 1 | 84.25% | 235 146 | 8 |
| cnn_gap | CNN variante : GlobalAvgPool (32-64-128) | keras | 83.60% | 1 | 83.64% | 93 962 | 35 |
| baseline_logreg | Régression logistique (pixels aplatis, C=0.1) | sklearn | 83.37% | 1 | 83.32% | 7 850 | 2 |
| exp_augmentation_zoom_rotation | CNN avec augmentation : Flip + translation + zoom + rotation | keras | 82.19% ± 0.49% | 3 | 82.35% | 241 546 | 52 |

Accuracy test : moyenne ± écart-type sur les seeds quand le modèle a été entraîné plusieurs fois (colonne Runs), sinon le run unique (seed 42). Macro F1 : run seed 42.

Les runs répétés (`_seed43`, `_seed44`) sont regroupés avec leur run principal. L'expérience sur la
taille des données (`exp_datasize_*`) est hors classement : c'est un même modèle entraîné sur
10 %, 25 %, 50 % et 100 % du train (voir `results/tableau_taille_donnees.md`) :

| Images d'entraînement | DenseNet121 fine-tuné | CNN de base |
|---|---|---|
| 560 (10 %) | 81,2 % ± 0,5 | |
| 1 400 (25 %) | 87,4 % ± 0,2 | |
| 2 800 (50 %) | 89,6 % ± 0,3 | |
| 5 600 (100 %) | 91,5 % ± 0,4 | 86,1 % |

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
    (1 400 images), DenseNet121 (87,4 %) fait déjà mieux que le CNN entraîné sur 100 %.
- **L'augmentation de données** n'aide pas dans notre configuration (moyennes sur 3 seeds) : le
  flip horizontal est neutre (86,7 % contre 86,6 %), et les translations, zooms et rotations
  font baisser le score (84,4 % puis 82,2 %). Deux raisons :
  - les objets du dataset sont toujours centrés et à la même échelle : déplacer ou tourner
    l'image crée des cas qui n'existent pas dans le test ;
  - les modèles augmentés apprennent plus lentement : ils atteignent la limite de 30 époques
    alors que leur accuracy de validation progresse encore. Avec plus d'époques, l'écart se
    réduirait probablement.
- *(à compléter)* Résultats des autres expériences (régularisation, optimiseurs).
- Dans tous les modèles, la classe **Shirt** reste la plus difficile, confondue avec
  T-shirt/top, Pullover et Coat, ce qu'annonçait déjà l'analyse exploratoire. Même DenseNet n'en
  reconnaît que 77 % (231 sur 300).
