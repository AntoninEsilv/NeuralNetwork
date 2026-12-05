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

| Nom | Modèle | Framework | Accuracy test | Macro F1 | Accuracy moyenne (seeds) | Paramètres | Temps d'entraînement (s) |
|---|---|---|---|---|---|---|---|
| exp_augmentation_flip | CNN avec augmentation : Flip horizontal | keras | 87.57% | 87.63% | 86.66% | 241 546 | 37 |
| exp_augmentation_aucune | CNN avec augmentation : Aucune | keras | 85.87% | 85.93% | 86.56% | 241 546 | 22 |
| baseline_mlp | MLP 784-256-128-10 (pixels aplatis) | sklearn | 85.40% | 85.32% | — | 235 146 | 5 |
| exp_augmentation_translation | CNN avec augmentation : Flip + translation | keras | 84.37% | 84.31% | 84.39% | 241 546 | 56 |
| baseline_logreg | Régression logistique (pixels aplatis, C=0.1) | sklearn | 83.37% | 83.32% | — | 7 850 | 1 |
| exp_augmentation_zoom_rotation | CNN avec augmentation : Flip + translation + zoom + rotation | keras | 82.37% | 82.35% | 82.19% | 241 546 | 52 |

« Accuracy test » = run avec la seed 42 ; « Accuracy moyenne (seeds) » = moyenne sur les seeds
42, 43 et 44, plus fiable pour comparer les expériences entre elles.

> Tableau à mettre à jour une fois tous les modèles au format commun :
> relancer `python compare_results.py` et recopier `results/tableau_comparatif.md`.

Transfer learning (détail dans [`transfer_learning.md`](transfer_learning.md) et `results/tableau_transfer.md`) :
**DenseNet121 fine-tuné : 91,5 % ± 0,4** sur 3 seeds (91,9 % avec la seed 42), MobileNetV2 fine-tuné :
90,6 % ± 0,4, et seulement 85,9 % pour DenseNet121 quand on n'entraîne que la dernière couche.

Figures de synthèse : `figures/comparaison/accuracy.png`, `f1_par_classe.png`,
`accuracy_vs_parametres.png`.

## Conclusions

- **Sans convolution**, on plafonne autour de 83-85 % : un modèle qui reçoit l'image « à plat »
  ne sait pas quels pixels sont voisins.
- **Le CNN de base** (86,6 %) ne gagne qu'environ 1 point sur le MLP (85,4 %), à nombre de
  paramètres comparable (~240 000) : avec 5 600 images centrées sur fond noir, la structure
  spatiale apporte peu à ce stade. *(à confirmer avec les variantes du CNN)*
- **Le transfer learning** (DenseNet121 fine-tuné, 91,5 % ± 0,4) est le meilleur modèle : +4,9 points sur le CNN,
  malgré l'écart de domaine (photos couleur ImageNet contre petites images grises 28×28), mais
  avec ~29 fois plus de paramètres et un GPU nécessaire.
- **L'augmentation de données** n'aide pas dans notre configuration : le flip horizontal est
  neutre (86,7 % contre 86,6 % en moyenne sur 3 seeds), et les translations, zooms et rotations
  font baisser le score (84,4 % puis 82,2 %). Deux raisons :
  - les objets du dataset sont toujours centrés et à la même échelle : déplacer ou tourner
    l'image crée des cas qui n'existent pas dans le test ;
  - les modèles augmentés apprennent plus lentement : ils atteignent la limite de 30 époques
    alors que leur accuracy de validation progresse encore. Avec plus d'époques, l'écart se
    réduirait probablement.
- *(à compléter)* Résultats des autres expériences (régularisation, optimiseurs, taille des données).
- Dans tous les modèles, la classe **Shirt** reste la plus difficile, confondue avec
  T-shirt/top, Pullover et Coat, ce qu'annonçait déjà l'analyse exploratoire. Même DenseNet n'en
  reconnaît que 77 % (231 sur 300).
