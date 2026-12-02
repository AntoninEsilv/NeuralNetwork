# NeuralNetwork
Projet de classification de Neural Network

Classification des 10 classes de Fashion-MNIST, sur un sous-ensemble de 10 000 images
(`dataset/fashion-mnist_test.csv`) pour limiter le temps de calcul.

## Fichiers

| Fichier | Rôle |
|---|---|
| `Separation.py` | Découpage commun : 70 % train / 30 % test, stratifié, seed 42 -> `dataset_split/` |
| `network.py` | CNN (Keras) entraîné from scratch |
| `transfer_learning.py` | Transfer learning DenseNet121 / MobileNetV2 pré-entraînés sur ImageNet (PyTorch) |
| `gradcam.py`, `transfer_summary.py` | Interprétation (Grad-CAM) et synthèse du transfer learning |
| `figures/` | Courbes d'apprentissage et matrices de confusion |

Les deux modèles utilisent le même découpage : 5 600 train / 1 400 validation / 3 000 test.

## Transfer learning

```
python Separation.py          # si dataset_split/ n'existe pas
python transfer_learning.py   # DenseNet121 fine-tuné, ~5 min sur RTX 2060 (--quick pour un test rapide)
```

Le DenseNet121 fine-tuné atteint 91,5 % ± 0,4 d'accuracy sur le test (3 seeds), contre 85,9 % quand on
n'entraîne que la dernière couche. MobileNetV2 fait 90,6 % ± 0,4 et s'entraîne 2,5 fois plus vite.
Shirt reste la classe la plus difficile. Les choix, l'analyse et toutes les commandes sont dans
[`transfer_learning.md`](transfer_learning.md).
