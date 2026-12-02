# Transfer learning

DenseNet121 pré-entraîné sur ImageNet puis fine-tuné atteint 91,5 % ± 0,4 d'accuracy sur le test (moyenne sur
3 seeds). Si on se contente de réentraîner la dernière couche, on plafonne à 85,9 %. Le choix du backbone pèse
moins : MobileNetV2, 3 fois plus petit, fait 90,6 % ± 0,4 et s'entraîne 2,5 fois plus vite.

| Modèle | Accuracy test | F1 Shirt | Paramètres entraînés | Entraînement | Inférence |
|---|---|---|---|---|---|
| DenseNet121 fine-tuné | 91,5 % ± 0,4 (3 seeds) | 0,76 | 6,96 M | 4,8 min | 1,66 ms/image |
| MobileNetV2 fine-tuné | 90,6 % ± 0,4 (3 seeds) | 0,72 | 2,24 M | 1,9 min | 0,53 ms/image |
| MobileNetV2 gelé | 86,4 % | 0,59 | 12 810 | 0,7 min | 0,52 ms/image |
| DenseNet121 gelé | 85,9 % | 0,63 | 10 250 | 1,8 min | 1,49 ms/image |

Les temps sont mesurés sur une RTX 2060. Le tableau complet, avec les variantes de résolution, est dans
[`results/tableau_transfer.md`](results/tableau_transfer.md).

![Comparaison des modèles](figures/transfer/comparaison_modeles.png)

## 1. L'approche

Avec 5 600 images d'entraînement, on ne peut pas apprendre correctement tous les filtres d'un réseau profond.
Un réseau entraîné sur ImageNet (1,28 million de photos, 1 000 classes) a déjà des filtres génériques : bords,
coins et textures dans les premières couches, formes et morceaux d'objets plus loin. Ils servent aussi pour des
vêtements. On garde donc la partie convolutive du réseau (`features`) et on remplace seulement la dernière couche,
qui passe de 1 000 sorties à 10.

J'ai comparé deux façons de transférer. En feature extraction (`--mode frozen`), les poids du backbone sont gelés
et on n'entraîne que la nouvelle couche, soit 10 250 paramètres pour DenseNet. En fine-tuning (`--mode finetune`),
on commence pareil (3 époques, tête seule), puis on dégèle tout et on réentraîne les 6,96 M de paramètres pendant
8 époques avec un learning rate 10 fois plus faible.

Les deux backbones sont construits différemment. Dans DenseNet121 (Huang et al., 2017), chaque couche d'un bloc
reçoit les sorties de toutes les couches précédentes, ce qui permet d'avoir 121 couches pour 7 M de paramètres.
MobileNetV2 (Sandler et al., 2018) utilise des convolutions séparables en profondeur et des blocs « inverted
residual » ; il a été conçu pour tourner sur téléphone et n'a que 2,2 M de paramètres.

## 2. Choix d'implémentation

| Choix | Pourquoi |
|---|---|
| Images agrandies de 28x28 à 224x224 | Les réseaux ImageNet divisent la taille de l'image par 32 en 5 étapes. En 28x28, il resterait moins d'un pixel à la sortie de `features`. En 224, il reste une grille 7x7. |
| 1 canal dupliqué en 3 | La première convolution attend une image RGB. En copiant le niveau de gris sur les 3 canaux, le réseau voit une photo en noir et blanc. |
| Normalisation avec la moyenne et l'écart-type d'ImageNet | Les poids ont été appris sur des images normalisées de cette façon. Sans elle, les activations sortiraient de la plage habituelle du réseau. |
| Agrandissement fait batch par batch sur le GPU | Les 10 000 images en 3x224x224 float32 prendraient environ 6 Go en mémoire. En 28x28 uint8, elles prennent 8 Mo. |
| Phase 1 tête seule, puis phase 2 tout le réseau | La nouvelle couche part de poids aléatoires. Si on dégelait tout dès le début, ses gros gradients remonteraient dans le backbone et abîmeraient les poids pré-entraînés. |
| Learning rate 1e-3 en phase 1, 1e-4 en phase 2 | En phase 2, les poids du backbone sont déjà bons : un learning rate de 1e-3 les déplacerait trop. |
| BatchNorm du backbone figées pendant la phase gelée | Sinon leurs moyennes et variances seraient recalculées sur nos images alors que les poids qui suivent ne bougent pas. |
| AdamW (weight decay 1e-4) | Adam avec une décroissance des poids séparée du gradient, ce qui revient à une régularisation L2 légère. |
| OneCycleLR (montée sur 15 % des pas, puis descente) | La montée progressive évite un choc au moment du dégel, et la descente vers ~0 stabilise la fin de l'entraînement. |
| Label smoothing 0,1 | La cible vaut 0,91 pour la bonne classe et 0,01 pour les autres. Le modèle est moins catégorique sur les classes qui se ressemblent (Shirt, T-shirt, Pullover, Coat). |
| Augmentation : retournement horizontal et translation de ±2 px | Un vêtement retourné gauche-droite reste le même vêtement. Je n'ai pas mis de retournement vertical, parce qu'une chaussure à l'envers n'existe pas dans le test. |
| Précision mixte (float16) sur GPU | Environ 2 fois plus rapide, avec moins de mémoire. Entre float16 et float32, seules 3 prédictions sur 3 000 changent (91,93 % contre 91,83 %). |
| Meilleure époque choisie sur la validation | Le test (3 000 images) ne sert qu'à la mesure finale. Choisir l'époque sur le test reviendrait à garder le modèle qui a eu de la chance sur ces images. |
| PyTorch pour les deux backbones | Le premier MobileNetV2 du groupe était en Keras, avec un autre prétraitement (96x96, pixels dans [-1, 1]). En le réécrivant en PyTorch, les deux modèles suivent le même protocole et la comparaison est équitable. PyTorch utilise aussi le GPU sous Windows, ce que TensorFlow ne fait plus. |

## 3. Protocole

Les données viennent de `common.load_split()`, avec le même découpage que le reste du groupe : 5 600 images
d'entraînement, 1 400 de validation (les 20 % dernières lignes de `train.csv`) et 3 000 de test, stratifiées,
seed 42. D'une expérience à l'autre, une seule chose change (le mode, le backbone ou la résolution).

Les deux fine-tunings ont été relancés avec les seeds 42, 43 et 44. L'écart-type est d'environ 0,4 point, donc
une différence de moins de 0,8 point entre deux runs n'est pas significative.

Pour les temps, la 1re époque de chaque phase dure 30 à 75 s de plus que les autres, parce que cuDNN y teste ses
algorithmes de convolution. J'ai retiré ce coût fixe des temps comparés (fonction `train_time()` dans
`transfer_summary.py`). Les logs bruts sont dans `results/logs/`.

## 4. Analyse des résultats

### 4.1 Gelé contre fine-tuné

![Gelé contre fine-tuné](figures/transfer/courbes_gele_vs_finetune.png)

Le fine-tuning fait gagner 5,6 points à DenseNet (de 85,9 % à 91,5 %) et 4,2 points à MobileNetV2. Le nombre
d'erreurs tombe de 422 à 242 sur 3 000 images, soit 43 % de moins.

Avec le backbone gelé, les deux modèles plafonnent vers 86 % dès les époques 5 à 7, avec seulement un point d'écart
entre train et validation. Le modèle ne surapprend pas : une couche linéaire posée sur des features figées n'a
simplement pas assez de liberté pour mieux séparer les classes. Ces features ont été apprises sur des photos en
couleur avec du fond et des textures, très loin de nos silhouettes 28x28 en gris sur fond noir.

Dès le dégel, à l'époque 4, l'accuracy de validation passe de 83,6 % à 87,5 % en une époque, puis monte jusqu'à
92,4 % : les couches profondes s'adaptent aux vêtements. On remarque aussi qu'en mode gelé les deux backbones font
jeu égal (85,9 % et 86,4 %). DenseNet ne prend l'avantage qu'une fois fine-tuné.

### 4.2 DenseNet121 contre MobileNetV2

DenseNet121 fait mieux que MobileNetV2 sur chacune des 3 seeds (91,5 % ± 0,4 contre 90,6 % ± 0,4). L'écart est
petit, mais il va toujours dans le même sens. En échange, MobileNetV2 a 3,1 fois moins de paramètres, s'entraîne
2,5 fois plus vite et prédit 3 fois plus vite (0,53 ms par image contre 1,66).

Pour la meilleure accuracy, je garderais DenseNet121. Pour un déploiement, par exemple sur mobile ou pour classer
un gros catalogue, MobileNetV2 perd moins d'un point et coûte 3 fois moins cher à faire tourner.

### 4.3 Résolution d'entrée

![Résolution](figures/transfer/resolution.png)

| Entrée | Accuracy test | Entraînement | Grille en sortie de `features` |
|---|---|---|---|
| 64x64 | 89,6 % | 1,8 min | 2x2 |
| 112x112 | 91,1 % | 2,2 min | 3x3 |
| 224x224 | 91,9 % | 4,8 min | 7x7 |

De 64 à 112 px, on gagne 1,5 point. À 64 px, la grille finale ne fait plus que 2x2 et le réseau perd presque toute
l'information sur la position des formes. De 112 à 224 px, on ne gagne que 0,9 point pour 2,2 fois plus de temps,
et ces runs n'ont qu'une seed, donc l'écart est à la limite de la significativité. Les images d'origine font
28x28 : les agrandir davantage n'apporte aucun détail en plus, ça les met seulement à l'échelle que le réseau
connaît.

### 4.4 Où le modèle se trompe

![F1 par classe](figures/transfer/f1_par_classe.png)

Pour le meilleur modèle, 62 % des erreurs ont lieu entre T-shirt, Pullover, Coat et Shirt. Les confusions les
plus fréquentes sont T-shirt ↔ Shirt (24 dans chaque sens), Shirt → Coat (23) et Pullover → Shirt (20).

Shirt est la classe la plus difficile, avec un F1 de 0,76 et un rappel de 77 %. En 28x28, une chemise se
distingue d'un T-shirt ou d'un pull surtout par son col et ses boutons, qui tiennent sur 1 ou 2 pixels.
À l'inverse, Trouser, Bag et Sandal sont à 0,98-0,99 de F1, parce que leur silhouette ne ressemble à aucune autre.

Le fine-tuning aide surtout les classes difficiles : le F1 de Shirt passe de 0,63 à 0,76, alors que Trouser ne
gagne que 0,03 (de 0,96 à 0,99).

### 4.5 Grad-CAM

![Grad-CAM moyen par classe](figures/transfer/gradcam_tl_densenet121_finetune_moyenne_par_classe.png)

Grad-CAM (Selvaraju et al., 2017) pondère chaque carte de la dernière couche convolutive par le gradient moyen du
score de la classe prédite, puis superpose le résultat à l'image (`gradcam.py`).

En moyenne, 64 % de l'attention tombe sur le vêtement, alors qu'il ne couvre que 46,5 % de l'image, soit 1,4 fois
plus qu'une attention répartie uniformément. Le reste déborde surtout sur les bords du vêtement : la carte n'a que
7x7 cases et elle est agrandie en 28x28, ce qui la rend floue. Le modèle ne se sert donc pas du fond pour décider.

Les zones regardées sont celles qu'on utiliserait soi-même : l'espace entre les jambes pour Trouser, le bas
élastique pour Pullover, l'ouverture centrale pour Coat, la cheville et le talon pour Ankle boot, la semelle basse
pour Sneaker.

Sur les images mal classées, l'attention sur le vêtement est encore plus forte (71,6 %). Le modèle regarde au bon
endroit, mais l'image ne contient pas assez d'information pour trancher. Plusieurs des 10 erreurs les plus
confiantes sont ambiguës même pour nous : un « Shirt » à bretelles qui ressemble à une robe, un « Pullover » qui
ressemble à un débardeur. Fashion-MNIST a des erreurs d'étiquetage connues, qui expliquent une partie du plafond.

![Erreurs les plus confiantes](figures/transfer/gradcam_tl_densenet121_finetune_erreurs.png)

### 4.6 Lecture des courbes d'apprentissage

![Courbes DenseNet fine-tuné](figures/transfer/tl_densenet121_finetune_courbes.png)

La loss de train reste au-dessus de celle de validation parce que le label smoothing n'est appliqué qu'à
l'entraînement. Avec une cible à 0,91 / 0,01, la loss ne peut pas descendre sous l'entropie de la cible, qui vaut
0,50, et la loss de train finit à 0,57.

Au dégel (époque 4), l'accuracy de train chute de 84 % à 67 %. Pendant la phase 1, les BatchNorm du backbone
utilisaient les statistiques d'ImageNet. Une fois dégelées, elles normalisent avec les statistiques de chaque
batch, et la tête, apprise avec l'ancienne normalisation, met une époque à s'y faire. L'accuracy de validation,
elle, continue de monter (83,6 % puis 87,5 %).

En fin d'entraînement, le modèle fait 98,8 % en train et 92,5 % en validation : il surapprend un peu. La loss de
validation ne bouge plus depuis l'époque 6 et la meilleure époque est choisie sur la validation, donc ce
surapprentissage ne dégrade pas le résultat sur le test.

## 5. Limites

Les runs gelés et l'étude de résolution n'ont qu'une seed. Les conclusions qui reposent sur moins d'un point
d'écart sont donc à prendre avec prudence.

Le groupe travaille sur un sous-ensemble de 10 000 images, donc 5 600 pour l'entraînement. Avec les 60 000 images
de Fashion-MNIST, l'écart entre un CNN from scratch et le transfer learning serait probablement plus faible.
L'expérience « taille des données » du bloc Expériences mesure cet effet, et le script la prend en charge avec
`--train-fraction`.

Il manque encore la comparaison avec le CNN from scratch du groupe. Elle apparaîtra dans le tableau et les figures
quand `results/cnn_base.json` existera, en relançant `python transfer_summary.py`.

## 6. Reproduire

Avec un GPU CUDA (environ 25 min au total sur une RTX 2060) :

```
python transfer_learning.py                                   # DenseNet121 fine-tuné   -> tl_densenet121_finetune
python transfer_learning.py --mode frozen                     # DenseNet121 gelé        -> tl_densenet121_frozen
python transfer_learning.py --backbone mobilenet_v2           # MobileNetV2 fine-tuné   -> tl_mobilenet_v2_finetune
python transfer_learning.py --backbone mobilenet_v2 --mode frozen
python transfer_learning.py --img-size 112                    # idem avec --img-size 64
python transfer_learning.py --seed 43                         # répétitions (43 et 44, les deux backbones)
python gradcam.py                                             # Grad-CAM du DenseNet fine-tuné
python transfer_summary.py                                    # tableau + figures comparatives
```

`python transfer_learning.py --quick` vérifie en une minute que tout fonctionne, sans rien sauvegarder.

| Fichier | Contenu |
|---|---|
| `transfer_learning.py` | Chargement, prétraitement, modèles, entraînement en 2 phases, évaluation |
| `gradcam.py` | Cartes Grad-CAM et part de l'attention sur le vêtement |
| `transfer_summary.py` | Tableau comparatif et figures de synthèse |
| `results/tl_*.json` | Métriques de chaque run (format commun `common.save_results`) |
| `results/logs/` | Sortie console complète de chaque run |
| `figures/transfer/` | Courbes, matrices de confusion, comparaisons, Grad-CAM |
