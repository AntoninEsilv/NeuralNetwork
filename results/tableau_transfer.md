| Modèle | Accuracy test (seed 42) | Moyenne ± écart-type (seeds) | Macro F1 | F1 Shirt | Paramètres entraînés | Paramètres totaux | Temps d'entraînement (hors calibrage) | Inférence | Meilleure époque |
|---|---|---|---|---|---|---|---|---|---|
| DenseNet121 fine-tuning (`tl_densenet121_finetune`) | 91.93% | 91.53% ± 0.40% (n=3) | 0.9194 | 0.7636 | 6 964 106 | 6 964 106 | 286 s | 1.66 ms/image | 11/11 |
| DenseNet121 fine-tuning 112px (`tl_densenet121_finetune_112px`) | 91.07% |  | 0.9109 | 0.7422 | 6 964 106 | 6 964 106 | 132 s | 0.68 ms/image | 10/11 |
| MobileNetV2 fine-tuning (`tl_mobilenet_v2_finetune`) | 90.27% | 90.64% ± 0.35% (n=3) | 0.9035 | 0.7170 | 2 236 682 | 2 236 682 | 111 s | 0.53 ms/image | 10/11 |
| DenseNet121 fine-tuning 64px (`tl_densenet121_finetune_64px`) | 89.63% |  | 0.8959 | 0.7119 | 6 964 106 | 6 964 106 | 108 s | 0.69 ms/image | 11/11 |
| MobileNetV2 gelé (`tl_mobilenet_v2_frozen`) | 86.43% |  | 0.8632 | 0.5936 | 12 810 | 2 236 682 | 40 s | 0.52 ms/image | 7/10 |
| CNN from scratch (`cnn_base`) | 86.10% |  | 0.8619 | 0.6196 | 241 546 | 241 546 | 32 s |  |  |
| DenseNet121 gelé (`tl_densenet121_frozen`) | 85.93% |  | 0.8606 | 0.6279 | 10 250 | 6 964 106 | 110 s | 1.49 ms/image | 7/10 |

Test : 3 000 images (300 par classe). Meilleure époque choisie sur la validation. Temps du transfer learning mesurés sur une RTX 2060, hors calibrage cuDNN de la 1re époque de chaque phase (voir train_time() dans transfer_summary.py).
