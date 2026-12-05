| Images d'entraînement | DenseNet121 fine-tuné (transfer learning) | CNN from scratch (100 % seulement) |
|---|---|---|
| 560 (10%) | 81.21% ± 0.55% (n=3) |  |
| 1 400 (25%) | 87.42% ± 0.23% (n=3) |  |
| 2 800 (50%) | 89.62% ± 0.34% (n=3) |  |
| 5 600 (100%) | 91.53% ± 0.40% (n=3) | 86.10% |

Sous-échantillonnage stratifié du train (seed du run), mêmes validation (1 400) et test (3 000) pour toutes les tailles. Même nombre d'époques pour toutes les tailles.
