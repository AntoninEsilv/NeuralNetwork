import time
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.neural_network import MLPClassifier

import common

common.set_seed()
# La régression logistique peut s'arrêter à max_iter avant convergence parfaite :
# sans conséquence sur le score ici, on masque juste l'avertissement.
warnings.filterwarnings("ignore", category=ConvergenceWarning)


d = common.load_split()
# (N, 28, 28, 1) -> (N, 784) : on « aplatit » l'image, c'est ce qui fait perdre l'information spatiale
X_train = d["X_train"].reshape(len(d["X_train"]), -1)
X_val = d["X_val"].reshape(len(d["X_val"]), -1)
X_test = d["X_test"].reshape(len(d["X_test"]), -1)
y_train, y_val, y_test = d["y_train"], d["y_val"], d["y_test"]
print(f"Train {X_train.shape} | Val {X_val.shape} | Test {X_test.shape}")


# 1. Régression logistique (multinomiale)

# Un poids par pixel et par classe : score_c = w_c . x + b_c, puis softmax.
# C'est l'équivalent d'un réseau de neurones à UNE seule couche Dense(10).
# C = inverse de la force de régularisation L2 (petit C = poids plus contraints).
# On choisit C sur la validation parmi quelques valeurs.
print("\n=== Régression logistique : choix de C sur la validation ===")
meilleur = None
for C in [0.01, 0.1, 1.0]:
    modele = LogisticRegression(C=C, max_iter=500, random_state=common.SEED)
    modele.fit(X_train, y_train)
    acc_val = accuracy_score(y_val, modele.predict(X_val))
    print(f"C = {C:<5} -> accuracy validation = {acc_val:.4f}")
    if meilleur is None or acc_val > meilleur[1]:
        meilleur = (C, acc_val)
C_choisi, acc_val_logreg = meilleur
print(f"C retenu : {C_choisi}")

# Ré-entraînement du modèle retenu (chronométré) puis une seule évaluation sur le test
debut = time.perf_counter()
logreg = LogisticRegression(C=C_choisi, max_iter=500, random_state=common.SEED).fit(X_train, y_train)
temps_logreg = time.perf_counter() - debut
y_pred_logreg = logreg.predict(X_test)
n_params_logreg = logreg.coef_.size + logreg.intercept_.size   # 784*10 + 10 = 7 850

common.save_results(
    "baseline_logreg", y_test, y_pred_logreg,
    model=f"Régression logistique (pixels aplatis, C={C_choisi})",
    framework="sklearn",
    n_params=n_params_logreg,
    train_time_s=temps_logreg,
    params={"C": C_choisi, "C_testes": [0.01, 0.1, 1.0], "val_accuracy": acc_val_logreg},
    notes="Référence linéaire : ignore la structure spatiale de l'image.",
)
common.plot_confusion(confusion_matrix(y_test, y_pred_logreg, labels=range(10)),
                      "baseline/confusion_logreg.png",
                      title="Régression logistique - matrice de confusion (test)")


# 2. MLP (perceptron multicouche)

# 784 -> 256 -> 128 -> 10, activation ReLU, optimiseur Adam : c'est la partie
# « Dense » d'un CNN, mais sans les couches de convolution devant.
# early_stopping=True : sklearn met de côté 10 % du train et arrête quand le
# score sur cette partie ne progresse plus depuis 10 époques (limite l'overfitting).
print("\n=== MLP ===")
debut = time.perf_counter()
mlp = MLPClassifier(
    hidden_layer_sizes=(256, 128),
    activation="relu",
    solver="adam",
    alpha=1e-4,               # régularisation L2
    batch_size=64,            # même taille de batch que le CNN
    max_iter=100,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=10,
    random_state=common.SEED,
)
mlp.fit(X_train, y_train)
temps_mlp = time.perf_counter() - debut
acc_val_mlp = accuracy_score(y_val, mlp.predict(X_val))
print(f"Arrêt après {mlp.n_iter_} époques | accuracy validation = {acc_val_mlp:.4f}")

y_pred_mlp = mlp.predict(X_test)
n_params_mlp = sum(w.size for w in mlp.coefs_) + sum(b.size for b in mlp.intercepts_)

common.save_results(
    "baseline_mlp", y_test, y_pred_mlp,
    model="MLP 784-256-128-10 (pixels aplatis)",
    framework="sklearn",
    n_params=n_params_mlp,
    train_time_s=temps_mlp,
    epochs=int(mlp.n_iter_),
    params={"hidden_layer_sizes": [256, 128], "alpha": 1e-4, "batch_size": 64,
            "early_stopping": True, "val_accuracy": acc_val_mlp},
    notes="Réseau dense sans convolution : ignore la structure spatiale de l'image.",
)
common.plot_confusion(confusion_matrix(y_test, y_pred_mlp, labels=range(10)),
                      "baseline/confusion_mlp.png",
                      title="MLP - matrice de confusion (test)")


# Résumé
print("\n=== Résumé des baselines ===")
for nom, y_pred, n_p, t in [("Régression logistique", y_pred_logreg, n_params_logreg, temps_logreg),
                            ("MLP", y_pred_mlp, n_params_mlp, temps_mlp)]:
    print(f"{nom:<22} accuracy test = {accuracy_score(y_test, y_pred):.4f} | "
          f"{n_p:,} paramètres | entraînement {t:.1f} s")
