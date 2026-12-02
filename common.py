"""
Module commun à tout le projet (CNN Keras, transfer learning PyTorch, expériences).

Tous les scripts DOIVENT passer par ce module pour :
  - charger les données  -> load_split()   (même train / val / test pour tout le monde)
  - enregistrer un résultat -> save_results() (un JSON par expérience dans results/)
  - tracer les courbes / la matrice de confusion -> plot_history(), plot_confusion()

Découpage (identique pour tous les modèles) :
  dataset/fashion-mnist_test.csv (10 000 images)
    -> Separation.py : 70 % train.csv / 30 % test.csv, stratifié, seed 42
    -> load_split()  : les 20 % DERNIÈRES lignes de train.csv servent de validation
  => 5 600 train / 1 400 validation / 3 000 test
  (c'est exactement ce que fait Keras avec validation_split=0.20)

Le jeu de test ne sert qu'à l'évaluation finale : jamais pour choisir un
hyperparamètre ou une époque (on utilise la validation pour ça).
"""

import json
import random
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parent
DATASET_CSV = ROOT / "dataset" / "fashion-mnist_test.csv"
SPLIT_DIR = ROOT / "dataset_split"
FIGURES_DIR = ROOT / "figures"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"

SEED = 42
VAL_RATIO = 0.20

CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


def set_seed(seed: int = SEED):
    """Fixe les graines random / numpy, et celles de TensorFlow / PyTorch s'ils ont déjà été importés
    par le script (on ne les importe pas ici : charger TensorFlow dans un script PyTorch prend du temps pour rien)."""
    random.seed(seed)
    np.random.seed(seed)
    if "tensorflow" in sys.modules:
        sys.modules["tensorflow"].random.set_seed(seed)
    if "torch" in sys.modules:
        sys.modules["torch"].manual_seed(seed)


def load_split(normalize: bool = True, val_ratio: float = VAL_RATIO):
    """Renvoie un dict de tableaux numpy :
    X_train, y_train, X_val, y_val, X_test, y_test.

    - images au format (N, 28, 28, 1) (format Keras ; en PyTorch faire X.transpose(0, 3, 1, 2))
    - normalize=True  -> float32 dans [0, 1]
      normalize=False -> uint8 dans [0, 255]
    - labels : int64 de 0 à 9 (voir CLASSES)
    """
    if not (SPLIT_DIR / "train.csv").exists():
        raise FileNotFoundError("dataset_split/ absent : lancer d'abord `python Separation.py`")

    def read(name):
        df = pd.read_csv(SPLIT_DIR / name)
        y = df["label"].to_numpy(dtype=np.int64)
        X = df.drop(columns="label").to_numpy(dtype=np.uint8).reshape(-1, 28, 28, 1)
        if normalize:
            X = X.astype(np.float32) / 255.0
        return X, y

    X_tr, y_tr = read("train.csv")
    X_test, y_test = read("test.csv")
    n_val = int(len(X_tr) * val_ratio)
    return {
        "X_train": X_tr[:-n_val], "y_train": y_tr[:-n_val],
        "X_val": X_tr[-n_val:], "y_val": y_tr[-n_val:],
        "X_test": X_test, "y_test": y_test,
    }


def save_results(name, y_true, y_pred, *, model, framework, n_params=None,
                 train_time_s=None, epochs=None, history=None, params=None, notes=""):
    """Calcule les métriques sur le TEST et écrit results/<name>.json.

    name      : identifiant unique, préfixé par le bloc : "baseline_...", "cnn_...",
                "tl_...", "exp_..." (ex. "cnn_base", "tl_densenet121_finetune")
    model     : description courte (ex. "CNN 3 conv + dropout 0.3")
    framework : "keras", "pytorch" ou "sklearn"
    history   : dict de listes {"train_loss", "val_loss", "train_acc", "val_acc"} (optionnel)
    params    : dict des hyperparamètres utilisés (lr, batch_size, augmentation, ...)
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    report = classification_report(y_true, y_pred, labels=range(10), target_names=CLASSES,
                                   output_dict=True, zero_division=0)
    res = {
        "name": name,
        "model": model,
        "framework": framework,
        "test_accuracy": float(accuracy_score(y_true, y_pred)),
        "test_macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "f1_per_class": {c: float(report[c]["f1-score"]) for c in CLASSES},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=range(10)).tolist(),
        "n_test": int(len(y_true)),
        "n_params": None if n_params is None else int(n_params),
        "train_time_s": None if train_time_s is None else float(train_time_s),
        "epochs": epochs,
        "params": params or {},
        "history": history,
        "notes": notes,
        "date": datetime.now().isoformat(timespec="seconds"),
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{name}.json"
    path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[{name}] test acc = {res['test_accuracy']:.4f} | macro F1 = {res['test_macro_f1']:.4f}"
          f" -> {path.relative_to(ROOT)}")
    return res


def keras_history(h):
    """Convertit un History Keras en dict au format attendu par save_results / plot_history."""
    h = h.history
    return {"train_loss": h["loss"], "val_loss": h["val_loss"],
            "train_acc": h["accuracy"], "val_acc": h["val_accuracy"]}


def plot_history(history, path, title="", vline=None):
    """Courbes loss / accuracy train vs validation. vline = époque où tracer une ligne
    verticale (ex. début du fine-tuning)."""
    ep = np.arange(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, m in zip(axes, ["loss", "acc"]):
        ax.plot(ep, history[f"train_{m}"], "o-", label="train")
        ax.plot(ep, history[f"val_{m}"], "o-", label="validation")
        if vline is not None:
            ax.axvline(vline + 0.5, color="gray", ls="--", lw=1)
        ax.set_title(f"{title} - {m}")
        ax.set_xlabel("époque")
        ax.legend()
    fig.tight_layout()
    _save(fig, path)


def plot_confusion(cm, path, title="Matrice de confusion (test)"):
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(10), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(10), CLASSES)
    for i in range(10):
        for j in range(10):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("prédit")
    ax.set_ylabel("réel")
    ax.set_title(title)
    fig.colorbar(im)
    fig.tight_layout()
    _save(fig, path)


def _save(fig, path):
    path = Path(path)
    if not path.is_absolute():
        path = FIGURES_DIR / path
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"Figure -> {path.relative_to(ROOT)}")


if __name__ == "__main__":
    d = load_split()
    for k, v in d.items():
        print(f"{k:8s} {v.shape} {v.dtype}")
    print("Répartition des classes (train) :", np.bincount(d["y_train"]))
