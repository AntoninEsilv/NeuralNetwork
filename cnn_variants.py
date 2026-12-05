"""Comparaison de variantes d'architecture du CNN from scratch sur Fashion-MNIST.

Même protocole que le CNN de base (données `common.load_split()`, graine 42,
Adam, batch_size=64, max 20 époques, EarlyStopping patience=3 sur val_accuracy).
On fait varier un seul choix architectural à la fois par rapport au modèle de base :
  - profondeur : 1 ou 2 blocs convolutifs (vs 3 pour cnn_base)
  - largeur    : filtres 16-32-64 ou 64-128-256 (vs 32-64-128)
  - tête       : GlobalAveragePooling2D (vs Flatten + Dense 128)
  - noyau      : 5x5 avec padding='same' (vs 3x3)
"""

import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

import common


def build_variant(filters=(32, 64, 128), kernel_size=(3, 3), padding="valid", use_gap=False):
    """Construit une variante du CNN selon les hyperparamètres d'architecture."""
    inputs = tf.keras.Input(shape=(28, 28, 1))
    x = inputs

    for i, f in enumerate(filters):
        x = tf.keras.layers.Conv2D(f, kernel_size, padding=padding, activation="relu")(x)
        # MaxPooling après chaque bloc sauf le dernier (comme dans cnn_base)
        if i < len(filters) - 1:
            x = tf.keras.layers.MaxPooling2D((2, 2))(x)

    if use_gap:
        # GlobalAveragePooling2D réduit chaque carte 2D à sa moyenne, supprimant la couche Flatten + Dense
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
    else:
        x = tf.keras.layers.Flatten()(x)
        x = tf.keras.layers.Dense(128, activation="relu")(x)

    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(10, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


VARIANTS = [
    ("cnn_1bloc", "1 bloc (32)", dict(filters=(32,))),
    ("cnn_2blocs", "2 blocs (32-64)", dict(filters=(32, 64))),
    ("cnn_etroit", "Étroit (16-32-64)", dict(filters=(16, 32, 64))),
    ("cnn_large", "Large (64-128-256)", dict(filters=(64, 128, 256))),
    ("cnn_gap", "GlobalAvgPool (32-64-128)", dict(filters=(32, 64, 128), use_gap=True)),
    # padding='same' indispensable pour 5x5 : sans padding, 28 -> 24 -> 12 -> 8 -> 4 < 5 au 3e bloc
    ("cnn_noyau_5x5", "Noyau 5x5 (same)", dict(filters=(32, 64, 128), kernel_size=(5, 5), padding="same")),
]


def run_variant(name, desc, cfg, data):
    """Entraîne une variante et sauvegarde ses métriques au format commun."""
    common.set_seed(common.SEED)
    model = build_variant(**cfg)

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=3,
        restore_best_weights=True,
    )

    t0 = time.perf_counter()
    history = model.fit(
        data["X_train"],
        data["y_train"],
        validation_data=(data["X_val"], data["y_val"]),
        epochs=20,
        batch_size=64,
        callbacks=[early_stopping],
        verbose=2,
    )
    train_time_s = time.perf_counter() - t0

    y_pred = np.argmax(model.predict(data["X_test"], verbose=0), axis=1)
    hist = common.keras_history(history)
    params = {
        **{k: list(v) if isinstance(v, tuple) else v for k, v in cfg.items()},
        "optimizer": "adam",
        "batch_size": 64,
        "patience": 3,
        "best_val_acc": float(max(hist["val_acc"])),
        "seed": common.SEED,
    }
    res = common.save_results(
        name,
        data["y_test"],
        y_pred,
        model=f"CNN variante : {desc}",
        framework="keras",
        n_params=model.count_params(),
        train_time_s=train_time_s,
        epochs=len(hist["train_loss"]),
        history=hist,
        params=params,
    )
    return res


def plot_summary(results):
    """Trace la figure récapitulative : accuracy val/test et nombre de paramètres."""
    names = [r["name"] for r in results]
    val_accs = [max(r["history"]["val_acc"]) for r in results]
    test_accs = [r["test_accuracy"] for r in results]
    n_params = [r["n_params"] / 1000.0 for r in results]  # en milliers

    y = np.arange(len(names))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True, gridspec_kw={"width_ratios": [1.4, 1]})

    h = 0.35
    ax1.barh(y - h / 2, val_accs, height=h, color="#6baed6", label="Validation (meilleure époque)")
    ax1.barh(y + h / 2, test_accs, height=h, color="#08519c", label="Test")
    for i, (va, te) in enumerate(zip(val_accs, test_accs)):
        ax1.text(va + 0.002, i - h / 2, f"{va:.1%}", va="center", fontsize=8)
        ax1.text(te + 0.002, i + h / 2, f"{te:.1%}", va="center", fontsize=8)
    ax1.set_yticks(y, names)
    ax1.set_xlim(0.75, 0.96)
    ax1.set_xlabel("Accuracy")
    ax1.set_title("Accuracy validation vs test")
    ax1.legend(loc="lower right", fontsize=8)
    ax1.grid(axis="x", linestyle="--", alpha=0.4)

    ax2.barh(y, n_params, height=0.55, color="#74c476")
    for i, p in enumerate(n_params):
        ax2.text(p + max(n_params) * 0.02, i, f"{p:.1f}k", va="center", fontsize=8)
    ax2.set_xlim(0, max(n_params) * 1.22)
    ax2.set_xlabel("Nombre de paramètres (en milliers)")
    ax2.set_title("Complexité du modèle")
    ax2.grid(axis="x", linestyle="--", alpha=0.4)

    fig.suptitle("Variantes d'architecture du CNN : performance et nombre de paramètres", fontsize=12)
    fig.tight_layout()
    common._save(fig, "cnn/comparaison_variantes.png")


if __name__ == "__main__":
    data = common.load_split()
    all_results = []

    base_path = common.RESULTS_DIR / "cnn_base.json"
    if base_path.exists():
        all_results.append(json.loads(base_path.read_text(encoding="utf-8")))

    for name, desc, cfg in VARIANTS:
        print(f"\n=== Entraînement {name} ({desc}) ===")
        all_results.append(run_variant(name, desc, cfg, data))

    # Tri sur la validation : c'est elle qui sert à comparer et choisir les variantes, le test ne sert qu'à la mesure finale
    all_results.sort(key=lambda r: max(r["history"]["val_acc"]))
    plot_summary(all_results)
