"""Utilitaires communs aux expériences du CNN."""

import time

import numpy as np
import tensorflow as tf

import common
from network import build_cnn


# Même optimiseur que cnn_base (Adam, lr par défaut de Keras) : chaque expérience ne change qu'une chose.
BASE_CONFIG = {"optimizer": "adam", "learning_rate": 1e-3}


def build_augmentation(level):
    """Construit l'augmentation demandée après que la graine a été fixée."""
    layers = []
    if level >= 1:
        layers.append(tf.keras.layers.RandomFlip("horizontal"))
    if level >= 2:
        layers.append(tf.keras.layers.RandomTranslation(
            0.1, 0.1, fill_mode="constant", fill_value=0,
        ))
    if level >= 3:
        layers.extend([
            tf.keras.layers.RandomZoom(0.1, fill_mode="constant", fill_value=0),
            tf.keras.layers.RandomRotation(0.03, fill_mode="constant", fill_value=0),
        ])
    return tf.keras.Sequential(layers, name=f"augmentation_niveau_{level}") if layers else None


def make_optimizer(config):
    """Construit les optimiseurs avec les taux demandés par la configuration."""
    name = config.get("optimizer", "adam").lower()
    learning_rate = config.get("learning_rate", BASE_CONFIG["learning_rate"])
    if name == "sgd":
        return tf.keras.optimizers.SGD(
            learning_rate=learning_rate,
            momentum=config.get("momentum", 0.0),
        )
    if name == "rmsprop":
        return tf.keras.optimizers.RMSprop(
            learning_rate=learning_rate,
        )
    if name == "adam":
        return tf.keras.optimizers.Adam(
            learning_rate=learning_rate,
        )
    if name == "adamw":
        return tf.keras.optimizers.AdamW(
            learning_rate=learning_rate,
        )
    raise ValueError(f"Optimiseur non pris en charge : {name}")


def run(config, seed, *, epochs=30, patience=5, batch_size=64, data=None):
    """Entraîne une configuration, choisit sur validation et évalue sur le test."""
    common.set_seed(seed)
    if data is None:
        data = common.load_split()

    level = config.get("augmentation_level")
    augmentation = build_augmentation(level) if level is not None else None
    optimizer = make_optimizer(config)
    model = build_cnn(
        augmentation=augmentation,
        dropout=config.get("dropout", 0.3),
        l2=config.get("l2", 0.0),
        batchnorm=config.get("batchnorm", False),
        optimizer=optimizer,
    )

    callbacks = []
    if config.get("early_stopping", True):
        callbacks.append(tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=patience,
            restore_best_weights=True,
        ))

    start = time.perf_counter()
    history = model.fit(
        data["X_train"],
        data["y_train"],
        validation_data=(data["X_val"], data["y_val"]),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=2,
    )
    train_time_s = time.perf_counter() - start

    # Validation mesurée sur les poids finaux, ceux qui servent au test : les meilleurs avec
    # early stopping (restore_best_weights), ceux de la dernière époque sans.
    _, val_accuracy = model.evaluate(data["X_val"], data["y_val"], verbose=0)
    y_pred = np.argmax(model.predict(data["X_test"], verbose=0), axis=1)
    return {
        "seed": seed,
        "val_accuracy": float(val_accuracy),
        "y_true": data["y_test"],
        "y_pred": y_pred,
        "history": common.keras_history(history),
        "epochs": len(history.history["loss"]),
        "train_time_s": train_time_s,
        "n_params": model.count_params(),
    }


def summarize_runs(runs):
    """Calcule les métriques moyennes et écarts-types des runs."""
    test_accuracies = [
        float(np.mean(result["y_pred"] == result["y_true"]))
        for result in runs
    ]
    val_accuracies = [result["val_accuracy"] for result in runs]
    return {
        "test_accuracy_mean": float(np.mean(test_accuracies)),
        "test_accuracy_std": float(np.std(test_accuracies, ddof=1)) if len(runs) > 1 else 0.0,
        "val_accuracy_mean": float(np.mean(val_accuracies)),
        "val_accuracy_std": float(np.std(val_accuracies, ddof=1)) if len(runs) > 1 else 0.0,
    }


def save_experiment(name, label, config, runs, seeds, *, notes=""):
    """Sauvegarde le run seed 42 et les statistiques de l'ensemble des seeds."""
    seed_42 = next(result for result in runs if result["seed"] == 42)
    stats = summarize_runs(runs)
    params = {
        **config,
        "seeds": list(seeds),
        **stats,
        "quick_run": len(seeds) == 1,
    }
    return common.save_results(
        name,
        seed_42["y_true"],
        seed_42["y_pred"],
        model=label,
        framework="keras",
        n_params=seed_42["n_params"],
        train_time_s=seed_42["train_time_s"],
        epochs=seed_42["epochs"],
        history=seed_42["history"],
        params=params,
        notes=notes,
    )
