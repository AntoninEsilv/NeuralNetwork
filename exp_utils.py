"""Outils partagés par les expériences du CNN."""

import time

import numpy as np
import tensorflow as tf

import common


def build_cnn(augmentation=None):
    """Construit le CNN de base, avec une augmentation active uniquement en entraînement.

    Copie temporaire : network.py n'expose pas encore build_cnn() et entraîne
    actuellement le modèle dès son import.
    """
    inputs = tf.keras.Input(shape=(28, 28, 1))
    x = inputs
    if augmentation is not None:
        x = augmentation(x)

    x = tf.keras.layers.Conv2D(32, (3, 3), activation="relu")(x)
    x = tf.keras.layers.MaxPooling2D((2, 2))(x)
    x = tf.keras.layers.Conv2D(64, (3, 3), activation="relu")(x)
    x = tf.keras.layers.MaxPooling2D((2, 2))(x)
    x = tf.keras.layers.Conv2D(128, (3, 3), activation="relu")(x)
    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(10, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs, name="cnn_experience")
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def run(config, seed, *, epochs=20, batch_size=64):
    """Entraîne une configuration et évalue le modèle une fois sur le test."""
    common.set_seed(seed)
    data = common.load_split()
    model = build_cnn(config.get("augmentation"))
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=3,
        restore_best_weights=True,
    )

    start = time.perf_counter()
    history = model.fit(
        data["X_train"],
        data["y_train"],
        validation_data=(data["X_val"], data["y_val"]),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stopping],
        verbose=2,
    )
    train_time_s = time.perf_counter() - start

    y_pred = np.argmax(model.predict(data["X_test"], verbose=0), axis=1)
    return {
        "seed": seed,
        "val_accuracy": float(max(history.history["val_accuracy"])),
        "y_true": data["y_test"],
        "y_pred": y_pred,
        "history": common.keras_history(history),
        "epochs": len(history.history["loss"]),
        "train_time_s": train_time_s,
        "n_params": model.count_params(),
    }
