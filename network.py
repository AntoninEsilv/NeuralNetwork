"""CNN from scratch sur Fashion-MNIST (modèle de base).

Fournit la fonction `build_cnn()` réutilisable par les autres modules du projet
(expériences et variantes), et entraîne le CNN de base lorsqu'il est exécuté
directement.
"""

import time

import numpy as np
import tensorflow as tf

import common


def build_cnn(augmentation=None, dropout=0.3, l2=0.0, batchnorm=False, optimizer="adam"):
    """Construit et compile le CNN de base (3 blocs Conv2D + classifieur Dense).

    Avec les valeurs par défaut, on obtient exactement le CNN de base (`cnn_base`).
    Les paramètres servent au module d'expériences, qui change une seule chose à la fois :
      - augmentation : couche Keras appliquée uniquement en entraînement (None = aucune)
      - dropout      : taux de Dropout après la couche Dense (0 = pas de Dropout)
      - l2           : coefficient de régularisation L2 sur les poids des Conv2D et Dense (0 = aucune)
      - batchnorm    : BatchNormalization après chaque convolution (Conv -> BatchNorm -> ReLU)
      - optimizer    : nom Keras ("adam", "sgd", "rmsprop"...) ou objet optimiseur (pour régler le lr)
    """
    # L2 : ajoute l2 * somme(poids²) à la loss, ce qui pousse les poids vers de petites valeurs
    reg = tf.keras.regularizers.L2(l2) if l2 > 0 else None

    def conv_block(x, filters, name):
        if not batchnorm:
            return tf.keras.layers.Conv2D(filters, (3, 3), activation="relu", kernel_regularizer=reg, name=name)(x)
        # BatchNorm avant l'activation : elle normalise la sortie brute de la convolution.
        # Le biais de la convolution est inutile (BatchNorm a son propre décalage beta).
        x = tf.keras.layers.Conv2D(filters, (3, 3), use_bias=False, kernel_regularizer=reg, name=name)(x)
        x = tf.keras.layers.BatchNormalization(name=f"{name}_bn")(x)
        return tf.keras.layers.Activation("relu", name=f"{name}_relu")(x)

    inputs = tf.keras.Input(shape=(28, 28, 1))
    x = inputs
    if augmentation is not None:
        x = augmentation(x)

    # Extraction progressive des motifs visuels : bords simples -> textures -> formes
    # Noyaux 3x3 : bon compromis entre champ récepteur local et nombre de paramètres
    x = conv_block(x, 32, "conv1")
    # MaxPooling 2x2 : divise la résolution par 2 pour réduire le coût et gagner en invariance locale
    x = tf.keras.layers.MaxPooling2D((2, 2), name="pool1")(x)

    x = conv_block(x, 64, "conv2")
    x = tf.keras.layers.MaxPooling2D((2, 2), name="pool2")(x)

    x = conv_block(x, 128, "conv3")

    # Passage des cartes 2D (3x3x128) vers un vecteur 1D pour la classification
    x = tf.keras.layers.Flatten(name="flatten")(x)
    x = tf.keras.layers.Dense(128, activation="relu", kernel_regularizer=reg, name="dense1")(x)
    # Dropout 0.3 (par défaut) : désactive 30 % des neurones à l'entraînement pour limiter le surapprentissage
    if dropout > 0:
        x = tf.keras.layers.Dropout(dropout, name="dropout")(x)
    outputs = tf.keras.layers.Dense(10, activation="softmax", name="output")(x)

    model = tf.keras.Model(inputs, outputs, name="cnn_base")
    # Adam converge rapidement sans réglage fin ; sparse_categorical_crossentropy évite le one-hot
    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


if __name__ == "__main__":
    common.set_seed(common.SEED)
    data = common.load_split()
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]

    print(f"Train : {X_train.shape} | Val : {X_val.shape} | Test : {X_test.shape}")

    model = build_cnn()
    model.summary()

    # Arrêt anticipé sur la validation pour éviter le surapprentissage et restaurer les meilleurs poids
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=3,
        restore_best_weights=True,
    )

    t0 = time.perf_counter()
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=20,
        batch_size=64,
        callbacks=[early_stopping],
        verbose=2,
    )
    train_time_s = time.perf_counter() - t0

    # Évaluation finale unique sur le jeu de test
    probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(probs, axis=1)

    res = common.save_results(
        "cnn_base",
        y_test,
        y_pred,
        model="CNN 3 conv (32/64/128) + Dense 128 + Dropout 0.3",
        framework="keras",
        n_params=model.count_params(),
        train_time_s=train_time_s,
        epochs=len(history.history["loss"]),
        history=common.keras_history(history),
        params={
            "optimizer": "adam",
            "lr": 1e-3,
            "batch_size": 64,
            "max_epochs": 20,
            "patience": 3,
            "dropout": 0.3,
            "seed": common.SEED,
        },
        notes="CNN de base entraîné sur le split commun 5600/1400/3000.",
    )

    common.plot_history(res["history"], "cnn/cnn_base_courbes.png", title="CNN de base")
    common.plot_confusion(
        res["confusion_matrix"],
        "cnn/cnn_base_confusion.png",
        title="CNN de base - Matrice de confusion (test)",
    )

    # --- Interprétation : galerie d'erreurs, filtres de conv1 et feature maps ---
    import matplotlib.pyplot as plt

    # 1. Galerie des 20 erreurs les plus confiantes sur le jeu de test
    err_idx = np.where(y_pred != y_test)[0]
    confs = probs[err_idx, y_pred[err_idx]]
    top_err = err_idx[np.argsort(-confs)[:20]]

    fig, axes = plt.subplots(4, 5, figsize=(11, 9))
    for ax, idx in zip(axes.flat, top_err):
        ax.imshow(X_test[idx, ..., 0], cmap="gray")
        ax.set_title(
            f"Vrai: {common.CLASSES[y_test[idx]]}\nPrédit: {common.CLASSES[y_pred[idx]]} ({probs[idx, y_pred[idx]]:.0%})",
            fontsize=8,
        )
        ax.axis("off")
    fig.suptitle("CNN de base : 20 erreurs les plus confiantes (test)", fontsize=12)
    fig.tight_layout()
    common._save(fig, "cnn/cnn_base_erreurs.png")

    # 2. Visualisation des 32 filtres 3x3 de la première couche convolutive
    weights, _ = model.get_layer("conv1").get_weights()  # (3, 3, 1, 32)
    fig, axes = plt.subplots(4, 8, figsize=(10, 5.2))
    vmax = np.abs(weights).max()
    for i, ax in enumerate(axes.flat):
        ax.imshow(weights[:, :, 0, i], cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax.set_title(f"F{i}", fontsize=7)
        ax.axis("off")
    fig.suptitle("Filtres 3x3 appris par la 1re couche (conv1)", fontsize=11)
    fig.tight_layout()
    common._save(fig, "cnn/cnn_base_filtres_conv1.png")

    # 3. Feature maps des 3 couches convolutives pour 3 images de classes différentes
    conv_outputs = [model.get_layer(name).output for name in ("conv1", "conv2", "conv3")]
    act_model = tf.keras.Model(inputs=model.input, outputs=conv_outputs)
    sample_classes = [0, 7, 9]  # T-shirt/top, Sneaker, Ankle boot
    sample_idx = [int(np.where(y_test == c)[0][0]) for c in sample_classes]
    acts = act_model.predict(X_test[sample_idx], verbose=0)

    fig, axes = plt.subplots(3, 4, figsize=(10, 7.5))
    col_titles = ["Image d'origine", "conv1 (26x26)", "conv2 (11x11)", "conv3 (3x3)"]
    for row, idx in enumerate(sample_idx):
        axes[row, 0].imshow(X_test[idx, ..., 0], cmap="gray")
        axes[row, 0].set_ylabel(common.CLASSES[y_test[idx]], fontsize=9)
        for col, layer_act in enumerate(acts, start=1):
            # Moyenne des activations sur les filtres pour montrer les zones activées à chaque niveau
            axes[row, col].imshow(layer_act[row].mean(axis=-1), cmap="viridis")
        for col in range(4):
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            if row == 0:
                axes[row, col].set_title(col_titles[col], fontsize=10)
    fig.suptitle("Feature maps moyennes à travers les 3 couches convolutives", fontsize=12)
    fig.tight_layout()
    common._save(fig, "cnn/cnn_base_feature_maps.png")