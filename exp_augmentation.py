"""Compare quatre niveaux d'augmentation sur Fashion-MNIST."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score

import common
from exp_utils import run


ROOT = Path(__file__).resolve().parent
FIGURES_DIR = ROOT / "figures" / "experiments"
SEEDS = (42, 43, 44)


def make_augmentation(level):
    """Crée la suite de transformations associée à un niveau d'augmentation."""
    layers = []
    if level >= 1:
        layers.append(tf.keras.layers.RandomFlip("horizontal"))
    if level >= 2:
        layers.append(tf.keras.layers.RandomTranslation(0.1, 0.1))
    if level >= 3:
        layers.extend([
            tf.keras.layers.RandomZoom(0.1),
            tf.keras.layers.RandomRotation(0.03),
        ])
    return tf.keras.Sequential(layers, name=f"augmentation_niveau_{level}") if layers else None


def plot_augmented_examples(X):
    """Enregistre côte à côte des images originales et augmentées."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sample = tf.convert_to_tensor(X[:6])
    fig, axes = plt.subplots(4, 6, figsize=(10, 7))
    titles = [
        ("Original", None),
        ("Flip horizontal", make_augmentation(1)),
        ("Flip +\ntranslation", make_augmentation(2)),
        ("Flip + translation\n+ zoom + rotation", make_augmentation(3)),
    ]
    for row, (title, augmentation) in enumerate(titles):
        images = sample if augmentation is None else augmentation(sample, training=True)
        fig.text(0.26, 0.875 - row * 0.25, title, fontsize=8, ha="right", va="center")
        for col in range(6):
            axes[row, col].imshow(np.squeeze(images[col].numpy()), cmap="gray", vmin=0, vmax=1)
            axes[row, col].axis("off")
    fig.subplots_adjust(left=0.28, right=0.98, top=0.98, bottom=0.02, wspace=0.03, hspace=0.08)
    path = FIGURES_DIR / "augmentation_examples.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f"Figure -> {path.relative_to(ROOT)}")


def plot_results(results):
    """Trace les moyennes d'accuracy test; les choix restent fondés sur la validation."""
    labels = [
        "Sans augmentation",
        "Flip horizontal",
        "Flip +\ntranslation",
        "Flip + translation\n+ zoom + rotation",
    ]
    means = [result["test_accuracy_mean"] for result in results]
    stds = [result["test_accuracy_std"] for result in results]
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(labels, means, yerr=stds, capsize=4, color="#4c78a8")
    ax.bar_label(bars, labels=[f"{mean:.1%}" for mean in means], padding=4)
    ax.set_ylabel("Accuracy test moyenne")
    ax.set_ylim(0, max(mean + std for mean, std in zip(means, stds)) + 0.08)
    ax.set_title("Effet de l'augmentation des données sur le CNN")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path = FIGURES_DIR / "augmentation_results.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f"Figure -> {path.relative_to(ROOT)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="2 époques et une seed, sans enregistrer de résultats")
    args = parser.parse_args()

    levels = [
        ("aucune", 0, "Aucune"),
        ("flip", 1, "Flip horizontal"),
        ("translation", 2, "Flip + translation"),
        ("zoom_rotation", 3, "Flip + translation + zoom + rotation"),
    ]
    seeds = (42,) if args.quick else SEEDS
    epochs = 2 if args.quick else 30
    data = common.load_split()
    if not args.quick:
        plot_augmented_examples(data["X_train"])

    summaries = []
    for name, level, label in levels:
        runs = []
        for seed in seeds:
            print(f"\n=== Augmentation: {label} | seed {seed} ===")
            runs.append(run({"augmentation": make_augmentation(level)}, seed, epochs=epochs))

        test_accuracies = [accuracy_score(result["y_true"], result["y_pred"]) for result in runs]
        val_accuracies = [result["val_accuracy"] for result in runs]
        summaries.append({
            "name": name,
            "label": label,
            "runs": runs,
            "test_accuracy_mean": float(np.mean(test_accuracies)),
            "test_accuracy_std": float(np.std(test_accuracies, ddof=1)) if len(runs) > 1 else 0.0,
            "val_accuracy_mean": float(np.mean(val_accuracies)),
            "val_accuracy_std": float(np.std(val_accuracies, ddof=1)) if len(runs) > 1 else 0.0,
        })

    if not args.quick:
        for summary in summaries:
            seed_42 = next(result for result in summary["runs"] if result["seed"] == 42)
            common.save_results(
                f"exp_augmentation_{summary['name']}",
                seed_42["y_true"],
                seed_42["y_pred"],
                model=f"CNN avec augmentation : {summary['label']}",
                framework="keras",
                n_params=seed_42["n_params"],
                train_time_s=seed_42["train_time_s"],
                epochs=seed_42["epochs"],
                history=seed_42["history"],
                params={
                    "augmentation": summary["name"],
                    "seeds": list(seeds),
                    "val_accuracy_mean": summary["val_accuracy_mean"],
                    "val_accuracy_std": summary["val_accuracy_std"],
                    "test_accuracy_mean": summary["test_accuracy_mean"],
                    "test_accuracy_std": summary["test_accuracy_std"],
                },
                notes=(
                    "La configuration n'est pas choisie sur le test. "
                    "Le flip vertical est exclu : il rend les vêtements irréalistes."
                ),
            )

        plot_results(summaries)
    print("\nRésumé (les décisions de réglage se font sur la validation) :")
    for result in summaries:
        print(
            f"{result['label']}: val={result['val_accuracy_mean']:.4f} "
            f"+/- {result['val_accuracy_std']:.4f} | "
            f"test={result['test_accuracy_mean']:.4f} "
            f"+/- {result['test_accuracy_std']:.4f}"
        )


if __name__ == "__main__":
    main()
