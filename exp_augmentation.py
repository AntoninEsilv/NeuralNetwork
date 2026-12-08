"""Compare quatre niveaux d'augmentation sur Fashion-MNIST."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

import common
from exp_utils import BASE_CONFIG, build_augmentation, run, save_experiment, summarize_runs


ROOT = Path(__file__).resolve().parent
FIGURES_DIR = ROOT / "figures" / "experiments"
SEEDS = (42, 43, 44)


def plot_augmented_examples(X):
    """Enregistre côte à côte des images originales et augmentées."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sample = tf.convert_to_tensor(X[:6])
    fig, axes = plt.subplots(4, 6, figsize=(10, 7))
    titles = [
        ("Original", 0),
        ("Flip horizontal", 1),
        ("Flip +\ntranslation", 2),
        ("Flip + translation\n+ zoom + rotation", 3),
    ]
    for row, (title, level) in enumerate(titles):
        if level == 0:
            images = sample
        else:
            common.set_seed(common.SEED)
            images = build_augmentation(level)(sample, training=True)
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
    epochs = 2 if args.quick else 60
    patience = 10
    data = common.load_split()
    if not args.quick:
        common.set_seed(common.SEED)
        plot_augmented_examples(data["X_train"])

    summaries = []
    for name, level, label in levels:
        runs = []
        for seed in seeds:
            print(f"\n=== Augmentation: {label} | seed {seed} ===")
            runs.append(run(
                {**BASE_CONFIG, "augmentation_level": level},
                seed,
                epochs=epochs,
                patience=patience,
            ))

        stats = summarize_runs(runs)
        summaries.append({
            "name": name,
            "label": label,
            "level": level,
            "runs": runs,
            **stats,
        })

    if not args.quick:
        for summary in summaries:
            save_experiment(
                f"exp_augmentation_{summary['name']}",
                f"CNN avec augmentation : {summary['label']}",
                {
                    **BASE_CONFIG,
                    "augmentation": summary["name"],
                    "augmentation_level": summary["level"],
                    "max_epochs": epochs,
                    "patience": patience,
                },
                summary["runs"],
                seeds,
                notes="Le flip vertical est exclu : il rend les vêtements irréalistes.",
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
