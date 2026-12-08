"""Compare les niveaux d'augmentation par ajout d'images déformées (vs remplacement du dataset)."""

import argparse
from pathlib import Path

# Importer TensorFlow / exp_utils avant matplotlib/sklearn (common) pour éviter un conflit DLL sous Windows
import tensorflow as tf
from exp_utils import BASE_CONFIG, build_augmentation, run, save_experiment, summarize_runs
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import common


ROOT = Path(__file__).resolve().parent
FIGURES_DIR = ROOT / "figures" / "experiments"
SEEDS = (42, 43, 44)


def plot_augmented_examples(X):
    """Enregistre côte à côte des images originales et leurs versions déformées ajoutées."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sample = tf.convert_to_tensor(X[:6])
    fig, axes = plt.subplots(4, 6, figsize=(10, 7))
    titles = [
        ("Original (conservé)", 0),
        ("Ajout : flip horizontal", 1),
        ("Ajout : flip +\ntranslation", 2),
        ("Ajout : flip + translation\n+ zoom + rotation", 3),
    ]
    for row, (title, level) in enumerate(titles):
        if level == 0:
            images = sample
        elif level == 1:
            images = tf.image.flip_left_right(sample)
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


def plot_results(ajout_results, remplacement_results):
    """Compare Ajout (originales + déformées = 11 200) vs Remplacement (5 600 déformées à la volée)."""
    labels = [
        "Sans augmentation\n(5 600)",
        "Flip horizontal",
        "Flip +\ntranslation",
        "Flip + translation\n+ zoom + rotation",
    ]
    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    # Niveau 0 : référence unique sans augmentation
    base = ajout_results[0]
    b0 = ax.bar(
        [0],
        [base["test_accuracy_mean"]],
        width=0.45,
        yerr=[base["test_accuracy_std"]],
        capsize=4,
        color="#9ecae1",
        label="Référence sans augmentation (5 600)",
    )
    ax.bar_label(b0, labels=[f"{base['test_accuracy_mean']:.1%}"], padding=4, fontsize=8)

    # Niveaux 1..3 : Ajout (11 200) vs Remplacement (5 600)
    ajout_means = [r["test_accuracy_mean"] for r in ajout_results[1:]]
    ajout_stds = [r["test_accuracy_std"] for r in ajout_results[1:]]
    remp_means = [r["test_accuracy_mean"] for r in remplacement_results]
    remp_stds = [r["test_accuracy_std"] for r in remplacement_results]

    b1 = ax.bar(
        x[1:] - width / 2,
        ajout_means,
        width=width,
        yerr=ajout_stds,
        capsize=4,
        color="#2171b5",
        label="Ajout d'images déformées (5 600 + 5 600 = 11 200)",
    )
    b2 = ax.bar(
        x[1:] + width / 2,
        remp_means,
        width=width,
        yerr=remp_stds,
        capsize=4,
        color="#fd8d3c",
        label="Remplacement du dataset à la volée (5 600)",
    )
    ax.bar_label(b1, labels=[f"{m:.1%}" for m in ajout_means], padding=4, fontsize=8)
    ax.bar_label(b2, labels=[f"{m:.1%}" for m in remp_means], padding=4, fontsize=8)

    ax.set_xticks(x, labels)
    ax.set_ylabel("Accuracy test moyenne (3 seeds)")
    all_tops = [m + s for m, s in zip(
        [base["test_accuracy_mean"]] + ajout_means + remp_means,
        [base["test_accuracy_std"]] + ajout_stds + remp_stds,
    )]
    ax.set_ylim(0, max(all_tops) + 0.08)
    ax.set_title("Augmentation des données : ajout d'images déformées vs remplacement du dataset")
    ax.legend(loc="lower left", fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path = FIGURES_DIR / "augmentation_results.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f"Figure -> {path.relative_to(ROOT)}")


def run_group(levels, mode, seeds, epochs, patience, data):
    summaries = []
    for name, level, label in levels:
        runs = []
        for seed in seeds:
            print(f"\n=== Augmentation ({mode}): {label} | seed {seed} ===")
            runs.append(run(
                {**BASE_CONFIG, "augmentation_level": level, "augmentation_mode": mode},
                seed,
                epochs=epochs,
                patience=patience,
                data=data,
            ))
        stats = summarize_runs(runs)
        summaries.append({
            "name": name,
            "label": label,
            "level": level,
            "mode": mode,
            "n_train": runs[0]["n_train"],
            "runs": runs,
            **stats,
        })
    return summaries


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
    patience = 5
    data = common.load_split()
    if not args.quick:
        common.set_seed(common.SEED)
        plot_augmented_examples(data["X_train"])

    ajout_results = run_group(levels, "ajout", seeds, epochs, patience, data)
    remplacement_results = run_group(levels[1:], "remplacement", seeds, epochs, patience, data)

    if not args.quick:
        for summary in ajout_results:
            n_tr = summary["n_train"]
            mode_note = (
                "Jeu original conservé + 5 600 images déformées ajoutées (11 200 au total)."
                if summary["level"] > 0
                else "Référence sans augmentation (5 600 images originales)."
            )
            save_experiment(
                f"exp_augmentation_{summary['name']}",
                f"CNN avec augmentation (ajout) : {summary['label']}",
                {
                    **BASE_CONFIG,
                    "augmentation": summary["name"],
                    "augmentation_level": summary["level"],
                    "augmentation_mode": "ajout",
                    "n_train": n_tr,
                    "max_epochs": epochs,
                    "patience": patience,
                },
                summary["runs"],
                seeds,
                notes=mode_note,
            )
        for summary in remplacement_results:
            save_experiment(
                f"exp_augmentation_{summary['name']}_remplacement",
                f"CNN avec augmentation (remplacement) : {summary['label']}",
                {
                    **BASE_CONFIG,
                    "augmentation": summary["name"],
                    "augmentation_level": summary["level"],
                    "augmentation_mode": "remplacement",
                    "n_train": summary["n_train"],
                    "max_epochs": epochs,
                    "patience": patience,
                },
                summary["runs"],
                seeds,
                notes="Dataset remplacé à la volée par des images déformées (5 600 images).",
            )

        plot_results(ajout_results, remplacement_results)

    print("\nRésumé (décisions fondées sur la validation) :")
    for label_group, group in (("AJOUT (11 200 images)", ajout_results), ("REMPLACEMENT (5 600 images)", remplacement_results)):
        print(f"\n--- {label_group} ---")
        for result in group:
            print(
                f"{result['label']} ({result['n_train']} img): val={result['val_accuracy_mean']:.4f} "
                f"+/- {result['val_accuracy_std']:.4f} | "
                f"test={result['test_accuracy_mean']:.4f} "
                f"+/- {result['test_accuracy_std']:.4f}"
            )


if __name__ == "__main__":
    main()
