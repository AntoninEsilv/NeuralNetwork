"""Compare les réglages de régularisation du CNN, un facteur à la fois."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import common
from exp_utils import BASE_CONFIG, run, save_experiment, summarize_runs


ROOT = Path(__file__).resolve().parent
FIGURES_DIR = ROOT / "figures" / "experiments"
SEEDS = (42, 43, 44)

CONFIGS = [
    ("dropout_0", "Dropout 0", {"dropout": 0.0}),
    ("dropout_03", "Dropout 0.3", {"dropout": 0.3}),
    ("dropout_05", "Dropout 0.5", {"dropout": 0.5}),
    ("l2_0", "L2 0", {"l2": 0.0}),
    ("l2_1e-4", "L2 1e-4", {"l2": 1e-4}),
    ("l2_1e-3", "L2 1e-3", {"l2": 1e-3}),
    ("batchnorm_non", "Sans BatchNorm", {"batchnorm": False}),
    ("batchnorm_oui", "Avec BatchNorm", {"batchnorm": True}),
    ("early_stopping_oui", "Early stopping", {"early_stopping": True}),
    ("early_stopping_non", "Sans early stopping", {"early_stopping": False}),
]


def plot_results(results):
    """Compare les moyennes validation/test avec leur variabilité entre seeds."""
    labels = [result["label"] for result in results]
    x = np.arange(len(results))
    width = 0.38
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(
        x - width / 2,
        [result["val_accuracy_mean"] for result in results],
        width,
        yerr=[result["val_accuracy_std"] for result in results],
        capsize=3,
        label="Validation",
        color="#6baed6",
    )
    ax.bar(
        x + width / 2,
        [result["test_accuracy_mean"] for result in results],
        width,
        yerr=[result["test_accuracy_std"] for result in results],
        capsize=3,
        label="Test",
        color="#08519c",
    )
    ax.set_xticks(x, labels, rotation=25, ha="right")
    ax.set_ylabel("Accuracy moyenne")
    ax.set_ylim(0, 1)
    ax.set_title("Effet des réglages de régularisation")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path = FIGURES_DIR / "regularisation_results.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f"Figure -> {path.relative_to(ROOT)}")


def plot_histories(results):
    """Trace les courbes des réglages de référence et du cas sans early stopping."""
    selected = [
        "exp_regularisation_dropout_03",
        "exp_regularisation_dropout_0",
        "exp_regularisation_l2_1e-3",
        "exp_regularisation_batchnorm_oui",
        "exp_regularisation_early_stopping_non",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for name in selected:
        result = next(item for item in results if item["name"] == name)
        history = result["runs"][0]["history"]
        label = result["label"]
        epochs = range(1, len(history["train_loss"]) + 1)
        for ax, train_key, val_key in (
            (axes[0], "train_loss", "val_loss"),
            (axes[1], "train_acc", "val_acc"),
        ):
            line, = ax.plot(epochs, history[train_key], label=label)
            ax.plot(epochs, history[val_key], color=line.get_color(), linestyle="--")
    axes[0].set_title("Loss (traits pleins: train, tirets: validation)")
    axes[1].set_title("Accuracy (traits pleins: train, tirets: validation)")
    for ax in axes:
        ax.set_xlabel("Époque")
        ax.grid(alpha=0.25)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    path = FIGURES_DIR / "regularisation_history.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f"Figure -> {path.relative_to(ROOT)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="2 époques et une seed, sans sauvegarde")
    args = parser.parse_args()
    seeds = (42,) if args.quick else SEEDS
    epochs = 2 if args.quick else 30
    patience = 5

    summaries = []
    for suffix, label, config in CONFIGS:
        runs = []
        for seed in seeds:
            print(f"\n=== Régularisation: {label} | seed {seed} ===")
            runs.append(run(
                {**BASE_CONFIG, **config},
                seed,
                epochs=epochs,
                patience=patience,
            ))
        summaries.append({
            "name": f"exp_regularisation_{suffix}",
            "label": label,
            "config": {**BASE_CONFIG, **config},
            "runs": runs,
            **summarize_runs(runs),
        })

    if not args.quick:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        for result in summaries:
            save_experiment(
                result["name"],
                f"CNN - {result['label']}",
                {**result["config"], "max_epochs": epochs, "patience": patience},
                result["runs"],
                seeds,
            )
        plot_results(summaries)
        plot_histories(summaries)

    for result in summaries:
        print(
            f"{result['label']}: val={result['val_accuracy_mean']:.4f} "
            f"+/- {result['val_accuracy_std']:.4f}; "
            f"test={result['test_accuracy_mean']:.4f} "
            f"+/- {result['test_accuracy_std']:.4f}"
        )


if __name__ == "__main__":
    main()
