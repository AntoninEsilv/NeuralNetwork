"""Compare les optimiseurs et taux d'apprentissage du CNN."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import common
from exp_utils import run, save_experiment, summarize_runs


ROOT = Path(__file__).resolve().parent
FIGURES_DIR = ROOT / "figures" / "experiments"
SEEDS = (42, 43, 44)

OPTIMIZERS = [
    ("sgd", "SGD", {"optimizer": "sgd", "learning_rate": 1e-3}),
    ("sgd_momentum", "SGD + momentum 0.9", {
        "optimizer": "sgd", "learning_rate": 1e-3, "momentum": 0.9,
    }),
    ("rmsprop", "RMSprop", {"optimizer": "rmsprop", "learning_rate": 1e-3}),
    ("adam", "Adam", {"optimizer": "adam", "learning_rate": 1e-3}),
    ("adamw", "AdamW", {"optimizer": "adamw", "learning_rate": 1e-3}),
]
ADAM_RATES = [
    (f"adam_lr_{rate:g}", f"Adam lr={rate:g}", {
        "optimizer": "adam", "learning_rate": rate,
    })
    for rate in (1e-2, 1e-3, 1e-4)
]
CONFIGS = OPTIMIZERS + ADAM_RATES


def plot_histories(results):
    """Trace les pertes validation des cinq optimiseurs principaux (seed 42)."""
    fig, ax = plt.subplots(figsize=(9, 5))
    for result in results[:len(OPTIMIZERS)]:
        history = result["runs"][0]["history"]
        ax.plot(
            range(1, len(history["val_loss"]) + 1),
            history["val_loss"],
            label=result["label"],
        )
    ax.set_xlabel("Époque")
    ax.set_ylabel("Loss validation")
    ax.set_title("Convergence des optimiseurs (seed 42)")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    path = FIGURES_DIR / "optimiseurs_val_loss.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f"Figure -> {path.relative_to(ROOT)}")


def plot_results(results):
    """Trace l'accuracy test moyenne et son écart-type pour chaque configuration."""
    labels = [
        "SGD",
        "SGD + momentum\n0.9",
        "RMSprop",
        "Adam",
        "AdamW",
        "Adam lr=0.01",
        "Adam lr=0.001",
        "Adam lr=0.0001",
    ]
    means = [result["test_accuracy_mean"] for result in results]
    stds = [result["test_accuracy_std"] for result in results]
    fig, ax = plt.subplots(figsize=(11, 5))
    bars = ax.bar(labels, means, yerr=stds, capsize=3, color="#4c78a8")
    ax.bar_label(bars, labels=[f"{mean:.1%}" for mean in means], padding=3, fontsize=8)
    ax.set_ylabel("Accuracy test moyenne")
    ax.set_ylim(0, max(mean + std for mean, std in zip(means, stds)) + 0.08)
    ax.set_title("Comparaison des optimiseurs et taux d'apprentissage")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path = FIGURES_DIR / "optimiseurs_results.png"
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
            print(f"\n=== Optimiseur: {label} | seed {seed} ===")
            runs.append(run(config, seed, epochs=epochs, patience=patience))
        summaries.append({
            "name": f"exp_optimiseurs_{suffix}",
            "label": label,
            "config": config,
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
        plot_histories(summaries)
        plot_results(summaries)

    for result in summaries:
        print(
            f"{result['label']}: val={result['val_accuracy_mean']:.4f} "
            f"+/- {result['val_accuracy_std']:.4f}; "
            f"test={result['test_accuracy_mean']:.4f} "
            f"+/- {result['test_accuracy_std']:.4f}"
        )


if __name__ == "__main__":
    main()
