"""Combine les meilleurs réglages d'expériences sélectionnés sur validation."""

import argparse
import json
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


def read_result(path):
    return json.loads(path.read_text(encoding="utf-8"))


def choose_best(paths):
    """Choisit la configuration ayant la meilleure moyenne de validation."""
    candidates = []
    for path in sorted(paths):  # ordre fixe : en cas d'égalité, le premier fichier l'emporte
        result = read_result(path)
        params = result.get("params") or {}
        val_accuracy = params.get("val_accuracy_mean")
        if val_accuracy is None:
            history = result.get("history") or {}
            val_accuracy = max(history.get("val_acc", [float("-inf")]))
        candidates.append((val_accuracy, result))
    if not candidates:
        raise FileNotFoundError("Résultats d'expériences manquants; lancez d'abord les expériences complètes.")
    return max(candidates, key=lambda item: item[0])[1]


def best_augmentation_level(result):
    params = result.get("params") or {}
    if "augmentation_level" in params:
        return params["augmentation_level"]
    return {
        "aucune": 0,
        "flip": 1,
        "translation": 2,
        "zoom_rotation": 3,
    }.get(params.get("augmentation"), 0)


def select_configuration():
    results_dir = common.RESULTS_DIR
    augmentation = choose_best(results_dir.glob("exp_augmentation_*.json"))
    dropout = choose_best(results_dir.glob("exp_regularisation_dropout_*.json"))
    l2 = choose_best(results_dir.glob("exp_regularisation_l2_*.json"))
    batchnorm = choose_best(results_dir.glob("exp_regularisation_batchnorm_*.json"))
    early_stopping = choose_best(results_dir.glob("exp_regularisation_early_stopping_*.json"))
    optimizer = choose_best(results_dir.glob("exp_optimiseurs_*.json"))

    optimizer_params = optimizer.get("params") or {}
    config = {
        "augmentation_level": best_augmentation_level(augmentation),
        "dropout": (dropout.get("params") or {}).get("dropout", 0.3),
        "l2": (l2.get("params") or {}).get("l2", 0.0),
        "batchnorm": (batchnorm.get("params") or {}).get("batchnorm", False),
        "early_stopping": (early_stopping.get("params") or {}).get("early_stopping", True),
        "optimizer": optimizer_params.get("optimizer", "adam"),
    }
    for key in ("learning_rate", "momentum"):
        if key in optimizer_params:
            config[key] = optimizer_params[key]

    selected = {
        "augmentation": augmentation["name"],
        "dropout": dropout["name"],
        "l2": l2["name"],
        "batchnorm": batchnorm["name"],
        "early_stopping": early_stopping["name"],
        "optimizer": optimizer["name"],
    }
    return config, selected


def result_accuracy(result):
    params = result.get("params") or {}
    return (
        params.get("test_accuracy_mean", result["test_accuracy"]),
        params.get("test_accuracy_std", 0.0),
    )


def plot_comparison(results):
    """Compare l'accuracy test moyenne du CNN amélioré, du CNN de base et du TL."""
    labels = [result["label"] for result in results]
    means = [result["accuracy_mean"] for result in results]
    stds = [result["accuracy_std"] for result in results]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(labels, means, yerr=stds, capsize=4, color=["#9ecae1", "#3182bd", "#756bb1"])
    ax.bar_label(bars, labels=[f"{mean:.1%}" for mean in means], padding=4)
    ax.set_ylabel("Accuracy test")
    ax.set_ylim(0, max(mean + std for mean, std in zip(means, stds)) + 0.08)
    ax.set_title("CNN amélioré face aux modèles de référence")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path = FIGURES_DIR / "cnn_ameliore_comparison.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f"Figure -> {path.relative_to(ROOT)}")


def plot_class_f1(results):
    """Compare le F1 test de chaque classe entre les trois modèles."""
    x = np.arange(len(common.CLASSES))
    width = 0.26
    fig, ax = plt.subplots(figsize=(13, 5))
    for i, result in enumerate(results):
        values = [result["f1_per_class"][name] for name in common.CLASSES]
        ax.bar(x + (i - 1) * width, values, width, label=result["label"])
    ax.set_xticks(x, common.CLASSES, rotation=30, ha="right")
    ax.set_ylabel("F1 test par classe")
    ax.set_ylim(0, 1)
    ax.set_title("F1 par classe : CNN amélioré, CNN de base et DenseNet121")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path = FIGURES_DIR / "cnn_ameliore_f1_par_classe.png"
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

    config, selected = select_configuration()
    print("Réglages choisis selon la validation :")
    for category, name in selected.items():
        print(f"  {category}: {name}")

    runs = []
    for seed in seeds:
        print(f"\n=== CNN amélioré | seed {seed} ===")
        runs.append(run(config, seed, epochs=epochs, patience=patience))

    stats = summarize_runs(runs)
    print(
        f"CNN amélioré: val={stats['val_accuracy_mean']:.4f} "
        f"+/- {stats['val_accuracy_std']:.4f}; "
        f"test={stats['test_accuracy_mean']:.4f} "
        f"+/- {stats['test_accuracy_std']:.4f}"
    )

    if args.quick:
        return

    improved = save_experiment(
        "exp_cnn_ameliore",
        "CNN amélioré",
        {
            **config,
            "selected_configs": selected,
            "max_epochs": epochs,
            "patience": patience,
        },
        runs,
        seeds,
        notes="Les hyperparamètres combinés sont sélectionnés individuellement sur la validation.",
    )

    references = []
    for name, label in (
        ("cnn_base", "CNN de base"),
        ("tl_densenet121_finetune", "DenseNet121 fine-tuné"),
    ):
        path = common.RESULTS_DIR / f"{name}.json"
        if not path.exists():
            raise FileNotFoundError(f"Résultat de référence introuvable : {path}")
        result = read_result(path)
        accuracy_mean, accuracy_std = result_accuracy(result)
        references.append({
            "name": name,
            "label": label,
            "accuracy_mean": accuracy_mean,
            "accuracy_std": accuracy_std,
            "macro_f1": result["test_macro_f1"],
            "n_params": result.get("n_params"),
            "train_time_s": result.get("train_time_s"),
            "f1_per_class": result.get("f1_per_class", {}),
        })

    improved_params = improved.get("params") or {}
    references.append({
        "name": "exp_cnn_ameliore",
        "label": "CNN amélioré",
        "accuracy_mean": improved_params.get("test_accuracy_mean", improved["test_accuracy"]),
        "accuracy_std": improved_params.get("test_accuracy_std", 0.0),
        "macro_f1": improved["test_macro_f1"],
        "n_params": improved["n_params"],
        "train_time_s": improved["train_time_s"],
        "f1_per_class": improved["f1_per_class"],
    })

    plot_comparison(references)
    plot_class_f1(references)
    print("\nComparaison test (F1 et métriques détaillées dans les fichiers JSON) :")
    for result in references:
        print(
            f"{result['label']}: accuracy={result['accuracy_mean']:.4f} "
            f"+/- {result['accuracy_std']:.4f}; macro-F1={result['macro_f1']:.4f}; "
            f"paramètres={result['n_params']}; temps={result['train_time_s']}"
        )


if __name__ == "__main__":
    main()
