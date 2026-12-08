"""Compare les réglages de régularisation du CNN, dont un balayage complet du Dropout."""

import argparse
from pathlib import Path

# Importer exp_utils (TensorFlow) avant matplotlib/sklearn (common) pour éviter un conflit DLL sous Windows
from exp_utils import BASE_CONFIG, run, save_experiment, summarize_runs
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import common


ROOT = Path(__file__).resolve().parent
FIGURES_DIR = ROOT / "figures" / "experiments"
SEEDS = (42, 43, 44)

DROPOUT_VALUES = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)


def dropout_suffix(rate):
    if rate == 0.0:
        return "dropout_0"
    return f"dropout_{str(rate).replace('.', '')}"


DROPOUT_CONFIGS = [
    (dropout_suffix(rate), f"Dropout {rate:g}", {"dropout": rate})
    for rate in DROPOUT_VALUES
]

OTHER_CONFIGS = [
    ("l2_0", "L2 0", {"l2": 0.0}),
    ("l2_1e-4", "L2 1e-4", {"l2": 1e-4}),
    ("l2_1e-3", "L2 1e-3", {"l2": 1e-3}),
    ("batchnorm_non", "Sans BatchNorm", {"batchnorm": False}),
    ("batchnorm_oui", "Avec BatchNorm", {"batchnorm": True}),
    ("early_stopping_oui", "Early stopping", {"early_stopping": True}),
    ("early_stopping_non", "Sans early stopping", {"early_stopping": False}),
]

CONFIGS = DROPOUT_CONFIGS + OTHER_CONFIGS


def plot_results(results):
    """Compare les moyennes validation/test avec leur variabilité entre seeds."""
    labels = [result["label"] for result in results]
    x = np.arange(len(results))
    width = 0.38
    fig, ax = plt.subplots(figsize=(14, 5))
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
    ax.set_xticks(x, labels, rotation=30, ha="right")
    ax.set_ylabel("Accuracy moyenne")
    ax.set_ylim(0, 1)
    ax.set_title("Effet des réglages de régularisation (tous les Dropouts + L2 + BatchNorm + EarlyStopping)")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path = FIGURES_DIR / "regularisation_results.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f"Figure -> {path.relative_to(ROOT)}")


def plot_dropouts(dropout_results):
    """Trace spécifiquement l'évolution de l'accuracy selon le taux de Dropout testé."""
    rates = [r["config"]["dropout"] for r in dropout_results]
    val_means = [r["val_accuracy_mean"] for r in dropout_results]
    val_stds = [r["val_accuracy_std"] for r in dropout_results]
    test_means = [r["test_accuracy_mean"] for r in dropout_results]
    test_stds = [r["test_accuracy_std"] for r in dropout_results]

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.errorbar(rates, val_means, yerr=val_stds, marker="o", capsize=4, lw=2,
                color="#6baed6", label="Validation (3 seeds)")
    ax.errorbar(rates, test_means, yerr=test_stds, marker="s", capsize=4, lw=2,
                color="#08519c", label="Test (3 seeds)")
    for r, vm, tm in zip(rates, val_means, test_means):
        ax.annotate(f"{vm:.1%}", (r, vm), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=8, color="#2b6cb0")
        ax.annotate(f"{tm:.1%}", (r, tm), textcoords="offset points", xytext=(0, -14),
                    ha="center", fontsize=8, color="#08519c")

    ax.set_xticks(rates, [f"{r:g}" for r in rates])
    ax.set_xlabel("Taux de Dropout")
    ax.set_ylabel("Accuracy moyenne")
    lo = min(min(val_means), min(test_means)) - 0.03
    hi = max(max(val_means), max(test_means)) + 0.03
    ax.set_ylim(max(0, lo), min(1, hi))
    ax.set_title("Liste et impact de tous les taux de Dropout testés (0.0 à 0.7)")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    path = FIGURES_DIR / "regularisation_dropout.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f"Figure -> {path.relative_to(ROOT)}")


def plot_histories(results):
    """Trace les courbes des réglages de référence et du cas sans early stopping."""
    selected = [
        "exp_regularisation_dropout_03",
        "exp_regularisation_dropout_0",
        "exp_regularisation_dropout_07",
        "exp_regularisation_l2_1e-3",
        "exp_regularisation_batchnorm_oui",
        "exp_regularisation_early_stopping_non",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for name in selected:
        result = next((item for item in results if item["name"] == name), None)
        if result is None:
            continue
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


def write_dropout_list(dropout_results, saved_json_by_name):
    """Écrit la liste complète et le tableau récapitulatif de tous les Dropouts testés."""
    lines = [
        "# Liste de tous les taux de Dropout testés",
        "",
        f"Valeurs testées (sur le CNN de base, 3 seeds `{list(SEEDS)}`, max 30 époques, patience 5) : "
        + ", ".join(f"`{r:g}`" for r in DROPOUT_VALUES)
        + ".",
        "",
        "| Taux de Dropout | Identifiant JSON | Val accuracy (moy ± std) | Test accuracy (moy ± std) | Macro F1 (seed 42) | Époques (seed 42) |",
        "|---|---|---|---|---|---|",
    ]
    best_val = max(dropout_results, key=lambda r: r["val_accuracy_mean"])
    for res in dropout_results:
        rate = res["config"]["dropout"]
        name = res["name"]
        saved = saved_json_by_name[name]
        lines.append(
            f"| {rate:g} | `{name}` | "
            f"{res['val_accuracy_mean']:.2%} ± {res['val_accuracy_std']:.2%} | "
            f"{res['test_accuracy_mean']:.2%} ± {res['test_accuracy_std']:.2%} | "
            f"{saved['test_macro_f1']:.2%} | {saved['epochs']} |"
        )
    lines.extend([
        "",
        f"Meilleur taux sur la validation : **Dropout {best_val['config']['dropout']:g}** "
        f"(validation = {best_val['val_accuracy_mean']:.2%} ± {best_val['val_accuracy_std']:.2%}, "
        f"test = {best_val['test_accuracy_mean']:.2%} ± {best_val['test_accuracy_std']:.2%}).",
        "",
        "Figure associée : `figures/experiments/regularisation_dropout.png`.",
    ])
    out = common.RESULTS_DIR / "liste_dropouts.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Liste Dropouts -> {out.relative_to(ROOT)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="2 époques et une seed, sans sauvegarde")
    args = parser.parse_args()
    seeds = (42,) if args.quick else SEEDS
    epochs = 2 if args.quick else 30
    patience = 5

    data = common.load_split()
    cache = {}
    summaries = []
    for suffix, label, config in CONFIGS:
        full_cfg = {**BASE_CONFIG, **config}
        # Évite de ré-entraîner à l'identique la configuration de référence (dropout=0.3, l2=0, sans BN, ES=True)
        key = (
            full_cfg.get("dropout", 0.3),
            full_cfg.get("l2", 0.0),
            full_cfg.get("batchnorm", False),
            full_cfg.get("early_stopping", True),
        )
        runs = []
        for seed in seeds:
            if (key, seed) in cache:
                print(f"\n=== Régularisation: {label} | seed {seed} (réutilisé) ===")
                runs.append(cache[(key, seed)])
            else:
                print(f"\n=== Régularisation: {label} | seed {seed} ===")
                res_run = run(full_cfg, seed, epochs=epochs, patience=patience, data=data)
                cache[(key, seed)] = res_run
                runs.append(res_run)
        summaries.append({
            "name": f"exp_regularisation_{suffix}",
            "label": label,
            "config": full_cfg,
            "runs": runs,
            **summarize_runs(runs),
        })

    dropout_summaries = [s for s in summaries if s["name"].startswith("exp_regularisation_dropout_")]

    if not args.quick:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        saved_json_by_name = {}
        for result in summaries:
            saved = save_experiment(
                result["name"],
                f"CNN - {result['label']}",
                {**result["config"], "max_epochs": epochs, "patience": patience},
                result["runs"],
                seeds,
            )
            saved_json_by_name[result["name"]] = saved
        plot_results(summaries)
        plot_dropouts(dropout_summaries)
        plot_histories(summaries)
        write_dropout_list(dropout_summaries, saved_json_by_name)

    print("\n=== Liste complète des Dropouts testés ===")
    for result in dropout_summaries:
        print(
            f"  Dropout {result['config']['dropout']:g} : "
            f"val={result['val_accuracy_mean']:.4f} +/- {result['val_accuracy_std']:.4f} | "
            f"test={result['test_accuracy_mean']:.4f} +/- {result['test_accuracy_std']:.4f}"
        )

    print("\n=== Résumé de toutes les régularisations ===")
    for result in summaries:
        print(
            f"{result['label']}: val={result['val_accuracy_mean']:.4f} "
            f"+/- {result['val_accuracy_std']:.4f}; "
            f"test={result['test_accuracy_mean']:.4f} "
            f"+/- {result['test_accuracy_std']:.4f}"
        )


if __name__ == "__main__":
    main()
