"""Recherche par grille de combinaisons d'hyperparamètres pour le CNN amélioré.

Contrairement à une sélection naïve des meilleurs hyperparamètres pris séparément,
ce script teste toutes les combinaisons d'une grille (Dropout, L2, BatchNorm,
augmentation par ajout) sur le jeu de validation (sans jamais regarder le test),
confirme les meilleures combinaisons sur 3 seeds, puis évalue la gagnante une fois
sur le jeu de test.
"""

import argparse
import itertools
import json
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

# Grille des combinaisons testées (32 combinaisons au total)
GRID_DROPOUTS = (0.0, 0.3, 0.5, 0.6)
GRID_L2 = (0.0, 1e-4)
GRID_BATCHNORM = (False, True)
GRID_AUG_LEVELS = (0, 3)  # 0 = sans (5 600 img), 3 = flip+trans+zoom+rot ajoutés (11 200 img)


def read_result(path):
    return json.loads(path.read_text(encoding="utf-8"))


def format_combo(cfg):
    aug_txt = "Sans aug" if cfg["augmentation_level"] == 0 else f"Aug lvl{cfg['augmentation_level']} (ajout)"
    bn_txt = "BN" if cfg["batchnorm"] else "Sans BN"
    return f"drop={cfg['dropout']:g}, l2={cfg['l2']:g}, {bn_txt}, {aug_txt}"


def build_grid():
    combos = []
    for dropout, l2, batchnorm, aug_level in itertools.product(
        GRID_DROPOUTS, GRID_L2, GRID_BATCHNORM, GRID_AUG_LEVELS
    ):
        combos.append({
            **BASE_CONFIG,
            "dropout": dropout,
            "l2": l2,
            "batchnorm": batchnorm,
            "early_stopping": True,
            "augmentation_level": aug_level,
            "augmentation_mode": "ajout",
        })
    return combos


def result_accuracy(result):
    params = result.get("params") or {}
    return (
        params.get("test_accuracy_mean", result["test_accuracy"]),
        params.get("test_accuracy_std", 0.0),
    )


def plot_grid_heatmap(grid_records):
    """Affiche l'accuracy de validation (seed 42) pour les 32 combinaisons testées."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    row_keys = [(bn, l2) for bn in GRID_BATCHNORM for l2 in GRID_L2]
    row_labels = [f"{'BN' if bn else 'Sans BN'} | L2={l2:g}" for bn, l2 in row_keys]
    col_labels = [f"Drop {d:g}" for d in GRID_DROPOUTS]

    lookup = {
        (r["config"]["batchnorm"], r["config"]["l2"], r["config"]["dropout"], r["config"]["augmentation_level"]):
        r["val_accuracy"]
        for r in grid_records
    }
    vals = list(lookup.values())
    vmin, vmax = min(vals), max(vals)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
    aug_titles = {0: "Sans augmentation (5 600 img)", 3: "Augmentation ajoutée lvl3 (11 200 img)"}

    for ax, aug_level in zip(axes, GRID_AUG_LEVELS):
        mat = np.array([
            [lookup[(bn, l2, d, aug_level)] for d in GRID_DROPOUTS]
            for bn, l2 in row_keys
        ])
        im = ax.imshow(mat, cmap="YlGnBu", vmin=vmin, vmax=vmax, aspect="auto")
        for i in range(len(row_keys)):
            for j in range(len(GRID_DROPOUTS)):
                v = mat[i, j]
                ax.text(
                    j, i, f"{v:.2%}",
                    ha="center", va="center", fontsize=8.5,
                    color="white" if v > (vmin + 0.6 * (vmax - vmin)) else "#191919",
                )
        ax.set_xticks(range(len(GRID_DROPOUTS)), col_labels)
        ax.set_yticks(range(len(row_keys)), row_labels)
        ax.set_title(aug_titles[aug_level], fontsize=10)

    fig.colorbar(im, ax=axes, fraction=0.025, pad=0.03, label="Accuracy validation (seed 42)")
    fig.suptitle("Grille des 32 combinaisons d'hyperparamètres (accuracy sur validation)", fontsize=12)
    fig.savefig(FIGURES_DIR / "grid_search_hyperparametres.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure -> {(FIGURES_DIR / 'grid_search_hyperparametres.png').relative_to(ROOT)}")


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
    ax.set_title("CNN amélioré (grid search) face aux modèles de référence")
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


def write_grid_report(grid_records, top_candidates, winner):
    """Enregistre le tableau complet des combinaisons testées dans results/tableau_hyperparametres.md."""
    ranked = sorted(grid_records, key=lambda r: -r["val_accuracy"])
    lines = [
        "# Recherche par grille d'hyperparamètres (CNN amélioré)",
        "",
        f"Étape 1 : **{len(ranked)} combinaisons** évaluées sur la validation (seed 42, sans toucher au jeu de test).",
        "",
        "## Top 5 des combinaisons confirmées sur 3 seeds (validation uniquement pour choisir)",
        "",
        "| Rang | Combinaison | Val accuracy (moy ± std, 3 seeds) |",
        "|---|---|---|",
    ]
    for rank, cand in enumerate(sorted(top_candidates, key=lambda c: -c["val_mean"]), start=1):
        lines.append(
            f"| {rank} | `{format_combo(cand['config'])}` | "
            f"{cand['val_mean']:.2%} ± {cand['val_std']:.2%} |"
        )
    lines.extend([
        "",
        f"**Combinaison retenue** : `{format_combo(winner['config'])}` "
        f"(validation = {winner['val_mean']:.2%} ± {winner['val_std']:.2%}, "
        f"test = {winner['test_mean']:.2%} ± {winner['test_std']:.2%}).",
        "",
        "## Toutes les combinaisons testées (étape 1, seed 42, triées par val_accuracy)",
        "",
        "| # | Dropout | L2 | BatchNorm | Augmentation (ajout) | Val accuracy | Époques |",
        "|---|---|---|---|---|---|---|",
    ])
    for idx, rec in enumerate(ranked, start=1):
        c = rec["config"]
        aug_txt = "Aucune (5 600)" if c["augmentation_level"] == 0 else f"Niveau {c['augmentation_level']} ajouté (11 200)"
        lines.append(
            f"| {idx} | {c['dropout']:g} | {c['l2']:g} | {'Oui' if c['batchnorm'] else 'Non'} | "
            f"{aug_txt} | {rec['val_accuracy']:.2%} | {rec['epochs']} |"
        )
    out = common.RESULTS_DIR / "tableau_hyperparametres.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Tableau combinaisons -> {out.relative_to(ROOT)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="4 combinaisons, 2 époques, 1 seed, sans sauvegarde")
    args = parser.parse_args()

    epochs = 2 if args.quick else 30
    patience = 5
    data = common.load_split()
    combos = build_grid()
    if args.quick:
        combos = combos[:4]

    # Étape 1 : balayage de la grille sur seed 42 (validation uniquement, evaluate_test=False)
    grid_records = []
    for i, cfg in enumerate(combos, start=1):
        print(f"\n=== Grille [{i}/{len(combos)}] : {format_combo(cfg)} ===")
        res_s42 = run(cfg, 42, epochs=epochs, patience=patience, data=data, evaluate_test=False)
        grid_records.append({
            "config": cfg,
            "val_accuracy": res_s42["val_accuracy"],
            "epochs": res_s42["epochs"],
            "run_s42": res_s42,
        })

    # Étape 2 : confirmer le top K sur les 3 seeds (sans évaluer le test)
    top_k = 2 if args.quick else 5
    seeds = (42,) if args.quick else SEEDS
    ranked = sorted(grid_records, key=lambda r: -r["val_accuracy"])
    top_candidates = []
    for idx, rec in enumerate(ranked[:top_k], start=1):
        cfg = rec["config"]
        runs_val = [rec["run_s42"]]
        for seed in seeds:
            if seed == 42:
                continue
            print(f"\n=== Confirmation Top {idx}/{top_k} ({format_combo(cfg)}) | seed {seed} ===")
            runs_val.append(run(cfg, seed, epochs=epochs, patience=patience, data=data, evaluate_test=False))
        vals = [r["val_accuracy"] for r in runs_val]
        top_candidates.append({
            "config": cfg,
            "val_mean": float(np.mean(vals)),
            "val_std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
        })

    # Choix final strictement sur la moyenne de validation des 3 seeds
    best_cand = max(top_candidates, key=lambda c: c["val_mean"])
    best_cfg = best_cand["config"]
    print(f"\n=== Évaluation finale sur TEST de la meilleure combinaison : {format_combo(best_cfg)} ===")
    final_runs = []
    for seed in seeds:
        final_runs.append(run(best_cfg, seed, epochs=epochs, patience=patience, data=data, evaluate_test=True))

    stats = summarize_runs(final_runs)
    winner = {
        "config": best_cfg,
        "val_mean": stats["val_accuracy_mean"],
        "val_std": stats["val_accuracy_std"],
        "test_mean": stats["test_accuracy_mean"],
        "test_std": stats["test_accuracy_std"],
    }
    print(
        f"CNN amélioré ({format_combo(best_cfg)}) : "
        f"val={stats['val_accuracy_mean']:.4f} +/- {stats['val_accuracy_std']:.4f} | "
        f"test={stats['test_accuracy_mean']:.4f} +/- {stats['test_accuracy_std']:.4f}"
    )

    if args.quick:
        return

    improved = save_experiment(
        "exp_cnn_ameliore",
        f"CNN amélioré ({format_combo(best_cfg)})",
        {
            **best_cfg,
            "max_epochs": epochs,
            "patience": patience,
            "n_combinations_tested": len(combos),
            "top_candidates_val": [
                {"config": format_combo(c["config"]), "val_mean": c["val_mean"], "val_std": c["val_std"]}
                for c in sorted(top_candidates, key=lambda x: -x["val_mean"])
            ],
        },
        final_runs,
        seeds,
        notes=(
            f"Meilleure combinaison issue d'un grid search sur {len(combos)} combinaisons "
            "(sélection sur validation uniquement, puis évaluation sur 3 seeds)."
        ),
    )

    plot_grid_heatmap(grid_records)
    write_grid_report(grid_records, top_candidates, winner)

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


if __name__ == "__main__":
    main()
