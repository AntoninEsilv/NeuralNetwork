"""
Synthèse du bloc transfer learning, à partir des fichiers results/tl_*.json (et results/cnn_base.json s'il existe).

Produit :
  - results/tableau_transfer.md                     tableau comparatif (accuracy, F1, coût)
  - figures/transfer/comparaison_modeles.png        accuracy test et temps d'entraînement par modèle
  - figures/transfer/courbes_gele_vs_finetune.png   accuracy de validation par époque : gelé contre fine-tuné
  - figures/transfer/f1_par_classe.png              F1 par classe et par modèle
  - figures/transfer/resolution.png                 effet de la taille d'entrée (si les runs 64 / 112 px existent)
  - figures/transfer/taille_donnees.png             accuracy en fonction du nombre d'images d'entraînement,
                                                    DenseNet fine-tuné contre CNN (si les runs exp_datasize_* existent)
  - results/tableau_taille_donnees.md               les mêmes chiffres en tableau

Il complète aussi le JSON (seed 42) de chaque run répété sur plusieurs seeds avec la moyenne et l'écart-type
(params.test_accuracy_mean / test_accuracy_std / val_accuracy_mean / val_accuracy_std / seeds), les mêmes champs
que le bloc Expériences : compare_results.py peut ainsi remplir sa colonne « Accuracy moyenne (seeds) ».

Usage : python transfer_summary.py
"""

import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

import common

# Couleurs : une teinte par famille de modèle (fixe, quel que soit le nombre de runs présents),
# et le mode (gelé / fine-tuné) codé par la forme du marqueur et le style de trait, pas par la couleur.
COLORS = {"densenet121": "#257de0", "mobilenet_v2": "#f47230", "cnn": "#666666"}
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#84b9f3", "#257de0", "#0f4a96"])
NICE = {"densenet121": "DenseNet121", "mobilenet_v2": "MobileNetV2"}
MAIN_RUNS = ["tl_densenet121_finetune", "tl_densenet121_frozen", "tl_mobilenet_v2_finetune", "tl_mobilenet_v2_frozen"]


def load():
    runs = {}
    for name in MAIN_RUNS + ["tl_densenet121_finetune_64px", "tl_densenet121_finetune_112px", "cnn_base"]:
        path = common.RESULTS_DIR / f"{name}.json"
        if path.exists():
            runs[name] = json.loads(path.read_text(encoding="utf-8"))
    return runs


def seed_files(name):
    """Le JSON du run `name` (seed 42) suivi de ses répétitions `name_seedXX.json`, s'ils existent."""
    return [p for p in [common.RESULTS_DIR / f"{name}.json", *sorted(common.RESULTS_DIR.glob(f"{name}_seed*.json"))]
            if p.exists()]


def seed_stats(name):
    """Accuracy test du run `name` (seed 42) et de ses répétitions `name_seedXX` : (moyenne, écart-type, n).

    Écart-type « échantillon » (ddof=1) : avec 3 seeds, c'est l'estimation non biaisée de la variabilité.
    """
    accs = [json.loads(p.read_text(encoding="utf-8"))["test_accuracy"] for p in seed_files(name)]
    if len(accs) < 2:
        return None
    return float(np.mean(accs)), float(np.std(accs, ddof=1)), len(accs)


def write_seed_stats():
    """Ajoute moyenne et écart-type sur les seeds dans le JSON seed 42 de chaque run répété (voir docstring)."""
    for path in sorted(common.RESULTS_DIR.glob("*.json")):
        name = path.stem
        if "_seed" in name or not (name.startswith("tl_") or name.startswith("exp_datasize_tl_")):
            continue
        runs = [json.loads(p.read_text(encoding="utf-8")) for p in seed_files(name)]
        if len(runs) < 2:
            continue
        test = [r["test_accuracy"] for r in runs]
        val = [r["params"]["best_val_acc"] for r in runs]
        r0 = runs[0]
        r0["params"].update(
            seeds=[r["params"]["seed"] for r in runs],
            test_accuracy_mean=float(np.mean(test)), test_accuracy_std=float(np.std(test, ddof=1)),
            val_accuracy_mean=float(np.mean(val)), val_accuracy_std=float(np.std(val, ddof=1)),
        )
        path.write_text(json.dumps(r0, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Moyenne sur {len(runs)} seeds -> {path.relative_to(common.ROOT)}")


def train_time(name, r):
    """Temps d'entraînement en secondes, hors calibrage de cuDNN.

    La 1re époque de chaque phase dure 30 à 75 s de plus que les autres : cuDNN y teste ses algorithmes
    de convolution pour les nouvelles tailles de tenseurs. Ce coût fixe ne dépend ni du modèle ni de la
    résolution et fausserait la comparaison : on remplace cette époque par la médiane des autres époques
    de la même phase. Durées lues dans l'historique (runs récents) ou, à défaut, dans results/logs/<nom>.log.
    """
    h = r.get("history") or {}
    times = h.get("epoch_time_s")
    if times is None:
        log = common.RESULTS_DIR / "logs" / f"{name}.log"
        if not log.exists():
            return r.get("train_time_s")
        times = [float(s) for s in re.findall(r"époque \d+/\d+ \|.*\| (\d+)s", log.read_text(encoding="utf-8"))]
    phases = h.get("phase") or ["?"] * len(times)
    if len(times) != len(phases):
        return r.get("train_time_s")
    total = 0.0
    for ph in dict.fromkeys(phases):          # phases dans l'ordre, sans doublon
        tp = [t for t, p in zip(times, phases) if p == ph]
        if len(tp) > 1:
            tp[0] = float(np.median(tp[1:]))
        total += sum(tp)
    return total


def label(name, r):
    if name == "cnn_base":
        return "CNN from scratch"
    p = r["params"]
    mode = "fine-tuning" if p["mode"] == "finetune" else "gelé"
    size = "" if p["img_size"] == 224 else f" {p['img_size']}px"
    return f"{NICE[p['backbone']]} {mode}{size}"


def family(name, r):
    return "cnn" if name == "cnn_base" else r["params"]["backbone"]


def style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c2c2c2")
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def save(fig, name):
    path = common.FIGURES_DIR / "transfer" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure -> {path.relative_to(common.ROOT)}")


def table(runs):
    shirt = common.CLASSES.index("Shirt")
    lines = ["| Modèle | Accuracy test (seed 42) | Moyenne ± écart-type (seeds) | Macro F1 | F1 Shirt "
             "| Paramètres entraînés | Paramètres totaux | Temps d'entraînement (hors calibrage) | Inférence "
             "| Meilleure époque |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in sorted(runs.items(), key=lambda kv: -kv[1]["test_accuracy"]):
        p = r.get("params", {})
        trained = p.get("trainable_params_phase2") or p.get("trainable_params_phase1") or r.get("n_params")
        t = train_time(name, r)
        inf = p.get("inference_ms_per_image")
        st = seed_stats(name)
        st_txt = "" if st is None else f"{st[0]:.2%} ± {st[1]:.2%} (n={st[2]})"
        lines.append(
            f"| {label(name, r)} (`{name}`) | {r['test_accuracy']:.2%} | {st_txt} | {r['test_macro_f1']:.4f} "
            f"| {r['f1_per_class'][common.CLASSES[shirt]]:.4f} "
            f"| {trained:,} | {r['n_params']:,} | {'' if t is None else f'{t:.0f} s'} "
            f"| {'' if inf is None else f'{inf:.2f} ms/image'} "
            f"| {str(p['best_epoch']) + '/' + str(r['epochs']) if p.get('best_epoch') else ''} |".replace(",", " ")
        )
    out = common.RESULTS_DIR / "tableau_transfer.md"
    out.write_text("\n".join(lines) + "\n\nTest : 3 000 images (300 par classe). Meilleure époque choisie sur la "
                   "validation. Temps du transfer learning mesurés sur une RTX 2060, hors calibrage cuDNN de la 1re époque de chaque "
                   "phase (voir train_time() dans transfer_summary.py).\n", encoding="utf-8")
    print(f"Tableau -> {out.relative_to(common.ROOT)}")
    print("\n".join(lines))


def fig_comparaison(runs):
    names = [n for n in MAIN_RUNS + ["cnn_base"] if n in runs]
    names.sort(key=lambda n: runs[n]["test_accuracy"])
    y = np.arange(len(names))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 0.55 * len(names) + 1.6), sharey=True,
                                   gridspec_kw={"width_ratios": [1.4, 1]})
    for k, n in enumerate(names):
        r = runs[n]
        c = COLORS[family(n, r)]
        frozen = r.get("params", {}).get("mode") == "frozen"
        st = seed_stats(n)
        acc = st[0] if st else r["test_accuracy"]
        ax1.plot([0.80, acc], [k, k], color=GRID, lw=1.5, zorder=1)
        if st:   # moustache = ± 1 écart-type sur les seeds
            ax1.errorbar(acc, k, xerr=st[1], color=INK2, capsize=4, lw=1.2, zorder=2)
        ax1.scatter(acc, k, s=90, zorder=3, color="white" if frozen else c, edgecolor=c, linewidth=2)
        txt = f"{acc:.1%}" + (f" ± {st[1]:.1%} ({st[2]} seeds)" if st else "")
        ax1.text(acc + (st[1] if st else 0) + 0.004, k, txt, va="center", fontsize=9, color=INK)
        t = train_time(n, r) or 0
        ax2.barh(k, t / 60, height=0.55, color="white" if frozen else c, edgecolor=c, linewidth=1.5)
        ax2.text(t / 60 + 0.08, k, f"{t / 60:.1f} min", va="center", fontsize=9, color=INK)
    ax1.set_yticks(y, [label(n, runs[n]) for n in names], color=INK)
    ax1.set_xlim(0.80, 0.97)
    ax1.set_xlabel("accuracy test, 3 000 images (moustache : ± 1 écart-type sur 3 seeds)", color=INK2)
    ax1.set_title("Performance", loc="left", color=INK, fontsize=11)
    ax2.set_xlabel("minutes d'entraînement (transfer learning : RTX 2060, hors calibrage cuDNN)", color=INK2)
    ax2.set_title("Coût", loc="left", color=INK, fontsize=11)
    ax2.set_xlim(0, max((train_time(n, runs[n]) or 0) for n in names) / 60 * 1.25)
    for ax in (ax1, ax2):
        style_axes(ax)
    handles = [Line2D([], [], marker="o", ls="", ms=8, color=COLORS["densenet121"], label="fine-tuning (plein)"),
               Line2D([], [], marker="o", ls="", ms=8, mfc="white", mec=COLORS["densenet121"], mew=2,
                      label="backbone gelé (creux)")]
    ax1.legend(handles=handles, loc="lower right", frameon=False, fontsize=8)
    fig.tight_layout()
    save(fig, "comparaison_modeles.png")


def fig_courbes(runs):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for n in MAIN_RUNS:
        if n not in runs:
            continue
        r = runs[n]
        va = r["history"]["val_acc"]
        frozen = r["params"]["mode"] == "frozen"
        c = COLORS[r["params"]["backbone"]]
        ep = np.arange(1, len(va) + 1)
        ax.plot(ep, va, ls="--" if frozen else "-", lw=2, color=c, marker="o", ms=4,
                mfc="white" if frozen else c, label=label(n, r))
    epochs_head = runs.get("tl_densenet121_finetune", {}).get("params", {}).get("epochs_head", 3)
    ax.axvline(epochs_head + 0.5, color="#c2c2c2", lw=1)
    ax.text(epochs_head + 0.6, ax.get_ylim()[0] + 0.005, "dégel du backbone (fine-tuning)", fontsize=8, color=INK2)
    ax.set_xlabel("époque", color=INK2)
    ax.set_ylabel("accuracy de validation", color=INK2)
    ax.set_title("Gelé contre fine-tuné : accuracy de validation par époque", loc="left", color=INK, fontsize=11)
    ax.set_xlim(0.5, max(len(runs[n]["history"]["val_acc"]) for n in MAIN_RUNS if n in runs) + 0.5)
    style_axes(ax)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    save(fig, "courbes_gele_vs_finetune.png")


def fig_f1(runs):
    names = sorted(runs, key=lambda n: -runs[n]["test_accuracy"])
    M = np.array([[runs[n]["f1_per_class"][c] for c in common.CLASSES] for n in names])
    fig, ax = plt.subplots(figsize=(12, 0.5 * len(names) + 1.8))
    lo = np.floor(M.min() * 20) / 20
    im = ax.imshow(M, cmap=BLUES, vmin=lo, vmax=1.0, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if v > lo + 0.6 * (1 - lo) else INK)
    ax.set_xticks(range(10), common.CLASSES, rotation=30, ha="right", color=INK, fontsize=9)
    ax.set_yticks(range(len(names)), [label(n, runs[n]) for n in names], color=INK, fontsize=9)
    ax.set_title("F1 par classe sur le test (plus foncé = meilleur)", loc="left", color=INK, fontsize=11)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.ax.tick_params(labelsize=8, colors=INK2)
    cb.outline.set_visible(False)
    fig.tight_layout()
    save(fig, "f1_par_classe.png")


def fig_resolution(runs):
    names = [n for n in ["tl_densenet121_finetune_64px", "tl_densenet121_finetune_112px", "tl_densenet121_finetune"]
             if n in runs]
    if len(names) < 2:
        return
    sizes = [runs[n]["params"]["img_size"] for n in names]
    acc = [runs[n]["test_accuracy"] for n in names]
    t = [train_time(n, runs[n]) / 60 for n in names]
    c = COLORS["densenet121"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
    ax1.plot(sizes, acc, "-o", color=c, lw=2, ms=8)
    for s, a in zip(sizes, acc):
        ax1.annotate(f"{a:.1%}", (s, a), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=9, color=INK)
    ax1.set_title("Accuracy test", loc="left", color=INK, fontsize=11)
    ax1.set_ylim(min(acc) - 0.02, max(acc) + 0.015)
    ax2.bar([str(s) for s in sizes], t, color=c, width=0.5)
    for k, v in enumerate(t):
        ax2.text(k, v + max(t) * 0.02, f"{v:.1f} min", ha="center", fontsize=9, color=INK)
    ax2.set_title("Temps d'entraînement (min, hors calibrage cuDNN)", loc="left", color=INK, fontsize=11)
    ax1.set_xticks(sizes)
    for ax in (ax1, ax2):
        style_axes(ax)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.grid(axis="x", visible=False)
        ax.set_xlabel("taille d'entrée (pixels de côté)", color=INK2)
    fig.suptitle("DenseNet121 fine-tuné : effet de la résolution d'entrée", x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout()
    save(fig, "resolution.png")


def datasize_points(prefix, full_name):
    """[(n_train, moyenne, écart-type ou None, n_seeds)] pour les runs `<prefix><pourcentage>` et le run complet.

    Le point à 100 % est le run complet du même modèle (`full_name`) : même protocole, tout le train.
    """
    pts = {}
    for path in common.RESULTS_DIR.glob(f"{prefix}*.json"):
        m = re.fullmatch(re.escape(prefix) + r"(\d+)", path.stem)
        if m:
            pts[int(m.group(1))] = path.stem
    if (common.RESULTS_DIR / f"{full_name}.json").exists():
        pts.setdefault(100, full_name)
    out = []
    for pct, name in sorted(pts.items()):
        r = json.loads((common.RESULTS_DIR / f"{name}.json").read_text(encoding="utf-8"))
        st = seed_stats(name)
        p = r.get("params") or {}
        if st is None and p.get("test_accuracy_mean") is not None:      # format du bloc Expériences
            st = (p["test_accuracy_mean"], p.get("test_accuracy_std"), len(p.get("seeds", [])) or None)
        n_train = p.get("n_train") or round(5600 * pct / 100)
        out.append((n_train, *(st if st else (r["test_accuracy"], None, 1))))
    return out


def fig_taille_donnees():
    tl = datasize_points("exp_datasize_tl_", "tl_densenet121_finetune")
    if len(tl) < 2:
        return
    cnn = datasize_points("exp_datasize_cnn_", "cnn_base")
    series = [("DenseNet121 fine-tuné (transfer learning)", tl, COLORS["densenet121"])]
    if len(cnn) >= 2:
        series.append(("CNN from scratch", cnn, COLORS["cnn"]))
    elif cnn:   # seulement le CNN de base sur tout le train : on l'affiche comme repère
        series.append(("CNN from scratch (100 % seulement)", cnn, COLORS["cnn"]))

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    for lab, pts, c in series:
        n, m, s = [p[0] for p in pts], [p[1] for p in pts], [p[2] or 0 for p in pts]
        ax.errorbar(n, m, yerr=s, fmt="-o", color=c, lw=2, ms=7, capsize=4, label=lab)
        for x, v in zip(n, m):
            ax.annotate(f"{v:.1%}", (x, v), textcoords="offset points", xytext=(12, -4), ha="left", fontsize=9,
                        color=INK)
    ax.set_xscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ticks = sorted({p[0] for _, pts, _ in series for p in pts})
    ax.set_xticks(ticks, [f"{t:,}".replace(",", " ") for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("images d'entraînement (échelle log ; validation et test inchangés)", color=INK2)
    ax.set_ylabel("accuracy test (moyenne ± écart-type sur les seeds)", color=INK2)
    ax.set_title("Combien d'images faut-il ? Transfer learning contre CNN from scratch", loc="left", color=INK,
                 fontsize=11)
    style_axes(ax)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    save(fig, "taille_donnees.png")

    lines = ["| Images d'entraînement | " + " | ".join(lab for lab, _, _ in series) + " |",
             "|---|" + "---|" * len(series)]
    for n in ticks:
        cells = []
        for _, pts, _ in series:
            p = next((q for q in pts if q[0] == n), None)
            cells.append("" if p is None else f"{p[1]:.2%}" + (f" ± {p[2]:.2%} (n={p[3]})" if p[2] else ""))
        lines.append(f"| {n:,} ({n / 5600:.0%}) | ".replace(",", " ") + " | ".join(cells) + " |")
    out = common.RESULTS_DIR / "tableau_taille_donnees.md"
    out.write_text("\n".join(lines) + "\n\nSous-échantillonnage stratifié du train (seed du run), mêmes validation "
                   "(1 400) et test (3 000) pour toutes les tailles. Même nombre d'époques pour toutes les tailles.\n",
                   encoding="utf-8")
    print(f"Tableau -> {out.relative_to(common.ROOT)}")
    print("\n".join(lines))


def main():
    write_seed_stats()
    runs = load()
    if not runs:
        raise SystemExit("Aucun résultat : lancer d'abord transfer_learning.py")
    print(f"Runs trouvés : {', '.join(runs)}")
    table(runs)
    fig_comparaison(runs)
    fig_courbes(runs)
    fig_f1(runs)
    fig_resolution(runs)
    fig_taille_donnees()


if __name__ == "__main__":
    main()
