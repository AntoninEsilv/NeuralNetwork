import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import common

OUT = common.FIGURES_DIR / "comparaison"


def sauver(fig, nom):
    """Enregistre une figure dans figures/comparaison/ et la ferme."""
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / nom, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure -> {(OUT / nom).relative_to(common.ROOT)}")


def charger_resultats():
    """Lit tous les results/*.json et renvoie une liste de dicts (ignorés : fichiers non conformes)."""
    resultats = []
    for path in sorted(common.RESULTS_DIR.glob("*.json")):
        try:
            res = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            print(f"[ignoré] {path.name} : JSON illisible")
            continue
        # On ne garde que les fichiers au format de save_results
        if "test_accuracy" not in res or "f1_per_class" not in res:
            print(f"[ignoré] {path.name} : pas au format de common.save_results")
            continue
        resultats.append(res)
    return resultats


def tableau(resultats):
    """Construit le tableau comparatif, trié de la meilleure à la moins bonne accuracy."""
    lignes = [{
        "Nom": r["name"],
        "Modèle": r["model"],
        "Framework": r["framework"],
        "Accuracy test": r["test_accuracy"],
        "Macro F1": r["test_macro_f1"],
        # Si l'expérience a été répétée sur plusieurs seeds, son JSON contient aussi la
        # moyenne (dans params) : plus fiable qu'un seul run pour comparer
        "Accuracy moyenne (seeds)": (r.get("params") or {}).get("test_accuracy_mean"),
        "Paramètres": r.get("n_params"),
        "Temps d'entraînement (s)": r.get("train_time_s"),
    } for r in resultats]
    return pd.DataFrame(lignes).sort_values("Accuracy test", ascending=False).reset_index(drop=True)


def en_markdown(df):
    """Tableau Markdown lisible (écrit à la main pour ne pas dépendre du paquet tabulate)."""
    def fmt(col, v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "—"                           # valeur absente dans le JSON
        if col in ("Accuracy test", "Macro F1", "Accuracy moyenne (seeds)"):
            return f"{v:.2%}"
        if col == "Paramètres":
            return f"{int(v):,}".replace(",", " ")  # espace comme séparateur de milliers
        if col == "Temps d'entraînement (s)":
            return f"{v:.0f}"
        return str(v)

    entete = "| " + " | ".join(df.columns) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    corps = ["| " + " | ".join(fmt(c, row[c]) for c in df.columns) + " |" for _, row in df.iterrows()]
    return "\n".join([entete, sep, *corps])


def couleur_bloc(nom):
    """Une couleur par bloc du projet, d'après le préfixe du nom (baseline_, cnn_, tl_, exp_)."""
    couleurs = {"baseline": "#9e9e9e", "cnn": "#4c78a8", "tl": "#f58518", "exp": "#54a24b"}
    return couleurs.get(nom.split("_")[0], "#b279a2")


def figure_accuracy(df):
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(df) + 1.5))
    d = df.iloc[::-1]   # meilleur modèle en haut
    barres = ax.barh(d["Nom"], d["Accuracy test"], color=[couleur_bloc(n) for n in d["Nom"]])
    ax.bar_label(barres, labels=[f"{a:.1%}" for a in d["Accuracy test"]], padding=3, fontsize=8)
    # On zoome sur la zone utile : toutes les accuracies sont élevées, partir de 0 écraserait les écarts
    ax.set_xlim(max(0, d["Accuracy test"].min() - 0.05), 1)
    ax.set_xlabel("accuracy sur le test (3 000 images)")
    ax.set_title("Accuracy test par modèle (gris = baseline, bleu = CNN, orange = transfer, vert = expériences)",
                 fontsize=10)
    fig.tight_layout()
    sauver(fig, "accuracy.png")


def figure_f1(resultats, df):
    # Lignes = modèles (même ordre que le tableau), colonnes = classes
    par_nom = {r["name"]: r for r in resultats}
    f1 = np.array([[par_nom[n]["f1_per_class"][c] for c in common.CLASSES] for n in df["Nom"]])

    fig, ax = plt.subplots(figsize=(11, 0.45 * len(df) + 2))
    im = ax.imshow(f1, cmap="RdYlGn", vmin=max(0, f1.min() - 0.05), vmax=1, aspect="auto")
    ax.set_xticks(range(10), common.CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(len(df)), df["Nom"])
    for i in range(f1.shape[0]):
        for j in range(10):
            ax.text(j, i, f"{f1[i, j]:.2f}", ha="center", va="center", fontsize=7)
    ax.set_title("F1 par classe et par modèle (test)")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    sauver(fig, "f1_par_classe.png")


def figure_parametres(df):
    d = df.dropna(subset=["Paramètres"])   # un modèle sans n_params ne peut pas être placé
    if d.empty:
        print("[accuracy vs paramètres] aucun JSON avec n_params : figure non produite")
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(d["Paramètres"], d["Accuracy test"], s=60, c=[couleur_bloc(n) for n in d["Nom"]])
    for _, row in d.iterrows():
        ax.annotate(row["Nom"], (row["Paramètres"], row["Accuracy test"]),
                    textcoords="offset points", xytext=(5, 4), fontsize=8)
    ax.set_xscale("log")   # de ~8 000 (logreg) à ~7 millions (DenseNet) : échelle log obligatoire
    ax.set_xlabel("nombre de paramètres (échelle log)")
    ax.set_ylabel("accuracy test")
    ax.set_title("Performance en fonction de la taille du modèle")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    sauver(fig, "accuracy_vs_parametres.png")


def main():
    resultats = charger_resultats()
    if not resultats:
        print("Aucun résultat dans results/ : lancer d'abord les scripts des modèles.")
        return
    print(f"{len(resultats)} résultat(s) trouvé(s)\n")

    df = tableau(resultats)
    md = en_markdown(df)
    print(md)
    (common.RESULTS_DIR / "tableau_comparatif.md").write_text(
        "# Tableau comparatif des modèles (jeu de test : 3 000 images)\n\n" + md + "\n",
        encoding="utf-8")
    print(f"\nTableau -> {(common.RESULTS_DIR / 'tableau_comparatif.md').relative_to(common.ROOT)}")

    figure_accuracy(df)
    figure_f1(resultats, df)
    figure_parametres(df)


if __name__ == "__main__":
    main()
