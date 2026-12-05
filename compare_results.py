import json
import re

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


def nom_principal(nom):
    """'tl_densenet121_finetune_seed43' -> 'tl_densenet121_finetune' (retire le suffixe _seedNN)."""
    return re.sub(r"_seed\d+$", "", nom)


def regrouper(resultats):
    """Regroupe les répétitions d'un même modèle (suffixe _seedNN) avec leur run principal.

    Renvoie un dict {nom principal: {"principal": JSON du run principal, "accs": [accuracies]}}.
    Le run principal (seed 42, sans suffixe) sert pour le F1 par classe, les paramètres, etc.
    """
    groupes = {}
    for r in resultats:
        g = groupes.setdefault(nom_principal(r["name"]), {"principal": None, "accs": []})
        g["accs"].append(r["test_accuracy"])
        if r["name"] == nom_principal(r["name"]):
            g["principal"] = r
    # Groupe sans run principal (seulement des _seedNN) : on prend le premier run
    for nom, g in groupes.items():
        if g["principal"] is None:
            g["principal"] = next(r for r in resultats if nom_principal(r["name"]) == nom)
    return groupes


def moyenne_ecart_type(g):
    """Accuracy moyenne et écart-type d'un groupe de runs.

    Priorité aux valeurs déjà calculées par le script du modèle (params.test_accuracy_mean / _std) :
    certaines expériences (augmentation) ont été répétées sur 3 seeds mais ne gardent qu'un JSON.
    Sinon, on calcule à partir des runs trouvés ; avec un seul run, pas d'écart-type.
    """
    p = g["principal"].get("params") or {}
    if p.get("test_accuracy_mean") is not None:
        return p["test_accuracy_mean"], p.get("test_accuracy_std"), len(p.get("seeds", [])) or len(g["accs"])
    accs = g["accs"]
    ecart = float(np.std(accs, ddof=1)) if len(accs) > 1 else None   # ddof=1 : écart-type d'échantillon
    return float(np.mean(accs)), ecart, len(accs)


def tableau(groupes):
    """Une ligne par modèle, triée de la meilleure à la moins bonne accuracy moyenne."""
    lignes = []
    for nom, g in groupes.items():
        r = g["principal"]
        moy, ecart, n_runs = moyenne_ecart_type(g)
        lignes.append({
            "Nom": nom,
            "Modèle": r["model"],
            "Framework": r["framework"],
            "Accuracy test": moy,
            "Écart-type": ecart,
            "Runs": n_runs,
            "Macro F1 (seed 42)": r["test_macro_f1"],   # du run principal
            "Paramètres": r.get("n_params"),
            "Temps d'entraînement (s)": r.get("train_time_s"),
        })
    return pd.DataFrame(lignes).sort_values("Accuracy test", ascending=False).reset_index(drop=True)


def en_markdown(df):
    """Tableau Markdown lisible (écrit à la main pour ne pas dépendre du paquet tabulate)."""
    def absent(v):
        return v is None or (isinstance(v, float) and np.isnan(v))

    def fmt(col, v):
        if absent(v):
            return "—"                           # valeur absente dans le JSON
        if col in ("Accuracy test", "Macro F1 (seed 42)"):
            return f"{v:.2%}"
        if col == "Paramètres":
            return f"{int(v):,}".replace(",", " ")  # espace comme séparateur de milliers
        if col == "Temps d'entraînement (s)":
            return f"{v:.0f}"
        return str(v)

    colonnes = [c for c in df.columns if c != "Écart-type"]
    entete = "| " + " | ".join(colonnes) + " |"
    sep = "|" + "|".join("---" for _ in colonnes) + "|"
    corps = []
    for _, row in df.iterrows():
        cellules = [fmt(c, row[c]) for c in colonnes]
        # Accuracy affichée « moyenne ± écart-type » quand le modèle a plusieurs runs
        if not absent(row["Écart-type"]):
            cellules[colonnes.index("Accuracy test")] += f" ± {row['Écart-type']:.2%}"
        corps.append("| " + " | ".join(cellules) + " |")
    return "\n".join([entete, sep, *corps])


def couleur_bloc(nom):
    """Une couleur par bloc du projet, d'après le préfixe du nom (baseline_, cnn_, tl_, exp_)."""
    couleurs = {"baseline": "#9e9e9e", "cnn": "#4c78a8", "tl": "#f58518", "exp": "#54a24b"}
    return couleurs.get(nom.split("_")[0], "#b279a2")


def figure_accuracy(df):
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(df) + 1.5))
    d = df.iloc[::-1]   # meilleur modèle en haut
    # Barre d'erreur = écart-type entre seeds (absente pour les modèles à un seul run)
    ecarts = d["Écart-type"].fillna(0).astype(float)
    barres = ax.barh(d["Nom"], d["Accuracy test"], xerr=ecarts, capsize=3,
                     color=[couleur_bloc(n) for n in d["Nom"]])
    ax.bar_label(barres, labels=[f"{a:.1%}" for a in d["Accuracy test"]], padding=8, fontsize=8)
    # On zoome sur la zone utile : toutes les accuracies sont élevées, partir de 0 écraserait les écarts
    ax.set_xlim(max(0, d["Accuracy test"].min() - 0.05), 1)
    ax.set_xlabel("accuracy sur le test (3 000 images) ; moyenne ± écart-type si plusieurs seeds")
    ax.set_title("Accuracy test par modèle (gris = baseline, bleu = CNN, orange = transfer, vert = expériences)",
                 fontsize=10)
    fig.tight_layout()
    sauver(fig, "accuracy.png")


def figure_f1(groupes, df):
    # Lignes = modèles (même ordre que le tableau), colonnes = classes ; F1 du run principal
    f1 = np.array([[groupes[n]["principal"]["f1_per_class"][c] for c in common.CLASSES] for n in df["Nom"]])

    fig, ax = plt.subplots(figsize=(11, 0.45 * len(df) + 2))
    im = ax.imshow(f1, cmap="RdYlGn", vmin=max(0, f1.min() - 0.05), vmax=1, aspect="auto")
    ax.set_xticks(range(10), common.CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(len(df)), df["Nom"])
    for i in range(f1.shape[0]):
        for j in range(10):
            ax.text(j, i, f"{f1[i, j]:.2f}", ha="center", va="center", fontsize=7)
    ax.set_title("F1 par classe et par modèle (test, run seed 42)")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    sauver(fig, "f1_par_classe.png")


def figure_parametres(df):
    d = df.dropna(subset=["Paramètres"])   # un modèle sans n_params ne peut pas être placé
    # Les expériences (exp_) gardent l'architecture du CNN de base : même taille, seul
    # l'entraînement change. Elles n'ont pas leur place sur un graphique « taille du modèle ».
    d = d[~d["Nom"].str.startswith("exp_")]
    if d.empty:
        print("[accuracy vs paramètres] aucun JSON avec n_params : figure non produite")
        return
    fig, ax = plt.subplots(figsize=(9, 5))
    # Beaucoup de modèles ont une taille proche : des noms écrits à côté des points se
    # chevauchent. On met un numéro à côté de chaque point, et le nom dans la légende.
    d = d.sort_values("Accuracy test", ascending=False)
    for k, (_, row) in enumerate(d.iterrows(), start=1):
        ax.scatter(row["Paramètres"], row["Accuracy test"], s=60, color=couleur_bloc(row["Nom"]),
                   label=f"{k}. {row['Nom']}")
        ax.annotate(str(k), (row["Paramètres"], row["Accuracy test"]),
                    textcoords="offset points", xytext=(5, 3), fontsize=8)
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5))
    ax.set_xscale("log")   # de ~8 000 (logreg) à ~7 millions (DenseNet) : échelle log obligatoire
    ax.set_xlabel("nombre de paramètres (échelle log)")
    ax.set_ylabel("accuracy test")
    ax.set_title("Performance en fonction de la taille du modèle")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    sauver(fig, "accuracy_vs_parametres.png")


def main():
    resultats = charger_resultats()
    # exp_datasize_* : une même expérience (DenseNet) à plusieurs tailles de train, pas des
    # modèles concurrents. On la sort du classement ; elle a son propre tableau
    # (results/tableau_taille_donnees.md).
    taille = [r for r in resultats if r["name"].startswith("exp_datasize")]
    resultats = [r for r in resultats if not r["name"].startswith("exp_datasize")]
    if taille:
        print(f"[hors classement] {len(taille)} run(s) exp_datasize_* -> voir results/tableau_taille_donnees.md")
    if not resultats:
        print("Aucun résultat dans results/ : lancer d'abord les scripts des modèles.")
        return

    groupes = regrouper(resultats)
    print(f"{len(resultats)} run(s) trouvé(s), regroupés en {len(groupes)} modèle(s)\n")

    df = tableau(groupes)
    md = en_markdown(df)
    print(md)
    note = ("\n\nAccuracy test : moyenne ± écart-type sur les seeds quand le modèle a été entraîné "
            "plusieurs fois (colonne Runs), sinon le run unique (seed 42). Macro F1 : run seed 42.\n")
    (common.RESULTS_DIR / "tableau_comparatif.md").write_text(
        "# Tableau comparatif des modèles (jeu de test : 3 000 images)\n\n" + md + note,
        encoding="utf-8")
    print(f"\nTableau -> {(common.RESULTS_DIR / 'tableau_comparatif.md').relative_to(common.ROOT)}")

    figure_accuracy(df)
    figure_f1(groupes, df)
    figure_parametres(df)


if __name__ == "__main__":
    main()
