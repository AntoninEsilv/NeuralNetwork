import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

import common

OUT = common.FIGURES_DIR / "eda"
OUT.mkdir(parents=True, exist_ok=True)
common.set_seed()
resume = {}  # chiffres clés, affichés à la fin pour les slides


def sauver(fig, nom):
    """Enregistre une figure dans figures/eda/ et la ferme."""
    path = OUT / nom
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure -> {path.relative_to(common.ROOT)}")


# Chargement
df = pd.read_csv(common.DATASET_CSV)          # CSV complet (10 000 images)
d = common.load_split()                        # même découpage que les modèles
X_tr, y_tr = d["X_train"], d["y_train"]
img_tr = X_tr[..., 0]                          # (N, 28, 28) sans le canal, pour l'affichage
resume["Images au total"] = len(df)
resume["Train / val / test"] = f"{len(y_tr)} / {len(d['y_val'])} / {len(d['y_test'])}"


# 1. Répartition des classes : complet, train, val, test
repartition = pd.DataFrame({
    "complet": np.bincount(df["label"], minlength=10),
    "train": np.bincount(d["y_train"], minlength=10),
    "val": np.bincount(d["y_val"], minlength=10),
    "test": np.bincount(d["y_test"], minlength=10),
}, index=common.CLASSES)
# On compare des PROPORTIONS (en %), car les 4 ensembles n'ont pas la même taille
proportions = repartition / repartition.sum() * 100
# NB : train et test viennent d'un split stratifié (Separation.py) -> proportions
# quasi identiques. La validation = les 20 % DERNIÈRES lignes de train.csv

fig, ax = plt.subplots(figsize=(11, 4))
proportions.plot.bar(ax=ax, width=0.8)
ax.axhline(10, color="black", ls="--", lw=1, label="10 % (équilibre parfait)")
ax.set_ylabel("% des images de l'ensemble")
ax.set_title("Répartition des classes : équilibrée partout (val un peu moins, car non stratifiée)")
ax.set_xticklabels(common.CLASSES, rotation=30, ha="right")
ax.legend(ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.25))
sauver(fig, "1_repartition_classes.png")

resume["Images par classe (complet)"] = f"{repartition['complet'].min()} à {repartition['complet'].max()}"
resume["Écart max à 10 % (train / val / test)"] = (
    f"{(proportions['train'] - 10).abs().max():.2f} / {(proportions['val'] - 10).abs().max():.2f}"
    f" / {(proportions['test'] - 10).abs().max():.2f} points")


# 2. Grille d'exemples : 10 images par classe (train)
rng = np.random.default_rng(common.SEED)
fig, axes = plt.subplots(10, 10, figsize=(10, 11))
for c in range(10):
    idx = rng.choice(np.where(y_tr == c)[0], 10, replace=False)
    for j, i in enumerate(idx):
        axes[c, j].imshow(img_tr[i], cmap="gray_r")
        axes[c, j].axis("off")
    axes[c, 0].set_title(common.CLASSES[c], fontsize=9, loc="left")
fig.suptitle("10 exemples par classe (train)", y=0.995)
fig.tight_layout()
sauver(fig, "2_exemples_par_classe.png")


# 3. Image moyenne et écart-type par pixel, pour chaque classe
moyennes = np.stack([img_tr[y_tr == c].mean(axis=0) for c in range(10)])   # (10, 28, 28)
ecarts = np.stack([img_tr[y_tr == c].std(axis=0) for c in range(10)])

fig, axes = plt.subplots(2, 10, figsize=(15, 3.6))
for c in range(10):
    axes[0, c].imshow(moyennes[c], cmap="gray_r", vmin=0, vmax=1)
    axes[0, c].set_title(common.CLASSES[c], fontsize=9)
    axes[1, c].imshow(ecarts[c], cmap="magma", vmin=0, vmax=ecarts.max())
    for ax in axes[:, c]:
        ax.axis("off")
axes[0, 0].text(-4, 14, "moyenne", rotation=90, va="center", ha="right")
axes[1, 0].text(-4, 14, "écart-type", rotation=90, va="center", ha="right")
fig.suptitle("Image moyenne (haut) et variabilité par pixel (bas), train")
sauver(fig, "3_moyenne_ecart_type.png")


# 4. Statistiques des pixels
pixels = (img_tr * 255).round().astype(np.uint8).ravel()      # retour en 0-255 pour l'histogramme
part_fond = (pixels == 0).mean()
intensite_classe = np.array([img_tr[y_tr == c].mean() for c in range(10)])

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
axes[0].hist(pixels, bins=64, color="#4c78a8")
axes[0].set_yscale("log")   # échelle log : sinon le pic à 0 (fond) écrase tout le reste
axes[0].set_xlabel("intensité du pixel (0 = noir/fond, 255 = blanc)")
axes[0].set_ylabel("nombre de pixels (échelle log)")
axes[0].set_title(f"Histogramme des intensités : {part_fond:.0%} des pixels valent 0")

ordre = np.argsort(intensite_classe)
axes[1].barh(np.array(common.CLASSES)[ordre], intensite_classe[ordre], color="#4c78a8")
axes[1].set_xlabel("intensité moyenne des pixels (0-1)")
axes[1].set_title("Intensité moyenne par classe")
fig.tight_layout()
sauver(fig, "4_statistiques_pixels.png")

resume["Pixels à 0 (fond)"] = f"{part_fond:.1%}"
resume["Classe la plus sombre / claire"] = (
    f"{common.CLASSES[ordre[0]]} ({intensite_classe[ordre[0]]:.2f}) / "
    f"{common.CLASSES[ordre[-1]]} ({intensite_classe[ordre[-1]]:.2f})")


# 5. Similarité entre classes : corrélation entre images moyennes
# Corrélation de Pearson entre les 784 pixels de deux images moyennes :
# 1 = même silhouette moyenne. Insensible à la luminosité globale, contrairement
# à une distance euclidienne, ce qui isole la FORME.
corr = np.corrcoef(moyennes.reshape(10, -1))

fig, ax = plt.subplots(figsize=(8, 7))
im = ax.imshow(corr, cmap="viridis", vmin=corr.min(), vmax=1)
ax.set_xticks(range(10), common.CLASSES, rotation=45, ha="right")
ax.set_yticks(range(10), common.CLASSES)
for i in range(10):
    for j in range(10):
        ax.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center", fontsize=7,
                color="black" if corr[i, j] > (corr.min() + 1) / 2 else "white")
ax.set_title("Corrélation entre images moyennes des classes")
fig.colorbar(im)
fig.tight_layout()
sauver(fig, "5_similarite_classes.png")

# Paires les plus proches (hors diagonale), pour le résumé
paires = sorted(((corr[i, j], i, j) for i in range(10) for j in range(i + 1, 10)), reverse=True)
resume["Paires les plus similaires"] = ", ".join(
    f"{common.CLASSES[i]}/{common.CLASSES[j]} ({r:.2f})" for r, i, j in paires[:4])
hauts = [0, 2, 4, 6]   # T-shirt, Pullover, Coat, Shirt
resume["Corrélation moyenne dans le groupe des hauts"] = (
    f"{np.mean([corr[i, j] for i in hauts for j in hauts if i < j]):.2f}")


# 6. Projection 2D : PCA puis t-SNE
X_plat = X_tr.reshape(len(X_tr), -1)          # (N, 784)
pca = PCA(random_state=common.SEED).fit(X_plat)
var_cum = np.cumsum(pca.explained_variance_ratio_)
n90 = int(np.searchsorted(var_cum, 0.90) + 1)
n95 = int(np.searchsorted(var_cum, 0.95) + 1)
X_pca2 = pca.transform(X_plat)[:, :2]

# t-SNE sur ~3 000 images (sous-échantillon stratifié pour limiter le temps de calcul).
# On l'applique sur les 50 premières composantes PCA : c'est la pratique standard,
# ça enlève du bruit et accélère beaucoup le calcul.
idx_tsne = np.concatenate([rng.choice(np.where(y_tr == c)[0], 300, replace=False) for c in range(10)])
X_50 = PCA(n_components=50, random_state=common.SEED).fit_transform(X_plat[idx_tsne])
X_tsne = TSNE(n_components=2, perplexity=30, init="pca", random_state=common.SEED).fit_transform(X_50)

couleurs = plt.cm.tab10(np.arange(10))
fig, axes = plt.subplots(1, 3, figsize=(19, 5.5))
axes[0].plot(np.arange(1, len(var_cum) + 1), var_cum, color="#4c78a8")
for seuil, n in [(0.90, n90), (0.95, n95)]:
    axes[0].axhline(seuil, color="gray", ls="--", lw=1)
    axes[0].axvline(n, color="gray", ls="--", lw=1)
    axes[0].text(n + 5, seuil - 0.04, f"{seuil:.0%} -> {n} composantes", fontsize=9)
axes[0].set_xscale("log")
axes[0].set_xlabel("nombre de composantes (échelle log)")
axes[0].set_ylabel("variance expliquée cumulée")
axes[0].set_title("PCA : variance expliquée cumulée")

for c in range(10):
    m = y_tr == c
    axes[1].scatter(X_pca2[m, 0], X_pca2[m, 1], s=3, alpha=0.5, color=couleurs[c], label=common.CLASSES[c])
    m2 = y_tr[idx_tsne] == c
    axes[2].scatter(X_tsne[m2, 0], X_tsne[m2, 1], s=4, alpha=0.7, color=couleurs[c], label=common.CLASSES[c])
axes[1].set_title(f"PCA 2D ({var_cum[1]:.0%} de la variance)")
axes[2].set_title("t-SNE (3 000 images du train)")
for ax in axes[1:]:
    ax.set_xticks([])
    ax.set_yticks([])
axes[2].legend(markerscale=4, fontsize=8, loc="center left", bbox_to_anchor=(1, 0.5))
fig.tight_layout()
sauver(fig, "6_pca_tsne.png")

resume["Variance expliquée par 2 composantes PCA"] = f"{var_cum[1]:.1%}"
resume["Composantes PCA pour 90 % / 95 %"] = f"{n90} / {n95} (sur 784 pixels)"


# 7. Contrôles qualité
print("\n=== Contrôles qualité ===")
n_manquantes = int(df.isna().sum().sum())
pixels_df = df.drop(columns="label")
print(f"Valeurs manquantes : {n_manquantes}")
print(f"Pixels dans [0, 255] : {bool(pixels_df.min().min() >= 0 and pixels_df.max().max() <= 255)}"
      f" | labels dans 0..9 : {bool(df['label'].between(0, 9).all())}")

# Doublons exacts : deux lignes avec exactement les mêmes 784 pixels
n_doublons = int(pixels_df.duplicated().sum())
print(f"Doublons exacts (mêmes pixels) : {n_doublons}")

# Fuite entre ensembles : une même image présente dans deux ensembles ?
def empreintes(X):
    """Une image -> une clé hashable (ses octets), pour comparer les ensembles rapidement."""
    return {np.ascontiguousarray(x).tobytes() for x in (X * 255).round().astype(np.uint8)}

ens = {k: empreintes(d[f"X_{k}"]) for k in ["train", "val", "test"]}
fuites = {f"{a}/{b}": len(ens[a] & ens[b]) for a, b in [("train", "val"), ("train", "test"), ("val", "test")]}
for paire, n in fuites.items():
    print(f"Images communes {paire} : {n}")

resume["Valeurs manquantes"] = n_manquantes
resume["Doublons exacts"] = n_doublons
resume["Images partagées train-val / train-test / val-test"] = " / ".join(str(n) for n in fuites.values())


# 8. Résumé chiffré
print("\n=== Résumé EDA ===")
for cle, val in resume.items():
    print(f"- {cle} : {val}")
print("\nImages par classe :")
print(repartition.to_string())
