"""
Grad-CAM : sur quelle zone de l'image le modèle s'appuie-t-il pour décider ?

Principe (Selvaraju et al., 2017), pour une image et la classe prédite c :
  1. A = sortie de la dernière couche convolutive (K cartes de taille h x w, ici 1024 x 7 x 7 pour DenseNet en 224).
  2. On calcule le gradient du score de c par rapport à chaque carte : dScore_c / dA_k.
  3. Poids de la carte k = moyenne de ce gradient sur les h x w positions (importance de la carte pour la classe c).
  4. Carte Grad-CAM = ReLU( somme_k poids_k * A_k ) : on ne garde que ce qui pousse VERS la classe c.
  5. On l'agrandit en 28 x 28 et on la superpose à l'image.

Ce script produit, sur le jeu de test :
  - des exemples bien classés (2 par classe) et les 10 erreurs les plus confiantes ;
  - la carte moyenne par classe (sur les images bien classées) ;
  - une mesure chiffrée : la part de l'attention qui tombe sur le vêtement plutôt que sur le fond noir.

Usage :
  python gradcam.py                                  # modèle models/tl_densenet121_finetune.pt
  python gradcam.py --run tl_mobilenet_v2_finetune
Sorties : figures/transfer/gradcam_<run>_*.png et results/gradcam_<run>.json
"""

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

import common
from transfer_learning import build_model, preprocess

CAM_CMAP = "inferno"   # séquentielle (sombre = ignoré, clair = regardé), lisible en niveaux de gris et pour les daltoniens


def features_and_logits(model, backbone, x):
    """Refait le forward du modèle en gardant la sortie du dernier bloc convolutif."""
    feats = model.features(x)
    out = F.relu(feats) if backbone == "densenet121" else feats   # DenseNet applique un ReLU après `features`, MobileNetV2 non
    out = torch.flatten(F.adaptive_avg_pool2d(out, 1), 1)
    return feats, model.classifier(out)


def grad_cam(model, backbone, x):
    """x : batch prétraité. Renvoie (cartes (B,28,28) dans [0,1], classe prédite, confiance)."""
    feats, logits = features_and_logits(model, backbone, x)
    feats.retain_grad()
    pred = logits.argmax(1)
    # Les images du batch sont indépendantes : la somme des scores donne d'un coup le gradient de chacune
    model.zero_grad(set_to_none=True)
    logits.gather(1, pred[:, None]).sum().backward()

    weights = feats.grad.mean(dim=(2, 3), keepdim=True)                  # (B, K, 1, 1)
    cam = F.relu((weights * feats).sum(dim=1, keepdim=True))            # (B, 1, h, w)
    cam = F.interpolate(cam, size=(28, 28), mode="bilinear", align_corners=False)[:, 0]
    cam = cam - cam.amin(dim=(1, 2), keepdim=True)
    cam = cam / (cam.amax(dim=(1, 2), keepdim=True) + 1e-8)
    conf = logits.softmax(1).gather(1, pred[:, None])[:, 0]
    return cam.detach().cpu().numpy(), pred.cpu().numpy(), conf.detach().cpu().numpy()


def show(ax, img, cam=None, title=None):
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    if cam is not None:
        ax.imshow(cam, cmap=CAM_CMAP, alpha=0.55, vmin=0, vmax=1)
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=8, color="#191919")


def save(fig, name):
    path = common.FIGURES_DIR / "transfer" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure -> {path.relative_to(common.ROOT)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="tl_densenet121_finetune", help="nom du modèle dans models/")
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(common.MODELS_DIR / f"{args.run}.pt", map_location=device)
    backbone, img_size = ckpt["backbone"], ckpt["img_size"]
    model = build_model(backbone, pretrained=False).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()   # BatchNorm et Dropout en mode évaluation ; les gradients restent calculables

    d = common.load_split(normalize=False)
    X_img = d["X_test"][..., 0]                                  # (N, 28, 28) uint8, pour l'affichage
    y = d["y_test"]
    X = torch.from_numpy(d["X_test"].transpose(0, 3, 1, 2).copy()).to(device)

    cams, preds, confs = [], [], []
    for k in range(0, len(X), args.batch_size):
        c, p, f = grad_cam(model, backbone, preprocess(X[k:k + args.batch_size], img_size, augment=False))
        cams.append(c), preds.append(p), confs.append(f)
    cams, preds, confs = np.concatenate(cams), np.concatenate(preds), np.concatenate(confs)
    correct = preds == y
    print(f"{args.run} : accuracy test recalculée = {correct.mean():.4f}")

    # --- Mesure : part de l'attention sur le vêtement (pixels non noirs) plutôt que sur le fond
    mask = X_img > 10
    on_object = (cams * mask).sum(axis=(1, 2)) / (cams.sum(axis=(1, 2)) + 1e-8)
    object_area = mask.mean(axis=(1, 2))
    per_class = {c: {"attention_sur_vetement": float(on_object[(y == i) & correct].mean()),
                     "surface_du_vetement": float(object_area[y == i].mean())}
                 for i, c in enumerate(common.CLASSES)}
    summary = {
        "run": args.run,
        "attention_sur_vetement_bien_classees": float(on_object[correct].mean()),
        "attention_sur_vetement_erreurs": float(on_object[~correct].mean()),
        "surface_moyenne_du_vetement": float(object_area.mean()),
        "par_classe": per_class,
    }
    out = common.RESULTS_DIR / f"gradcam_{args.run}.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Attention sur le vêtement : {summary['attention_sur_vetement_bien_classees']:.1%} (bien classées), "
          f"{summary['attention_sur_vetement_erreurs']:.1%} (erreurs), alors que le vêtement couvre "
          f"{summary['surface_moyenne_du_vetement']:.1%} de l'image en moyenne -> {out.relative_to(common.ROOT)}")

    # --- Figure 1 : 2 exemples bien classés par classe (les 2 premiers du test, sans tri : pas de sélection flatteuse)
    fig, axes = plt.subplots(4, 10, figsize=(16, 7.2))
    for i, c in enumerate(common.CLASSES):
        idx = np.where((y == i) & correct)[0][:2]
        for r, j in enumerate(idx):
            show(axes[2 * r, i], X_img[j], title=c if r == 0 else None)
            show(axes[2 * r + 1, i], X_img[j], cams[j], title=f"confiance {confs[j]:.0%}")
    fig.suptitle(f"Grad-CAM ({args.run}) : exemples bien classés. Clair = zone qui a pesé dans la décision",
                 fontsize=11, color="#191919")
    fig.tight_layout()
    save(fig, f"gradcam_{args.run}_correct.png")

    # --- Figure 2 : les 10 erreurs les plus confiantes (là où le modèle se trompe en étant sûr de lui)
    err = np.where(~correct)[0]
    err = err[np.argsort(-confs[err])][:10]
    fig, axes = plt.subplots(2, 10, figsize=(16, 4.2))
    for k, j in enumerate(err):
        show(axes[0, k], X_img[j], title=f"vrai : {common.CLASSES[y[j]]}")
        show(axes[1, k], X_img[j], cams[j], title=f"prédit : {common.CLASSES[preds[j]]}\n({confs[j]:.0%})")
    fig.suptitle(f"Grad-CAM ({args.run}) : les 10 erreurs les plus confiantes du test", fontsize=11, color="#191919")
    fig.tight_layout()
    save(fig, f"gradcam_{args.run}_erreurs.png")

    # --- Figure 3 : image moyenne et carte moyenne par classe (images bien classées)
    fig, axes = plt.subplots(2, 10, figsize=(16, 4))
    for i, c in enumerate(common.CLASSES):
        sel = (y == i) & correct
        mean_img, mean_cam = X_img[sel].mean(0), cams[sel].mean(0)
        show(axes[0, i], mean_img, title=c)
        show(axes[1, i], mean_img, mean_cam / mean_cam.max(),
             title=f"{per_class[c]['attention_sur_vetement']:.0%} sur le vêtement")
    fig.suptitle(f"Grad-CAM ({args.run}) : image moyenne et carte moyenne par classe", fontsize=11, color="#191919")
    fig.tight_layout()
    save(fig, f"gradcam_{args.run}_moyenne_par_classe.png")


if __name__ == "__main__":
    main()
