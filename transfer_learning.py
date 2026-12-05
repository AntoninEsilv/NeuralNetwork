"""
Transfer learning sur Fashion-MNIST : un réseau pré-entraîné sur ImageNet (1,2 M de photos, 1 000 classes)
est adapté à nos 10 classes de vêtements.

Deux backbones, entraînés avec exactement le même protocole pour que la comparaison soit équitable :
  - densenet121  : ~7 M de paramètres. Chaque couche d'un bloc reçoit les sorties de toutes les précédentes,
                   ce qui réutilise beaucoup les features et limite le nombre de poids.
  - mobilenet_v2 : ~2,2 M de paramètres. Convolutions séparables en profondeur, conçu pour être léger et rapide.

Deux façons de transférer (--mode) :
  - frozen   : "feature extraction". Le backbone est gelé, seule la nouvelle couche de sortie est entraînée.
  - finetune : la même phase 1 (tête seule, 3 époques), puis une phase 2 où tout le réseau est réentraîné
               avec un learning rate 10 fois plus faible.

Données : common.load_split() -> 5 600 train / 1 400 validation / 3 000 test, le même découpage que tout le groupe.
Le meilleur modèle est choisi sur la VALIDATION ; le test ne sert qu'à la mesure finale.

Usage :
  python transfer_learning.py                            # DenseNet121, fine-tuning, images 224x224
  python transfer_learning.py --mode frozen              # DenseNet121, backbone gelé
  python transfer_learning.py --backbone mobilenet_v2    # MobileNetV2, fine-tuning
  python transfer_learning.py --img-size 112             # étude de la résolution d'entrée
  python transfer_learning.py --train-fraction 0.25      # expérience "taille des données" : 25 % du train -> exp_datasize_tl_25
  python transfer_learning.py --quick                    # vérification rapide sur un petit sous-ensemble (rien n'est sauvegardé)

Sorties : results/<nom>.json, figures/transfer/<nom>_courbes.png et _confusion.png, models/<nom>.pt
"""

import argparse
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import classification_report
from torchvision.models import DenseNet121_Weights, MobileNet_V2_Weights, densenet121, mobilenet_v2

import common

# Moyenne et écart-type des pixels d'ImageNet (par canal RGB) : les poids pré-entraînés ont appris
# sur des images normalisées ainsi, donc on doit normaliser nos images de la même façon.
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

BACKBONES = ["densenet121", "mobilenet_v2"]


# ---------------------------------------------------------------------------
# 1. Données
# ---------------------------------------------------------------------------
def subsample_stratifie(X, y, fraction, seed):
    """Garde `fraction` du train en conservant la proportion de chaque classe (10 % -> 56 images par classe).

    Stratifié pour que la seule chose qui change soit le nombre d'images, pas l'équilibre des classes.
    Seule la partie train est réduite : validation et test restent identiques pour toutes les fractions.
    """
    from sklearn.model_selection import train_test_split
    X_sub, _, y_sub, _ = train_test_split(X, y, train_size=fraction, stratify=y, random_state=seed)
    return X_sub, y_sub


def load_data(quick: bool, train_fraction: float, seed: int):
    """Renvoie {"train"|"val"|"test": (X uint8 (N,1,28,28), y int64)} en tenseurs PyTorch.

    On garde les images en 28x28 uint8 (~8 Mo pour les 10 000) : l'agrandissement est fait batch par batch
    sur le GPU, sinon 10 000 images 3x224x224 en float32 occuperaient ~6 Go.
    """
    d = common.load_split(normalize=False)
    X_train, y_train = d["X_train"], d["y_train"]

    if train_fraction < 1.0:
        # Même sous-échantillon stratifié que le CNN de l'expérience "taille des données" (bloc Expériences) :
        # on prend la fonction de exp_taille_donnees.py si elle existe, sinon la copie identique ci-dessous.
        try:
            from exp_taille_donnees import subsample
        except ImportError:
            subsample = subsample_stratifie
        X_train, y_train = subsample(X_train, y_train, train_fraction, seed)

    splits = {"train": (X_train, y_train), "val": (d["X_val"], d["y_val"]), "test": (d["X_test"], d["y_test"])}
    if quick:
        sizes = {"train": 700, "val": 100, "test": 200}
        splits = {k: (X[:sizes[k]], y[:sizes[k]]) for k, (X, y) in splits.items()}

    # Keras range les images en (N, H, W, C), PyTorch en (N, C, H, W)
    return {k: (torch.from_numpy(X.transpose(0, 3, 1, 2).copy()), torch.from_numpy(y.copy()).long())
            for k, (X, y) in splits.items()}


def preprocess(x_uint8: torch.Tensor, img_size: int, augment: bool) -> torch.Tensor:
    """(B,1,28,28) uint8 -> (B,3,img_size,img_size) float, normalisé comme ImageNet.

    - agrandissement 28 -> img_size : les réseaux ImageNet sont faits pour ~224x224 ; à 28x28,
      les 5 sous-échantillonnages successifs réduiraient l'image à moins d'un pixel.
    - 1 canal -> 3 canaux identiques : la première convolution attend du RGB.
    - augmentation (train uniquement) : retournement horizontal et petite translation.
      Un vêtement retourné gauche-droite reste le même vêtement ; un retournement vertical, non
      (une chaussure à l'envers n'existe pas dans le test), donc on ne le fait pas.
    """
    x = x_uint8.float() / 255.0
    if augment:
        flip = torch.rand(x.size(0), device=x.device) < 0.5
        x[flip] = x[flip].flip(-1)
        x = F.pad(x, (2, 2, 2, 2))                       # translation de ±2 pixels : padding puis recadrage
        i, j = np.random.randint(0, 5, size=2)
        x = x[:, :, i:i + 28, j:j + 28]
    x = F.interpolate(x, size=(img_size, img_size), mode="bilinear", align_corners=False)
    x = x.repeat(1, 3, 1, 1)
    return (x - IMAGENET_MEAN.to(x.device)) / IMAGENET_STD.to(x.device)


def iterate(X, y, batch_size, shuffle):
    idx = torch.randperm(len(X), device=X.device) if shuffle else torch.arange(len(X), device=X.device)
    for k in range(0, len(X), batch_size):
        b = idx[k:k + batch_size]
        yield X[b], y[b]


# ---------------------------------------------------------------------------
# 2. Modèle
# ---------------------------------------------------------------------------
def build_model(backbone: str, num_classes: int = 10, pretrained: bool = True) -> nn.Module:
    """Charge le backbone pré-entraîné et remplace sa couche de sortie (1 000 classes ImageNet -> 10).

    Les deux modèles torchvision ont la même structure : `features` (la partie convolutive, qu'on transfère)
    puis `classifier` (la tête, qu'on remplace).
    """
    if backbone == "densenet121":
        model = densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None)
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)          # 1024 -> 10
    elif backbone == "mobilenet_v2":
        model = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)    # 1280 -> 10 (Dropout 0.2 conservé)
    else:
        raise ValueError(f"backbone inconnu : {backbone}")
    return model


def set_backbone_trainable(model: nn.Module, trainable: bool):
    for p in model.features.parameters():
        p.requires_grad = trainable


def count_params(model: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


# ---------------------------------------------------------------------------
# 3. Entraînement
# ---------------------------------------------------------------------------
def run_epoch(model, data, args, device, optimizer=None, scaler=None, scheduler=None, freeze_bn=False):
    """Une passe sur `data`. Entraînement si un optimiseur est fourni, sinon simple évaluation."""
    train = optimizer is not None
    model.train(train)
    if train and freeze_bn:
        # Backbone gelé : ses BatchNorm restent en mode évaluation. Sinon leurs moyennes et variances
        # seraient recalculées sur nos images (très différentes d'ImageNet) alors que les poids, eux, sont figés.
        model.features.eval()

    X, y = data
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for xb, yb in iterate(X, y, args.batch_size, shuffle=train):
            xb = preprocess(xb, args.img_size, augment=train)
            # Précision mixte (float16) sur GPU : ~2x plus rapide et moins de mémoire, sans perte de précision mesurable
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(xb)
                # Label smoothing (train uniquement) : la cible devient 0,91 pour la bonne classe et 0,01 pour les autres.
                # Le modèle est moins sûr de lui, ce qui aide sur les classes proches (Shirt / T-shirt / Pullover / Coat).
                loss = F.cross_entropy(logits, yb, label_smoothing=0.1 if train else 0.0)
            if train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scale_before = scaler.get_scale()
                scaler.step(optimizer)   # en float16, ce pas est sauté si un gradient déborde (calibrage du scaler)
                scaler.update()
                # On n'avance le planning du learning rate que si l'optimiseur a réellement fait son pas
                # (c'est ce qui provoquait l'avertissement "lr_scheduler.step() before optimizer.step()").
                if scaler.get_scale() >= scale_before:
                    scheduler.step()
            total_loss += loss.item() * len(yb)
            correct += (logits.argmax(1) == yb).sum().item()
            n += len(yb)
    return total_loss / n, correct / n


def train_phase(name, model, splits, args, device, epochs, lr, freeze_backbone, history, best):
    """Entraîne `epochs` époques et garde en mémoire les poids de la meilleure époque (accuracy de validation)."""
    set_backbone_trainable(model, not freeze_backbone)
    params = [p for p in model.parameters() if p.requires_grad]
    # AdamW : Adam avec une vraie décroissance des poids (weight decay découplé du gradient)
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    steps = epochs * ((len(splits["train"][0]) + args.batch_size - 1) // args.batch_size)
    # OneCycle : le lr monte pendant 15 % des pas puis redescend vers ~0. La montée évite de casser les poids
    # pré-entraînés au début du fine-tuning, la descente stabilise la fin de l'entraînement.
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, total_steps=steps, pct_start=0.15)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    n_trainable = sum(p.numel() for p in params)
    print(f"\n=== {name} : {epochs} époque(s), lr max={lr}, paramètres entraînables={n_trainable:,} ===")

    for ep in range(1, epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, splits["train"], args, device, optimizer, scaler, scheduler,
                                    freeze_bn=freeze_backbone)
        va_loss, va_acc = run_epoch(model, splits["val"], args, device)
        # La 1re époque de chaque phase est plus longue : cuDNN y teste ses algorithmes de convolution
        history.append({"phase": name, "train_loss": tr_loss, "train_acc": tr_acc,
                        "val_loss": va_loss, "val_acc": va_acc, "epoch_time_s": time.time() - t0})
        flag = ""
        if va_acc > best["acc"]:
            best.update(acc=va_acc, epoch=len(history),
                        state={k: v.detach().clone() for k, v in model.state_dict().items()})
            flag = "  <- meilleur"
        print(f"[{name}] époque {ep}/{epochs} | train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
              f"val loss {va_loss:.4f} acc {va_acc:.4f} | {time.time() - t0:.0f}s{flag}")
    return n_trainable


# ---------------------------------------------------------------------------
# 4. Évaluation
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict(model, data, args, device):
    model.eval()
    X, y = data
    preds = []
    for xb, _ in iterate(X, y, args.batch_size, shuffle=False):
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            preds.append(model(preprocess(xb, args.img_size, augment=False)).argmax(1).cpu())
    return torch.cat(preds).numpy(), y.cpu().numpy()


def run_name(args) -> str:
    if args.train_fraction < 1.0:
        name = f"exp_datasize_tl_{round(args.train_fraction * 100)}"
    else:
        name = f"tl_{args.backbone}_{args.mode}"
    if args.img_size != 224:
        name += f"_{args.img_size}px"
    if args.seed != common.SEED:
        name += f"_seed{args.seed}"   # répétitions avec d'autres graines, pour mesurer la variabilité
    return name


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", choices=BACKBONES, default="densenet121")
    ap.add_argument("--mode", choices=["finetune", "frozen"], default="finetune")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--epochs-head", type=int, default=None, help="phase 1 (défaut : 3 en finetune, 10 en frozen)")
    ap.add_argument("--epochs-ft", type=int, default=8, help="phase 2, mode finetune uniquement")
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lr-ft", type=float, default=1e-4)
    ap.add_argument("--train-fraction", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=common.SEED)
    ap.add_argument("--quick", action="store_true", help="petit sous-ensemble, 1 époque par phase, rien n'est sauvegardé")
    args = ap.parse_args()
    if args.epochs_head is None:
        # En mode frozen, la tête est la seule chose entraînée : on lui laisse plus d'époques pour converger
        args.epochs_head = 10 if args.mode == "frozen" else 3
    if args.quick:
        args.epochs_head, args.epochs_ft = 1, 1

    name = run_name(args)
    common.set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(f"Run : {name} | device : {device_name}" + ("" if device.type == "cuda" else "  /!\\ sans GPU ce sera très lent"))
    torch.backends.cudnn.benchmark = True   # cuDNN choisit l'algorithme de convolution le plus rapide pour ces tailles

    splits = {k: (X.to(device), y.to(device)) for k, (X, y) in load_data(args.quick, args.train_fraction, args.seed).items()}
    print("Tailles : " + ", ".join(f"{k}={len(v[0])}" for k, v in splits.items())
          + f" | images agrandies en {args.img_size}x{args.img_size}x3")

    model = build_model(args.backbone).to(device)
    history, best = [], {"acc": -1.0, "epoch": 0, "state": None}

    t_start = time.time()
    trainable_p1 = train_phase("Phase 1", model, splits, args, device, args.epochs_head, args.lr_head,
                               freeze_backbone=True, history=history, best=best)
    trainable_p2 = None
    if args.mode == "finetune":
        trainable_p2 = train_phase("Phase 2", model, splits, args, device, args.epochs_ft, args.lr_ft,
                                   freeze_backbone=False, history=history, best=best)
    train_time = time.time() - t_start

    # Évaluation finale du meilleur modèle (choisi sur la validation) sur le test
    model.load_state_dict(best["state"])
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_inf = time.time()
    y_pred, y_true = predict(model, splits["test"], args, device)
    inference_ms = (time.time() - t_inf) / len(y_true) * 1000

    print(f"\n=== Test : meilleur modèle = époque {best['epoch']} (val acc {best['acc']:.4f}) ===")
    print(classification_report(y_true, y_pred, labels=range(10), target_names=common.CLASSES, digits=4,
                                zero_division=0))
    if args.quick:
        print("Mode --quick : rien n'est sauvegardé.")
        return

    hist = {k: [h[k] for h in history]
            for k in ("train_loss", "val_loss", "train_acc", "val_acc", "phase", "epoch_time_s")}
    params = {
        "backbone": args.backbone, "mode": args.mode, "img_size": args.img_size, "batch_size": args.batch_size,
        "epochs_head": args.epochs_head, "epochs_ft": args.epochs_ft if args.mode == "finetune" else 0,
        "lr_head": args.lr_head, "lr_ft": args.lr_ft if args.mode == "finetune" else None,
        "optimizer": "AdamW (weight_decay=1e-4)", "scheduler": "OneCycleLR (pct_start=0.15)",
        "label_smoothing": 0.1, "augmentation": "flip horizontal + translation ±2 px",
        "mixed_precision": device.type == "cuda", "seed": args.seed,
        "train_fraction": args.train_fraction, "n_train": int(len(splits["train"][0])),
        "trainable_params_phase1": trainable_p1, "trainable_params_phase2": trainable_p2,
        "best_epoch": best["epoch"], "best_val_acc": best["acc"],
        "inference_ms_per_image": inference_ms, "device": device_name,
    }
    mode_txt = "backbone gelé" if args.mode == "frozen" else "fine-tuning complet"
    res = common.save_results(
        name, y_true, y_pred,
        model=f"{args.backbone} pré-entraîné ImageNet, {mode_txt}, {args.img_size}x{args.img_size}",
        framework="pytorch", n_params=count_params(model), train_time_s=train_time, epochs=len(history),
        history=hist, params=params,
    )
    common.plot_history(hist, f"transfer/{name}_courbes.png", title=name,
                        vline=args.epochs_head if args.mode == "finetune" else None)
    common.plot_confusion(res["confusion_matrix"], f"transfer/{name}_confusion.png",
                          title=f"{name} : matrice de confusion (test)")

    common.MODELS_DIR.mkdir(exist_ok=True)
    torch.save({"state_dict": best["state"], "backbone": args.backbone, "img_size": args.img_size,
                "classes": common.CLASSES, "test_acc": res["test_accuracy"]},
               common.MODELS_DIR / f"{name}.pt")
    print(f"Modèle -> models/{name}.pt | entraînement {train_time:.0f}s | inférence {inference_ms:.2f} ms/image")


if __name__ == "__main__":
    main()
