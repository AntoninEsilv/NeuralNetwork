"""Mesure l'effet du nombre d'images d'entraînement sur le CNN."""

import argparse

from sklearn.model_selection import train_test_split

import common
from exp_utils import BASE_CONFIG, run, save_experiment, summarize_runs


SEEDS = (42, 43, 44)
FRACTIONS = (
    (10, 0.1),
    (25, 0.25),
    (50, 0.5),
    (100, 1.0),
)


def subsample(X, y, fraction, seed):
    """Sous-échantillonne le train en préservant la proportion de chaque classe."""
    X_sub, _, y_sub, _ = train_test_split(
        X,
        y,
        train_size=fraction,
        stratify=y,
        random_state=seed,
    )
    return X_sub, y_sub


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="2 époques et une seed, sans sauvegarde")
    args = parser.parse_args()
    seeds = (42,) if args.quick else SEEDS
    epochs = 2 if args.quick else 30
    patience = 5
    full_data = common.load_split()

    for percent, fraction in FRACTIONS:
        runs = []
        n_train = None
        for seed in seeds:
            if fraction == 1.0:
                X_sub, y_sub = full_data["X_train"], full_data["y_train"]
            else:
                X_sub, y_sub = subsample(
                    full_data["X_train"],
                    full_data["y_train"],
                    fraction,
                    seed,
                )
            n_train = len(y_sub)
            data = {
                **full_data,
                "X_train": X_sub,
                "y_train": y_sub,
            }
            print(
                f"\n=== Taille du train: {percent}% ({len(y_sub)} images) "
                f"| seed {seed} ==="
            )
            runs.append(run(BASE_CONFIG, seed, epochs=epochs, patience=patience, data=data))

        stats = summarize_runs(runs)
        print(
            f"{percent}%: val={stats['val_accuracy_mean']:.4f} "
            f"+/- {stats['val_accuracy_std']:.4f}; "
            f"test={stats['test_accuracy_mean']:.4f} "
            f"+/- {stats['test_accuracy_std']:.4f}"
        )
        if not args.quick:
            save_experiment(
                f"exp_datasize_cnn_{percent}",
                f"CNN avec {percent}% des données d'entraînement",
                {
                    **BASE_CONFIG,
                    "fraction": fraction,
                    "n_train": n_train,
                    "max_epochs": epochs,
                    "patience": patience,
                },
                runs,
                seeds,
                notes="Sous-échantillonnage stratifié; validation et test inchangés.",
            )


if __name__ == "__main__":
    main()
