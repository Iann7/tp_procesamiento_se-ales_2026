"""
Entrena el mismo modelo sobre poses suavizadas con distintos filtros y compara
las métricas de test. El split es el mismo para todos los filtros (las semillas
del split están fijas en dataset.py); lo que cambia entre corridas de un mismo
filtro es la semilla de entrenamiento (inicialización y orden de los batches).

Uso (desde la raíz del repo):
    python src/model_training/compare_filters.py                     # split 70/15/15, semillas 1 2 3
    python src/model_training/compare_filters.py --loso              # leave-one-signer-out, los 10 signers
    python src/model_training/compare_filters.py --loso --signers 3 5 --seeds 1
    python src/model_training/compare_filters.py --dirs gaussiano=data/poses/shifted_and_blurred fourier_8hz=data/poses/fourier_8hz
"""

import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch

import dataset
from metrics import get_all_metrics
from train_baseline import train_epochs

DEFAULT_DIRS = [
    "gaussiano=data/poses/shifted_and_blurred",   # sigma = 5 frames: con lo que se entrenó hasta ahora
    "fourier=data/poses/shifted_fourier",          # pasabajos de Fourier, Butterworth 6 Hz
]
FIELDS = ["filtro", "carpeta", "split", "signer", "seed", "accuracy", "top3_accuracy", "f1", "segundos"]


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_one(device, pose_dir, seed, signer=None):
    dataset.POSE_DIR = pose_dir
    seed_everything(seed)
    if signer is None:
        train_loader, val_loader, test_loader = dataset.split_dataset()
    else:
        train_loader, val_loader, test_loader = dataset.split_dataset_by_LOSO(signer)
    best_state = train_epochs(device, train_loader, val_loader)
    return get_all_metrics(test_loader, best_state, device)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dirs", nargs="+", default=DEFAULT_DIRS, help="nombre=carpeta de poses")
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--loso", action="store_true", help="leave-one-signer-out en vez del split 70/15/15")
    parser.add_argument("--signers", nargs="+", type=int, default=list(range(1, 11)), help="[loso] signers a dejar afuera")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", default="results/comparacion_filtros.csv")
    args = parser.parse_args()

    filters = [d.split("=", 1) for d in args.dirs]
    for name, path in filters:
        if not Path(path).is_dir():
            raise SystemExit(f"No existe {path} ({name}). Generalo con src/pose_extraction/shift_landmarks.py")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    new_file = not out.exists()
    signers = args.signers if args.loso else [None]
    rows = []
    with out.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        for signer in signers:
            for seed in args.seeds:
                for name, path in filters:      # filtros intercalados: si se corta, quedan pares comparables
                    print(f"\n=== {name} | {'LOSO signer ' + str(signer) if signer else 'split 70/15/15'} | seed {seed} ===")
                    start = time.time()
                    m = run_one(args.device, path, seed, signer)
                    row = dict(filtro=name, carpeta=path, split="loso" if signer else "70/15/15",
                               signer=signer or "", seed=seed, accuracy=round(m["accuracy"], 3),
                               top3_accuracy=round(m["top3_accuracy"], 3), f1=round(100 * m["f1"], 3),
                               segundos=round(time.time() - start))
                    writer.writerow(row)
                    f.flush()
                    rows.append(row)
                    print(f"→ {name}: acc {row['accuracy']:.2f}%  f1 {row['f1']:.2f}%  ({row['segundos']} s)")

    print("\n" + "=" * 64)
    print(f"RESUMEN ({'LOSO' if args.loso else 'split 70/15/15'}, test)  — guardado en {out}")
    print("=" * 64)
    for name, _ in filters:
        acc = np.array([r["accuracy"] for r in rows if r["filtro"] == name])
        f1 = np.array([r["f1"] for r in rows if r["filtro"] == name])
        print(f"{name:14s} accuracy {acc.mean():6.2f}% ± {acc.std():.2f}   F1 {f1.mean():6.2f}% ± {f1.std():.2f}   (n={len(acc)})")
    if len(filters) == 2:
        a, b = (np.array([r["accuracy"] for r in rows if r["filtro"] == n]) for n, _ in filters)
        diff = b - a
        print(f"\nDiferencia {filters[1][0]} − {filters[0][0]} (pareada): {diff.mean():+.2f} pp ± {diff.std():.2f}")


if __name__ == "__main__":
    main()
