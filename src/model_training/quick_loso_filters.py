"""
Comparación rápida de filtros con leave-one-signer-out (LOSO) completo.

Entrenar la GRU con LOSO para cada filtro tarda decenas de horas en una
laptop. Esta prueba usa un clasificador lineal: cada seña se remuestrea a
FRAMES frames, se aplana (FRAMES x 225 valores) y se clasifica con
RidgeClassifier. No compite con la GRU en accuracy; sirve para ver, con los
10 signers, cuánta información útil para distinguir señas deja cada filtro.

Uso (desde la raíz del repo):
    python src/model_training/quick_loso_filters.py
    python src/model_training/quick_loso_filters.py --frames 24 --alpha 30
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

METADATA = Path("data/metadata/real_labels.csv")
DEFAULT_DIRS = [
    "sin_filtrar=data/poses/shifted_unfiltered",
    "gaussiano=data/poses/shifted_and_blurred",
    "one_euro=data/poses/shifted_one_euro",
    "fourier=data/poses/shifted_fourier",
    "wavelet=data/poses/shifted_wavelet",
]


def resample(sequence, frames):
    """Remuestrea (T, F) a (frames, F) con interpolación lineal en el tiempo."""
    t_old = np.linspace(0.0, 1.0, sequence.shape[0])
    t_new = np.linspace(0.0, 1.0, frames)
    return np.stack([np.interp(t_new, t_old, sequence[:, j]) for j in range(sequence.shape[1])], axis=1)


def load_features(pose_dir, meta, frames):
    return np.stack([resample(np.load(Path(pose_dir) / f), frames).ravel() for f in meta["filename"]])


def loso(X, y, subjects, alpha):
    accs, f1s = {}, {}
    for s in np.unique(subjects):
        train, test = subjects != s, subjects == s
        scaler = StandardScaler().fit(X[train])
        clf = RidgeClassifier(alpha=alpha).fit(scaler.transform(X[train]), y[train])
        pred = clf.predict(scaler.transform(X[test]))
        accs[s] = 100 * np.mean(pred == y[test])
        f1s[s] = 100 * f1_score(y[test], pred, average="weighted")
    return accs, f1s


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dirs", nargs="+", default=DEFAULT_DIRS, help="nombre=carpeta de poses")
    parser.add_argument("--frames", type=int, default=32)
    parser.add_argument("--alpha", type=float, default=10.0, help="regularización del RidgeClassifier")
    parser.add_argument("--out", default="results/loso_rapido_filtros.csv")
    args = parser.parse_args()

    meta = pd.read_csv(METADATA)
    y = meta["sign_id"].to_numpy()
    subjects = meta["subject"].to_numpy()
    rows, per_filter = [], {}
    for name, path in (d.split("=", 1) for d in args.dirs):
        if not Path(path).is_dir():
            raise SystemExit(f"No existe {path} ({name}). Generalo con src/pose_extraction/shift_landmarks.py")
        X = load_features(path, meta, args.frames)
        accs, f1s = loso(X, y, subjects, args.alpha)
        per_filter[name] = np.array([accs[s] for s in sorted(accs)])
        rows += [dict(filtro=name, signer=s, accuracy=round(accs[s], 3), f1=round(f1s[s], 3)) for s in sorted(accs)]
        print(f"{name:12s} LOSO accuracy {per_filter[name].mean():6.2f}% ± {per_filter[name].std():.2f}"
              f"   F1 {np.mean(list(f1s.values())):6.2f}%   por signer: {np.round(per_filter[name], 1).tolist()}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)

    base = next(iter(per_filter))
    print(f"\nDiferencia pareada contra {base} (mismos 10 signers):")
    for name, accs in per_filter.items():
        if name != base:
            d = accs - per_filter[base]
            print(f"  {name:12s} {d.mean():+6.2f} pp ± {d.std():.2f}   (mejora en {int((d > 0).sum())}/10 signers)")
    print(f"\nGuardado en {out}")


if __name__ == "__main__":
    main()
