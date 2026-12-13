"""
¿Por qué el denoising por wavelets casi no saca ruido de las manos?

Mide la forma del ruido de MediaPipe en los coeficientes de detalle más finos
(D1) y compara variantes del umbral contra el pasabajos de Fourier.

Uso (desde la raíz del repo):
    python -m src.analysis.wavelet_variants [--limit 300]

Columnas:
    >10 Hz      energía (sin tendencia) que queda por encima de 10 Hz: ruido que sobrevive
    eliminada   energía que saca el filtro
    toca <3 Hz  RMS del cambio que el filtro le hace a la banda de 0-3 Hz (el movimiento
                de la seña): cuanto más chico, menos deforma la señal
"""

import argparse

import numpy as np
import pandas as pd
import pywt
from scipy.signal import detrend

from src.analysis.fourier_analysis import GROUPS, RAW_DIR, METADATA, high_band_energy, load_shifted, trajectories
from src.pose_extraction.fourier_filter import DATASET_FPS, fourier_lowpass
from src.pose_extraction.wavelet_filter import DEFAULT_WAVELET, MAD_TO_SIGMA, wavelet_denoise

VARIANTS = [
    ("Donoho: sigma MAD global, hard (el del pipeline)", {}),
    ("sigma MAD por nivel, hard", dict(per_level=True)),
    ("sigma MAD por nivel, soft", dict(per_level=True, threshold_mode="soft")),
    ("sigma std global, hard", dict(noise_estimator="std")),
    ("sigma std por nivel, hard", dict(noise_estimator="std", per_level=True)),
    ("sigma std por nivel, soft", dict(noise_estimator="std", per_level=True, threshold_mode="soft")),
    ("sigma MAD por nivel, hard, 3 niveles", dict(per_level=True, level=3)),
]


def low_band_change(original, filtered, fps):
    low = lambda x: fourier_lowpass(x, fps, 3.0, "ideal")
    return np.sqrt(((low(original) - low(filtered)) ** 2).mean())


def evaluate(trajs, fn, fps):
    hf = np.mean([high_band_energy(fn(t), fps) for t in trajs])
    removed = np.mean([((t - fn(t)) ** 2).sum() / (detrend(t, axis=0) ** 2).sum() for t in trajs])
    touch = np.mean([low_band_change(t, fn(t), fps) for t in trajs])
    return 100 * hf, 100 * removed, touch


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, default=300, help="videos al azar (0 = todos)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fps", type=float, default=DATASET_FPS)
    args = parser.parse_args()

    meta = pd.read_csv(METADATA)
    if args.limit:
        meta = meta.sample(n=min(args.limit, len(meta)), random_state=args.seed)
    hands = GROUPS["Manos (21+21 landmarks)"]
    trajs = []
    for name in meta["filename"]:
        landmarks, detected = load_shifted(RAW_DIR / name)
        if landmarks.shape[0] >= 16:
            t = trajectories(landmarks, detected, hands)
            if t.shape[1]:
                trajs.append(t)

    d1 = [pywt.wavedec(t, DEFAULT_WAVELET, mode="symmetric", level=1, axis=0)[-1] for t in trajs]
    mad = np.concatenate([np.median(np.abs(d), axis=0) / MAD_TO_SIGMA for d in d1])
    std = np.concatenate([d.std(axis=0) for d in d1])
    kurt = np.concatenate([((d - d.mean(0)) ** 4).mean(0) / np.maximum(d.var(0), 1e-30) ** 2 for d in d1])
    print(f"{len(meta)} videos, {sum(t.shape[1] for t in trajs)} trayectorias de manos")
    print(f"Ruido en D1: curtosis mediana {np.median(kurt):.1f} (gaussiano = 3)"
          f" | std / sigma_MAD = {np.median(std / np.maximum(mad, 1e-30)):.2f} (gaussiano = 1)")
    print("→ colas pesadas: el ruido de MediaPipe es impulsivo (saltos sueltos), no blanco gaussiano.\n")

    print(f"{"filtro":60s} {'>10 Hz':>8s} {'eliminada':>10s} {'toca <3 Hz':>11s}")
    raw_hf = 100 * np.mean([high_band_energy(t, args.fps) for t in trajs])
    print(f"{"sin filtrar":60s} {raw_hf:7.3f}% {0:9.2f}% {0:11.2e}")
    hf, rem, touch = evaluate(trajs, lambda t: fourier_lowpass(t, args.fps, 6.0), args.fps)
    print(f"{"FFT Butterworth 6 Hz":60s} {hf:7.3f}% {rem:9.2f}% {touch:11.2e}")
    for label, kwargs in VARIANTS:
        hf, rem, touch = evaluate(trajs, lambda t: wavelet_denoise(t, fps=args.fps, **kwargs), args.fps)
        print(f"{"wavelet " + label:60s} {hf:7.3f}% {rem:9.2f}% {touch:11.2e}")


if __name__ == "__main__":
    main()
