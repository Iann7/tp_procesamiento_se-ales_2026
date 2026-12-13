"""
Análisis espectral de las trayectorias de landmarks de LSA64 y comparación
de cuatro suavizados: el pasabajos de Fourier (FFT), el denoising por wavelets,
el gaussiano (sigma = 5 frames, el de data/poses/shifted_and_blurred, con el
que entrena el modelo) y el One Euro (el que usa producción).

Uso (desde la raíz del repo):
    python -m src.analysis.fourier_analysis [--cutoff 6] [--limit 800]

Genera en plots/:
    fourier_espectro.png        PSD promedio (cuerpo vs manos) + energía acumulada
    fourier_respuesta.png       respuesta en frecuencia de los filtros
    fourier_ejemplo.png         una trayectoria real con los cuatro filtros
    fourier_corte.png           análisis de residuos de Winter para elegir el corte
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import detrend

from src.pose_extraction.fourier_filter import (
    DATASET_FPS, DEFAULT_CUTOFF_HZ, DEFAULT_ORDER, apply_fourier_filter, lowpass_response,
)
from src.pose_extraction.wavelet_filter import apply_wavelet_filter, level_for_fps
from src.pose_extraction.shift_landmarks import (
    GAUSSIAN_SIGMA_FRAMES, apply_one_euro_filter, fill_in_zeroes, shift_landmarks,
)

RAW_DIR = Path("data/poses/real")
METADATA = Path("data/metadata/real_labels.csv")
PLOTS_DIR = Path("plots")

NFFT = 512
GROUPS = {
    "Brazos y torso (pose 11-22)": np.arange(11, 23),
    "Manos (21+21 landmarks)": np.arange(33, 75),
}
COLORS = {"raw": "0.55", "gauss": "tab:blue", "one_euro": "tab:orange", "ideal": "tab:green", "butter": "tab:red",
          "wavelet": "tab:purple"}
NOISE_BAND_HZ = (20.0, 30.0)   # por encima de esto no hay movimiento humano voluntario
WINTER_FIT_HZ = (20.0, 28.0)   # tramo de la curva de residuos donde solo queda ruido


def gaussian(landmarks):
    return gaussian_filter1d(landmarks, GAUSSIAN_SIGMA_FRAMES, axis=0)


def gaussian_response(freqs, fps):
    """La transformada de Fourier de una gaussiana de desvío sigma_t es otra gaussiana."""
    sigma_t = GAUSSIAN_SIGMA_FRAMES / fps
    return np.exp(-2 * np.pi ** 2 * sigma_t ** 2 * np.asarray(freqs) ** 2)


def load_shifted(path):
    """Carga un .npy crudo y aplica el mismo preprocesamiento que shift_landmarks (sin suavizar)."""
    raw = np.load(path).reshape(-1, 75, 3)
    detected = ~(raw == 0).all(axis=2)               # (frames, 75): landmark detectado en ese frame
    landmarks = raw.copy()
    fill_in_zeroes(landmarks)
    return shift_landmarks(landmarks), detected


def trajectories(landmarks, detected, idx, min_detected=0.8):
    """Trayectorias x, y de los landmarks `idx` detectados en al menos `min_detected` de los frames."""
    keep = idx[detected[:, idx].mean(axis=0) >= min_detected]
    if keep.size == 0:
        return np.empty((landmarks.shape[0], 0))
    return landmarks[:, keep, :2].reshape(landmarks.shape[0], -1)


def psd(signals, fps=DATASET_FPS):
    """Periodograma con ventana de Hann de cada columna, sobre una grilla fija de NFFT puntos."""
    x = detrend(signals, axis=0, type="linear")
    window = np.hanning(x.shape[0])[:, None]
    spectrum = np.fft.rfft(x * window, n=NFFT, axis=0)
    power = np.abs(spectrum) ** 2 / (fps * (window ** 2).sum())
    power[1:-1] *= 2
    return power                                       # (NFFT/2+1, columnas)


def high_band_energy(signal, fps, f_min=10.0):
    """Fracción de la energía (sin tendencia) que está por encima de f_min."""
    p = psd(signal, fps)
    f = np.fft.rfftfreq(NFFT, 1.0 / fps)
    return p[f >= f_min].sum() / max(p.sum(), 1e-20)


def best_lag(reference, filtered, max_lag=15):
    """Retardo (en frames) que maximiza la correlación entre la señal y su versión filtrada."""
    r = detrend(reference, axis=0).ravel(order="F")
    lags = np.arange(-max_lag, max_lag + 1)
    scores = []
    for lag in lags:
        shifted = np.roll(detrend(filtered, axis=0), -lag, axis=0).ravel(order="F")
        scores.append(np.dot(r, shifted))
    return lags[int(np.argmax(scores))]


def cumulative_cutoffs(freqs, mean_psd, levels=(0.90, 0.95, 0.99)):
    cumulative = np.cumsum(mean_psd) / mean_psd.sum()
    return {lvl: freqs[np.searchsorted(cumulative, lvl)] for lvl in levels}, cumulative


def winter_cutoff(cutoffs, rms):
    """
    Análisis de residuos (Winter, Biomechanics and Motor Control of Human Movement).
    rms[i] = RMS de (señal - señal filtrada con corte cutoffs[i]). En el tramo alto
    lo único que se saca es ruido y la curva es una recta; su ordenada al origen
    estima el RMS del ruido. El corte óptimo es donde el residuo vale eso: por
    encima se deja pasar ruido, por debajo se empieza a recortar señal.
    """
    band = (cutoffs >= WINTER_FIT_HZ[0]) & (cutoffs <= WINTER_FIT_HZ[1])
    slope, noise_rms = np.polyfit(cutoffs[band], rms[band], 1)
    i = np.where(rms <= noise_rms)[0]
    if i.size == 0 or i[0] == 0:
        return np.nan, noise_rms, slope
    i = i[0]
    fc = np.interp(noise_rms, [rms[i], rms[i - 1]], [cutoffs[i], cutoffs[i - 1]])
    return fc, noise_rms, slope


def snr_cutoff(freqs, mean_psd, factor=2.0):
    """Primera frecuencia donde la PSD baja a `factor` veces el piso de ruido."""
    band = (freqs >= NOISE_BAND_HZ[0]) & (freqs <= NOISE_BAND_HZ[1])
    floor = np.median(mean_psd[band])
    below = np.where((mean_psd <= factor * floor) & (freqs > 0.5))[0]
    return (freqs[below[0]] if below.size else np.nan), floor


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cutoff", type=float, default=DEFAULT_CUTOFF_HZ, help="frecuencia de corte a evaluar (Hz)")
    parser.add_argument("--fps", type=float, default=DATASET_FPS)
    parser.add_argument("--limit", type=int, default=0, help="usar solo N videos (0 = todos)")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--example", default="", help="archivo .npy para el gráfico de ejemplo")
    args = parser.parse_args()
    PLOTS_DIR.mkdir(exist_ok=True)

    meta = pd.read_csv(METADATA)
    if args.limit:
        meta = meta.sample(n=min(args.limit, len(meta)), random_state=args.seed)
    files = [RAW_DIR / f for f in meta["filename"]]
    freqs = np.fft.rfftfreq(NFFT, 1.0 / args.fps)

    psd_sum = {g: np.zeros_like(freqs) for g in GROUPS}
    n_traj = {g: 0 for g in GROUPS}
    cutoffs_grid = np.arange(1.0, 28.5, 0.5)
    removed = {g: np.zeros_like(cutoffs_grid) for g in GROUPS}
    residual_sq = {g: np.zeros_like(cutoffs_grid) for g in GROUPS}
    n_samples = {g: 0 for g in GROUPS}
    methods = {
        "gaussiano": gaussian,
        "one_euro": lambda lm: apply_one_euro_filter(lm.copy()),
        "fourier": lambda lm: apply_fourier_filter(lm, args.fps, args.cutoff),
        "wavelet": lambda lm: apply_wavelet_filter(lm, args.fps),
    }
    comparison = {"crudo": {"hf": []}} | {m: {"hf": [], "lag": [], "removed": []} for m in methods}

    for path in files:
        landmarks, detected = load_shifted(path)
        if landmarks.shape[0] < 16:
            continue
        for g, idx in GROUPS.items():
            traj = trajectories(landmarks, detected, idx)
            if traj.shape[1] == 0:
                continue
            p = psd(traj, args.fps)
            psd_sum[g] += p.sum(axis=1)
            n_traj[g] += traj.shape[1]
            total = (detrend(traj, axis=0) ** 2).sum()
            n_samples[g] += traj.size
            for i, fc in enumerate(cutoffs_grid):
                residual = traj - apply_fourier_filter(traj, args.fps, fc)
                removed[g][i] += (residual ** 2).sum() / max(total, 1e-20) * traj.shape[1]
                residual_sq[g][i] += (residual ** 2).sum()

        hands = trajectories(landmarks, detected, GROUPS["Manos (21+21 landmarks)"])
        if hands.shape[1]:
            comparison["crudo"]["hf"].append(high_band_energy(hands, args.fps))
            total = (detrend(hands, axis=0) ** 2).sum()
            for name, smooth in methods.items():
                filtered = trajectories(smooth(landmarks), detected, GROUPS["Manos (21+21 landmarks)"])
                comparison[name]["hf"].append(high_band_energy(filtered, args.fps))
                comparison[name]["lag"].append(best_lag(hands, filtered))
                comparison[name]["removed"].append(((hands - filtered) ** 2).sum() / max(total, 1e-20))

    print(f"Videos analizados: {len(files)}  |  fps = {args.fps}  |  resolución espectral NFFT={NFFT}")
    summary = {}
    for g in GROUPS:
        mean_psd = psd_sum[g] / max(n_traj[g], 1)
        levels, cumulative = cumulative_cutoffs(freqs, mean_psd)
        f_snr, floor = snr_cutoff(freqs, mean_psd)
        rms = np.sqrt(residual_sq[g] / max(n_samples[g], 1))
        f_winter, noise_rms, slope = winter_cutoff(cutoffs_grid, rms)
        summary[g] = dict(mean_psd=mean_psd, cumulative=cumulative, levels=levels, f_snr=f_snr, floor=floor,
                          removed=removed[g] / max(n_traj[g], 1), rms=rms, f_winter=f_winter,
                          noise_rms=noise_rms, slope=slope)
        print(f"\n{g}: {n_traj[g]} trayectorias")
        for lvl, f in levels.items():
            print(f"  {int(lvl * 100)}% de la energía por debajo de {f:5.2f} Hz")
        print(f"  la PSD llega a 2x el piso de ruido en {f_snr:5.2f} Hz")
        print(f"  Winter: ruido RMS ≈ {noise_rms:.2e} (en anchos de torso) → corte óptimo {f_winter:5.2f} Hz")
        i = np.argmin(np.abs(cutoffs_grid - args.cutoff))
        print(f"  con corte en {args.cutoff} Hz se elimina el {100 * summary[g]['removed'][i]:.2f}% de la energía")

    f3db = np.sqrt(np.log(np.sqrt(2)) / (2 * np.pi ** 2)) * args.fps / GAUSSIAN_SIGMA_FRAMES
    print(f"\nComparación sobre las manos (Fourier: Butterworth orden {DEFAULT_ORDER}, corte {args.cutoff} Hz;"
          f" gaussiano sigma = {GAUSSIAN_SIGMA_FRAMES:g} frames, -3 dB en {f3db:.2f} Hz;"
          f" wavelet sym4 {level_for_fps(args.fps)} niveles, umbral hard):")
    for name, c in comparison.items():
        line = f"  {name:9s} energía > 10 Hz: {100 * np.mean(c['hf']):6.3f}%"
        if "lag" in c:
            lags = np.array(c["lag"])
            line += (f"   energía eliminada: {100 * np.mean(c['removed']):5.2f}%"
                     f"   retardo medio: {lags.mean():+.2f} frames ({1000 * lags.mean() / args.fps:+.1f} ms)")
        print(line)

    plot_spectrum(freqs, summary, args.cutoff)
    plot_response(args.cutoff, args.fps)
    plot_cutoff_tradeoff(cutoffs_grid, summary, args.cutoff)
    example = RAW_DIR / args.example if args.example else pick_example(files)
    plot_example(example, args.cutoff, args.fps)


def pick_example(files):
    """Elige el video cuya mano tiene más movimiento (para que el ejemplo se vea bien)."""
    best, best_score = files[0], -1
    for path in files[:300]:
        landmarks, detected = load_shifted(path)
        hands = trajectories(landmarks, detected, GROUPS["Manos (21+21 landmarks)"], min_detected=0.95)
        if hands.shape[1] and landmarks.shape[0] >= 60:
            score = detrend(hands, axis=0).std()
            if score > best_score:
                best, best_score = path, score
    return best


def plot_spectrum(freqs, summary, cutoff):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    for g, s in summary.items():
        ax1.semilogy(freqs, s["mean_psd"], label=g)
        ax1.axhline(s["floor"], ls=":", lw=0.8, color=ax1.lines[-1].get_color())
        ax2.plot(freqs, 100 * s["cumulative"], label=g)
    for ax in (ax1, ax2):
        ax.axvline(cutoff, color="k", ls="--", lw=1, label=f"corte = {cutoff} Hz")
        ax.set_xlabel("Frecuencia (Hz)")
        ax.set_xlim(0, freqs[-1])
        ax.grid(alpha=0.3)
        ax.legend()
    ax1.set_ylabel("PSD promedio (u² / Hz)")
    ax1.set_title("Espectro de las trayectorias (punteado: piso de ruido)")
    ax2.set_ylabel("Energía acumulada (%)")
    ax2.set_ylim(80, 100.5)
    ax2.set_title("Energía acumulada")
    save(fig, "fourier_espectro.png")


def plot_response(cutoff, fps):
    f = np.linspace(0, fps / 2, 1000)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(f, lowpass_response(f, cutoff, "ideal"), label="Ideal (rectangular)")
    for order in (2, 4, 8):
        ax.plot(f, lowpass_response(f, cutoff, "butterworth", order), label=f"Butterworth orden {order}")
    ax.plot(f, gaussian_response(f, fps), color="k", lw=2, alpha=0.6,
            label=f"Gaussiano σ = {GAUSSIAN_SIGMA_FRAMES:g} frames (shifted_and_blurred)")
    ax.axvline(cutoff, color="k", ls="--", lw=1)
    ax.set_xlabel("Frecuencia (Hz)")
    ax.set_ylabel("|H(f)|")
    ax.set_title(f"Respuesta en frecuencia (fc = {cutoff} Hz, {fps:g} fps)")
    ax.grid(alpha=0.3)
    ax.legend()
    save(fig, "fourier_respuesta.png")


def plot_cutoff_tradeoff(cutoffs, summary, cutoff):
    fig, axes = plt.subplots(1, len(summary), figsize=(7 * len(summary), 4.5))
    for ax, (g, s) in zip(np.atleast_1d(axes), summary.items()):
        ax.plot(cutoffs, s["rms"], marker=".", label="RMS del residuo")
        ax.plot(cutoffs, s["noise_rms"] + s["slope"] * cutoffs, "r--", lw=1,
                label=f"recta del ruido (ajuste {WINTER_FIT_HZ[0]:g}-{WINTER_FIT_HZ[1]:g} Hz)")
        ax.axhline(s["noise_rms"], color="r", ls=":", lw=1)
        ax.plot([s["f_winter"]], [s["noise_rms"]], "ro", label=f"corte óptimo ≈ {s['f_winter']:.1f} Hz")
        ax.axvline(cutoff, color="k", ls="--", lw=1, label=f"corte elegido = {cutoff} Hz")
        ax.set_xlabel("Frecuencia de corte (Hz)")
        ax.set_ylabel("RMS (anchos de torso)")
        ax.set_ylim(0, s["rms"][np.searchsorted(cutoffs, 2.0)])
        ax.set_title(f"Análisis de residuos — {g}")
        ax.grid(alpha=0.3)
        ax.legend()
    save(fig, "fourier_corte.png")


def plot_example(path, cutoff, fps):
    landmarks, detected = load_shifted(path)
    hand_idx = GROUPS["Manos (21+21 landmarks)"]
    present = hand_idx[detected[:, hand_idx].mean(axis=0) >= 0.95]
    lm = int(present[0]) if present.size else 16          # muñeca de la mano detectada (o muñeca de la pose)
    t = np.arange(landmarks.shape[0]) / fps
    raw = landmarks[:, lm, 1]
    ideal = apply_fourier_filter(landmarks, fps, cutoff, "ideal")[:, lm, 1]
    butter = apply_fourier_filter(landmarks, fps, cutoff, "butterworth")[:, lm, 1]
    one_euro = apply_one_euro_filter(landmarks.copy())[:, lm, 1]
    gauss = gaussian(landmarks)[:, lm, 1]
    wavelet = apply_wavelet_filter(landmarks, fps)[:, lm, 1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    ax1.plot(t, raw, color=COLORS["raw"], lw=1, marker=".", ms=3, label="Sin filtrar")
    ax1.plot(t, gauss, color=COLORS["gauss"], label=f"Gaussiano σ = {GAUSSIAN_SIGMA_FRAMES:g} (entrenamiento)")
    ax1.plot(t, one_euro, color=COLORS["one_euro"], label="One Euro (producción)")
    ax1.plot(t, ideal, color=COLORS["ideal"], ls="--", label=f"Fourier ideal {cutoff} Hz")
    ax1.plot(t, butter, color=COLORS["butter"], label=f"Fourier Butterworth {cutoff} Hz")
    ax1.plot(t, wavelet, color=COLORS["wavelet"], label="Wavelet sym4 (umbral hard)")
    ax1.set_xlabel("Tiempo (s)")
    ax1.set_ylabel("Coordenada y normalizada")
    ax1.set_title(f"{path.name}, landmark {lm}")
    ax1.grid(alpha=0.3)
    ax1.legend()

    f = np.fft.rfftfreq(NFFT, 1.0 / fps)
    for name, sig, c in (("Sin filtrar", raw, "raw"), ("Gaussiano", gauss, "gauss"),
                         ("One Euro", one_euro, "one_euro"), ("Fourier Butterworth", butter, "butter"),
                         ("Wavelet", wavelet, "wavelet")):
        ax2.semilogy(f, psd(sig[:, None], fps)[:, 0] + 1e-12, color=COLORS[c], label=name)
    ax2.axvline(cutoff, color="k", ls="--", lw=1)
    ax2.set_xlabel("Frecuencia (Hz)")
    ax2.set_ylabel("PSD")
    ax2.set_title("Espectro de esa trayectoria")
    ax2.grid(alpha=0.3)
    ax2.legend()
    save(fig, "fourier_ejemplo.png")


def save(fig, name):
    fig.tight_layout()
    path = PLOTS_DIR / name
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Gráfico guardado en: {path}")


if __name__ == "__main__":
    main()
