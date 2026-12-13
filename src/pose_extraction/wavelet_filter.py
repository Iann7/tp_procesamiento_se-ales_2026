"""
Denoising por wavelets (Donoho & Johnstone) para trayectorias de landmarks.

A diferencia del pasabajos de Fourier, que recorta las mismas frecuencias en
toda la señal, la transformada wavelet discreta (DWT) descompone la señal en
bandas de frecuencia *localizadas en el tiempo*. Con 2 niveles a 60 fps:

    detalle D1:      fs/4 .. fs/2  → 15  - 30  Hz  (se umbraliza)
    detalle D2:      fs/8 .. fs/4  → 7.5 - 15  Hz  (se umbraliza)
    aproximación A2: 0 .. fs/8     → 0   - 7.5 Hz  (no se toca)

El nivel sale de los fps para que la banda conservada sea siempre 0 - 7.5 Hz
(2 niveles a 60 fps, 1 nivel a 30 fps). Con 3 niveles a 60 fps la banda D3
(3.75 - 7.5 Hz) se superpone con el movimiento lento de la seña y el umbral
empieza a recortar señal: en pruebas con señales sintéticas daba más error.

El ruido blanco se reparte parejo en muchos coeficientes chicos, mientras que
un movimiento real (aunque sea rápido, como un giro de muñeca) se concentra en
pocos coeficientes grandes. Entonces:

    1. DWT de la señal (wavelet sym4, extensión simétrica en los bordes).
    2. Estimación del desvío del ruido con la mediana de los detalles más
       finos: sigma = mediana(|D1|) / 0.6745 (estimador robusto MAD).
    3. Umbral universal lambda = sigma * sqrt(2 ln N) sobre todos los detalles.
       Umbralado "hard": los coeficientes chicos (ruido) se van a cero y los
       grandes (movimiento) quedan intactos. Con "soft" también se achican en
       lambda, lo que suaviza más pero sesga los movimientos rápidos.
    4. DWT inversa.
"""

import numpy as np
import pywt

try:
    from .fourier_filter import DATASET_FPS
except ImportError:
    from fourier_filter import DATASET_FPS

DEFAULT_WAVELET = "sym4"
DEFAULT_KEEP_HZ = 7.5        # la aproximación (0 .. KEEP_HZ) no se umbraliza
DEFAULT_THRESHOLD_MODE = "hard"
MAD_TO_SIGMA = 0.6745        # mediana(|N(0,1)|)


def level_for_fps(fps, keep_hz=DEFAULT_KEEP_HZ):
    """Niveles de DWT para que la aproximación cubra 0 .. keep_hz (la de nivel L cubre 0 .. fps / 2^(L+1))."""
    return max(1, int(round(np.log2(fps / (2.0 * keep_hz)))))


def threshold(coeffs, value, mode=DEFAULT_THRESHOLD_MODE):
    """Umbralado elemento a elemento; `value` se broadcastea (un umbral por columna)."""
    if mode == "soft":
        return np.sign(coeffs) * np.maximum(np.abs(coeffs) - value, 0.0)
    if mode == "hard":
        return coeffs * (np.abs(coeffs) > value)
    raise ValueError(f"mode desconocido: {mode!r} (usar 'soft' o 'hard')")


def noise_sigma(detail, estimator="mad"):
    """Desvío del ruido por columna a partir de coeficientes de detalle."""
    if estimator == "mad":
        return np.median(np.abs(detail), axis=0) / MAD_TO_SIGMA
    if estimator == "std":
        return detail.std(axis=0)
    raise ValueError(f"estimator desconocido: {estimator!r} (usar 'mad' o 'std')")


def wavelet_denoise(signal, fps=DATASET_FPS, wavelet=DEFAULT_WAVELET, level=None,
                    threshold_mode=DEFAULT_THRESHOLD_MODE, noise_estimator="mad",
                    per_level=False, axis=0):
    """
    Saca el ruido de `signal` a lo largo de `axis` (el eje temporal).

    Cada columna (cada coordenada de cada landmark) tiene su propio sigma y su
    propio umbral. level=None lo calcula con level_for_fps(fps). Si la secuencia
    es muy corta para esos niveles usa los que entren; si no entra ninguno, la
    devuelve sin cambios.
    noise_estimator: "mad" (robusto, Donoho) o "std".
    per_level: False = un sigma estimado en D1 para todos los niveles (ruido
    blanco); True = un sigma por nivel (ruido coloreado, Johnstone & Silverman).
    Devuelve un array float64 de la misma forma.
    """
    x = np.moveaxis(np.asarray(signal, dtype=float), axis, 0)
    n = x.shape[0]
    w = pywt.Wavelet(wavelet)
    level = level_for_fps(fps) if level is None else level
    used_level = min(level, pywt.dwt_max_level(n, w.dec_len))
    if used_level < 1:
        return np.moveaxis(x.copy(), 0, axis)

    flat = x.reshape(n, -1)
    coeffs = pywt.wavedec(flat, w, mode="symmetric", level=used_level, axis=0)
    # coeffs = [A_L, D_L, ..., D_2, D_1]
    sigma_d1 = noise_sigma(coeffs[-1], noise_estimator)
    universal = np.sqrt(2.0 * np.log(n))
    coeffs = [coeffs[0]] + [
        threshold(d, universal * (noise_sigma(d, noise_estimator) if per_level else sigma_d1), threshold_mode)
        for d in coeffs[1:]
    ]
    denoised = pywt.waverec(coeffs, w, mode="symmetric", axis=0)[:n]
    return np.moveaxis(denoised.reshape(x.shape), 0, axis)


def apply_wavelet_filter(landmarks, fps=DATASET_FPS, wavelet=DEFAULT_WAVELET, level=None,
                         threshold_mode=DEFAULT_THRESHOLD_MODE):
    """Atajo para (frames, landmarks, 3): denoising de cada coordenada de cada landmark en el tiempo."""
    return wavelet_denoise(landmarks, fps=fps, wavelet=wavelet, level=level,
                           threshold_mode=threshold_mode, axis=0)
