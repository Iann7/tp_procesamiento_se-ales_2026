"""
Filtro pasabajos de Fourier para trayectorias de landmarks.

Cada coordenada (x, y, z) de cada landmark es una señal 1D en el tiempo,
muestreada a `fps` Hz. El filtrado se hace en el dominio de la frecuencia:

    1. Extensión simétrica (espejo) de la señal: x[0..N-1] + x[N-1..0].
       La FFT asume que la señal es periódica; si el último valor no coincide
       con el primero, esa "costura" es un salto que mete energía en todas las
       frecuencias y, al recortar las altas, produce oscilaciones en los bordes
       (fenómeno de Gibbs). Con la extensión en espejo la señal periódica es
       continua, así que la costura desaparece (es equivalente a filtrar con
       la DCT).
    2. FFT real (rfft) de la señal extendida.
    3. Multiplicación por la respuesta en frecuencia H(f) del pasabajos.
       H(f) es real y no negativa → filtro de fase cero: no retrasa la señal
       (a diferencia del One Euro, que es causal y mete retardo).
    4. IFFT y recorte a los N frames originales.

Respuestas disponibles:
    - "ideal":        H(f) = 1 si f <= fc, 0 si no. Corte abrupto: elimina
                      todo lo que está por encima de fc pero produce
                      oscilaciones (ringing) cerca de cambios bruscos.
    - "butterworth":  |H(f)| = 1 / sqrt(1 + (f/fc)^(2·orden)). Transición
                      suave: -3 dB en fc, casi sin ringing.
"""

import numpy as np

DATASET_FPS = 60.0       # LSA64 está grabado a 60 fps
DEFAULT_CUTOFF_HZ = 6.0
DEFAULT_RESPONSE = "butterworth"
DEFAULT_ORDER = 4


def lowpass_response(freqs, cutoff_hz, response=DEFAULT_RESPONSE, order=DEFAULT_ORDER):
    """Respuesta en frecuencia H(f) (real, fase cero) evaluada en `freqs` (Hz)."""
    freqs = np.asarray(freqs, dtype=float)
    if response == "ideal":
        return (freqs <= cutoff_hz).astype(float)
    if response == "butterworth":
        return 1.0 / np.sqrt(1.0 + (freqs / cutoff_hz) ** (2 * order))
    raise ValueError(f"response desconocida: {response!r} (usar 'ideal' o 'butterworth')")


def fourier_lowpass(signal, fps=DATASET_FPS, cutoff_hz=DEFAULT_CUTOFF_HZ,
                    response=DEFAULT_RESPONSE, order=DEFAULT_ORDER, axis=0):
    """
    Filtra pasabajos `signal` a lo largo de `axis` (el eje temporal).

    signal: array de cualquier forma, p. ej. (frames, landmarks, 3) o (frames, 225).
    fps: frecuencia de muestreo en Hz.
    cutoff_hz: frecuencia de corte en Hz. Debe ser menor que la de Nyquist (fps/2).
    Devuelve un array float64 de la misma forma.
    """
    x = np.moveaxis(np.asarray(signal, dtype=float), axis, 0)
    n = x.shape[0]
    if not 0 < cutoff_hz < fps / 2:
        raise ValueError(f"cutoff_hz debe estar entre 0 y fps/2 = {fps / 2} Hz")
    if n < 3:
        return np.moveaxis(x.copy(), 0, axis)

    extended = np.concatenate([x, x[::-1]], axis=0)            # (2N, ...)
    spectrum = np.fft.rfft(extended, axis=0)                     # (N+1, ...)
    freqs = np.fft.rfftfreq(2 * n, d=1.0 / fps)                  # (N+1,)
    gain = lowpass_response(freqs, cutoff_hz, response, order)
    gain = gain.reshape((-1,) + (1,) * (x.ndim - 1))
    filtered = np.fft.irfft(spectrum * gain, n=2 * n, axis=0)[:n]
    return np.moveaxis(filtered, 0, axis)


def apply_fourier_filter(landmarks, fps=DATASET_FPS, cutoff_hz=DEFAULT_CUTOFF_HZ,
                         response=DEFAULT_RESPONSE, order=DEFAULT_ORDER):
    """Atajo para (frames, landmarks, 3): filtra cada coordenada de cada landmark en el tiempo."""
    return fourier_lowpass(landmarks, fps=fps, cutoff_hz=cutoff_hz,
                           response=response, order=order, axis=0)
