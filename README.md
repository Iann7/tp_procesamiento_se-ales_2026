# LSA64_classifier

## Filtros temporales: Fourier, wavelet, gaussiano y One Euro

Cada coordenada (x, y, z) de cada landmark es una señal en el tiempo muestreada
a **60 fps** (LSA64 está grabado a 60 fps). MediaPipe le mete ruido de alta
frecuencia (temblor de la detección). Comparamos cuatro formas de sacarlo:

| filtro | dónde está | qué hace |
|---|---|---|
| **Fourier (FFT)** | `src/pose_extraction/fourier_filter.py` | extensión en espejo → FFT → pasabajos Butterworth de orden 4 con corte en 6 Hz → IFFT. Fase cero (no atrasa la señal) |
| **Wavelet** | `src/pose_extraction/wavelet_filter.py` | DWT sym4 de 2 niveles (se conserva 0–7,5 Hz) y umbral universal de Donoho (σ por MAD), umbralado hard |
| **Gaussiano σ = 5 frames** | `apply_gaussian_filter` en `shift_landmarks.py` | es el de `data/poses/shifted_and_blurred`, **con el que entrena el modelo** |
| **One Euro** | `apply_one_euro_filter` en `shift_landmarks.py` | causal y adaptativo; es el que usa `src/production/testing.py` |

### Cómo correrlo (desde la raíz del repo)

```bash
pip install -r requirements.txt

# generar las poses con cada filtro (parte de data/poses/real, tarda segundos)
python -m src.pose_extraction.shift_landmarks --filter fourier    # -> data/poses/shifted_fourier
python -m src.pose_extraction.shift_landmarks --filter wavelet    # -> data/poses/shifted_wavelet
python -m src.pose_extraction.shift_landmarks --filter one_euro   # -> data/poses/shifted_one_euro
python -m src.pose_extraction.shift_landmarks --filter none       # -> data/poses/shifted_unfiltered
python -m src.pose_extraction.shift_landmarks --filter gaussian   # -> data/poses/shifted_and_blurred (la reproduce exacta)

# análisis espectral + gráficos en plots/fourier_*.png
python -m src.analysis.fourier_analysis
python -m src.analysis.wavelet_variants

# clasificación
python src/model_training/quick_loso_filters.py        # LOSO completo con un clasificador lineal (~3 min)
python src/model_training/compare_filters.py           # GRU, split 70/15/15 (horas; más rápido con --device mps)
LSA64_POSE_DIR=data/poses/shifted_fourier python src/model_training/train_baseline.py
```

`--filter` es obligatorio para no pisar `shifted_and_blurred` sin querer.

### Hallazgos

1. **`shifted_and_blurred` no es One Euro: es un gaussiano con σ = 5 frames.**
   Regenerándola con `--filter gaussian` la diferencia es de ~1e-15. El
   gaussiano ya es un pasabajos: su transformada de Fourier es otra gaussiana,
   con −3 dB en **1,6 Hz**. A 3 Hz deja solo el 29 % de la amplitud, así que
   achata los picos del movimiento (ver `plots/fourier_ejemplo.png`).
2. **Producción no preprocesa igual que el entrenamiento.** `testing.py` usa
   One Euro y el modelo se entrenó con el gaussiano. Ahora hay un `SMOOTHING`
   configurable en `testing.py`. Además, σ = 5 *frames* a 30 fps de webcam
   suaviza el doble de *tiempo* que a 60 fps. El filtro de Fourier no tiene ese
   problema porque su corte está en Hz (`CAMERA_FPS`).
3. **El One Euro asume 30 fps** (`dt = 1/30`) y los videos son de 60.
4. **Dónde está la señal.** El 95 % de la energía de las trayectorias está por
   debajo de 2,3 Hz. En las manos el espectro llega al piso de ruido cerca de
   11 Hz. El análisis de residuos de Winter da un corte óptimo de **5,8 Hz para
   las manos** (9,5 Hz para brazos y torso): por eso el corte en 6 Hz.
5. **El ruido de MediaPipe es impulsivo, no gaussiano.** La curtosis de los
   detalles finos de la wavelet es 6,4 (sería 3 si fuera gaussiano). El
   denoising por wavelets supone ruido gaussiano: toma esos saltos como
   "señal" y los deja pasar. Ninguna variante del umbral se acerca a la FFT
   sin deformar el movimiento (`results/wavelet_variantes.txt`). Como la seña
   (< ~6 Hz) y el ruido están separados en frecuencia, el pasabajos lineal es
   la herramienta correcta.

### Resultados

Señal (`results/analisis_espectral.txt`, las 3.200 secuencias, trayectorias de las manos):

| filtro | ruido que queda > 10 Hz | energía que saca | retardo |
|---|---|---|---|
| sin filtrar | 0,741 % | — | — |
| gaussiano σ = 5 | 0,000 % | 6,91 % (incluye movimiento real) | 0 ms |
| One Euro | 0,066 % | 15,33 % (por el desfase) | +11 ms |
| **Fourier 6 Hz** | **0,003 %** | **1,04 %** | **0 ms** |
| wavelet | 0,651 % | 0,11 % | 0 ms |

Clasificación, LOSO completo (10 signers) con clasificador lineal
(`results/loso_rapido_filtros.txt`, 32 frames remuestreados + RidgeClassifier):

| filtro | accuracy LOSO | diferencia pareada vs. sin filtrar |
|---|---|---|
| sin filtrar | 97,34 % ± 1,83 | — |
| gaussiano | 97,81 % ± 1,44 | +0,47 ± 0,74 pp (mejora en 7/10 signers) |
| One Euro | 97,34 % ± 2,14 | +0,00 ± 0,56 pp |
| Fourier | 97,28 % ± 2,30 | −0,06 ± 0,70 pp |
| wavelet | 97,22 % ± 2,02 | −0,12 ± 0,38 pp |

Con este dataset el filtro casi no cambia la accuracy: las diferencias quedan
dentro de la variación entre signers. El ruido es chico comparado con lo que
separa una seña de otra. Donde sí importa es en la forma de la señal (picos y
retardo) y en que entrenamiento y producción usen el mismo preprocesamiento.

Ojo: **el clasificador lineal saca 97,3 % en LOSO y la GRU sacaba 87,8 %**
(notebook). Vale la pena revisarlo. Ver el bug del `state_dict` más abajo.

GRU, split 70/15/15, semilla 1 para todos los filtros
(`results/split_*.csv`, 480 señas de test):

| filtro | accuracy | top-3 | F1 | aciertos | épocas (mejor) |
|---|---|---|---|---|---|
| gaussiano | 99,17 % | 100,00 % | 99,17 % | 476/480 | 109 (94) |
| Fourier | 99,58 % | 99,79 % | 99,58 % | 478/480 | 110 (85) |
| wavelet | 99,58 % | 99,79 % | 99,58 % | 478/480 | 111 (96) |

Los tres quedan a 2 señas de distancia (cada error vale 0,21 pp) y es una
sola semilla, así que no sirve para elegir filtro. En este split los mismos
signers están en train y en test, y la accuracy toca el techo. La comparación
que discrimina es la de LOSO de arriba. El gaussiano se entrenó en CPU y los
otros dos en MPS (`--device mps`, `LSA64_NUM_WORKERS=0`).

### Arreglos necesarios para que el entrenamiento corra

- `augmentation_classes.py`: error de sintaxis (`CompletelyOccludeBo"dyParts`).
- `model.py`: `self.classifier` no existía; `fusion` ya devuelve los logits.
- `train_baseline.py`: `best_model_state = model.state_dict().copy()` es una
  copia superficial. Los tensores seguían entrenándose, así que el "mejor
  modelo" era en realidad el de la última época (16 después del mejor). Ahora
  usa `copy.deepcopy`. Además, `train_baseline()` corría al importar el módulo.
- `dataset.py`: `LSA64_POSE_DIR` y `LSA64_NUM_WORKERS` por variable de entorno.

Pendiente, sin tocar: en `split_dataset()` (split 70/15/15) las
aumentaciones nunca se aplican. `train_subset.transform = ...` le pone el
atributo al `Subset`, no al dataset de adentro. En LOSO sí se aplican.
