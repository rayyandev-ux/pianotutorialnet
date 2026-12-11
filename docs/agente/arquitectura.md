# Arquitectura de PianoTutorialNet (referencia)

Este archivo es la referencia de capas y formas. Las fases dicen **cuándo** construir cada parte;
este archivo dice **qué** es cada parte. Si una fase y este archivo se contradicen, detente y pregunta.

## Resumen

| Campo | Valor |
| --- | --- |
| Tipo | Una sola red: capas fijas de pre y post-procesamiento + CNN armónica + BiLSTM agrupada por tecla |
| Base | HPPNet-sp (Wei et al., 2022) + etiquetas suaves y decodificador de Kong et al. (2021) |
| Entrada | Onda decodificada `[B, C, N]` a cualquier frecuencia de muestreo |
| Salidas | Logits `[B, T, 88]` × 4 (entrenamiento); notas y frames de video (inferencia) |
| Parámetros entrenables | ~1,2M esperados (~4,8 MB en float32). Límite: 20 MB |
| Resolución temporal | 50 frames por segundo (salto de 320 muestras a 16 kHz = 20 ms) |

Las formas de abajo son para un fragmento de entrenamiento de 20 s: N′ = 320 000 muestras, T ≈ 1000 frames.

## Etapa A: preprocesamiento (fija, sin parámetros entrenables)

Todo como `register_buffer`, nunca como `nn.Parameter`. Todo en float32.

| # | Capa | Detalle | Salida |
| --- | --- | --- | --- |
| A1 | Mono | Promedio de los canales | `[B, 1, N]` |
| A2 | Remuestreo | Conv1d con kernel sinc de banda limitada y ventana Kaiser, de la tasa de entrada a 16 kHz. Si la entrada ya está a 16 kHz, es la identidad | `[B, 1, N′]` |
| A3 | Aumentación | Solo con `self.training == True`. Ver la tabla de aumentación | `[B, 1, N′]` |
| A4 | CQT | Conv1d con kernels fijos: salto 320, ventana 2048, 48 bandas por octava, 352 bandas, fmin 27,5 Hz | `[B, 1, 352, T]` |
| A5 | Log | `log(x + 1e-5)` | igual |
| A6 | Estandarización | `(x − μ) / σ`, con μ y σ calculados en la fase 1 solo con entrenamiento | igual |

**Aumentación (A3), solo en entrenamiento, sobre la onda:**

| Transformación | Parámetros | Probabilidad |
| --- | --- | --- |
| Ganancia | Entre −12 y +3 dB | 0,5 |
| Ruido de fondo | Ruido 1/fᵃ con a entre 0 y 1,5; SNR entre 10 y 35 dB | 0,5 |
| Reverberación | Convolución con respuesta al impulso sintética, RT60 entre 0,2 y 0,8 s, mezcla de 10 a 40 % | 0,3 |
| Control de saturación | Si el pico supera 1, dividir la señal entre el pico | Siempre, al final |

La versión degradada del dataset propio usa estas mismas tres transformaciones con probabilidad 1 y semilla fija por audio.

## Etapa B: CNN acústica (entrenable)

Dos ramas con la misma estructura y pesos distintos: **rama onset** y **rama frame** (alimenta frame, offset y velocidad).
Disposición de los tensores: `[B, canales, frecuencia, tiempo]`.

| # | Capa | Detalle | Salida |
| --- | --- | --- | --- |
| B1 | 3 × Conv2d 7×7 | 16 filtros, padding 3, InstanceNorm2d, ReLU | `[B, 16, 352, T]` |
| B2 | HD-Conv | 8 Conv2d en paralelo, kernel (3, 1) sobre (frecuencia, tiempo), 128 filtros, dilatación en frecuencia d_k = round(48 · log₂ k) para k = 2…9 → **48, 76, 96, 111, 124, 135, 144, 152**, padding (d_k, 0). Las 8 salidas se **suman**. Luego ReLU (a confirmar con el paper) | `[B, 128, 352, T]` |
| B3 | MaxPool | Kernel (4, 1): solo frecuencia, 352 → 88 (una banda por tecla) | `[B, 128, 88, T]` |
| B4 | 4 × Conv2d dilatada | Kernel (3, 5) sobre (frecuencia, tiempo), dilatación (12, 1), es decir, una octava en frecuencia; padding (12, 2); 128 filtros; ReLU | `[B, 128, 88, T]` |
| B5 | Dropout | p = 0,2 | igual |

## Etapa C: secuencia y cabezas (entrenable)

| # | Capa | Detalle | Salida |
| --- | --- | --- | --- |
| C0 | Reordenar | `[B, 128, 88, T]` → `[B·88, T, 128]`. Cada tecla es una secuencia independiente | `[B·88, T, 128]` |
| C1 | FG-LSTM | Una BiLSTM, 64 unidades por sentido, **compartida por las 88 teclas**. Cada cabeza tiene la suya | `[B·88, T, 128]` |
| C2 | Cabeza | Dropout 0,5 → Linear(128 → 1) → reordenar a `[B, T, 88]`. Devuelve **logits**; la sigmoide se aplica en la pérdida o en D | `[B, T, 88]` |

- **Cabeza onset:** sobre la rama onset.
- **Cabezas frame, offset y velocidad:** sobre la rama frame, con las features de la rama onset concatenadas en el eje de canales y **con `.detach()`**, para que sus pérdidas no modifiquen la rama onset. A confirmar con el paper: si se concatenan las features acústicas de onset (128 canales) o su predicción (1 canal). Registrar la elección en `ESTADO.md`.

## Etapa D: decodificador (fija, solo en inferencia)

1. **D1, picos de onset:** p_on ≥ θ_on **y** p_on == MaxPool1d(k = 3, stride = 1, padding = 1)(p_on), por tecla.
2. **D2, tiempo exacto (Kong):** con A, B, C = frames vecinos del pico B. Si y_C > y_A: desplazamiento = ((x_B − x_A)/2) · ((y_C − y_A)/(y_B − y_A)), hacia C. Si y_A > y_C, la forma espejo hacia A. Lo mismo para los offsets.
3. **D3, seguimiento:** la nota sigue mientras p_frame ≥ θ_frame. Termina con lo primero que pase: p_frame < θ_frame, un pico de offset, o un nuevo onset en la misma tecla.
4. **D4, velocidad:** round(127 · v) en el frame del onset.
5. **D5, umbrales:** iniciales θ_on = θ_frame = θ_off = 0,4. Se ajustan con validación.

Salida: notas `[N, 4]` = (tecla MIDI 21–108, inicio en s, fin en s, velocidad 0–127).

## Etapa E: render (fija)

- Teclado de 88 teclas (52 blancas y 36 negras) como imagen base fija.
- Barra por nota: x según la tecla, y según el tiempo, alto = duración × velocidad de caída. La barra toca el teclado en el instante del inicio.
- Opacidad de la barra según la velocidad de la nota.
- Teclas que suenan, iluminadas.
- 30 FPS, 1280×720. Los frames salen en bloques de 1 s (30 frames, uint8 `[30, 720, 1280, 3]`) hacia el codificador, junto con el audio original.

## Inferencia de audios largos

Las etapas A–C se aplican en trozos de 20 s con solapamiento y las salidas se unen en orden antes de D.
El solapamiento y la forma de unir son decisión de diseño: deben validarse comprobando que no se cortan
notas en los bordes (prueba en la fase 5).

## Entrenamiento (resumen)

- **Pérdida:** BCE de onset con peso de positivos w = 2 + BCE de frame + BCE de offset + MSE de velocidad solo en los frames con onset. Suma sin pesos.
- **Transfer learning por ajuste fino:** primero solo MAESTRO; después 75 % dataset propio y 25 % MAESTRO.
- No se usan pesos preentrenados externos: no hay un checkpoint verificado de HPPNet, y el de Kong es otra arquitectura (~20M de parámetros).
- Hiperparámetros completos en `fase_4_entrenamiento.md`.

## Flujo

- **Entrenamiento:** audio → A (con aumentación) → B → C → logits → pérdida → backward solo en B y C → AdamW.
- **Inferencia:** archivo → onda → A → B → C → sigmoide → D → notas → E → frames → MP4 con el audio original.

## Fuentes

- HPPNet: https://arxiv.org/abs/2208.14339
- Kong et al.: https://arxiv.org/abs/2010.01815 (código y checkpoints: https://github.com/bytedance/piano_transcription)
- Onsets and Frames: https://arxiv.org/abs/1710.11153
- nnAudio (espectrogramas como convoluciones): https://arxiv.org/abs/1912.12055
- CenterNet (picos con MaxPool): https://arxiv.org/abs/1904.07850
- AdamW: https://arxiv.org/abs/1711.05101
- mir_eval: https://mir-eval.readthedocs.io/latest/api/transcription.html
- MAESTRO: https://magenta.tensorflow.org/datasets/maestro
- Notebook de la Unidad I: https://colab.research.google.com/drive/1-0_u8j_XZcmFianm-up41Hu6pxNCfAM_?usp=sharing
