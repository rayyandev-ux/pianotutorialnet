# PianoTutorialNet

Proyecto del curso Deep Learning. Una sola red recibe el audio de una melodía de piano
(WAV o MP3) y entrega las notas (tecla, inicio, fin, velocidad) y los frames de un video
tutorial de barras que caen sobre las teclas. Framework: PyTorch. Métricas: mir_eval.

## La red en 10 líneas

Todo es un único `nn.Module`. Solo leer el archivo de audio y escribir el MP4 quedan fuera,
porque son códecs, no operaciones de tensores.

- **A. Preprocesamiento (fijo, sin pesos entrenables):** mono → remuestreo a 16 kHz → aumentación (solo en entrenamiento) → CQT de 352 bandas, un frame cada 20 ms → log → estandarización.
- **B. CNN acústica (entrenable, 2 ramas):** convoluciones 7×7 → convolución armónica dilatada → MaxPool a 88 teclas → convoluciones dilatadas por octava.
- **C. Secuencia y cabezas (entrenable):** BiLSTM compartida por tecla (FG-LSTM) → 4 cabezas: onset, frame, offset y velocidad.
- **D. Decodificador (fijo, solo inferencia):** de probabilidades a notas.
- **E. Render (fijo):** de notas a frames de video, entregados por bloques.

Base: HPPNet-sp, más las etiquetas suaves y el decodificador de Kong et al. Detalle completo, con formas
de tensores, en `docs/agente/arquitectura.md`.

## Cómo trabajar

1. Lee `docs/agente/ESTADO.md` al empezar cada sesión: dice en qué fase estamos y qué ya se decidió.
2. Lee **solo** el archivo de la fase actual antes de escribir código.
3. Trabaja una fase a la vez. No empieces la siguiente hasta que todas las revisiones de la actual pasen.
   Un error en los datos o en las etiquetas se arrastra a todo lo que viene después.
4. Al cerrar una fase, actualiza `ESTADO.md`: fase cerrada, pruebas que pasaron y decisiones tomadas.
5. Si una instrucción no se puede cumplir o parece equivocada, detente y pregunta. No improvises otra arquitectura.

## Mapa de fases

| Fase | Leer | Cuándo |
| --- | --- | --- |
| 0 | `docs/agente/fase_0_datos.md` | Selección, descarga, limpieza y partición de datos |
| 1 | `docs/agente/fase_1_preprocesamiento.md` | Etapa A dentro de la red |
| 2 | `docs/agente/fase_2_etiquetas.md` | Etiquetas por frame: frame, onset, offset y velocidad |
| 3 | `docs/agente/fase_3_modelo.md` | Etapas B y C |
| 4 | `docs/agente/fase_4_entrenamiento.md` | Pérdidas, bucle, *checkpoints* y parada temprana |
| 5 | `docs/agente/fase_5_decodificador_metricas.md` | Etapa D, inferencia por trozos y métricas |
| 6 | `docs/agente/fase_6_render.md` | Etapa E y exportación del MP4 |
| 7 | `docs/agente/fase_7_corridas.md` | Entrenamiento con MAESTRO y ajuste fino |
| 8 | `docs/agente/fase_8_ablaciones.md` | Ablaciones y comparaciones externas |
| 9 | `docs/agente/fase_9_evaluacion_final.md` | Evaluación única del conjunto de prueba |

Consulta `docs/agente/arquitectura.md` siempre que una fase toque capas o formas de tensores.

## Reglas SIEMPRE

- Splits por obra (MAESTRO) y por melodía completa (dataset propio). Las 8 versiones de una melodía van al mismo split; si no, el modelo se evalúa con canciones que ya vio.
- Umbrales e hiperparámetros se eligen **solo con validación**.
- La etapa A trabaja en float32 aunque el resto use precisión mixta. La CQT pierde precisión en float16.
- La pérdida se calcula sobre la salida de C (logits). D y E no son derivables y no participan en el entrenamiento.
- Las notas de referencia se alargan mientras el pedal de sustain esté abajo, igual en entrenamiento y en evaluación.
- *Checkpoint* cada 1000 pasos con modelo, optimizador, *scheduler*, *scaler*, paso y estado aleatorio. Las sesiones de Kaggle y Colab se cortan a las 12 h o antes.
- Semilla 42. Cada corrida guarda su configuración y sus métricas en `runs/<nombre>/`.
- Rutas y parámetros en `config/*.yaml`, nunca escritos en el código. El mismo código debe correr en Colab y en Kaggle.
- Toda cifra que se reporte sale de un script ejecutado y queda guardada en `runs/`.

## Reglas NUNCA

- Nunca cargar el conjunto de prueba antes de la fase 9. Se evalúa una sola vez; usarlo antes infla el resultado.
- Nunca cambiar una capa, un hiperparámetro fijado o una métrica sin registrarlo en `ESTADO.md` y avisar. Cada valor viene de un paper o de una decisión del grupo.
- Nunca usar cambio de tono, estiramiento de tiempo, SpecAugment, Cutout ni MixUp: obligan a cambiar las etiquetas o borran teclas completas.
- Nunca descargar el zip completo de MAESTRO (101 GB). Se lee por rangos de bytes.
- Nunca armar el video completo en memoria: 3 minutos a 720p y 30 FPS son unos 15 GB.
- Nunca poner pesos entrenables en las etapas A, D ni E.
- Nunca reportar accuracy como métrica: casi todas las celdas son silencio y la accuracy sale alta sin acertar notas.

## Estructura

```
config/        parámetros y rutas (yaml)
datos/         selección, descarga, limpieza, partición, etiquetas
modelo/        etapa_a.py ... etapa_e.py y pianotutorialnet.py, que las une
entrenamiento/ pérdidas, bucle, checkpoints
evaluacion/    evaluar_transcripcion.py y barrido de umbrales
render/        utilidades del video
pruebas/       una prueba por cada revisión de las fases (pytest)
runs/          configuración y métricas de cada corrida
docs/agente/   arquitectura, fases y ESTADO.md
```

## Verificación

- `python -m pytest pruebas/ -q` antes de cerrar cualquier fase. Todo debe pasar.
- `python -m pytest pruebas/test_fase<N>_*.py -q` para la fase actual.
