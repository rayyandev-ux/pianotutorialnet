# PianoTutorialNet

Proyecto final de Deep Learning (UPAO, 2026-20), Grupo 4. Una sola red en PyTorch recibe la grabación de una melodía
de piano y entrega las notas (tecla, inicio, fin y velocidad) y los cuadros de un video tutorial de barras que caen
sobre las teclas.

```
onda [B, C, N] ─ A (fija) ─> log-CQT [B, 1, 352, T] ─ B (2 ramas CNN armónicas) ─> [B, 64, 88, T]
               ─ C (FG-LSTM, 4 cabezas) ─> logits [B, T, 88] × 4 ─ D (fija) ─> notas [N, 4] ─ E (fija) ─> video
```

- **A** mono → 16 kHz (sinc + Kaiser) → aumentación (solo entrenamiento) → CQT por convolución (352 bandas, 48 por octava, salto de 20 ms) → log → estandarización.
- **B** 3 × Conv 7×7 → convolución armónica dilatada (HD-Conv, dilataciones 48…152) → MaxPool a 88 teclas → 4 × Conv dilatada una octava.
- **C** BiLSTM compartida por las 88 teclas y cabezas de onset, frame, offset y velocidad.
- **D** picos de onset con MaxPool y tiempo fino de Kong et al.; la nota sigue mientras el frame supera el umbral.
- **E** render por bloques de 1 s; el MP4 se escribe fuera de la red (`render/exportar.py`).

Solo B y C tienen pesos entrenables (862 532 parámetros).

## Cómo correrlo

Pensado para Colab con una GPU T4. `PianoTutorialNet_Colab.ipynb` escribe este repositorio y corre cada fase.

```bash
pip install -r requirements.txt          # + apt: fluidsynth fluid-soundfont-gm timgm6mb-soundfont
python -m datos.preparar                 # fase 0: MAESTRO por rangos de bytes + dataset propio
python -m datos.normalizacion            # fase 1: μ y σ de la log-CQT con train
python -m pytest pruebas/ -q             # fases 0 a 6
python -m entrenamiento.entrenar --nombre fase1_maestro --fuentes maestro --minutos 140
bash herramientas/cadena.sh              # corrida 2, umbrales, prueba (una vez) y ablaciones
python -m evaluacion.externo_kong        # comparación con Kong et al. en validación
```

Todo valor está en `config/*.yaml`; cada corrida guarda configuración, métricas y checkpoints en `runs/<nombre>/`.
Una corrida cortada se reanuda con la misma línea y da los mismos pesos (lo comprueba `pruebas/test_fase4`).

## Estructura

| Carpeta | Qué hay |
| --- | --- |
| `config/` | datos, modelo, entrenamiento, render y umbrales |
| `datos/` | selección y descarga, regla de pedal y limpieza, etiquetas suaves, normalización |
| `modelo/` | `etapa_a.py` … `etapa_e.py` y `pianotutorialnet.py` |
| `entrenamiento/` | pérdidas y bucle reanudable |
| `evaluacion/` | métricas mir_eval, barrido de umbrales, evaluación final, comparación con Kong |
| `render/` | exportación del MP4 |
| `pruebas/` | una prueba pytest por cada revisión de las fases |
| `herramientas/` | armado del notebook, cadena de corridas |
| `docs/agente/` | plan por fases del grupo, arquitectura y `ESTADO.md` con cada decisión y su motivo |

## Reglas que se respetan

- Partición por obra (MAESTRO) y por melodía completa (dataset propio).
- Umbrales e hiperparámetros solo con validación; prueba se abre una vez, con el hash de los pesos guardado antes.
- Nunca accuracy: más del 94 % de las celdas tecla–frame son silencio.

## Datos y licencias

MAESTRO v3.0.0 (Hawthorne et al., 2019) se distribuye con licencia CC BY-NC-SA 4.0: este modelo no debe usarse con
fines comerciales. Los pianos virtuales usan FluidR3_GM (MIT) y TimGM6mb (GPL-2). Las melodías propias son de dominio
público o composiciones del grupo.
