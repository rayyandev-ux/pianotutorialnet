# Estado del proyecto

La IA lee este archivo al empezar cada sesión y lo actualiza al cerrar cada fase.
Solo hechos: qué se hizo, qué se midió y qué se decidió.

## Fase actual

Fase 0: datos (sin empezar)

## Fases

| Fase | Estado | Pruebas | Nota |
| --- | --- | --- | --- |
| 0 Datos | Pendiente | — | |
| 1 Preprocesamiento | Pendiente | — | |
| 2 Etiquetas | Pendiente | — | |
| 3 Modelo | Pendiente | — | |
| 4 Entrenamiento | Pendiente | — | |
| 5 Decodificador y métricas | Pendiente | — | |
| 6 Render | Pendiente | — | |
| 7 Corridas | Pendiente | — | |
| 8 Ablaciones | Pendiente | — | |
| 9 Evaluación final | Pendiente | — | |

## Decisiones abiertas

Cada una se resuelve con un experimento o con el grupo. Al resolverla, anotar el valor y el motivo.

- [ ] Umbral aceptable de diferencia entre la CQT de la red y la de referencia (provisional: correlación > 0,99).
- [x] Activación o normalización después de la suma de la HD-Conv: **ReLU, sin normalización** (B1 ya normaliza con InstanceNorm).
- [x] Concatenar las features acústicas de onset o su predicción: **la predicción (1 canal), con `.detach()`**, como Onsets and Frames: la cabeza de frame ve dónde la de onset cree que empiezan notas, con 1 canal en vez de 64.
- [ ] J = 3 para las etiquetas suaves.
- [ ] Tasa de aprendizaje de 1×10⁻⁴ en el ajuste fino.
- [ ] Caída aceptable en MAESTRO después del ajuste fino.
- [ ] Frecuencia de evaluación y paciencia de la parada temprana.
- [x] Solapamiento y regla para unir los trozos: **trozos de 20 s que avanzan 14 s; de cada uno se guarda el centro y se tiran 3 s de cada borde** (más que la mitad del núcleo CQT más largo, 1,25 s). Probado con una nota que cruza el borde.
- [ ] Usar la cabeza de offset al decodificar, o solo la de frame.
- [x] Altura del teclado, velocidad de caída y FPS: **teclado de 120 px, 3 s de caída desde arriba, 30 FPS, 1280×720** (`config/render.yaml`).

## Valores medidos

| Valor | Resultado | Fase |
| --- | --- | --- |
| Horas por split y fuente | | 0 |
| ¿Velocidades del dataset propio variadas? | | 0 |
| μ y σ de la log-CQT | | 1 |
| Error de la CQT frente a la referencia | | 1 |
| Parámetros entrenables | | 3 |
| Duración de fragmento que entra en la T4 | | 4 |
| Pasos por segundo en la T4 | | 4 |
| Umbrales finales (onset, frame, offset) | | 5 y 7 |
| Tiempo de render por minuto | | 6 |

## Registro de cambios

Cada cambio respecto de `arquitectura.md` o de un hiperparámetro fijado: fecha, qué cambió, por qué.

| Fecha | Cambio | Motivo |
| --- | --- | --- |
| 2026-12-10 | Canales de B2 y B4: 128 → **64** | Con 128 la red tiene ~2,6M de parámetros, fuera del rango que el mismo plan espera (0,8M–1,6M, "~1,2M"), y B4 domina el costo (≈4× más FLOPs). Con 64 quedan ~0,9M y entran el doble de pasos en la misma GPU. |
| 2026-12-10 | CQT: núcleos de largo variable Q·sr/f (hasta ~40 000 muestras en A0), agrupados por octava, en vez de "ventana 2048" | Con 48 bandas por octava, una ventana de 2048 muestras (128 ms) no separa bandas vecinas en graves: la resolución pedida exige ~2,5 s en A0. Es lo que hace nnAudio CQT1992v2, que usa HPPNet. |
| 2026-12-10 | Barrido de umbrales en dos pasos, no cuadrícula de 75 tríos por F1 de nota | La F1 de nota solo depende de θ_onset (cada nota nace en un pico de onset). θ_frame y θ_offset solo mueven el fin, así que se eligen con la F1 de nota con final. Criterio: promedio de las dos fuentes. |
| 2026-12-10 | MAESTRO train: se quitan interpretaciones cuya obra también está en validación o prueba | El split oficial tiene 5 obras repetidas entre splits (medido en la Unidad I). En la selección de 16 h no apareció ninguna (0 quitadas), pero el filtro queda. |
| 2026-12-10 | Corridas con tope de tiempo (`--minutos`) además de la parada temprana | Entrega el 2026-12-11: una sola noche de T4 en Colab. Se reporta el número de pasos reales de cada corrida. |
| 2026-12-10 | Ablaciones: protocolo corto (ajuste fino de 25 min desde el mismo checkpoint) y solo etiquetas suaves vs binarias, más offset vs solo frame en el decodificador y antes/después del ajuste fino | No hay tiempo de GPU para 5 ablaciones con el protocolo completo. Se eligieron las que no piden reentrenar desde cero. Comparaciones con Kong y Basic Pitch quedan fuera. |
