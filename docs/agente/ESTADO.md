# Estado del proyecto

La IA lee este archivo al empezar cada sesión y lo actualiza al cerrar cada fase.
Solo hechos: qué se hizo, qué se midió y qué se decidió.

## Fase actual

Fases 0 a 7 y 9 cerradas (2026-12-11). Fase 8 parcial: Colab cortó la GPU por límite de uso a la 01:24, a mitad de las ablaciones.
Los resultados están en `resultados/resumen_informe.json` (resumen compacto de runs/ copiado antes del corte) y `resultados/demo.json`.

## Fases

| Fase | Estado | Pruebas | Nota |
| --- | --- | --- | --- |
| 0 Datos | Cerrada | 5/5 | 16,13 h MAESTRO train; 384 audios propios; 0 obras en dos splits |
| 1 Preprocesamiento | Cerrada | 7/7 | CQT = librosa / largo del filtro (razón ≈ 1,00 por octava) |
| 2 Etiquetas | Cerrada | 4/4 | imágenes de alineación en runs/fase2 |
| 3 Modelo | Cerrada | 5/5 | 862 532 parámetros; sobreajuste 2,033 → 0,038 |
| 4 Entrenamiento | Cerrada | 4/4 | reanudar exacto tras corregir el generador del DataLoader |
| 5 Decodificador y métricas | Cerrada | 7/7 | F1 = 1,0 con etiquetas reales |
| 6 Render | Cerrada | 3/3 | 35,6 s por minuto sin codificar |
| 7 Corridas | Cerrada | — | corrida 1: 8410 pasos, 140 min, F1 val MAESTRO 0,954 · corrida 2: 2862 pasos, 45 min, F1 val propio 0,999 |
| 8 Ablaciones | Parcial | — | con datos: decodificador con/sin offset, antes/después del ajuste fino, Kong. Etiquetas binarias y sin HD-Conv: perdidas por el corte de GPU |
| 9 Evaluación final | Cerrada | — | prueba una vez: F1 nota MAESTRO 0,967, propio 1,000; 0,41 s/min GPU, 27,3 s/min CPU, 3,49 MB |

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
| Horas por split y fuente | MAESTRO 16,13 / 0,36 / 0,39 h · propio 272 / 56 / 56 audios | 0 |
| ¿Velocidades del dataset propio variadas? | Sí: 52 a 95, 42 valores distintos | 0 |
| μ y σ de la log-CQT | −8,658 y 1,682 (506 audios, 18,32 h) | 1 |
| Error de la CQT frente a la referencia | razón frente a librosa/largo: 1,00 a 1,01 por octava | 1 |
| Parámetros entrenables | 862 532 | 3 |
| Duración de fragmento que entra en la T4 | 4 × 20 s, 5,63 GB | 4 |
| Pasos por segundo en la T4 | 1,04 | 4 |
| Umbrales finales (onset, frame, offset) | 0,6 · 0,3 · sin cabeza de offset | 5 y 7 |
| Tiempo de render por minuto | 35,6 s sin codificar | 6 |

## Registro de cambios

Cada cambio respecto de `arquitectura.md` o de un hiperparámetro fijado: fecha, qué cambió, por qué.

| Fecha | Cambio | Motivo |
| --- | --- | --- |
| 2026-12-10 | Canales de B2 y B4: 128 → **64** | Con 128 la red tiene ~2,6M de parámetros, fuera del rango que el mismo plan espera (0,8M–1,6M, "~1,2M"), y B4 domina el costo (≈4× más FLOPs). Con 64 quedan ~0,9M y entran el doble de pasos en la misma GPU. |
| 2026-12-10 | CQT: núcleos de largo variable Q·sr/f (hasta ~40 000 muestras en A0), agrupados por octava, en vez de "ventana 2048" | Con 48 bandas por octava, una ventana de 2048 muestras (128 ms) no separa bandas vecinas en graves: la resolución pedida exige ~2,5 s en A0. Es lo que hace nnAudio CQT1992v2, que usa HPPNet. |
| 2026-12-10 | Barrido de umbrales en dos pasos, no cuadrícula de 75 tríos por F1 de nota | La F1 de nota solo depende de θ_onset (cada nota nace en un pico de onset). θ_frame y θ_offset solo mueven el fin, así que se eligen con la F1 de nota con final. Criterio: promedio de las dos fuentes. |
| 2026-12-10 | MAESTRO train: se quitan interpretaciones cuya obra también está en validación o prueba | El split oficial tiene 5 obras repetidas entre splits (medido en la Unidad I). En la selección de 16 h no apareció ninguna (0 quitadas), pero el filtro queda. |
| 2026-12-10 | Corridas con tope de tiempo (`--minutos`) además de la parada temprana | Entrega el 2026-12-11: una sola noche de T4 en Colab. Se reporta el número de pasos reales de cada corrida. |
| 2026-12-10 | Pruebas corregidas: CQT contra librosa / largo del filtro; sobreajuste con un lote real; estandarización con fragmentos ponderados por duración | Las versiones del plan medían otra cosa (librosa no normaliza por el largo; con etiquetas aleatorias la red solo aprende la proporción; los audios al azar sobrerrepresentan los propios cortos). |
| 2026-12-10 | DataLoader con generador propio | La prueba de reanudación falló: crear el iterador consumía el generador global y desfasaba el dropout. Con el generador propio la reanudación da los mismos pesos. |
| 2026-12-10 | Comparación externa: checkpoint público de Kong et al. en validación (evaluacion/externo_kong.py) | Medido: 42 946 305 parámetros (no ~20M como decía arquitectura.md). Mismo script y misma regla de pedal (se lee su MIDI con pedal). Basic Pitch queda fuera. |
| 2026-12-10 | Prueba en seco de validacion.py y evaluacion_final.py con un checkpoint intermedio, solo en validación (--split validation) | Para no descubrir un error recién al abrir prueba. Carpetas borradas después. CPU medido: ~46 s por minuto de audio con 1 hilo (meta 10 s, no se cumple: la CQT con núcleos largos es cara en CPU). |
| 2026-12-11 | Ablaciones de etiquetas suaves y HD-Conv sin resultados | Colab terminó el entorno por límite de uso de GPU a la 01:24 (abl_base terminada, abl_binarias en curso); se perdieron con la máquina. Quedan como primera tarea pendiente. |
| 2026-12-10 | Ablaciones: protocolo corto (ajuste fino de 25 min desde el mismo checkpoint) y solo etiquetas suaves vs binarias, más offset vs solo frame en el decodificador y antes/después del ajuste fino | No hay tiempo de GPU para 5 ablaciones con el protocolo completo. Se eligieron las que no piden reentrenar desde cero. Comparaciones con Kong y Basic Pitch quedan fuera. |
