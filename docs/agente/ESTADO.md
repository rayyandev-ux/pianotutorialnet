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
- [ ] Activación o normalización después de la suma de la HD-Conv.
- [ ] Concatenar las features acústicas de onset (128 canales) o su predicción (1 canal).
- [ ] J = 3 para las etiquetas suaves.
- [ ] Tasa de aprendizaje de 1×10⁻⁴ en el ajuste fino.
- [ ] Caída aceptable en MAESTRO después del ajuste fino.
- [ ] Frecuencia de evaluación y paciencia de la parada temprana.
- [ ] Solapamiento y regla para unir los trozos en la inferencia.
- [ ] Usar la cabeza de offset al decodificar, o solo la de frame.
- [ ] Altura del teclado, velocidad de caída de las barras y FPS del video.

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
