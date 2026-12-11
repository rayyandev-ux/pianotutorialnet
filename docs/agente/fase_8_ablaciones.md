# Fase 8: ablaciones y comparaciones externas

## Objetivo

Demostrar con datos que cada pieza de la arquitectura aporta, y situar el modelo frente a sistemas conocidos.

## Recibe

- El modelo final de la fase 7 y su configuración.

## Construir

### Ablaciones

Cada ablación cambia **una sola cosa** respecto del modelo final y repite el mismo protocolo de la fase 7 (corrida 1 + ajuste fino, o solo ajuste fino si el tiempo no alcanza; anotar cuál se usó). Todas con la misma semilla.

| # | Se compara | Pregunta |
| --- | --- | --- |
| 1 | Etiquetas suaves de Kong vs etiquetas binarias | ¿Las etiquetas suaves mejoran el inicio de las notas? |
| 2 | HD-Conv vs una convolución normal con el mismo número de filtros | ¿La convolución armónica reduce los errores de octava? |
| 3 | Peso w = 2 vs *focal loss* | ¿Qué maneja mejor el desbalance de los inicios? |
| 4 | Con Dropout vs sin Dropout | ¿El Dropout ayuda con pocos datos? |
| 5 | Solo MAESTRO vs MAESTRO + ajuste fino | ¿Cuánto aporta el transfer learning? (sale de la fase 7) |

Además, en el decodificador: **con offset vs solo frame** (`usar_offset`), sin reentrenar.

### Comparaciones externas

| Sistema | Cómo se usa |
| --- | --- |
| Kong et al. | Checkpoint público (repositorio `bytedance/piano_transcription`, paquete de inferencia) sin reentrenar |
| Basic Pitch (Spotify) | Modelo público sin reentrenar |
| CNN + GRU de la Unidad I | Reimplementar: mel de 229 bandas; 2 conv 3×3 de 32 filtros; MaxPool 2×1; conv 3×3 de 64; MaxPool 2×1; Linear 3648 → 512; BiGRU de 192 por sentido; 3 cabezas. Entrenar con el mismo protocolo de la fase 7 |

## Reglas de esta fase

- Todas las ablaciones y comparaciones se evalúan **en validación**, nunca en prueba.
- Las cinco ablaciones se pueden repartir en cuentas distintas de Kaggle, cada una con su carpeta en `runs/ablacion_<n>/`.
- Los sistemas externos se evalúan con el mismo script y la misma regla de pedal.

## No hacer

- No cambiar dos cosas a la vez en una ablación.
- No elegir el modelo final según qué ablación salió mejor en prueba.

## Revisiones

- [ ] Tabla en `ESTADO.md` con, para cada variante y sistema: F1 de nota, F1 con final, F1 de frame y falsos positivos por armónico, en validación del dataset propio degradado y de MAESTRO.
- [ ] Si una ablación supera al modelo final, se anota y se consulta antes de cambiar la arquitectura.

## Entregable

La tabla de ablaciones y comparaciones, con las configuraciones y métricas de cada corrida en `runs/`.
