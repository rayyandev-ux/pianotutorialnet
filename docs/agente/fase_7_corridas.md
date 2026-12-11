# Fase 7: corridas de entrenamiento

## Objetivo

Entrenar el modelo en dos fases: primero con MAESTRO (piano real) y después con ajuste fino en la mezcla de las dos fuentes. Es el transfer learning del proyecto.

## Recibe

- Las fases 0 a 6 cerradas y con todas sus pruebas en verde.
- `config/entrenamiento.yaml` y los umbrales iniciales.

## Construir

### Corrida 1: solo MAESTRO (`runs/fase1_maestro/`)

1. Kaggle, GPU T4 × 2. Lanzar como ejecución en lote (*version*) para que no le afecte el límite de inactividad.
2. Tasa de aprendizaje 6×10⁻⁴ con decaimiento 0,9 cada 10 000 pasos.
3. En la primera hora, medir los pasos por segundo y estimar las horas totales. Anotarlo en `ESTADO.md`.
4. Si la sesión se corta, reanudar desde el último *checkpoint*.
5. Termina con la parada temprana. Se queda el mejor *checkpoint* según el F1 de nota en validación de MAESTRO.

### Corrida 2: ajuste fino (`runs/fase2_ajuste/`)

1. Parte del mejor *checkpoint* de la corrida 1.
2. Mezcla: 75 % dataset propio (limpio y degradado) y 25 % MAESTRO.
3. Tasa de aprendizaje 1×10⁻⁴ y la misma parada temprana, ahora según el F1 de nota en validación del dataset propio.
4. Al terminar, repetir el barrido de umbrales de la fase 5 sobre validación.

### Comparación antes y después (solo validación)

| Modelo | F1 nota, propio degradado | F1 nota, propio limpio | F1 nota, MAESTRO |
| --- | --- | --- | --- |
| Corrida 1 | | | |
| Corrida 2 | | | |

## Reglas de esta fase

- El ajuste fino debe subir el F1 del dataset propio **sin olvidar el piano real**. La caída aceptable en MAESTRO es una decisión abierta: anotar la caída medida y consultar antes de aceptarla.
- Cada corrida guarda su configuración, sus métricas y sus *checkpoints* en su carpeta de `runs/`.
- Si la cuota semanal de Kaggle no alcanza, continuar en otra cuenta del grupo desde el *checkpoint*, sin cambiar la configuración.

## No hacer

- No evaluar en prueba.
- No cambiar la arquitectura ni los hiperparámetros entre la corrida 1 y la 2, salvo la tasa de aprendizaje y la mezcla de datos.
- No reiniciar desde cero una corrida cortada.

## Revisiones (`pruebas/test_fase7_corridas.py` y revisión manual)

- [ ] Las curvas de pérdida de entrenamiento bajan y el F1 de validación sube hasta estabilizarse (gráficas en `runs/`).
- [ ] La diferencia entre el F1 de entrenamiento y el de validación está anotada; si es grande, hay sobreajuste y hay que reportarlo.
- [ ] La tabla de comparación antes y después está completa en `ESTADO.md`.
- [ ] Los umbrales finales están en `config/` y en `ESTADO.md`.

## Entregable

Dos *checkpoints* (corrida 1 y corrida 2), sus métricas de validación, los umbrales finales y la tabla de comparación.
