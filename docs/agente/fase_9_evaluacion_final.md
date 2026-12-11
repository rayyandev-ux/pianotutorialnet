# Fase 9: evaluación final

## Objetivo

Evaluar el modelo final **una sola vez** en el conjunto de prueba y medir su eficiencia. Es la única fase que puede abrir prueba.

## Recibe

- El modelo y los umbrales finales de la fase 7, congelados.
- Las tablas de las fases 7 y 8.

## Construir

1. **Congelar:** anotar en `ESTADO.md` el hash del *checkpoint* y los umbrales antes de abrir prueba. Después de esto no se cambia nada.
2. **Evaluar en prueba:** dataset propio (versión degradada y versión limpia) y MAESTRO, con `evaluar_transcripcion.py`, por pieza y promediando.
3. **Grabaciones de celular:** si existen en `celular/`, evaluarlas aparte.
4. **Eficiencia:**
   - Tiempo por minuto de audio en GPU (T4) y en CPU.
   - Tamaño del archivo de pesos en MB y número de parámetros.
   - Tiempo de render por minuto de audio.
5. **Video de muestra:** generar el MP4 completo de 2 o 3 melodías de prueba con el modelo final.

## Metas

| Métrica | Meta | Dónde |
| --- | --- | --- |
| F1 de nota (principal) | ≥ 0,70 | Prueba, propio degradado |
| Recall de nota | ≥ 0,70 | Prueba, propio degradado |
| F1 de nota con final | ≥ 0,50 | Prueba, propio degradado |
| F1 de nota | ≥ 0,50 | Prueba, MAESTRO |
| Precisión, F1 con velocidad, F1 de frame | Se reportan | Prueba, ambas fuentes |
| Tiempo por minuto de audio | ≤ 1 s en GPU y ≤ 10 s en CPU | — |
| Tamaño | ≤ 20 MB | — |

## Reglas de esta fase

- Prueba se evalúa una sola vez. Si aparece un error de código, se corrige y se vuelve a evaluar, pero **nunca** se cambian el modelo ni los umbrales mirando los resultados de prueba.
- Se reportan todas las métricas, también las que no llegan a la meta.

## No hacer

- No reentrenar ni ajustar umbrales después de ver prueba.
- No reportar solo las piezas que salieron bien.

## Revisiones

- [ ] Tabla completa de metas con su valor medido, en `ESTADO.md` y en `runs/final/metricas.csv`.
- [ ] Diagnósticos de prueba: falsos positivos por armónico, brecha entre versión limpia y degradada, F1 por registro y por polifonía.
- [ ] Videos de muestra guardados en `runs/final/`.

## Entregable

`runs/final/` con métricas, diagnósticos y videos, y el resumen en `ESTADO.md` listo para el informe.
