# Fase 2: etiquetas

## Objetivo

Convertir cada MIDI limpio en las 4 matrices de etiquetas, alineadas con los frames de 20 ms de la etapa A.

## Recibe

- MIDI limpios y `datos/particion.csv` de la fase 0 (notas ya alargadas con el pedal).
- La etapa A de la fase 1, para comprobar la alineación.

## Construir

`datos/etiquetas.py`, que para cada pieza produce matrices `[T, 88]` a 50 frames por segundo:

| Matriz | Valor |
| --- | --- |
| Frame | 1 desde el frame del inicio hasta el frame del fin de la nota; 0 en el resto |
| Onset | Etiqueta suave de Kong: g(Δ) = max(0, 1 − \|Δ\| / (J · 0,02 s)), con **J = 3** y Δ = distancia en segundos entre el centro del frame y el inicio de la nota. El frame más cercano al inicio vale cerca de 1 |
| Offset | La misma fórmula, sobre el fin de la nota |
| Velocidad | velocidad MIDI / 127 en el frame más cercano al inicio; 0 en el resto |

Además, una máscara de velocidad (1 en el frame más cercano a cada inicio) para la pérdida.

**Muestreo de fragmentos para entrenar:**
- Fragmentos de 20 s (10 s si la fase 4 decide bajar), con sus etiquetas recortadas igual.
- Cada fragmento debe contener al menos una nota.
- Cada audio se elige con probabilidad proporcional a su duración.

## Reglas de esta fase

- El tiempo de cada frame es el centro de su ventana, igual que en la etapa A. Si A centra las ventanas, las etiquetas también.
- Si dos notas de la misma tecla dejan dos picos de onset a menos de 3 frames, se toma el máximo de las dos etiquetas, no la suma: la etiqueta nunca pasa de 1.
- Si la fase 0 marcó que las velocidades del dataset propio son constantes, la máscara de velocidad de esos datos es toda 0.

## No hacer

- No usar etiquetas binarias para onset y offset; esa es la versión de la ablación 1 (fase 8) y debe quedar como opción de configuración, no por defecto.
- No mirar las etiquetas de prueba.

## Revisiones (`pruebas/test_fase2_etiquetas.py`)

- [ ] Las 4 matrices tienen la misma T que la salida de la etapa A para el mismo audio (diferencia máxima de 1 frame, que se recorta).
- [ ] Todos los valores están en [0, 1].
- [ ] Una nota sintética que empieza justo en el centro de un frame da onset = 1 en ese frame, ≈ 0,67 y ≈ 0,33 en los vecinos, y 0 más lejos.
- [ ] Ningún fragmento muestreado está vacío.
- [ ] Imagen guardada en `runs/fase2/` con el piano-roll encima de la CQT para 3 piezas de cada fuente. La revisa una persona antes de cerrar la fase.

## Entregable

`datos/etiquetas.py`, el *dataset* de PyTorch con el muestreo de fragmentos, pruebas en verde y las imágenes de alineación.
