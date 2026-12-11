# Fase 5: etapa D, inferencia por trozos y métricas

## Objetivo

Convertir las probabilidades en notas dentro de la red, procesar audios de cualquier duración y medir con el protocolo estándar.

## Recibe

- El modelo de la fase 3 y el bucle de la fase 4.
- `evaluacion/evaluar_transcripcion.py` (ya existe como punto de partida; revisarlo y completarlo).

## Construir

### Etapa D (`modelo/etapa_d.py`, sin parámetros, sin gradiente)

1. **D1, picos de onset:** p_on ≥ θ_on y p_on igual a su MaxPool1d(k = 3, stride = 1, padding = 1), por tecla.
2. **D2, tiempo exacto:** fórmula de Kong con los 3 frames del pico (ver `arquitectura.md`). Lo mismo para los picos de offset.
3. **D3, seguimiento:** la nota sigue mientras p_frame ≥ θ_frame; termina con p_frame < θ_frame, un pico de offset ≥ θ_off o un nuevo onset en la misma tecla.
4. **D4, velocidad:** round(127 · σ(z_vel)) en el frame del onset.
5. Salida: tensor `[N, 4]` = (tecla 21–108, inicio s, fin s, velocidad).
6. Opción de configuración `usar_offset: true/false` para la comparación de la fase 8.

### Inferencia por trozos (`modelo/pianotutorialnet.py`)

- A–C en trozos de 20 s con solapamiento; las salidas se unen en orden antes de D.
- El solapamiento y la regla para unir son decisión de diseño. Registrar lo elegido en `ESTADO.md`.

### Métricas (`evaluacion/evaluar_transcripcion.py`)

Con mir_eval, **por pieza y luego promediadas**:

| Métrica | Criterio |
| --- | --- |
| Nota (principal) | Tecla correcta e inicio dentro de ±50 ms |
| Nota con final | Además, final dentro de max(50 ms, 0,2 × duración de la nota de referencia) |
| Nota con final y velocidad | Además, velocidad correcta según mir_eval |
| Frame | Celda tecla–frame a 50 fps |

Para cada una: precisión, recall y F1. Diagnósticos:
- Falsos positivos que son errores de armónico: +12, +19 y +24 semitonos sobre una nota real con el mismo inicio.
- F1 por registro (grave, medio, agudo) y por polifonía.

### Barrido de umbrales (`evaluacion/barrer_umbrales.py`)

Cuadrícula sobre validación: θ_on ∈ {0,2; 0,3; 0,4; 0,5; 0,6}, θ_frame ∈ {0,3; 0,4; 0,5; 0,6; 0,7}, θ_off ∈ {0,3; 0,4; 0,5}. Se elige el trío con mayor F1 de nota y se guarda en `config/`.

## Reglas de esta fase

- Las notas de referencia pasan por la misma regla de pedal que en entrenamiento.
- Los umbrales salen solo de validación.
- D trabaja bajo `torch.no_grad()`.

## No hacer

- No usar accuracy.
- No promediar sobre todas las notas juntas: se promedia por pieza.
- No ajustar umbrales mirando prueba.

## Revisiones (`pruebas/test_fase5_decodificador.py`)

- [ ] Etiquetas reales como entrada: pasar las matrices verdaderas de frame, onset y offset por D y evaluar contra el MIDI. F1 de nota ≥ 0,99 en 5 piezas de validación.
- [ ] Una nota sintética que cruza el borde entre dos trozos sale como una sola nota.
- [ ] Un audio de 3 minutos se procesa sin error de memoria en una T4.
- [ ] `evaluar_transcripcion.py` da, en su ejemplo incluido, F1 de nota ≈ 0,857, F1 con final ≈ 0,571 y 1 falso positivo por armónico.
- [ ] Los umbrales elegidos quedan en `config/` y en `ESTADO.md`.

## Entregable

`modelo/etapa_d.py`, la inferencia por trozos, `evaluar_transcripcion.py` completo, `barrer_umbrales.py` y las pruebas en verde.
