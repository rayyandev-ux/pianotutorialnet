# Fase 1: etapa A, preprocesamiento dentro de la red

## Objetivo

Implementar `modelo/etapa_a.py`: un módulo sin parámetros entrenables que convierte la onda en una log-CQT estandarizada, con aumentación solo en entrenamiento.

## Recibe

- Audios de la fase 0, en mono a su tasa original.
- Especificación de A1–A6 y de la aumentación en `arquitectura.md`.

## Construir

1. **A1, mono:** promedio de canales. Acepta `[B, C, N]` y devuelve `[B, 1, N]`.
2. **A2, remuestreo a 16 kHz:** convolución con kernel sinc de banda limitada y ventana Kaiser, con el kernel como *buffer*. Debe aceptar al menos 16, 22,05, 44,1 y 48 kHz.
3. **A3, aumentación:** ganancia, ruido 1/fᵃ, reverberación y control de saturación, con los parámetros y probabilidades de `arquitectura.md`. Activa solo si `self.training`. Debe aceptar una semilla para generar la versión degradada reproducible del dataset propio.
4. **A4, CQT:** convolución 1D con kernels fijos al estilo nnAudio: salto 320, ventana 2048, 48 bandas por octava, 352 bandas, fmin 27,5 Hz. Salida `[B, 1, 352, T]`.
5. **A5, log:** `log(x + 1e-5)`.
6. **A6, estandarización:** calcular μ y σ de la log-CQT **solo con los audios de entrenamiento** de las dos fuentes, sin aumentación. Guardarlos como *buffers* del módulo y en `ESTADO.md`.

## Reglas de esta fase

- Todo en float32, también cuando el resto del modelo use precisión mixta: envolver la etapa en `torch.autocast(enabled=False)`.
- Cero `nn.Parameter` en esta etapa.
- El módulo debe funcionar en GPU y en CPU.

## No hacer

- No usar espectrograma mel: la convolución armónica necesita un eje de frecuencia logarítmico.
- No calcular μ y σ con validación ni con prueba.
- No aplicar aumentaciones que muevan notas en el tiempo o en la altura.

## Revisiones (`pruebas/test_fase1_preprocesamiento.py`)

- [ ] `sum(p.numel() for p in etapa_a.parameters() if p.requires_grad) == 0`.
- [ ] Un audio de 20 s a 44,1 kHz produce `[1, 1, 352, T]` con T ≈ 1000.
- [ ] La CQT de A4 coincide con una CQT de referencia calculada aparte con los mismos parámetros. Provisional: correlación > 0,99 entre las dos log-CQT. Registrar el error obtenido en `ESTADO.md`; el umbral definitivo es una decisión abierta.
- [ ] Un tono puro de 440 Hz tiene su máximo en la banda de La4.
- [ ] En modo `eval()` dos pasadas del mismo audio dan exactamente el mismo resultado; en modo `train()` difieren.
- [ ] Después de A6, la log-CQT de entrenamiento tiene media ≈ 0 y desviación ≈ 1.

## Entregable

`modelo/etapa_a.py`, sus pruebas en verde, y μ, σ y el error frente a la CQT de referencia anotados en `ESTADO.md`.
