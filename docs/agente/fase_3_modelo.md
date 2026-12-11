# Fase 3: etapas B y C, el modelo

## Objetivo

Implementar las dos ramas CNN y las cuatro cabezas con FG-LSTM, y unir A, B y C en `modelo/pianotutorialnet.py`.

## Recibe

- `modelo/etapa_a.py` de la fase 1.
- Especificación de B1–B5 y C0–C2 en `arquitectura.md`.

## Construir

1. `modelo/etapa_b.py`: una rama con B1 (3 conv 7×7, 16 filtros, InstanceNorm, ReLU), B2 (HD-Conv con dilataciones 48, 76, 96, 111, 124, 135, 144 y 152, sumadas), B3 (MaxPool solo en frecuencia, 352 → 88), B4 (4 conv de kernel (3, 5) con dilatación (12, 1)) y B5 (Dropout 0,2). Se instancia dos veces: rama onset y rama frame.
2. `modelo/etapa_c.py`: FG-LSTM (BiLSTM de 64 unidades por sentido, compartida por las 88 teclas) + Dropout 0,5 + Linear → logits `[B, T, 88]`. Cuatro instancias: onset, frame, offset y velocidad.
3. Conexión de las ramas: frame, offset y velocidad reciben la rama frame concatenada con las features de la rama onset **con `.detach()`**.
4. `modelo/pianotutorialnet.py`: une A → B → C. En modo entrenamiento, `forward` devuelve los 4 logits. En inferencia, se agregan D y E en las fases 5 y 6.

## Reglas de esta fase

- Disposición de tensores en la CNN: `[B, canales, frecuencia, tiempo]`. Ninguna capa reduce el eje del tiempo.
- La salida de C son **logits**, sin sigmoide. La sigmoide va en la pérdida (con `BCEWithLogitsLoss`) o en D.
- Hay dos puntos a confirmar con el paper de HPPNet; registrar en `ESTADO.md` lo que se elija:
  - Si hay activación o normalización después de la suma de la HD-Conv.
  - Si se concatenan las features acústicas de onset (128 canales) o su predicción (1 canal).

## No hacer

- No agregar capas, atención ni Transformers. No hay evidencia de que un modelo más grande ayude con unas 16 h de datos.
- No volver a la capa densa 3648 → 512 de la Unidad I.

## Revisiones (`pruebas/test_fase3_modelo.py`)

- [ ] Con entrada `[2, 1, 320000]` a 16 kHz, cada uno de los 4 logits sale `[2, T, 88]` con T ≈ 1000.
- [ ] Parámetros entrenables impresos y anotados en `ESTADO.md`. Se esperan unos 1,2M; si quedan fuera de 0,8M–1,6M, revisar la implementación antes de seguir.
- [ ] La pérdida de frame, offset y velocidad, por sí sola, deja en cero los gradientes de la rama onset.
- [ ] Sobreajuste de un solo batch: con 300 pasos sobre el mismo batch, la pérdida total baja más de 90 %.
- [ ] El modelo pasa a GPU y a CPU sin errores.

## Entregable

`modelo/etapa_b.py`, `modelo/etapa_c.py`, `modelo/pianotutorialnet.py`, pruebas en verde y el conteo de parámetros en `ESTADO.md`.
