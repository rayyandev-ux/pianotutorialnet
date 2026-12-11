# Fase 6: etapa E, render del video

## Objetivo

Convertir la lista de notas en frames de video dentro de la red y exportar un MP4 sincronizado con el audio original, sin quedarse sin memoria.

## Recibe

- La salida de D: notas `[N, 4]`. Para empezar, usar notas leídas del **MIDI verdadero**: así esta fase no depende de tener el modelo entrenado.

## Construir

### Etapa E (`modelo/etapa_e.py`, sin parámetros)

1. **Teclado:** imagen base fija de 88 teclas (52 blancas, 36 negras encima), en la franja inferior del frame.
2. **Geometría:** la posición x y el ancho de cada barra salen de la tecla, igual que en el teclado dibujado.
3. **Tiempo:** para el frame en el instante t, una nota con inicio t₀ y fin t₁ ocupa en vertical desde y(t₀) hasta y(t₁), con y(τ) = y_teclado − (τ − t) · v_caída. La barra toca el teclado justo en t₀.
4. **Opacidad:** proporcional a la velocidad de la nota.
5. **Teclas iluminadas:** las que suenan en el instante t.
6. **Salida:** 1280×720, 30 FPS. Un generador que entrega bloques de 1 s (30 frames, uint8 `[30, 720, 1280, 3]`).

### Exportación (`render/exportar.py`, fuera de la red)

- Recibe los bloques y los escribe al codificador de video, uno a la vez, añadiendo la pista del **audio original**.
- Este es el único paso de salida que queda fuera de la red, porque es un códec.

## Reglas de esta fase

- Nunca acumular todos los frames: 3 minutos a 720p y 30 FPS son unos 15 GB.
- La duración del video es igual a la del audio, con una diferencia máxima de 1 frame.
- La altura del teclado y la velocidad de caída son decisiones de diseño. Ponerlas en `config/render.yaml` y anotarlas en `ESTADO.md`.

## No hacer

- No colorear por mano izquierda y derecha: la red no predice la mano, y cualquier regla sería inventada.
- No resintetizar el audio desde el MIDI: se usa el audio que subió el usuario.

## Revisiones (`pruebas/test_fase6_render.py`)

- [ ] Una sola nota de Do4 de 1 s produce una barra cuya base toca el teclado en el frame de su inicio y desaparece en el frame de su fin.
- [ ] La memoria máxima al renderizar una canción de 3 minutos queda por debajo de 2 GB (límite provisional; anotar el valor medido).
- [ ] El MP4 resultante tiene la misma duración que el audio (±1 frame) y conserva su sonido.
- [ ] El tiempo de render por minuto de audio está medido y anotado en `ESTADO.md`.

## Entregable

`modelo/etapa_e.py`, `render/exportar.py`, `config/render.yaml`, las pruebas en verde y un MP4 de ejemplo hecho con el MIDI verdadero.
