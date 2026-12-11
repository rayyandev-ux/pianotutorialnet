# Fase 0: datos

## Objetivo

Dejar listos, limpios y particionados los audios y MIDI de las dos fuentes, sin fugas entre splits.

## Recibe

- El notebook de la Unidad I (enlace en `arquitectura.md`), que ya lee MAESTRO por rangos de bytes y genera el dataset propio.
- MAESTRO v3.0.0: metadatos en `maestro-v3.0.0.csv`, que viene en el zip de solo MIDI (56 MB). El zip completo con audio pesa 101 GB.

## Construir

1. **MAESTRO, entrenamiento:** del split oficial `train`, interpretaciones de 420 s o menos, elegidas al azar con semilla 42 hasta sumar unas **16 h** (57 600 s). Es el 10 % del split, el punto donde HPPNet-sp todavía rinde bien con pocos datos.
2. **MAESTRO, validación y prueba:** las mismas interpretaciones que eligió la Unidad I (5 obras en validación y 6 en prueba). Sacar la lista del notebook.
3. **Descarga:** solo los WAV elegidos, leyendo por rangos de bytes dentro del zip. Guardarlos en **mono, a su tasa original, en 16 bits** (unos 5 GB para 16 h). No remuestrear aquí: eso lo hace la etapa A dentro de la red.
4. **Dataset propio:** 48 melodías × 4 pianos × 2 versiones (limpia y degradada) = 384 audios, generados con el notebook. Partición 70/15/15 por melodía completa, estratificada por tipo (tradicional o compuesta):
   - **Validación:** Aura Lee, When the Saints y las composiciones 02, 05, 25, 27 y 31.
   - **Prueba:** London Bridge, Escala y arpegios en Do y las composiciones 09, 20, 22, 26 y 28.
   - **Entrenamiento:** el resto (34 melodías).
5. **Limpieza de MIDI**, en este orden:
   1. Alargar cada nota mientras el pedal de sustain (CC64 ≥ 64) esté abajo; si la misma tecla se vuelve a tocar antes, la nota se corta ahí.
   2. Eliminar notas fuera de A0–C8 (MIDI 21–108).
   3. Eliminar notas con fin ≤ inicio. En el dataset propio aparecen cuando las dos manos tocan la misma tecla a la vez (en la Unidad I fueron 47 por versión).
   4. Recortar las notas que pasan del final del audio.
   5. Marcar el par si el MIDI dura más de 1 s que el audio.
   6. Detectar duplicados con MD5 del audio.
6. **Velocidades del dataset propio:** comprobar si los MIDI generados tienen velocidades distintas entre sí. Si todas son iguales, registrarlo en `ESTADO.md`: la pérdida de velocidad no se calcula con esos datos.
7. **Archivo de partición** `datos/particion.csv` con las columnas `id, fuente, split, obra_o_melodia, tipo, piano, version, audio, midi, duracion_s, sr`.

## Reglas de esta fase

- Respetar el split oficial de MAESTRO, que ya separa por obra.
- Las 8 versiones de una melodía (4 pianos × limpia/degradada) van siempre al mismo split.
- Los audios de prueba se pueden descargar y listar, pero **no** abrir ni analizar hasta la fase 9.

## No hacer

- No bajar el zip completo de MAESTRO.
- No remuestrear ni convertir a espectrograma aquí.
- No reutilizar la media −4,735 ni la desviación 4,170 de la Unidad I: eran del espectrograma mel.

## Revisiones (`pruebas/test_fase0_datos.py`)

- [ ] Ninguna obra de MAESTRO ni melodía propia aparece en dos splits.
- [ ] Cada melodía propia tiene sus 8 versiones en un solo split.
- [ ] Horas por split y fuente impresas; MAESTRO entrenamiento entre 15 y 17 h.
- [ ] Ninguna nota fuera de 21–108, con duración ≤ 0 o después del final del audio.
- [ ] Todos los audios listados en `particion.csv` existen y su duración coincide con la columna `duracion_s`.

## Entregable

`datos/particion.csv`, los audios y MIDI limpios, y un resumen en `ESTADO.md` con las horas por split y el resultado de la revisión de velocidades.
