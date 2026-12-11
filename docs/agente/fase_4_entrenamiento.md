# Fase 4: pérdidas y bucle de entrenamiento

## Objetivo

Un bucle de entrenamiento reanudable que corre igual en Colab y en Kaggle, con las pérdidas, el optimizador y la parada temprana fijados.

## Recibe

- `modelo/pianotutorialnet.py` de la fase 3 y el *dataset* de la fase 2.

## Construir

### Pérdidas (`entrenamiento/perdidas.py`)

Todas sobre los logits de C, calculadas en float32:

| Salida | Pérdida |
| --- | --- |
| Onset | BCE con logits y peso de positivos **w = 2** sobre la etiqueta suave: −[w · y · log σ(z) + (1 − y) · log(1 − σ(z))] |
| Frame | BCE con logits, w = 1 |
| Offset | BCE con logits sobre la etiqueta suave, w = 1 |
| Velocidad | MSE entre σ(z) y la etiqueta, **solo donde la máscara de velocidad vale 1** |
| Total | Suma de las cuatro, sin pesos |

Cada pérdida se promedia sobre sus celdas válidas.

### Hiperparámetros (`config/entrenamiento.yaml`)

| Parámetro | Valor | Origen |
| --- | --- | --- |
| Optimizador | AdamW, *weight decay* 1×10⁻² | Loshchilov y Hutter |
| Tasa de aprendizaje, fase 1 | 6×10⁻⁴, multiplicada por 0,9 cada 10 000 pasos | HPPNet y Kong |
| Tasa de aprendizaje, ajuste fino | 1×10⁻⁴ | A validar |
| Batch | 4 fragmentos de 20 s; 10 s si no entra en memoria | HPPNet |
| Recorte de gradiente | Norma L2 ≤ 3 | Implementación de Onsets and Frames |
| Precisión mixta | float16 en B y C; A siempre en float32 | — |
| *Checkpoint* | Cada 1000 pasos | Sesiones de 12 h |
| Evaluación | Cada 2000 pasos, F1 de nota en validación con piezas completas | A validar |
| Parada temprana | 5 evaluaciones seguidas sin mejora | A validar |
| Semilla | 42 | — |

### Bucle (`entrenamiento/entrenar.py`)

1. Cargar la configuración; si existe un *checkpoint* en `runs/<nombre>/`, reanudar desde él.
2. Cada paso: forward → pérdidas → backward con *GradScaler* → recorte → AdamW → *scheduler*.
3. Cada 1000 pasos: guardar modelo, optimizador, *scheduler*, *scaler*, paso, mejor métrica y estados aleatorios de Python, NumPy y PyTorch.
4. Cada 2000 pasos: evaluar en validación con el decodificador de la fase 5 (umbrales 0,4 hasta que la fase 5 los ajuste) y guardar el mejor modelo según el F1 de nota.
5. Registrar en `runs/<nombre>/metricas.csv`: paso, cada pérdida, tasa de aprendizaje, memoria máxima y F1 de validación.
6. Opción `--fuentes` para elegir la mezcla: solo MAESTRO, o 75 % dataset propio + 25 % MAESTRO.

## Reglas de esta fase

- Todos los valores salen de `config/entrenamiento.yaml`; ninguno escrito en el código.
- La evaluación usa solo validación.
- Mientras la fase 5 no esté cerrada, la evaluación del paso 4 puede usar el F1 de frame como sustituto. Registrarlo en `ESTADO.md`.

## No hacer

- No usar accuracy ni la pérdida de validación para la parada temprana: la métrica es el F1 de nota.
- No cambiar w, las tasas ni el recorte sin registrarlo.

## Revisiones (`pruebas/test_fase4_entrenamiento.py`)

- [ ] Con 4 × 20 s en una T4 no hay error de memoria. Si lo hay, bajar a 10 s y registrarlo en `ESTADO.md`.
- [ ] Una corrida de 1000 pasos cortada en el paso 500 y reanudada termina con los mismos pesos (tolerancia numérica) que una corrida sin cortes.
- [ ] La pérdida de onset con w = 2 vale el doble que con w = 1 cuando todas las etiquetas son 1.
- [ ] La pérdida de velocidad es 0 cuando la máscara es toda 0.
- [ ] Pasos por segundo en T4 medidos y anotados en `ESTADO.md`, junto con la estimación de horas totales.

## Entregable

`entrenamiento/perdidas.py`, `entrenamiento/entrenar.py`, `config/entrenamiento.yaml` y las pruebas en verde.
