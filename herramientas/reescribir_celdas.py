# Deja el notebook igual a lo que de verdad se ejecuto. Corre en el kernel e imprime en una linea JSON el contenido
# actual de cada archivo del repo y el texto de las celdas de cada fase; desde la pagina (consola del navegador) se
# aplica con setText a las celdas %%writefile y a las celdas listadas en OTRAS. Despues se ejecutan todas en orden.
import json, pathlib
R = pathlib.Path('/content/pianotutorialnet')
archivos = {str(p.relative_to(R)): p.read_text() for d in ['config', 'datos', 'modelo', 'entrenamiento', 'evaluacion', 'render', 'pruebas']
            for p in (R / d).rglob('*') if p.suffix in ('.py', '.yaml') and '__pycache__' not in str(p)}
archivos['util.py'] = (R / 'util.py').read_text()
archivos['requirements.txt'] = (R / 'requirements.txt').read_text()

OTRAS = {
43: """## Fase 0: datos
MAESTRO por rangos de bytes (16 h de train; validación y prueba son las mismas piezas de la Unidad I) + dataset propio (48 melodías × 4 pianos × limpia/degradada). La primera ejecución fue en segundo plano en este mismo entorno (`runs/preparar.log`); al volver a correrla, lo ya descargado no se baja otra vez.""",
44: "!python -m datos.preparar 2>&1 | tail -n 45",
45: "!python -m pytest pruebas/test_fase0_datos.py -q",
46: """## Fases 1 a 6: normalización de la etapa A y pruebas
μ y σ de la log-CQT con todos los audios de entrenamiento; después, todas las pruebas de las fases 0 a 6.""",
47: "!python -m datos.normalizacion",
48: "!python -m pytest pruebas/ -q -rs 2>&1 | tail -n 30",
49: "import json\nprint(json.dumps(json.load(open('runs/pruebas/valores.json')), indent=1, ensure_ascii=False))",
50: """## Fase 7: corrida 1 (solo MAESTRO) y corrida 2 (ajuste fino 75 % propio + 25 % MAESTRO)
Las corridas largas se lanzaron en segundo plano desde la terminal de este mismo entorno, para no bloquear el kernel:
`setsid nohup python -m entrenamiento.entrenar --nombre fase1_maestro --fuentes maestro --minutos 140 &`.
La corrida 2, los umbrales, la prueba y las ablaciones las encadenó `herramientas/cadena.sh`.
Estas celdas leen sus registros: `config.yaml`, `metricas.csv` (cada 50 pasos), `evaluaciones.csv` (cada 2000 pasos) y `resumen.json`.""",
51: "!head -n 2 runs/fase1_maestro.log; echo ...; tail -n 3 runs/fase1_maestro.log\n!echo; cat runs/fase1_maestro/evaluaciones.csv; echo; cat runs/fase1_maestro/resumen.json",
52: """import pandas as pd, matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
desfase = 0
for n, c in (('fase1_maestro', 'tab:blue'), ('fase2_ajuste', 'tab:orange')):
    m = pd.read_csv(f'runs/{n}/metricas.csv'); e = pd.read_csv(f'runs/{n}/evaluaciones.csv')
    ax[0].plot(m.paso + desfase, m.total, c=c, lw=1, label=n)
    ax[1].plot(e.paso + desfase, e.f1_val, 'o-', c=c, label=f'{n}: validación de su fuente')
    desfase += m.paso.max()
ax[0].set_title('pérdida de entrenamiento'); ax[1].set_title('F1 de nota en validación (umbral 0,4)')
for a in ax: a.legend(); a.set_xlabel('paso')
plt.show()""",
53: "!head -n 2 runs/fase2_ajuste.log; echo ...; tail -n 3 runs/fase2_ajuste.log\n!echo; cat runs/fase2_ajuste/evaluaciones.csv; echo; cat runs/fase2_ajuste/resumen.json",
54: "!cat herramientas/cadena.sh; echo; cat runs/cadena.estado",
55: """## Fases 5 y 7: umbrales y comparación antes/después del ajuste fino (solo validación)
θ_onset se elige con la F1 de nota (es lo único que la cambia); θ_frame y θ_offset con la F1 de nota con final. El criterio es el promedio de las dos fuentes.""",
56: "!tail -n 40 runs/val_fase1.log",
57: "!tail -n 40 runs/val_fase2.log\n!echo; cat config/umbrales.yaml",
58: """## Fase 9: evaluación única en prueba, eficiencia y videos
Antes de abrir prueba se guardó el hash de los pesos y los umbrales (`runs/final/congelado.json`); el script se niega a correr con otros.""",
59: "!cat runs/final/congelado.json; echo; tail -n 70 runs/final.log",
60: """from IPython.display import HTML
from base64 import b64encode
import glob
v = sorted(glob.glob('runs/final/*.mp4'))[0]
print(v)
HTML(f'<video width=720 controls src="data:video/mp4;base64,{b64encode(open(v, "rb").read()).decode()}"></video>')""",
61: """## Fase 8: ablaciones cortas (solo validación)
Cada una cambia una sola cosa y tiene 25 min de T4: etiquetas suaves vs binarias (ajuste fino desde el mismo checkpoint) y HD-Conv vs convolución 3×3 normal (desde cero).""",
62: """import json, os
for n in ['abl_base', 'abl_binarias', 'abl_hd_cero', 'abl_sin_hd_cero']:
    if not os.path.exists(f'runs/{n}/validacion.json'):
        print(n, 'sin resultados'); continue
    r = json.load(open(f'runs/{n}/resumen.json')); v = json.load(open(f'runs/{n}/validacion.json'))['elegidos']['por_grupo']
    print(f"{n:16s} pasos {r['pasos']:5d} | " + ' | '.join(f"{g}: F1 {m['nota_F1']:.3f}, con final {m['nota_off_F1']:.3f}, FP armónico {m['fp_armonicos']:.1f}" for g, m in v.items()))""",
63: """# entrada -> salida de una melodía de prueba que la red nunca vio (guardado por la fase 9)
import numpy as np
d = np.load('runs/final/demo.npz', allow_pickle=True)
print('pieza:', d['id'], '-', d['obra'], '| audio:', int(d['n_muestras']), 'muestras a', int(d['sr']), 'Hz')
print('entrada a B (primeros 15 s):', (1, 1) + d['cqt'].shape, ' -> salida de C, frame (primeros 15 s):', (1,) + d['p_frame'].shape)
print('notas transcritas:', d['est'].shape, '| notas reales:', d['ref'].shape)
print('primeras notas (tecla, inicio s, fin s, velocidad):'); print(np.round(d['est'][:8], 3))""",
64: "## Resultados para el informe",
65: """!cd /content/pianotutorialnet && zip -qr /content/runs_pianotutorialnet.zip runs config herramientas -x 'runs/*/checkpoint.pt' && ls -la /content/runs_pianotutorialnet.zip
from google.colab import files
files.download('/content/runs_pianotutorialnet.zip')""",
}
print('@@CELDAS@@' + json.dumps({'archivos': archivos, 'otras': OTRAS}, ensure_ascii=True) + '@@FIN@@')
