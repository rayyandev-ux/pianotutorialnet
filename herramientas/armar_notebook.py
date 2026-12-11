"""Arma PianoTutorialNet_Colab.ipynb: el notebook escribe el repo completo en Colab (%%writefile) y lo corre fase por fase.
Uso: python3 herramientas/armar_notebook.py"""
import json
import subprocess
from pathlib import Path

R = Path(__file__).resolve().parents[1]
ARCHIVOS = ['util.py', 'requirements.txt'] + sorted(str(p.relative_to(R)) for d in
            ['config', 'datos', 'modelo', 'entrenamiento', 'evaluacion', 'render', 'pruebas']
            for p in (R / d).rglob('*') if p.suffix in ('.py', '.yaml') and '__pycache__' not in str(p))
try:
    COMMIT = subprocess.run(['git', '-C', str(R), 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
except Exception:
    COMMIT = ''

celdas = []
md = lambda s: celdas.append(dict(cell_type='markdown', metadata={}, source=s))
code = lambda s: celdas.append(dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=s))

md(f"""# PianoTutorialNet: de una grabación de piano a un tutorial de barras que caen
**Deep Learning · Proyecto final · Grupo 4**

Polo Luján Willian Axel · Pérez Rocha Hugo Paolo · Ariff Khan Montoya Rayyan · Escalante Díaz Rodrigo Alonso · Dávalos Mendo Charles-Augustus

Una sola red (PyTorch) recibe el audio y entrega las notas (tecla, inicio, fin, velocidad) y los frames del video.
- **A** preprocesamiento fijo: mono → 16 kHz → (aumentación) → CQT de 352 bandas cada 20 ms → log → estandarización
- **B** CNN acústica con convolución armónica dilatada (HPPNet), dos ramas
- **C** BiLSTM compartida por tecla (FG-LSTM) y 4 cabezas: onset, frame, offset, velocidad
- **D** decodificador fijo: probabilidades → notas · **E** render fijo: notas → video

Código versionado con git (commit `{COMMIT or 's/n'}`). Este notebook escribe el repo en `/content/pianotutorialnet` y corre cada fase con sus pruebas.
Entorno: **T4 GPU**. Todo número del informe sale de `runs/`.""")
code("""!nvidia-smi --query-gpu=name,memory.total --format=csv
!apt-get -qq update > /dev/null && apt-get -qq install -y fluidsynth fluid-soundfont-gm timgm6mb-soundfont > /dev/null
!pip -q install pretty_midi mir_eval""")
md("## Código del proyecto\nCada celda escribe un archivo del repo. Las etapas de la red están en `modelo/`.")
carpetas = sorted({str(Path(a).parent) for a in ARCHIVOS if Path(a).parent != Path('.')})
code("import os\nos.makedirs('/content/pianotutorialnet', exist_ok=True)\n%cd /content/pianotutorialnet\n" +
     '\n'.join(f"os.makedirs('{c}', exist_ok=True)" for c in carpetas + ['runs']))
for a in ARCHIVOS:
    code(f'%%writefile {a}\n' + (R / a).read_text())
md("""## Cómo se lanzan los procesos largos
Las corridas largas se lanzan en segundo plano con `lanzar()` (un `!comando &` deja la celda bloqueada hasta que termina).
Cada proceso escribe su log en `runs/`; las celdas de avance solo leen esos logs.""")
code("""import subprocess, time
def lanzar(cmd, log):
    subprocess.Popen(cmd, shell=True, stdout=open(log, 'w'), stderr=subprocess.STDOUT, start_new_session=True)
    print('lanzado:', cmd, '->', log)""")
md("## Fase 0: datos\nMAESTRO por rangos de bytes (16 h de train, mismas piezas de validación y prueba que la Unidad I) + dataset propio (48 melodías × 4 pianos × limpia/degradada).")
code("!mkdir -p runs && python -m datos.preparar > runs/preparar.log 2>&1; tail -c 2500 runs/preparar.log")
md("## Fases 0 a 6: pruebas\nNormalización de la etapa A con los audios de entrenamiento y todas las pruebas de las fases 0 a 6.")
code("!python -m datos.normalizacion")
code("!python -m pytest pruebas/ -q -rs 2>&1 | tail -n 25\n!cat runs/pruebas/valores.json")
md("## Fase 7: corrida 1 (solo MAESTRO) y corrida 2 (ajuste fino 75 % propio + 25 % MAESTRO)\nSi la sesión se corta, volver a lanzar la misma línea: reanuda desde el checkpoint.")
code("lanzar('python -m entrenamiento.entrenar --nombre fase1_maestro --fuentes maestro --minutos 140', 'runs/fase1_maestro.log')")
code("!tail -n 3 runs/fase1_maestro.log; echo; cat runs/fase1_maestro/evaluaciones.csv 2>/dev/null")
code("lanzar('python -m entrenamiento.entrenar --nombre fase2_ajuste --fuentes mezcla --desde runs/fase1_maestro/mejor.pt --lr 1e-4 --minutos 45', 'runs/fase2_ajuste.log')")
code("!tail -n 3 runs/fase2_ajuste.log; echo; cat runs/fase2_ajuste/evaluaciones.csv 2>/dev/null")
md("## Fases 5 y 7: umbrales y comparación antes/después del ajuste fino (solo validación)")
code("!python -m evaluacion.validacion --pesos runs/fase1_maestro/mejor.pt > runs/val_fase1.log 2>&1; tail -n 30 runs/val_fase1.log")
code("!python -m evaluacion.validacion --pesos runs/fase2_ajuste/mejor.pt --guardar-umbrales > runs/val_fase2.log 2>&1; tail -n 30 runs/val_fase2.log\n!cat config/umbrales.yaml")
md("## Fase 9: evaluación única en prueba, eficiencia y videos\nSe corre antes de las ablaciones, con el modelo y los umbrales ya congelados. Las ablaciones solo miran validación.")
code("!python -m evaluacion.evaluacion_final --pesos runs/fase2_ajuste/mejor.pt 2>&1 | tail -n 80")
code("""from IPython.display import HTML
from base64 import b64encode
import glob
v = sorted(glob.glob('runs/final/*.mp4'))[0]
HTML(f'<video width=720 controls src="data:video/mp4;base64,{b64encode(open(v,"rb").read()).decode()}"></video>')""")
md("""## Fase 8: ablaciones cortas (solo validación)
Cada ablación cambia una sola cosa y usa el mismo presupuesto de 25 min de T4:
- **Etiquetas suaves vs binarias:** ajuste fino desde el mismo checkpoint de MAESTRO.
- **HD-Conv vs convolución normal 3×3 (mismos 64 filtros):** desde cero, con la mezcla de datos.
Además, sin reentrenar: decodificador con cabeza de offset vs solo frame (en `validacion.json`).""")
code("""cmds = ' && '.join([
  'python -m entrenamiento.entrenar --nombre abl_base --fuentes mezcla --desde runs/fase1_maestro/mejor.pt --lr 1e-4 --minutos 25',
  'python -m entrenamiento.entrenar --nombre abl_binarias --fuentes mezcla --desde runs/fase1_maestro/mejor.pt --lr 1e-4 --minutos 25 --set etiquetas_suaves=false',
  'python -m entrenamiento.entrenar --nombre abl_hd_cero --fuentes mezcla --minutos 25',
  'python -m entrenamiento.entrenar --nombre abl_sin_hd_cero --fuentes mezcla --minutos 25 --set hd_conv=false'] +
  [f'python -m evaluacion.validacion --pesos runs/{n}/mejor.pt' for n in ['abl_base', 'abl_binarias', 'abl_hd_cero', 'abl_sin_hd_cero']])
lanzar(cmds, 'runs/ablaciones.log')""")
code("!tail -n 2 runs/ablaciones.log; for f in runs/abl_*/resumen.json; do echo $f; cat $f; done")
md("## Resultados para el informe")
code("""!cd /content/pianotutorialnet && zip -qr /content/runs_pianotutorialnet.zip runs config -x 'runs/*/checkpoint.pt' && ls -la /content/runs_pianotutorialnet.zip
from google.colab import files
files.download('/content/runs_pianotutorialnet.zip')""")

nb = dict(nbformat=4, nbformat_minor=5, cells=celdas,
          metadata=dict(accelerator='GPU', colab=dict(gpuType='T4', provenance=[]),
                        kernelspec=dict(name='python3', display_name='Python 3'), language_info=dict(name='python')))
for c in nb['cells']:
    c['source'] = c['source'].splitlines(keepends=True)
salida = R / 'PianoTutorialNet_Colab.ipynb'
json.dump(nb, open(salida, 'w'), indent=1, ensure_ascii=False)
print(salida, len(celdas), 'celdas,', len(ARCHIVOS), 'archivos')
