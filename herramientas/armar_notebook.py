"""Arma PianoTutorialNet_Colab.ipynb: el notebook escribe el repo completo en Colab (%%writefile) y lo corre fase por fase.
Uso: python3 herramientas/armar_notebook.py"""
import json
import subprocess
from pathlib import Path

R = Path(__file__).resolve().parents[1]
ARCHIVOS = ['util.py', 'requirements.txt', 'herramientas/resumen_informe.py'] + sorted(str(p.relative_to(R)) for d in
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
md("## Fase 0: datos\nMAESTRO por rangos de bytes (16 h de train; validación y prueba son las mismas piezas de la Unidad I) + dataset propio (48 melodías × 4 pianos × limpia/degradada).")
code("!mkdir -p runs && python -m datos.preparar 2>&1 | tail -n 45")
md("## Fases 1 a 6: normalización de la etapa A y pruebas de cada fase")
code("!python -m datos.normalizacion")
code("!python -m pytest pruebas/ -q -rs 2>&1 | tail -n 30")
code("import json\nprint(json.dumps(json.load(open('runs/pruebas/valores.json')), indent=1, ensure_ascii=False))")
md("""## Fase 7: corrida 1 (solo MAESTRO)
Tope de 90 minutos de T4. Imprime la pérdida cada 50 pasos y el F1 de nota en validación cada 2000. Si la sesión se corta, volver a correr la celda: reanuda desde el checkpoint.""")
code("!python -m entrenamiento.entrenar --nombre fase1_maestro --fuentes maestro --minutos 90 2>&1 | grep -v Warning")
md("## Fase 7: corrida 2, ajuste fino (75 % propio + 25 % MAESTRO)")
code("!python -m entrenamiento.entrenar --nombre fase2_ajuste --fuentes mezcla --desde runs/fase1_maestro/mejor.pt --lr 1e-4 --minutos 30 2>&1 | grep -v Warning")
code("""import pandas as pd, matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
desfase = 0
for n, c in (('fase1_maestro', 'tab:blue'), ('fase2_ajuste', 'tab:orange')):
    m = pd.read_csv(f'runs/{n}/metricas.csv'); e = pd.read_csv(f'runs/{n}/evaluaciones.csv')
    ax[0].plot(m.paso + desfase, m.total, c=c, lw=1, label=n)
    ax[1].plot(e.paso + desfase, e.f1_val, 'o-', c=c, label=f'{n}: validación de su fuente')
    desfase += m.paso.max()
ax[0].set_title('pérdida de entrenamiento'); ax[1].set_title('F1 de nota en validación (umbral 0,4)')
for a in ax: a.legend(); a.set_xlabel('paso')
plt.show()""")
md("""## Fases 5 y 7: umbrales y comparación antes/después del ajuste fino (solo validación)
θ_onset se elige con la F1 de nota (es lo único que la cambia); θ_frame y θ_offset con la F1 de nota con final. El criterio es el promedio de las dos fuentes.""")
code("!python -m evaluacion.validacion --pesos runs/fase1_maestro/mejor.pt 2>&1 | tail -n 25")
code("!python -m evaluacion.validacion --pesos runs/fase2_ajuste/mejor.pt --guardar-umbrales 2>&1 | tail -n 25\n!cat config/umbrales.yaml")
md("## Fase 8: comparación con un sistema publicado (Kong et al., checkpoint público, solo validación)")
code("!pip -q install piano_transcription_inference\n!mkdir -p ~/piano_transcription_inference_data && wget -q -c --tries=30 -O ~/piano_transcription_inference_data/note_F1=0.9677_pedal_F1=0.9186.pth 'https://zenodo.org/record/4034264/files/CRNN_note_F1%3D0.9677_pedal_F1%3D0.9186.pth?download=1'\n!python -m evaluacion.externo_kong 2>&1 | grep -v Segment | grep -v 'Write out' | tail -n 30")
md("""## Fase 9: evaluación única en prueba, eficiencia y videos
Antes de abrir prueba se guarda el hash de los pesos y los umbrales (`runs/final/congelado.json`); el script se niega a correr con otros.""")
code("!python -m evaluacion.evaluacion_final --pesos runs/fase2_ajuste/mejor.pt 2>&1 | tail -n 70")
code("""from IPython.display import HTML
from base64 import b64encode
import glob
v = sorted(glob.glob('runs/final/*.mp4'))[0]
print(v)
HTML(f'<video width=720 controls src="data:video/mp4;base64,{b64encode(open(v, "rb").read()).decode()}"></video>')""")
code("""# entrada -> salida de una melodía de prueba que la red nunca vio
import numpy as np
d = np.load('runs/final/demo.npz', allow_pickle=True)
print('pieza:', d['id'], '-', d['obra'], '| audio:', int(d['n_muestras']), 'muestras a', int(d['sr']), 'Hz')
print('entrada a B (primeros 15 s):', (1, 1) + d['cqt'].shape, ' -> salida de C, frame (primeros 15 s):', (1,) + d['p_frame'].shape)
print('notas transcritas:', d['est'].shape, '| notas reales:', d['ref'].shape)
print('primeras notas (tecla, inicio s, fin s, velocidad):'); print(np.round(d['est'][:8], 3))""")
md('## Inferencia con un audio nuevo\nUso del modelo terminado: se sube cualquier audio de piano y sale la transcripción y el video. Necesita los pesos de la fase 7 (`runs/fase2_ajuste/mejor.pt`) y los umbrales que dejó la fase 5.')
code('# Inferencia con un audio nuevo: se sube un audio de piano (wav, mp3, m4a...) y la red entrenada devuelve\n# las notas (tecla, inicio, fin, velocidad) y el video tutorial con el audio original.\nimport librosa, pandas as pd, soundfile as sf\nfrom base64 import b64encode\nfrom google.colab import files\nfrom IPython.display import HTML, display\nfrom evaluacion.inferencia import cargar_modelo\nfrom render.exportar import exportar_mp4\nfrom util import cargar_config\n\nnombre = next(iter(files.upload()))                       # abre el selector de archivos\nonda, sr = librosa.load(nombre, sr=44100, mono=False)     # 44,1 kHz: 882 muestras por frame de 20 ms\ndur = onda.shape[-1] / sr\nmodelo = cargar_modelo(\'runs/fase2_ajuste/mejor.pt\', con_render=True)   # pesos de la corrida 2 + config/umbrales.yaml\nnotas = modelo.transcribir(onda, sr)                      # etapas A-D, por trozos de 20 s\nprint(f\'{nombre}: {dur:.1f} s de audio -> {len(notas)} notas\')\ndisplay(pd.DataFrame(notas.numpy(), columns=[\'tecla MIDI\', \'inicio s\', \'fin s\', \'velocidad\']).round(3).head(20))\n\ncfg = cargar_config(\'render\')\nsf.write(\'/content/entrada.wav\', onda.T, sr)\nexportar_mp4(modelo.video(notas, dur), \'/content/entrada.wav\', \'/content/salida.mp4\', cfg[\'ancho\'], cfg[\'alto\'], cfg[\'fps\'])\ndisplay(HTML(f\'<video width=720 controls src="data:video/mp4;base64,{b64encode(open("/content/salida.mp4", "rb").read()).decode()}"></video>\'))\n')
md("## Resultados para el informe\nTodo número del informe sale de este resumen de `runs/`.")
code("!python herramientas/resumen_informe.py > runs/resumen_informe.json && ls -la runs runs/final && wc -c runs/resumen_informe.json")

nb = dict(nbformat=4, nbformat_minor=5, cells=celdas,
          metadata=dict(accelerator='GPU', colab=dict(gpuType='T4', provenance=[]),
                        kernelspec=dict(name='python3', display_name='Python 3'), language_info=dict(name='python')))
for c in nb['cells']:
    c['source'] = c['source'].splitlines(keepends=True)
salida = R / 'PianoTutorialNet_Colab.ipynb'
json.dump(nb, open(salida, 'w'), indent=1, ensure_ascii=False)
print(salida, len(celdas), 'celdas,', len(ARCHIVOS), 'archivos')
