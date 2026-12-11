"""Fase 8, comparación externa: el modelo público de Kong et al. (2021), sin reentrenar, en VALIDACIÓN.

Uso: pip install piano_transcription_inference && python -m evaluacion.externo_kong
Kong escribe un MIDI con las notas y el pedal; lo leemos con la misma regla de pedal que nuestras referencias
(datos/notas.py) y lo evaluamos con el mismo script. Resultado en runs/externo_kong/validacion.json.
"""
import json
import time

import librosa
import numpy as np
import pretty_midi
import torch

from util import RAIZ, ruta_datos
from datos.etiquetas import leer_particion
from datos.notas import notas_de_midi, limpiar
from evaluacion.inferencia import notas_ref
from evaluacion.evaluar_transcripcion import evaluar_pieza
from evaluacion.validacion import tabla_por_grupo


def main():
    from piano_transcription_inference import PianoTranscription, sample_rate
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    modelo = PianoTranscription(device=dev)
    n_param = sum(p.numel() for p in modelo.model.parameters()) if hasattr(modelo, 'model') else None
    out = RAIZ / 'runs' / 'externo_kong'
    out.mkdir(parents=True, exist_ok=True)
    filas = leer_particion(ruta_datos(), ['validation'])
    met, t0 = [], time.time()
    for r in filas.itertuples():
        audio, _ = librosa.load(str(ruta_datos() / r.audio), sr=sample_rate, mono=True)
        mid = out / 'tmp.mid'
        modelo.transcribe(audio, str(mid))
        est, _ = notas_de_midi(pretty_midi.PrettyMIDI(str(mid)), usar_pedal=True)
        est, _ = limpiar(est, r.duracion_s)
        met.append(evaluar_pieza(notas_ref(r), est))
    df, g, pz = tabla_por_grupo(filas, met)
    res = dict(sistema='Kong et al. (2021), checkpoint público de piano_transcription_inference', parametros=n_param,
               minutos=round((time.time() - t0) / 60, 1), por_grupo=g.round(4).to_dict(orient='index'),
               por_piano=pz.round(4).to_dict(orient='index'))
    json.dump(res, open(out / 'validacion.json', 'w'), indent=1, ensure_ascii=False, default=float)
    print(json.dumps(res, indent=1, ensure_ascii=False, default=float)[:3000])


if __name__ == '__main__':
    main()
