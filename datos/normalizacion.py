"""Fase 1, A6: media y desviacion de la log-CQT con TODOS los audios de entrenamiento (las dos fuentes),
sin aumentacion. Uso: python -m datos.normalizacion -> runs/fase1/normalizacion.json"""
import json

import numpy as np
import soundfile as sf
import torch

from util import RAIZ, cargar_config, ruta_datos
from modelo.etapa_a import EtapaA
from .etiquetas import leer_particion


@torch.no_grad()
def calcular(dev='cuda' if torch.cuda.is_available() else 'cpu'):
    raiz = ruta_datos()
    a = EtapaA(cargar_config('modelo')).to(dev).eval()
    df = leer_particion(raiz, ['train'])
    s = s2 = n = 0.0
    for r in df.itertuples():
        x, sr = sf.read(raiz / r.audio, dtype='float32', always_2d=True)
        w = a.a_16k(torch.from_numpy(x.T)[None].to(dev), sr)
        for i in range(0, w.shape[-1], 16000 * 60):                    # de a 1 minuto
            c = a.log_cqt(w[..., i:i + 16000 * 60]).double()
            s += c.sum().item(); s2 += (c ** 2).sum().item(); n += c.numel()
    media = s / n
    desv = float(np.sqrt(s2 / n - media ** 2))
    out = dict(media=media, desviacion=desv, audios=len(df), horas=round(df.duracion_s.sum() / 3600, 2))
    (RAIZ / 'runs' / 'fase1').mkdir(parents=True, exist_ok=True)
    json.dump(out, open(RAIZ / 'runs' / 'fase1' / 'normalizacion.json', 'w'), indent=1)
    print(out)
    return out


def cargar():
    return json.load(open(RAIZ / 'runs' / 'fase1' / 'normalizacion.json'))


if __name__ == '__main__':
    calcular()
