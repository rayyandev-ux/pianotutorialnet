"""Cargar un modelo entrenado y sacar probabilidades / notas de piezas completas de la particion."""
import json

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from util import RAIZ, cargar_config, ruta_datos
from modelo.pianotutorialnet import PianoTutorialNet, SALIDAS


def crear_modelo(cfg_modelo=None, umbrales=None, con_render=False):
    cfg = cfg_modelo or cargar_config('modelo')
    m = PianoTutorialNet(cfg, cargar_config('render') if con_render else None, umbrales or cargar_config('umbrales'))
    norm = RAIZ / 'runs' / 'fase1' / 'normalizacion.json'
    if norm.exists():
        n = json.load(open(norm))
        m.etapa_a.media.fill_(n['media']); m.etapa_a.desviacion.fill_(n['desviacion'])
    return m


def cargar_modelo(ruta_pesos, dev=None, con_render=False):
    dev = dev or ('cuda' if torch.cuda.is_available() else 'cpu')
    ck = torch.load(ruta_pesos, map_location='cpu', weights_only=False)
    m = crear_modelo(ck.get('cfg_modelo'), con_render=con_render)
    m.load_state_dict(ck['modelo'])
    return m.to(dev).eval()


def leer_audio(fila, raiz=None):
    raiz = raiz or ruta_datos()
    x, sr = sf.read(raiz / fila.audio, dtype='float32', always_2d=True)
    return x.T, sr


def probabilidades_conjunto(modelo, filas, raiz=None):
    """lista de dicts de probabilidades [T, 88] (float16 para ahorrar memoria), una por pieza"""
    out = []
    for r in filas.itertuples():
        x, sr = leer_audio(r, raiz)
        p = modelo.probabilidades(x, sr)
        out.append({k: v.half() for k, v in p.items()})
    return out


def notas_ref(fila, raiz=None):
    return np.load((raiz or ruta_datos()) / fila.notas)
