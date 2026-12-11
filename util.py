"""Cosas comunes: rutas, configuracion y semillas."""
import os
import random
from pathlib import Path

import numpy as np
import yaml

RAIZ = Path(__file__).resolve().parent


def cargar_config(nombre):
    with open(RAIZ / 'config' / f'{nombre}.yaml') as f:
        return yaml.safe_load(f)


def guardar_config(datos, ruta):
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    with open(ruta, 'w') as f:
        yaml.safe_dump(datos, f, allow_unicode=True, sort_keys=False)


def ruta_datos():
    return RAIZ / cargar_config('datos')['raiz_datos']


def fijar_semilla(semilla=42):
    import torch
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    torch.cuda.manual_seed_all(semilla)
    os.environ['PYTHONHASHSEED'] = str(semilla)
