import json
import sys
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
VALORES = RAIZ / 'runs' / 'pruebas' / 'valores.json'


def anotar(clave, valor):
    """guarda un valor medido por una prueba en runs/pruebas/valores.json (va a ESTADO.md y al informe)"""
    VALORES.parent.mkdir(parents=True, exist_ok=True)
    d = json.load(open(VALORES)) if VALORES.exists() else {}
    d[clave] = valor
    json.dump(d, open(VALORES, 'w'), indent=1, ensure_ascii=False, default=str)


@pytest.fixture
def particion():
    from util import ruta_datos
    import pandas as pd
    f = ruta_datos() / 'particion.csv'
    if not f.exists():
        pytest.skip('falta correr python -m datos.preparar')
    return pd.read_csv(f)
