import json

from util import RAIZ

VALORES = RAIZ / 'runs' / 'pruebas' / 'valores.json'


def anotar(clave, valor):
    """guarda un valor medido por una prueba en runs/pruebas/valores.json (va a ESTADO.md y al informe)"""
    VALORES.parent.mkdir(parents=True, exist_ok=True)
    d = json.load(open(VALORES)) if VALORES.exists() else {}
    d[clave] = valor
    json.dump(d, open(VALORES, 'w'), indent=1, ensure_ascii=False, default=str)
