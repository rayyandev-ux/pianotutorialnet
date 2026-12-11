"""Fase 5 y 7: barrido de umbrales y metricas completas, SOLO en validacion.

Uso: python -m evaluacion.validacion --pesos runs/fase2_ajuste/mejor.pt [--guardar-umbrales]

Por que el barrido va en dos pasos y no en una cuadricula de 75 trios: la F1 de nota (tecla + inicio) solo depende
de theta_onset, porque cada nota nace en un pico de onset; theta_frame y theta_offset solo mueven el FIN de la nota.
Entonces: 1) theta_onset se elige con la F1 de nota; 2) theta_frame y theta_offset con la F1 de nota con final.
El criterio es el promedio de las dos fuentes (MAESTRO y propio), para que ninguna pese mas por tener mas piezas.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from util import RAIZ, ruta_datos, guardar_config
from datos.etiquetas import leer_particion
from evaluacion.inferencia import cargar_modelo, probabilidades_conjunto, notas_ref
from evaluacion.evaluar_transcripcion import evaluar_pieza

GRID_ON = [0.2, 0.3, 0.4, 0.5, 0.6]
GRID_FR = [0.3, 0.4, 0.5, 0.6, 0.7]
GRID_OFF = [0.3, 0.4, 0.5]


def decodificar(modelo, probs, on, fr, off, usar_offset=True):
    modelo.etapa_d.fijar_umbrales(on, fr, off, usar_offset)
    return [modelo.etapa_d(p['onset'], p['frame'], p['offset'], p['velocidad']).numpy() for p in probs]


def puntaje(filas, refs, ests, clave):
    df = filas.assign(v=[evaluar_pieza(r, e, solo_nota=clave == 'nota_F1')[clave] for r, e in zip(refs, ests)])
    return float(df.groupby('fuente').v.mean().mean())


def tabla_por_grupo(filas, metricas):
    """promedio por pieza dentro de cada grupo: fuente/version, y piano dentro del dataset propio"""
    df = pd.concat([filas.reset_index(drop=True), pd.DataFrame(metricas)], axis=1)
    df['grupo'] = np.where(df.fuente == 'maestro', 'MAESTRO', 'propio ' + df.version)
    cols = [c for c in pd.DataFrame(metricas).columns]
    por_grupo = df.groupby('grupo')[cols].mean()
    por_piano = df[df.fuente == 'propio'].groupby('piano')[cols].mean()
    return df, por_grupo, por_piano


def main(pesos, guardar_umbrales=False, nombre=None):
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    modelo = cargar_modelo(pesos, dev)
    filas = leer_particion(ruta_datos(), ['validation'])
    refs = [notas_ref(r) for r in filas.itertuples()]
    probs = probabilidades_conjunto(modelo, filas)
    barrido = []
    # 1) theta_onset por F1 de nota
    for on in GRID_ON:
        s = puntaje(filas, refs, decodificar(modelo, probs, on, 0.4, 0.4), 'nota_F1')
        barrido.append(dict(paso=1, onset=on, frame=0.4, offset=0.4, usar_offset=True, nota_F1=s))
    on = max((b for b in barrido if b['paso'] == 1), key=lambda b: b['nota_F1'])['onset']
    # 2) theta_frame y theta_offset por F1 de nota con final; tambien sin la cabeza de offset (ablacion del decodificador)
    for fr in GRID_FR:
        for off in GRID_OFF + [None]:
            usar = off is not None
            s = puntaje(filas, refs, decodificar(modelo, probs, on, fr, off or 0.5, usar), 'nota_off_F1')
            barrido.append(dict(paso=2, onset=on, frame=fr, offset=off, usar_offset=usar, nota_off_F1=s))
    p2 = [b for b in barrido if b['paso'] == 2]
    mejor = max(p2, key=lambda b: b['nota_off_F1'])
    mejor_con = max([b for b in p2 if b['usar_offset']], key=lambda b: b['nota_off_F1'])
    mejor_sin = max([b for b in p2 if not b['usar_offset']], key=lambda b: b['nota_off_F1'])
    umbrales = dict(onset=on, frame=mejor['frame'], offset=mejor['offset'] or 0.4, usar_offset=mejor['usar_offset'])
    # metricas completas con los umbrales elegidos, y tambien con 0.4 fijo (para ver cuanto aporta el barrido)
    res = {}
    for etiqueta, u in (('elegidos', umbrales), ('fijos_0.4', dict(onset=0.4, frame=0.4, offset=0.4, usar_offset=True))):
        ests = decodificar(modelo, probs, u['onset'], u['frame'], u['offset'], u['usar_offset'])
        met = [evaluar_pieza(r, e) for r, e in zip(refs, ests)]
        df, g, pz = tabla_por_grupo(filas, met)
        res[etiqueta] = dict(umbrales=u, por_grupo=g.round(4).to_dict(orient='index'),
                             por_piano=pz.round(4).to_dict(orient='index'))
        if etiqueta == 'elegidos':
            por_pieza = df
    nombre = nombre or Path(pesos).parent.name
    out = RAIZ / 'runs' / nombre
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(barrido).to_csv(out / 'barrido_umbrales.csv', index=False)
    por_pieza.drop(columns=['md5'], errors='ignore').to_csv(out / 'validacion_por_pieza.csv', index=False)
    res['decodificador'] = dict(con_offset=mejor_con, sin_offset=mejor_sin)
    json.dump(res, open(out / 'validacion.json', 'w'), indent=1, ensure_ascii=False, default=float)
    if guardar_umbrales:
        guardar_config(umbrales, RAIZ / 'config' / 'umbrales.yaml')
    print(json.dumps({k: v for k, v in res.items()}, indent=1, ensure_ascii=False, default=float)[:4000])
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--pesos', required=True)
    ap.add_argument('--guardar-umbrales', action='store_true')
    ap.add_argument('--nombre')
    a = ap.parse_args()
    main(a.pesos, a.guardar_umbrales, a.nombre)
