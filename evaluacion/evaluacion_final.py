"""Fase 9: evaluacion UNICA en prueba, eficiencia y videos de muestra.

Uso: python -m evaluacion.evaluacion_final --pesos runs/fase2_ajuste/mejor.pt
Antes de abrir prueba se congela el modelo: hash de los pesos y umbrales en runs/final/congelado.json.
Si ese archivo ya existe con otro hash, el script se niega a correr (prueba se mira una sola vez).
"""
import argparse
import hashlib
import json
import os
import time

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from util import RAIZ, cargar_config, ruta_datos
from datos.etiquetas import leer_particion
from evaluacion.inferencia import cargar_modelo, notas_ref, leer_audio
from evaluacion.evaluar_transcripcion import evaluar_pieza
from evaluacion.validacion import tabla_por_grupo
from modelo.pianotutorialnet import contar_parametros
from render.exportar import exportar_mp4


def sha256(ruta):
    return hashlib.sha256(open(ruta, 'rb').read()).hexdigest()


def main(pesos, videos=3, split='test', salida='final'):
    out = RAIZ / 'runs' / salida
    out.mkdir(parents=True, exist_ok=True)
    umbrales = cargar_config('umbrales')
    cong = dict(pesos=str(pesos), sha256=sha256(pesos), umbrales=umbrales)
    f_cong = out / 'congelado.json'
    if split == 'test' and f_cong.exists():
        previo = json.load(open(f_cong))
        if previo['sha256'] != cong['sha256'] or previo['umbrales'] != umbrales:
            raise SystemExit('prueba ya se evaluo con otro modelo/umbrales: no se vuelve a elegir mirando prueba')
    json.dump(cong, open(f_cong, 'w'), indent=1)

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    modelo = cargar_modelo(pesos, dev, con_render=True)
    modelo.etapa_d.fijar_umbrales(umbrales['onset'], umbrales['frame'], umbrales['offset'], umbrales['usar_offset'])
    filas = leer_particion(ruta_datos(), [split])                 # 'test': unica vez que se abre prueba
    met, ests = [], []
    for r in filas.itertuples():
        x, sr = leer_audio(r)
        est = modelo.transcribir(x, sr).numpy()
        ests.append(est)
        met.append(evaluar_pieza(notas_ref(r), est))
    df, g, pz = tabla_por_grupo(filas, met)
    df.drop(columns=['md5'], errors='ignore').to_csv(out / 'prueba_por_pieza.csv', index=False)

    # eficiencia: tiempo por minuto de audio (GPU y CPU), tamano, render
    larga = filas[filas.fuente == 'maestro'].sort_values('duracion_s').iloc[-1]
    x, sr = leer_audio(larga)
    x60 = x[:, :sr * 60]
    ef = dict(parametros=contar_parametros(modelo), mb_pesos=round(sum(p.numel() * 4 for p in modelo.parameters()) / 1e6, 2),
              mb_archivo=round(os.path.getsize(pesos) / 1e6, 2))
    if dev == 'cuda':
        modelo.transcribir(x60, sr); torch.cuda.synchronize()
        t = time.time(); modelo.transcribir(x60, sr); torch.cuda.synchronize()
        ef['s_por_min_gpu'] = round(time.time() - t, 3)
    m_cpu = cargar_modelo(pesos, 'cpu')
    m_cpu.etapa_d.fijar_umbrales(umbrales['onset'], umbrales['frame'], umbrales['offset'], umbrales['usar_offset'])
    torch.set_num_threads(max(1, torch.get_num_threads()))
    t = time.time(); m_cpu.transcribir(x60, sr)
    ef['s_por_min_cpu'] = round(time.time() - t, 2)
    ef['hilos_cpu'] = torch.get_num_threads()

    # videos de muestra: melodias de prueba, version degradada, con el modelo final
    vids = []
    sel = filas[(filas.fuente == 'propio') & (filas.version == 'degradada') & (filas.piano == 'piano de cola')].head(videos)
    for r in sel.itertuples():
        x, sr = leer_audio(r)
        notas = modelo.transcribir(x, sr)
        dur = x.shape[1] / sr
        t = time.time()
        n = exportar_mp4(modelo.video(notas, dur), ruta_datos() / r.audio, out / f'{r.id}.mp4')
        vids.append(dict(id=r.id, obra=r.obra_o_melodia, duracion_s=round(dur, 2), frames=n,
                         s_render_por_min=round((time.time() - t) / dur * 60, 1)))
    ef['render'] = vids

    # ejemplo de entrada -> salida para el informe: la primera melodia de video, primeros 15 s
    if len(sel):
        r = next(sel.itertuples())
        x, sr = leer_audio(r)
        with torch.no_grad():
            cqt = modelo.etapa_a.eval()(torch.from_numpy(x[:, :sr * 15])[None].to(dev), sr)[0, 0].cpu().numpy()
        p = modelo.probabilidades(x, sr)
        est = modelo.transcribir(x, sr).numpy()
        np.savez_compressed(out / 'demo.npz', cqt=cqt.astype(np.float16), p_onset=p['onset'][:750].numpy(),
                            p_frame=p['frame'][:750].numpy(), est=est, ref=notas_ref(r), sr=sr,
                            n_muestras=x.shape[1], id=r.id, obra=r.obra_o_melodia)

    res = dict(congelado=cong, por_grupo=g.round(4).to_dict(orient='index'), por_piano=pz.round(4).to_dict(orient='index'),
               eficiencia=ef, piezas=len(filas))
    json.dump(res, open(out / 'prueba.json', 'w'), indent=1, ensure_ascii=False, default=float)
    print(json.dumps(res, indent=1, ensure_ascii=False, default=float))
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--pesos', required=True)
    ap.add_argument('--videos', type=int, default=3)
    ap.add_argument('--split', default='test', help="'validation' para probar el script sin abrir prueba")
    ap.add_argument('--salida', default='final')
    a = ap.parse_args()
    if a.split != 'test' and a.salida == 'final':
        raise SystemExit('con --split validation usar otra --salida')
    main(a.pesos, a.videos, a.split, a.salida)
