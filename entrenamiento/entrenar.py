"""Fase 4: bucle de entrenamiento reanudable.

Uso:
  python -m entrenamiento.entrenar --nombre fase1_maestro --fuentes maestro --minutos 120
  python -m entrenamiento.entrenar --nombre fase2_ajuste --fuentes mezcla --desde runs/fase1_maestro/mejor.pt --lr 1e-4
  --set clave=valor cambia un valor de config/modelo.yaml o config/entrenamiento.yaml (ablaciones).
Todo queda en runs/<nombre>/: config.yaml, metricas.csv, evaluaciones.csv, checkpoint.pt y mejor.pt.
"""
import argparse
import csv
import json
import random
import subprocess
import time

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset, Sampler

from util import RAIZ, cargar_config, guardar_config, ruta_datos, fijar_semilla
from datos.etiquetas import Fragmentos, juntar, leer_particion
from entrenamiento.perdidas import perdidas
from evaluacion.inferencia import crear_modelo, notas_ref, leer_audio
from evaluacion.evaluar_transcripcion import evaluar_pieza


class Mezcla(Dataset):
    """75 % dataset propio + 25 % MAESTRO (o lo que diga `pesos`), decidido por indice -> reproducible."""
    def __init__(self, conjuntos, pesos, semilla=42):
        self.c, self.p, self.s = conjuntos, np.array(pesos) / np.sum(pesos), semilla
    def __len__(self):
        return 10 ** 7
    def __getitem__(self, i):
        k = np.random.default_rng((self.s, i, 7)).choice(len(self.c), p=self.p)
        return self.c[k][i]


class DesdeIndice(Sampler):
    """indices i0, i0+1, ... : al reanudar en el paso n se sigue con los mismos fragmentos que sin corte"""
    def __init__(self, i0, n=10 ** 7):
        self.i0, self.n = i0, n
    def __iter__(self):
        return iter(range(self.i0, self.n))
    def __len__(self):
        return self.n - self.i0


def potencia_gpu():
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=power.draw', '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, timeout=5).stdout
        return sum(float(x) for x in out.split())
    except Exception:
        return float('nan')


def aplicar_sets(cfg_m, cfg_e, sets):
    for s in sets or []:
        k, v = s.split('=', 1)
        (cfg_m if k in cfg_m else cfg_e)[k] = yaml.safe_load(v)


@torch.no_grad()
def f1_validacion(modelo, filas, umbral=0.4, max_piezas=None):
    """F1 de nota (tecla + inicio +-50 ms) promedio por pieza, en validacion."""
    modelo.etapa_d.fijar_umbrales(umbral, umbral, umbral)
    f1 = []
    for r in list(filas.itertuples())[:max_piezas]:
        x, sr = leer_audio(r)
        est = modelo.transcribir(x, sr).numpy()
        f1.append(evaluar_pieza(notas_ref(r), est, solo_nota=True)['nota_F1'])
    modelo.train()
    return float(np.mean(f1))


def entrenar(nombre, fuentes='maestro', desde=None, lr=None, minutos=None, sets=None, pasos_max=None, filas_train=None,
             filas_val=None, dev=None):
    cfg_m, cfg_e = cargar_config('modelo'), cargar_config('entrenamiento')
    aplicar_sets(cfg_m, cfg_e, sets)
    if lr is not None:
        cfg_e['lr'] = lr
    if minutos is not None:
        cfg_e['minutos_max'] = minutos
    if pasos_max is not None:
        cfg_e['pasos_max'] = pasos_max
    dev = dev or ('cuda' if torch.cuda.is_available() else 'cpu')
    fijar_semilla(cfg_e['semilla'])
    carpeta = RAIZ / 'runs' / nombre
    carpeta.mkdir(parents=True, exist_ok=True)
    guardar_config(dict(nombre=nombre, fuentes=fuentes, desde=str(desde), modelo=cfg_m, entrenamiento=cfg_e), carpeta / 'config.yaml')

    raiz = ruta_datos()
    if filas_train is None:
        tr = leer_particion(raiz, ['train'])
        va = leer_particion(raiz, ['validation'])
    else:
        tr, va = filas_train, filas_val
    seg, J = cfg_e['fragmento_s'], 3
    suaves = cfg_e.get('etiquetas_suaves', True)
    sin_vel = cfg_e.get('fuentes_sin_velocidad', [])
    d_mae = Fragmentos(tr[tr.fuente == 'maestro'], raiz, seg, J, suaves, semilla=cfg_e['semilla'], sin_vel=sin_vel) if (tr.fuente == 'maestro').any() else None
    d_pro = Fragmentos(tr[tr.fuente == 'propio'], raiz, seg, J, suaves, semilla=cfg_e['semilla'], sin_vel=sin_vel) if (tr.fuente == 'propio').any() else None
    if fuentes == 'maestro':
        ds, val = d_mae, va[va.fuente == 'maestro']
    elif fuentes == 'propio':
        ds, val = d_pro, va[va.fuente == 'propio']
    else:                                                     # mezcla: 75 % propio + 25 % MAESTRO
        ds, val = Mezcla([d_pro, d_mae], [0.75, 0.25], cfg_e['semilla']), va[va.fuente == 'propio']
    val_otro = va[va.fuente != val.fuente.iloc[0]] if len(va.fuente.unique()) > 1 else None

    modelo = crear_modelo(cfg_m).to(dev)
    if desde:
        ck = torch.load(desde, map_location='cpu', weights_only=False)
        modelo.load_state_dict(ck['modelo'])
        print('pesos iniciales de', desde)
    params = [p for p in modelo.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg_e['lr'], weight_decay=cfg_e['weight_decay'])
    sch = torch.optim.lr_scheduler.StepLR(opt, cfg_e['lr_cada'], cfg_e['lr_gamma'])
    amp = cfg_e['precision_mixta'] and dev == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    paso, mejor, sin_mejora, energia_wh, t_previo = 0, -1.0, 0, 0.0, 0.0

    ck_ruta = carpeta / 'checkpoint.pt'
    if ck_ruta.exists():                                      # reanudar
        ck = torch.load(ck_ruta, map_location='cpu', weights_only=False)
        modelo.load_state_dict(ck['modelo']); opt.load_state_dict(ck['opt']); sch.load_state_dict(ck['sch'])
        scaler.load_state_dict(ck['scaler'])
        paso, mejor, sin_mejora = ck['paso'], ck['mejor'], ck['sin_mejora']
        energia_wh, t_previo = ck.get('energia_wh', 0.0), ck.get('segundos', 0.0)
        random.setstate(ck['rng_py']); np.random.set_state(ck['rng_np']); torch.set_rng_state(ck['rng_torch'])
        if dev == 'cuda' and ck.get('rng_cuda') is not None:
            torch.cuda.set_rng_state_all(ck['rng_cuda'])
        print(f'reanudando desde el paso {paso}')

    def guardar(ruta, solo_pesos=False):
        d = dict(modelo=modelo.state_dict(), cfg_modelo=cfg_m, paso=paso, mejor=mejor)
        if not solo_pesos:
            d.update(opt=opt.state_dict(), sch=sch.state_dict(), scaler=scaler.state_dict(), sin_mejora=sin_mejora,
                     energia_wh=energia_wh, segundos=t_previo + time.time() - t0,
                     rng_py=random.getstate(), rng_np=np.random.get_state(), rng_torch=torch.get_rng_state(),
                     rng_cuda=torch.cuda.get_rng_state_all() if dev == 'cuda' else None)
        tmp = str(ruta) + '.tmp'
        torch.save(d, tmp)
        import os; os.replace(tmp, ruta)

    B = cfg_e['batch']
    # generador propio: crear el iterador del DataLoader consume una semilla; con el generador global, reanudar
    # desfasaria el dropout y la aumentacion respecto de una corrida sin cortes (lo detecto la prueba de la fase 4)
    dl = DataLoader(ds, batch_size=B, sampler=DesdeIndice(paso * B), collate_fn=juntar,
                    generator=torch.Generator().manual_seed(cfg_e['semilla']),
                    num_workers=cfg_e['trabajadores'], persistent_workers=cfg_e['trabajadores'] > 0,
                    prefetch_factor=4 if cfg_e['trabajadores'] > 0 else None)
    f_met = open(carpeta / 'metricas.csv', 'a', newline='')
    w_met = csv.writer(f_met)
    f_ev = open(carpeta / 'evaluaciones.csv', 'a', newline='')
    w_ev = csv.writer(f_ev)
    if paso == 0:
        w_met.writerow(['paso', 'total', 'onset', 'frame', 'offset', 'velocidad', 'lr', 'mem_gb', 'pasos_s', 'potencia_w', 'energia_wh'])
        w_ev.writerow(['paso', 'f1_val', 'f1_val_otra_fuente', 'mejor', 'minutos'])
    t0 = time.time()
    t_ultimo, acum, n_acum = time.time(), {}, 0
    modelo.train()
    tope_min = cfg_e['minutos_max'] or float('inf')
    motivo = 'pasos_max'
    for lote in dl:
        if paso >= cfg_e['pasos_max']:
            break
        if (t_previo + time.time() - t0) / 60 >= tope_min:
            motivo = 'tiempo'
            break
        y = {k: lote[k].to(dev, non_blocking=True) for k in ('onset', 'frame', 'offset', 'velocidad', 'mascara_vel')}
        cqt = torch.cat([modelo.etapa_a(a[None].to(dev), sr) for a, sr in zip(lote['audio'], lote['sr'])])
        with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=amp):
            z = modelo.desde_cqt(cqt)
        p = perdidas(z, y, cfg_e['w_onset'])
        opt.zero_grad(set_to_none=True)
        scaler.scale(p['total']).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, cfg_e['recorte_grad'])
        scaler.step(opt); scaler.update(); sch.step()
        paso += 1
        for k, v in p.items():
            acum[k] = acum.get(k, 0.0) + v.item()
        n_acum += 1
        if paso % 50 == 0:
            dt = time.time() - t_ultimo
            w = potencia_gpu() if dev == 'cuda' else float('nan')
            if w == w:
                energia_wh += w * dt / 3600
            mem = torch.cuda.max_memory_allocated() / 1e9 if dev == 'cuda' else 0
            fila = [paso] + [round(acum[k] / n_acum, 5) for k in ('total', 'onset', 'frame', 'offset', 'velocidad')]
            fila += [sch.get_last_lr()[0], round(mem, 2), round(n_acum / dt, 3), w, round(energia_wh, 2)]
            w_met.writerow(fila); f_met.flush()
            print(f'[{nombre}] paso {paso}  perdida {fila[1]:.4f}  {n_acum / dt:.2f} pasos/s  mem {mem:.1f} GB', flush=True)
            acum, n_acum, t_ultimo = {}, 0, time.time()
        if paso % cfg_e['checkpoint_cada'] == 0:
            guardar(ck_ruta)
        if paso % cfg_e['evaluar_cada'] == 0:
            f1 = f1_validacion(modelo, val, cfg_e['umbral_eval'])
            f1_o = f1_validacion(modelo, val_otro, cfg_e['umbral_eval']) if val_otro is not None and len(val_otro) else ''
            if f1 > mejor:
                mejor, sin_mejora = f1, 0
                guardar(carpeta / 'mejor.pt', solo_pesos=True)
            else:
                sin_mejora += 1
            w_ev.writerow([paso, round(f1, 4), f1_o if f1_o == '' else round(f1_o, 4), round(mejor, 4),
                           round((t_previo + time.time() - t0) / 60, 1)]); f_ev.flush()
            print(f'[{nombre}] paso {paso}  F1 nota val {f1:.3f}  (otra fuente {f1_o})  mejor {mejor:.3f}', flush=True)
            guardar(ck_ruta)
            if sin_mejora >= cfg_e['paciencia']:
                motivo = 'parada_temprana'
                break
    # evaluacion final de la corrida, para no perder los pasos desde la ultima evaluacion
    if paso % cfg_e['evaluar_cada'] != 0 and len(val):
        f1 = f1_validacion(modelo, val, cfg_e['umbral_eval'])
        if f1 > mejor:
            mejor = f1
            guardar(carpeta / 'mejor.pt', solo_pesos=True)
        w_ev.writerow([paso, round(f1, 4), '', round(mejor, 4), round((t_previo + time.time() - t0) / 60, 1)]); f_ev.flush()
    guardar(ck_ruta)
    resumen = dict(nombre=nombre, pasos=paso, mejor_f1_val=mejor, motivo_fin=motivo,
                   minutos=round((t_previo + time.time() - t0) / 60, 1), energia_wh=round(energia_wh, 1))
    json.dump(resumen, open(carpeta / 'resumen.json', 'w'), indent=1)
    print(resumen)
    return modelo, resumen


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--nombre', required=True)
    ap.add_argument('--fuentes', default='maestro', choices=['maestro', 'propio', 'mezcla'])
    ap.add_argument('--desde')
    ap.add_argument('--lr', type=float)
    ap.add_argument('--minutos', type=float)
    ap.add_argument('--pasos', type=int)
    ap.add_argument('--set', action='append')
    a = ap.parse_args()
    entrenar(a.nombre, a.fuentes, a.desde, a.lr, a.minutos, a.set, a.pasos)
