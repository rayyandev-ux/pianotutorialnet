"""Fase 0: seleccion, descarga, limpieza y particion. Uso: python -m datos.preparar

Deja en config/datos.yaml:raiz_datos los audios (WAV mono 16 bits a su tasa original), las notas limpias (.npy)
y particion.csv. Resumen en runs/fase0/resumen.json."""
import hashlib
import io
import json
import os
import subprocess
import threading
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pretty_midi
import soundfile as sf
import torch

from util import RAIZ, cargar_config, ruta_datos
from .notas import notas_de_midi, limpiar
from . import melodias as M


class ArchivoRemoto(io.RawIOBase):
    """Permite que zipfile lea el zip de 101 GB de MAESTRO por internet pidiendo solo rangos de bytes."""
    def __init__(self, url):
        self.url, self.pos = url, 0
        self.size = int(urllib.request.urlopen(urllib.request.Request(url, method='HEAD')).headers['Content-Length'])
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos
    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b''
        fin = min(self.pos + n, self.size) - 1
        for intento in range(6):
            try:
                req = urllib.request.Request(self.url, headers={'Range': f'bytes={self.pos}-{fin}'})
                d = urllib.request.urlopen(req, timeout=120).read()
                break
            except Exception as e:
                print('reintentando', e); time.sleep(3 * (intento + 1))
        else:
            raise IOError('no se pudo leer ' + self.url)
        self.pos += len(d)
        return d
    def readinto(self, b):
        d = self.read(len(b)); b[:len(d)] = d
        return len(d)


def elegir(meta, split, minutos, max_dur, semilla):
    """Mismo criterio que la Unidad I: barajar con la semilla y sumar hasta llegar a los minutos."""
    m = meta[(meta.split == split) & (meta.duration <= max_dur)].sample(frac=1, random_state=semilla)
    sel, tot = [], 0
    for i, r in m.iterrows():
        if tot >= minutos * 60:
            break
        sel.append(i); tot += r.duration
    return meta.loc[sel]


def maestro(cfg, raiz):
    base = cfg['maestro_base']
    dm = raiz / 'maestro'
    (dm / 'audio').mkdir(parents=True, exist_ok=True)
    (dm / 'midi').mkdir(parents=True, exist_ok=True)
    for f in ['maestro-v3.0.0.csv', 'maestro-v3.0.0-midi.zip']:
        if not (dm / f).exists():
            urllib.request.urlretrieve(base + f, dm / f)
    meta = pd.read_csv(dm / 'maestro-v3.0.0.csv')
    s = cfg['semilla']
    sub = pd.concat([elegir(meta, 'train', cfg['maestro_horas_train'] * 60, cfg['maestro_max_dur_s'], s),
                     elegir(meta, 'validation', cfg['maestro_min_val'], cfg['maestro_max_dur_s'], s),
                     elegir(meta, 'test', cfg['maestro_min_test'], cfg['maestro_max_dur_s'], s)])
    # MAESTRO tiene unas pocas obras en mas de un split oficial: se sacan de train si estan en validacion o prueba
    otras = set(sub[sub.split != 'train'].canonical_title)
    quitadas = int(((sub.split == 'train') & sub.canonical_title.isin(otras)).sum())
    sub = sub[~((sub.split == 'train') & sub.canonical_title.isin(otras))]
    print('interpretaciones de train quitadas por compartir obra con validacion/prueba:', quitadas)
    maestro.quitadas = quitadas
    zmidi = zipfile.ZipFile(dm / 'maestro-v3.0.0-midi.zip')
    ruta_midi = {n.split('maestro-v3.0.0/')[-1]: n for n in zmidi.namelist() if n.endswith('.midi')}
    local = threading.local()

    def zip_remoto():
        if not hasattr(local, 'z'):
            local.z = zipfile.ZipFile(ArchivoRemoto(base + 'maestro-v3.0.0.zip'))
            local.rutas = {n.split('maestro-v3.0.0/')[-1]: n for n in local.z.namelist() if n.endswith('.wav')}
        return local.z, local.rutas

    def bajar(r):
        id_ = 'mae_' + Path(r.audio_filename).stem
        wav = dm / 'audio' / f'{id_}.wav'
        md5_f = wav.with_suffix('.md5')
        if not wav.exists():
            z, rutas = zip_remoto()
            b = z.read(rutas[r.audio_filename])
            x, sr = sf.read(io.BytesIO(b), dtype='int16')
            if x.ndim > 1:
                x = x.astype(np.int32).mean(1).round().astype(np.int16)      # estereo -> mono, sin remuestrear
            sf.write(wav, x, sr, subtype='PCM_16')
            md5_f.write_text(hashlib.md5(b).hexdigest())
        return id_, wav

    t0 = time.time()
    filas = []
    with ThreadPoolExecutor(cfg['hilos_descarga']) as ex:
        for k, ((id_, wav), (_, r)) in enumerate(zip(ex.map(bajar, [r for _, r in sub.iterrows()]), sub.iterrows())):
            mid = dm / 'midi' / f'{id_}.midi'
            if not mid.exists():
                mid.write_bytes(zmidi.read(ruta_midi[r.midi_filename]))
            info = sf.info(wav)
            filas.append(dict(id=id_, fuente='maestro', split=r.split, obra_o_melodia=r.canonical_title,
                              tipo=r.canonical_composer, piano='Yamaha Disklavier', version='real',
                              audio=str(wav.relative_to(raiz)), midi=str(mid.relative_to(raiz)),
                              duracion_s=info.frames / info.samplerate, sr=info.samplerate,
                              md5=(wav.with_suffix('.md5')).read_text()))
            if (k + 1) % 20 == 0:
                print(f'MAESTRO {k + 1}/{len(sub)}  {time.time() - t0:.0f} s', flush=True)
    return filas


SONIDOS = [('FluidR3_GM.sf2', 0, 'piano de cola'), ('FluidR3_GM.sf2', 1, 'piano brillante'),
           ('FluidR3_GM.sf2', 2, 'piano electrico de cola'), ('TimGM6mb.sf2', 0, 'piano TimGM6mb')]


def propio(cfg, raiz):
    from modelo.etapa_a import Aumentacion
    dp = raiz / 'propio'
    (dp / 'audio').mkdir(parents=True, exist_ok=True)
    (dp / 'midi').mkdir(parents=True, exist_ok=True)
    sf2 = {os.path.basename(p): p for p in map(str, Path('/usr/share/sounds').rglob('*.sf2'))}
    aum = Aumentacion(cargar_config('modelo')['aumentacion'], cfg['sr_propio'])
    val = [v.lower() for v in cfg['propio_validacion']]
    pru = [v.lower() for v in cfg['propio_prueba']]
    split_de = lambda nom: ('validation' if any(nom.lower().startswith(v) for v in val)
                            else 'test' if any(nom.lower().startswith(v) for v in pru) else 'train')
    filas = []
    for m in M.melodias:
        split = split_de(m['nombre'])
        for s, (fsf2, prog, nombre_sonido) in enumerate(SONIDOS):
            pm = M.a_pretty_midi(m, prog)
            base = f"pro_m{m['id']:02d}_s{s}"
            mid = dp / 'midi' / f'{base}.mid'
            pm.write(str(mid))
            limpia = dp / 'audio' / f'{base}_limpia.wav'
            if not limpia.exists():
                subprocess.run(['fluidsynth', '-ni', '-R', '0', '-C', '0', '-g', '0.6', '-r', str(cfg['sr_propio']),
                                '-F', str(limpia), sf2[fsf2], str(mid)], capture_output=True, check=True)
                x, sr = sf.read(limpia, dtype='float32')
                sf.write(limpia, x.mean(1) if x.ndim > 1 else x, sr, subtype='PCM_16')
            x, sr = sf.read(limpia, dtype='float32')
            degr = dp / 'audio' / f'{base}_degradada.wav'
            if not degr.exists():
                g = torch.Generator().manual_seed(m['id'] * 10 + s)          # semilla fija por audio
                xd = aum(torch.from_numpy(x)[None, None], gen=g, forzar=True)[0, 0].numpy()
                sf.write(degr, xd, sr, subtype='PCM_16')
            for version, wav in (('limpia', limpia), ('degradada', degr)):
                filas.append(dict(id=f'{base}_{version}', fuente='propio', split=split, obra_o_melodia=m['nombre'],
                                  tipo=m['fuente'], piano=nombre_sonido, version=version,
                                  audio=str(wav.relative_to(raiz)), midi=str(mid.relative_to(raiz)),
                                  duracion_s=len(x) / sr, sr=sr, md5=hashlib.md5(sf.read(wav, dtype='int16')[0].tobytes()).hexdigest()))
    return filas


def main():
    cfg = cargar_config('datos')
    raiz = ruta_datos()
    (raiz / 'notas').mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    filas = maestro(cfg, raiz) + propio(cfg, raiz)
    df = pd.DataFrame(filas)
    # limpieza de notas
    rep = {'fuera_rango': 0, 'dur_cero': 0, 'midi_mas_largo': 0, 'despues_del_final': 0, 'recortadas': 0,
           'cortadas_por_repeticion': 0}
    vel_propio = []
    for i, r in df.iterrows():
        pm = pretty_midi.PrettyMIDI(str(raiz / r.midi))
        n, cortadas = notas_de_midi(pm, usar_pedal=True)
        n, rp = limpiar(n, r.duracion_s)
        for k, v in rp.items():
            rep[k] += int(v)
        rep['cortadas_por_repeticion'] += cortadas
        np.save(raiz / 'notas' / f'{r.id}.npy', n)
        df.loc[i, 'notas'] = f'notas/{r.id}.npy'
        df.loc[i, 'n_notas'] = len(n)
        if r.fuente == 'propio' and r.split == 'train':
            vel_propio.append(n[:, 3])
    dup = int(df.md5.duplicated().sum())
    df = df.drop_duplicates('md5')
    df.to_csv(raiz / 'particion.csv', index=False)
    v = np.concatenate(vel_propio)
    horas = (df.groupby(['fuente', 'split']).duracion_s.sum() / 3600).round(2)
    resumen = dict(horas_por_fuente_y_split={f'{a}/{b}': float(h) for (a, b), h in horas.items()},
                   audios_por_fuente_y_split={f'{a}/{b}': int(n) for (a, b), n in df.groupby(['fuente', 'split']).size().items()},
                   limpieza=rep, duplicados_md5=dup, maestro_train_quitadas_por_obra=getattr(maestro, 'quitadas', None),
                   velocidades_propio=dict(min=int(v.min()), max=int(v.max()), distintas=int(len(np.unique(v))),
                                           variadas=bool(len(np.unique(v)) > 1)),
                   tasas=df.sr.value_counts().to_dict(), minutos=round((time.time() - t0) / 60, 1))
    (RAIZ / 'runs' / 'fase0').mkdir(parents=True, exist_ok=True)
    with open(RAIZ / 'runs' / 'fase0' / 'resumen.json', 'w') as f:
        json.dump(resumen, f, indent=1, ensure_ascii=False, default=str)
    print(json.dumps(resumen, indent=1, ensure_ascii=False, default=str))


if __name__ == '__main__':
    main()
