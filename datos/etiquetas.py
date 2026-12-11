"""Fase 2: de notas a las 4 matrices de etiquetas [T, 88] a 50 fps, y el dataset de fragmentos para entrenar.

El frame i esta centrado en el tiempo i / 50 s, igual que la CQT de la etapa A (que centra sus ventanas).
- frame:     1 desde el frame del inicio hasta antes del frame del fin (al menos 1 frame)
- onset:     etiqueta suave de Kong, g(d) = max(0, 1 - |d| / (J * 0.02 s)), d = centro del frame - inicio
- offset:    lo mismo sobre el fin
- velocidad: velocidad / 127 en el frame mas cercano al inicio, con su mascara
"""
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from torch.utils.data import Dataset

FPS = 50
NOTA_MIN = 21


def etiquetas(notas, T, J=3, suaves=True, fps=FPS):
    """notas [n, 4] en segundos (relativas al inicio del fragmento) -> dict de matrices float32 [T, 88]"""
    on = np.zeros((T, 88), np.float32)
    fr = np.zeros_like(on); off = np.zeros_like(on); vel = np.zeros_like(on); mask = np.zeros_like(on)
    for p, a, b, v in notas:
        k = int(p) - NOTA_MIN
        if not 0 <= k < 88 or b < 0 or a >= T / fps:
            continue
        ia, ib = int(round(a * fps)), int(round(b * fps))
        fr[max(ia, 0):min(max(ib, ia + 1), T), k] = 1
        for tiempo, M in ((a, on), (b, off)):
            c = int(round(tiempo * fps))
            if suaves:
                for i in range(c - J, c + J + 1):
                    if 0 <= i < T:
                        M[i, k] = max(M[i, k], max(0.0, 1 - abs(i / fps - tiempo) / (J / fps)))
            elif 0 <= c < T:
                M[c, k] = 1
        if 0 <= ia < T:
            vel[ia, k] = v / 127
            mask[ia, k] = 1
    return dict(onset=on, frame=fr, offset=off, velocidad=vel, mascara_vel=mask)


class Fragmentos(Dataset):
    """Fragmentos de `segundos` de audio a su tasa original, con sus etiquetas.
    Cada audio se elige con probabilidad proporcional a su duracion; un fragmento siempre tiene al menos una nota.
    El inicio del fragmento cae en la grilla de 20 ms, asi las etiquetas quedan alineadas con la CQT."""
    def __init__(self, filas, raiz, segundos=20.0, J=3, suaves=True, largo=10 ** 7, semilla=42, sin_vel=()):
        self.f = filas.reset_index(drop=True)
        self.raiz, self.W, self.J, self.suaves, self.largo, self.semilla = raiz, int(segundos * FPS), J, suaves, largo, semilla
        self.notas = [np.load(raiz / n) for n in self.f.notas]
        p = self.f.duracion_s.values
        self.p = p / p.sum()
        self.sin_vel = set(sin_vel)          # fuentes con velocidades constantes -> mascara en cero

    def __len__(self):
        return self.largo

    def __getitem__(self, idx):
        rng = np.random.default_rng((self.semilla, idx))
        for _ in range(50):
            i = rng.choice(len(self.f), p=self.p)
            r = self.f.loc[i]
            paso = int(r.sr) // FPS                          # muestras por frame a la tasa original
            frames_tot = int(r.duracion_s * FPS)
            f0 = int(rng.integers(0, max(1, frames_tot - self.W)))
            t0 = f0 / FPS
            n = self.notas[i]
            n = n[(n[:, 2] > t0) & (n[:, 1] < t0 + self.W / FPS)].copy()
            if len(n):
                break
        n[:, 1:3] -= t0
        x, _ = sf.read(self.raiz / r.audio, start=f0 * paso, frames=self.W * paso, dtype='float32', always_2d=True)
        x = x.T
        if x.shape[1] < self.W * paso:
            x = np.pad(x, ((0, 0), (0, self.W * paso - x.shape[1])))
        e = etiquetas(n, self.W, self.J, self.suaves)
        if r.fuente in self.sin_vel:
            e['mascara_vel'][:] = 0
        return dict(audio=torch.from_numpy(x), sr=int(r.sr), **{k: torch.from_numpy(v) for k, v in e.items()})


def juntar(lote):
    """collate: los audios pueden tener tasas distintas, por eso van en lista"""
    out = {'audio': [b['audio'] for b in lote], 'sr': [b['sr'] for b in lote]}
    for k in ('onset', 'frame', 'offset', 'velocidad', 'mascara_vel'):
        out[k] = torch.stack([b[k] for b in lote])
    return out


def leer_particion(raiz, splits, fuentes=None):
    """Lee particion.csv. Prueba solo se puede pedir en la fase 9 (ver evaluacion/evaluacion_final.py)."""
    df = pd.read_csv(raiz / 'particion.csv')
    df = df[df.split.isin(splits)]
    if fuentes:
        df = df[df.fuente.isin(fuentes)]
    return df.reset_index(drop=True)
