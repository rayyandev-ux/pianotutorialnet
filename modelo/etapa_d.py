"""Etapa D: decodificador. De probabilidades [T, 88] a notas [N, 4] = (tecla 21-108, inicio s, fin s, velocidad).
Sin parametros y sin gradiente. Picos de onset con MaxPool (CenterNet) y tiempo fino con la formula de Kong."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def picos(p, umbral):
    """p [T, 88] -> mascara booleana de maximos locales en el tiempo (k=3) que pasan el umbral"""
    m = F.max_pool1d(p.T[None], 3, stride=1, padding=1)[0].T
    pk = (p >= umbral) & (p == m)
    # meseta: dos frames seguidos iguales -> queda solo el primero
    pk[1:] &= ~pk[:-1]
    return pk


def desplazamiento_kong(p, t, k):
    """Correccion sub-frame (en frames) del pico en el frame t de la tecla k (Kong et al., 2021)."""
    T = p.shape[0]
    if t == 0 or t == T - 1:
        return 0.0
    a, b, c = float(p[t - 1, k]), float(p[t, k]), float(p[t + 1, k])
    if c > a:
        return 0.5 * (c - a) / (b - a) if b > a else 0.0
    if a > c:
        return -0.5 * (a - c) / (b - c) if b > c else 0.0
    return 0.0


class EtapaD(nn.Module):
    def __init__(self, fps=50, umbrales=None):
        super().__init__()
        self.fps = fps
        u = umbrales or {}
        self.on, self.fr, self.off = u.get('onset', 0.4), u.get('frame', 0.4), u.get('offset', 0.4)
        self.usar_offset = u.get('usar_offset', True)

    def fijar_umbrales(self, onset=None, frame=None, offset=None, usar_offset=None):
        self.on = self.on if onset is None else onset
        self.fr = self.fr if frame is None else frame
        self.off = self.off if offset is None else offset
        self.usar_offset = self.usar_offset if usar_offset is None else usar_offset

    @torch.no_grad()
    def forward(self, p_on, p_fr, p_off, p_vel):
        """probabilidades [T, 88] (ya con sigmoide) -> tensor [N, 4]"""
        p_on, p_fr, p_off, p_vel = [x.float().cpu() for x in (p_on, p_fr, p_off, p_vel)]
        T = p_on.shape[0]
        pk_on = picos(p_on, self.on).numpy()
        pk_off = picos(p_off, self.off).numpy() if self.usar_offset else np.zeros_like(pk_on)
        fr = (p_fr >= self.fr).numpy()
        notas = []
        for k in range(88):
            inicios = np.flatnonzero(pk_on[:, k])
            for i, t in enumerate(inicios):
                sig = inicios[i + 1] if i + 1 < len(inicios) else T
                fin_t, fin_fino = sig, None
                for j in range(t + 1, sig):
                    if pk_off[j, k]:
                        fin_t, fin_fino = j, j + desplazamiento_kong(p_off, j, k)
                        break
                    if not fr[j, k]:
                        fin_t = j
                        break
                ini = (t + desplazamiento_kong(p_on, t, k)) / self.fps
                fin = (fin_fino if fin_fino is not None else fin_t) / self.fps
                fin = max(fin, ini + 1 / self.fps)
                notas.append((k + 21, ini, fin, round(127 * float(p_vel[t, k]))))
        if not notas:
            return torch.zeros(0, 4)
        n = torch.tensor(notas, dtype=torch.float64)
        return n[torch.argsort(n[:, 1])]
