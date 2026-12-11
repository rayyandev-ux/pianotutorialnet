"""PianoTutorialNet: une las etapas.

Entrenamiento: onda -> A (con aumentacion) -> B (2 ramas) -> C (4 cabezas) -> logits [B, T, 88] x 4.
Inferencia:    onda -> A -> B -> C -> sigmoide -> D (notas) -> E (bloques de video).
Solo B y C tienen pesos entrenables.
"""
import numpy as np
import torch
import torch.nn as nn

from .etapa_a import EtapaA, n_frames
from .etapa_b import Rama
from .etapa_c import Cabeza
from .etapa_d import EtapaD
from .etapa_e import EtapaE

SALIDAS = ('onset', 'frame', 'offset', 'velocidad')


class PianoTutorialNet(nn.Module):
    def __init__(self, cfg, cfg_render=None, umbrales=None):
        super().__init__()
        self.cfg = cfg
        self.salto, self.sr = cfg['salto'], cfg['sr']
        self.fps = self.sr / self.salto
        self.etapa_a = EtapaA(cfg)
        self.rama_onset = Rama(cfg)
        self.rama_frame = Rama(cfg)
        c, u, d = cfg['canales'], cfg['lstm_unidades'], cfg['dropout_c']
        self.usa_prediccion = cfg['entrada_onset_a_frame'] == 'prediccion'
        extra = 1 if self.usa_prediccion else c
        self.cabezas = nn.ModuleDict({'onset': Cabeza(c, u, d)})
        for k in ('frame', 'offset', 'velocidad'):
            self.cabezas[k] = Cabeza(c + extra, u, d)
        self.etapa_d = EtapaD(self.fps, umbrales)
        self.etapa_e = EtapaE(cfg_render) if cfg_render else None

    # ------------------------------------------------------------ B + C
    def desde_cqt(self, x):
        """log-CQT estandarizada [B, 1, 352, T] -> dict de logits [B, T, 88]"""
        f_on = self.rama_onset(x)                                   # [B, c, 88, T]
        f_fr = self.rama_frame(x)
        z = {'onset': self.cabezas['onset'](f_on)}
        if self.usa_prediccion:
            extra = torch.sigmoid(z['onset']).detach().transpose(1, 2)[:, None]   # [B, 1, 88, T]
        else:
            extra = f_on.detach()
        f = torch.cat([f_fr, extra.to(f_fr.dtype)], 1)
        for k in ('frame', 'offset', 'velocidad'):
            z[k] = self.cabezas[k](f)
        return z

    def forward(self, x, sr, gen=None):
        """x [B, C, N] a la tasa sr -> logits"""
        return self.desde_cqt(self.etapa_a(x, sr, gen))

    # ------------------------------------------------------------ inferencia por trozos
    @torch.no_grad()
    def probabilidades(self, onda, sr, trozo_s=20.0, margen_s=3.0):
        """onda [C, N] o [N] (un solo audio, cualquier duracion) -> dict de probabilidades [T, 88] en CPU.
        Se procesa en trozos de 20 s que se solapan; de cada trozo se guarda solo el centro (se tiran 3 s
        de cada borde, salvo al inicio y al final), asi ninguna nota se corta en un borde."""
        self.eval()
        dev = next(self.parameters()).device
        onda = torch.as_tensor(onda, dtype=torch.float32)
        if onda.dim() == 1:
            onda = onda[None]
        paso_orig = self.salto * sr // self.sr                       # muestras originales por frame (882 a 44,1 kHz)
        assert paso_orig * self.sr == self.salto * sr, 'tasa no compatible con el salto de 20 ms'
        N = onda.shape[-1]
        T = n_frames(int(np.ceil(N * self.sr / sr)), self.salto)
        W, m = int(trozo_s * self.fps), int(margen_s * self.fps)
        salida = {k: torch.zeros(T, 88) for k in SALIDAS}
        f0 = 0
        while True:
            seg = onda[:, f0 * paso_orig:(f0 + W) * paso_orig]
            if seg.shape[-1] < W * paso_orig:
                seg = torch.nn.functional.pad(seg, (0, W * paso_orig - seg.shape[-1]))
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == 'cuda'):
                z = self(seg[None].to(dev), sr)
            ultimo = f0 + W >= T
            a = 0 if f0 == 0 else m
            b = W if ultimo else W - m
            for k in SALIDAS:
                p = torch.sigmoid(z[k][0].float()).cpu()
                salida[k][f0 + a:min(f0 + b, T)] = p[a:min(b, T - f0)]
            if ultimo:
                break
            f0 += W - 2 * m
        return salida

    @torch.no_grad()
    def transcribir(self, onda, sr, **kw):
        """onda -> notas [N, 4] = (tecla, inicio s, fin s, velocidad)"""
        p = self.probabilidades(onda, sr, **kw)
        return self.etapa_d(p['onset'], p['frame'], p['offset'], p['velocidad'])

    def video(self, notas, duracion_s):
        """notas -> generador de bloques de 1 s de video"""
        return self.etapa_e.bloques(notas.numpy() if torch.is_tensor(notas) else notas, duracion_s)


def contar_parametros(modelo):
    return sum(p.numel() for p in modelo.parameters() if p.requires_grad)
