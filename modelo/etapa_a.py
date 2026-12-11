"""Etapa A: de la onda a la log-CQT estandarizada. Sin parametros entrenables.

Entrada: onda [B, C, N] a cualquier tasa (16, 22.05, 44.1 o 48 kHz).
Salida:  log-CQT estandarizada [B, 1, 352, T], un frame cada 20 ms (T = (N' - 1) // 320 + 1, N' = muestras a 16 kHz).
Todo va como register_buffer y en float32, aunque el resto de la red use precision mixta.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TASAS = (16000, 22050, 44100, 48000)


# ---------------------------------------------------------------- A2: remuestreo
def nucleo_sinc(orig, nueva, ancho_filtro=16, rolloff=0.945, beta=14.769656459379492):
    """Nucleos sinc de banda limitada con ventana Kaiser (mismo metodo que torchaudio.functional.resample).
    Devuelve (nucleos [nueva', 1, L], ancho, orig', nueva') con orig' y nueva' ya divididos por el mcd."""
    g = math.gcd(orig, nueva)
    orig, nueva = orig // g, nueva // g
    base = min(orig, nueva) * rolloff
    ancho = math.ceil(ancho_filtro * orig / base)
    idx = torch.arange(-ancho, ancho + orig, dtype=torch.float64)[None, None] / orig
    t = torch.arange(0, -nueva, -1, dtype=torch.float64)[:, None, None] / nueva + idx
    t = (t * base).clamp(-ancho_filtro, ancho_filtro)
    ventana = torch.i0(beta * torch.sqrt(1 - (t / ancho_filtro) ** 2)) / torch.i0(torch.tensor(beta, dtype=torch.float64))
    t = t * math.pi
    sinc = torch.where(t == 0, torch.ones_like(t), torch.sin(t) / t)
    return (sinc * ventana * base / orig).float(), ancho, orig, nueva


class Remuestreo(nn.Module):
    def __init__(self, destino=16000, tasas=TASAS):
        super().__init__()
        self.destino = destino
        self.info = {}
        for sr in tasas:
            if sr == destino:
                continue
            k, ancho, o, n = nucleo_sinc(sr, destino)
            self.register_buffer(f'k_{sr}', k, persistent=False)
            self.info[sr] = (ancho, o, n)

    def forward(self, x, sr):                         # x [B, 1, N]
        if sr == self.destino:
            return x
        if sr not in self.info:
            raise ValueError(f'tasa {sr} no soportada; usar {TASAS}')
        ancho, o, n = self.info[sr]
        B, _, N = x.shape
        y = F.conv1d(F.pad(x, (ancho, ancho + o)), getattr(self, f'k_{sr}'), stride=o)   # [B, n, L]
        y = y.transpose(1, 2).reshape(B, 1, -1)
        return y[..., :math.ceil(n * N / o)]


# ---------------------------------------------------------------- A3: aumentacion
def ruido_color(B, N, alfa, dev, gen):
    """ruido 1/f^alfa con potencia 1"""
    W = torch.fft.rfft(torch.randn(B, N, device=dev, generator=gen))
    f = torch.arange(W.shape[1], device=dev).clamp(min=1).float()
    n = torch.fft.irfft(W / f ** (alfa / 2), n=N)
    return n / n.pow(2).mean(1, keepdim=True).sqrt().clamp(min=1e-8)


class Aumentacion(nn.Module):
    """Ganancia, ruido de fondo 1/f^a y reverberacion sintetica, sobre la onda a 16 kHz. Nada mueve las notas."""
    def __init__(self, cfg, sr=16000):
        super().__init__()
        self.c, self.sr = cfg, sr

    def forward(self, w, gen=None, forzar=False):     # w [B, 1, N]
        c = self.c
        x = w[:, 0]
        B, N = x.shape
        dev = x.device
        u = lambda *s: torch.rand(*s, device=dev, generator=gen)
        p = (lambda k: 1.0) if forzar else (lambda k: c[k])
        rango = lambda r, *s: r[0] + (r[1] - r[0]) * u(*s)
        # reverberacion: respuesta al impulso = ruido que cae exponencialmente segun RT60
        m = u(B) < p('p_reverb')
        if m.any():
            L = int(0.6 * self.sr * c['reverb_rt60'][1] / 0.8)
            t = torch.arange(L, device=dev) / self.sr
            rt60 = rango(c['reverb_rt60'], B, 1)
            ir = torch.randn(B, L, device=dev, generator=gen) * torch.exp(-6.9 * t / rt60)
            ir = ir / ir.norm(dim=1, keepdim=True)
            nf = N + L - 1
            hum = torch.fft.irfft(torch.fft.rfft(x, nf) * torch.fft.rfft(ir, nf), nf)[:, :N]
            hum = hum * (x.std(1, keepdim=True) / (hum.std(1, keepdim=True) + 1e-8))
            mez = rango(c['reverb_mezcla'], B, 1)
            x = torch.where(m[:, None], (1 - mez) * x + mez * hum, x)
        # ruido de fondo con SNR entre 10 y 35 dB
        m = u(B) < p('p_ruido')
        if m.any():
            snr = rango(c['ruido_snr_db'], B, 1)
            alfa = rango(c['ruido_alfa'], B, 1)
            rms = x.pow(2).mean(1, keepdim=True).sqrt() + 1e-4
            x = torch.where(m[:, None], x + ruido_color(B, N, alfa, dev, gen) * rms / 10 ** (snr / 20), x)
        # ganancia
        m = u(B) < p('p_ganancia')
        db = rango(c['ganancia_db'], B, 1)
        x = torch.where(m[:, None], x * 10 ** (db / 20), x)
        # control de saturacion, siempre
        x = x / x.abs().amax(1, keepdim=True).clamp(min=1.0)
        return x[:, None]


# ---------------------------------------------------------------- A4: CQT como convolucion
class CQT(nn.Module):
    """CQT con nucleos fijos (estilo nnAudio CQT1992v2): un nucleo complejo por banda, de largo Q*sr/f.
    Las bandas se agrupan por octava para que las agudas no paguen el largo de las graves.
    Frame i centrado en la muestra i*salto, igual que las etiquetas."""
    def __init__(self, sr=16000, salto=320, bandas=352, por_octava=48, fmin=27.5):
        super().__init__()
        self.salto, self.bandas = salto, bandas
        Q = 1 / (2 ** (1 / por_octava) - 1)
        freqs = fmin * 2 ** (np.arange(bandas) / por_octava)
        largos = np.ceil(Q * sr / freqs).astype(int)
        self.grupos = []
        for g, ini in enumerate(range(0, bandas, por_octava)):
            sel = np.arange(ini, min(ini + por_octava, bandas))
            L = int(largos[sel].max()) | 1                # impar: el centro cae en una muestra
            k = np.zeros((2 * len(sel), 1, L), np.float32)
            for j, b in enumerate(sel):
                l = int(largos[b])
                n = np.arange(l) - (l - 1) / 2
                ven = np.hanning(l)
                ven = ven / ven.sum()
                a = (L - l) // 2
                k[j, 0, a:a + l] = ven * np.cos(2 * np.pi * freqs[b] * n / sr)
                k[len(sel) + j, 0, a:a + l] = ven * np.sin(2 * np.pi * freqs[b] * n / sr)
            self.register_buffer(f'k{g}', torch.from_numpy(k), persistent=False)
            self.grupos.append((f'k{g}', len(sel), L))
        self.register_buffer('frecuencias', torch.tensor(freqs, dtype=torch.float32), persistent=False)

    def forward(self, x):                             # x [B, 1, N] -> magnitud [B, 1, bandas, T]
        salida = []
        for nombre, n, L in self.grupos:
            y = F.conv1d(F.pad(x, (L // 2, L // 2)), getattr(self, nombre), stride=self.salto)
            salida.append(torch.sqrt(y[:, :n] ** 2 + y[:, n:] ** 2 + 1e-12))
        return torch.cat(salida, 1)[:, None]


def n_frames(n_muestras_16k, salto=320):
    return (n_muestras_16k - 1) // salto + 1


# ---------------------------------------------------------------- Etapa A completa
class EtapaA(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.sr = cfg['sr']
        self.eps = cfg['log_eps']
        self.remuestreo = Remuestreo(self.sr)
        self.aumentacion = Aumentacion(cfg['aumentacion'], self.sr)
        self.cqt = CQT(self.sr, cfg['salto'], cfg['cqt_bandas'], cfg['cqt_bandas_octava'], cfg['cqt_fmin'])
        # A6: se llenan en la fase 1 con los audios de entrenamiento (datos/normalizacion.py)
        self.register_buffer('media', torch.tensor(0.0))
        self.register_buffer('desviacion', torch.tensor(1.0))

    def a_16k(self, x, sr):
        """A1 + A2"""
        x = x.float()
        if x.dim() == 2:
            x = x[:, None]
        return self.remuestreo(x.mean(1, keepdim=True), sr)

    def log_cqt(self, w16):
        """A4 + A5 sobre la onda a 16 kHz"""
        return torch.log(self.cqt(w16) + self.eps)

    def forward(self, x, sr, gen=None):
        with torch.autocast(device_type=x.device.type, enabled=False):
            w = self.a_16k(x, sr)
            if self.training:
                w = self.aumentacion(w, gen)
            return (self.log_cqt(w) - self.media) / self.desviacion
