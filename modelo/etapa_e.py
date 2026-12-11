"""Etapa E: render. De notas [N, 4] a frames de video uint8, entregados en bloques de 1 s [fps, alto, ancho, 3].
Sin parametros. Nunca arma el video completo en memoria."""
import math

import numpy as np
import torch.nn as nn

BLANCAS_PC = {0, 2, 4, 5, 7, 9, 11}


def geometria_teclado(ancho):
    """x0, x1 (px) y si es negra, para las 88 teclas (MIDI 21..108)"""
    n_blancas = sum(1 for p in range(21, 109) if p % 12 in BLANCAS_PC)       # 52
    wb = ancho / n_blancas
    geo, w = {}, 0
    for p in range(21, 109):
        if p % 12 in BLANCAS_PC:
            geo[p] = (w * wb, (w + 1) * wb, False)
            w += 1
        else:
            borde = w * wb                                   # borde derecho de la blanca de abajo
            geo[p] = (borde - 0.3 * wb, borde + 0.3 * wb, True)
    return geo


class EtapaE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.W, self.H, self.fps = cfg['ancho'], cfg['alto'], cfg['fps']
        self.hk = cfg['alto_teclado']
        self.y_kb = self.H - self.hk                         # linea donde la barra toca el teclado
        self.v = self.y_kb / cfg['segundos_visibles']        # px por segundo
        self.S = cfg['segundos_visibles']
        self.fondo = np.array(cfg['fondo'], np.float32)
        self.color = np.array(cfg['color_barra'], np.float32)
        self.color_act = np.array(cfg['color_tecla_activa'], np.uint8)
        self.geo = geometria_teclado(self.W)
        # mapa de teclas: a que tecla pertenece cada pixel del teclado (-1 = borde)
        mapa = np.full((self.hk, self.W), -1, np.int16)
        teclado = np.zeros((self.hk, self.W, 3), np.uint8)
        for p, (x0, x1, negra) in self.geo.items():
            if not negra:
                a, b = int(round(x0)) + 1, int(round(x1)) - 1
                mapa[:, a:b] = p
                teclado[:, a:b] = 235
        for p, (x0, x1, negra) in self.geo.items():
            if negra:
                a, b = int(round(x0)), int(round(x1))
                mapa[:int(self.hk * 0.62), a:b] = p
                teclado[:int(self.hk * 0.62), a:b] = 25
        self.mapa, self.teclado = mapa, teclado

    def frame(self, notas, t):
        img = np.empty((self.H, self.W, 3), np.uint8)
        img[:self.y_kb] = self.fondo.astype(np.uint8)
        visibles = notas[(notas[:, 1] <= t + self.S) & (notas[:, 2] >= t)]
        # primero blancas y despues negras, para que las negras queden encima
        for negras in (False, True):
            for p, t0, t1, vel in visibles:
                x0, x1, negra = self.geo[int(p)]
                if negra != negras:
                    continue
                y_ini = self.y_kb - (t0 - t) * self.v            # base de la barra (inicio de la nota)
                y_fin = self.y_kb - (t1 - t) * self.v            # tope de la barra (fin de la nota)
                a, b = max(0, int(math.floor(y_fin))), min(self.y_kb, int(math.ceil(y_ini)))
                if b <= a:
                    continue
                alfa = 0.35 + 0.65 * float(vel) / 127
                col = (alfa * self.color + (1 - alfa) * self.fondo).astype(np.uint8)
                img[a:b, int(round(x0)) + 1:int(round(x1)) - 1] = col
        tec = self.teclado.copy()
        activas = visibles[(visibles[:, 1] <= t) & (visibles[:, 2] > t), 0].astype(np.int16)
        if len(activas):
            tec[np.isin(self.mapa, activas)] = self.color_act
        img[self.y_kb:] = tec
        return img

    def bloques(self, notas, duracion_s):
        """generador de bloques de 1 s: uint8 [<=fps, H, W, 3]"""
        notas = np.asarray(notas, dtype=np.float64).reshape(-1, 4)
        total = int(math.ceil(duracion_s * self.fps))
        for ini in range(0, total, self.fps):
            yield np.stack([self.frame(notas, i / self.fps) for i in range(ini, min(ini + self.fps, total))])
