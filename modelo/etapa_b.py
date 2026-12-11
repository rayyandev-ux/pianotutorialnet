"""Etapa B: CNN acustica (una rama). Se instancia dos veces: rama onset y rama frame.

Entrada: log-CQT [B, 1, 352, T]. Salida: features [B, 128, 88, T].
Disposicion [B, canales, frecuencia, tiempo]; ninguna capa reduce el tiempo.
"""
import math

import torch
import torch.nn as nn


def dilataciones_armonicas(armonicos, por_octava=48):
    """armonico k esta log2(k) octavas arriba de la fundamental -> round(48 * log2 k) bandas"""
    return [round(por_octava * math.log2(k)) for k in armonicos]


class HDConv(nn.Module):
    """B2: convolucion armonica dilatada. 8 convoluciones en paralelo, cada una mira la banda f y la banda
    del armonico k (f + d_k), y se suman. Asi un filtro ve juntos la fundamental y sus armonicos."""
    def __init__(self, cin, cout, dilataciones):
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv2d(cin, cout, (3, 1), dilation=(d, 1), padding=(d, 0)) for d in dilataciones])
        self.act = nn.ReLU()

    def forward(self, x):
        return self.act(sum(c(x) for c in self.convs))


class Rama(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        c1, c = cfg['canales_b1'], cfg['canales']
        capas = []
        for i in range(3):                                        # B1
            capas += [nn.Conv2d(1 if i == 0 else c1, c1, 7, padding=3), nn.InstanceNorm2d(c1, affine=True), nn.ReLU()]
        self.b1 = nn.Sequential(*capas)
        if cfg.get('hd_conv', True):
            self.b2 = HDConv(c1, c, dilataciones_armonicas(cfg['hd_armonicos'], cfg['cqt_bandas_octava']))
        else:                                                     # ablacion: convolucion normal, mismos filtros
            self.b2 = nn.Sequential(nn.Conv2d(c1, c, 3, padding=1), nn.ReLU())
        self.b3 = nn.MaxPool2d((cfg['cqt_bandas_octava'] // 12, 1))   # 4 bandas por semitono -> 1 por tecla
        octava = 12
        capas = []
        for _ in range(cfg['b4_capas']):                         # B4: dilatacion de una octava en frecuencia
            capas += [nn.Conv2d(c, c, (3, 5), dilation=(octava, 1), padding=(octava, 2)), nn.ReLU()]
        self.b4 = nn.Sequential(*capas)
        self.b5 = nn.Dropout(cfg['dropout_b'])

    def forward(self, x):
        return self.b5(self.b4(self.b3(self.b2(self.b1(x)))))
