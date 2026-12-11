import subprocess
import sys

import numpy as np
import pytest
import torch

from medidas import anotar
from util import RAIZ
from util import cargar_config
from datos.etiquetas import etiquetas
from evaluacion.evaluar_transcripcion import evaluar_pieza
from modelo.etapa_d import EtapaD
from modelo.pianotutorialnet import PianoTutorialNet


def test_etiquetas_reales_pasan_por_d(particion):
    """si la red fuera perfecta (sus salidas = las etiquetas), D tiene que devolver las mismas notas"""
    from util import ruta_datos
    val = particion[particion.split == 'validation'].groupby('fuente').head(3)
    d = EtapaD(50, dict(onset=0.4, frame=0.4, offset=0.4, usar_offset=True))
    f1 = []
    for r in val.itertuples():
        ref = np.load(ruta_datos() / r.notas)
        T = int(r.duracion_s * 50) + 2
        e = etiquetas(ref, T)
        est = d(*(torch.from_numpy(e[k]) for k in ('onset', 'frame', 'offset', 'velocidad'))).numpy()
        f1.append(evaluar_pieza(ref, est)['nota_F1'])
    anotar('F1_decodificador_con_etiquetas_reales', [round(x, 4) for x in f1])
    assert min(f1) >= 0.99, f1


class Falso(PianoTutorialNet):
    """modelo de mentira: pone un onset donde empieza el sonido DENTRO del trozo que recibe.
    Si la union de trozos estuviera mal, la nota que cruza un borde saldria partida en dos."""
    def forward(self, x, sr, gen=None):
        T = (x.shape[-1] - 1) // 320 + 1
        e = x[0, 0, :T * 320].reshape(-1, 320).abs().mean(1) if x.shape[-1] >= T * 320 else torch.nn.functional.pad(x[0, 0], (0, T * 320 - x.shape[-1])).reshape(-1, 320).abs().mean(1)
        suena = (e > 0.05).float()
        on = torch.zeros_like(suena)
        on[1:] = (suena[1:] - suena[:-1]).clamp(min=0)
        on[0] = suena[0]
        z = {k: torch.full((1, T, 88), -20.0) for k in ('onset', 'frame', 'offset', 'velocidad')}
        z['onset'][0, :, 48] = on * 40 - 20
        z['frame'][0, :, 48] = suena * 40 - 20
        return z


@pytest.mark.parametrize('ini,fin', [(12.0, 22.0), (16.5, 21.5), (19.0, 23.0)])
def test_nota_que_cruza_el_borde_sale_entera(ini, fin):
    m = Falso(cargar_config('modelo'))
    t = np.arange(16000 * 40) / 16000
    x = (np.sin(2 * np.pi * 440 * t) * ((t >= ini) & (t < fin))).astype(np.float32)
    notas = m.transcribir(x, 16000).numpy()
    assert len(notas) == 1, notas
    assert abs(notas[0, 1] - ini) < 0.03 and abs(notas[0, 2] - fin) < 0.03


@pytest.mark.skipif(not torch.cuda.is_available(), reason='necesita la T4')
def test_tres_minutos_en_gpu():
    m = PianoTutorialNet(cargar_config('modelo')).cuda()
    torch.cuda.reset_peak_memory_stats()
    p = m.probabilidades(np.random.randn(2, 44100 * 180).astype(np.float32) * 0.05, 44100)
    assert p['frame'].shape == (9000, 88) or abs(p['frame'].shape[0] - 9000) <= 1
    anotar('memoria_gb_inferencia_3min', round(torch.cuda.max_memory_allocated() / 1e9, 2))


def test_ejemplo_de_evaluar_transcripcion():
    ref = [(60, 0.00, 0.50, 80), (64, 0.50, 1.00, 80), (67, 1.00, 1.50, 80)]
    est = [(60, 0.01, 0.52, 78), (64, 0.52, 0.70, 82), (67, 1.03, 1.48, 80), (72, 0.00, 0.30, 40)]
    m = evaluar_pieza(ref, est)
    assert abs(m['nota_F1'] - 0.857) < 1e-3 and abs(m['nota_off_F1'] - 0.571) < 1e-3 and m['fp_armonicos'] == 1


def test_umbrales_en_config():
    u = cargar_config('umbrales')
    assert {'onset', 'frame', 'offset', 'usar_offset'} <= set(u)
