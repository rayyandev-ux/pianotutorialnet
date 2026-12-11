import numpy as np
import soundfile as sf

from conftest import anotar
from util import ruta_datos


def test_sin_obras_en_dos_splits(particion):
    for fuente in ('maestro', 'propio'):
        d = particion[particion.fuente == fuente]
        assert (d.groupby('obra_o_melodia').split.nunique() == 1).all(), fuente


def test_ocho_versiones_por_melodia_en_un_split(particion):
    d = particion[particion.fuente == 'propio']
    g = d.groupby('obra_o_melodia')
    assert (g.size() == 8).all()
    assert (g.split.nunique() == 1).all()


def test_horas(particion):
    h = (particion.groupby(['fuente', 'split']).duracion_s.sum() / 3600).round(2)
    anotar('horas_por_fuente_split', {f'{a}/{b}': v for (a, b), v in h.items()})
    assert 15 <= h[('maestro', 'train')] <= 17


def test_notas_limpias(particion):
    raiz = ruta_datos()
    for r in particion.itertuples():
        n = np.load(raiz / r.notas)
        assert ((n[:, 0] >= 21) & (n[:, 0] <= 108)).all()
        assert (n[:, 2] > n[:, 1]).all()
        assert (n[:, 2] <= r.duracion_s + 1e-6).all()


def test_audios_existen_y_duran_lo_que_dice(particion):
    raiz = ruta_datos()
    for r in particion.itertuples():
        i = sf.info(raiz / r.audio)
        assert abs(i.frames / i.samplerate - r.duracion_s) < 1e-3
