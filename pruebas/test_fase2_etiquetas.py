import numpy as np
import torch

from medidas import anotar
from util import RAIZ
from util import cargar_config, ruta_datos
from datos.etiquetas import etiquetas, Fragmentos
from modelo.etapa_a import EtapaA


def test_nota_en_el_centro_de_un_frame():
    e = etiquetas(np.array([[60, 1.00, 1.50, 100]]), 100)
    on = e['onset'][:, 60 - 21]
    assert np.isclose(on[50], 1) and np.allclose(on[[49, 51]], 2 / 3, atol=1e-3)
    assert np.allclose(on[[48, 52]], 1 / 3, atol=1e-3) and np.allclose(on[[47, 53]], 0)
    assert e['frame'][50:75, 39].all() and not e['frame'][75, 39]
    assert e['mascara_vel'][50, 39] == 1 and np.isclose(e['velocidad'][50, 39], 100 / 127)


def test_dos_notas_cercanas_no_pasan_de_1():
    e = etiquetas(np.array([[60, 1.00, 1.02, 100], [60, 1.04, 1.5, 90]]), 100)
    assert e['onset'].max() <= 1 and e['offset'].max() <= 1


def test_misma_T_que_la_etapa_a_y_valores_validos(particion):
    raiz = ruta_datos()
    a = EtapaA(cargar_config('modelo')).eval()
    tr = particion[particion.split == 'train']
    ds = Fragmentos(tr, raiz, segundos=20)
    for i in range(8):
        b = ds[i]
        T = a(b['audio'][None], b['sr']).shape[-1]
        assert abs(T - b['onset'].shape[0]) <= 1
        for k in ('onset', 'frame', 'offset', 'velocidad'):
            assert 0 <= b[k].min() and b[k].max() <= 1
        assert b['frame'].sum() > 0, 'fragmento vacio'


def test_imagenes_de_alineacion(particion):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    raiz = ruta_datos()
    a = EtapaA(cargar_config('modelo')).eval()
    out = RAIZ / 'runs' / 'fase2'
    out.mkdir(parents=True, exist_ok=True)
    tr = particion[particion.split == 'train']
    for fuente in ('maestro', 'propio'):
        ds = Fragmentos(tr[tr.fuente == fuente], raiz, segundos=8, semilla=1)
        for i in range(3):
            b = ds[i]
            c = a(b['audio'][None], b['sr'])[0, 0].numpy()
            fig, ax = plt.subplots(figsize=(12, 5))
            ax.imshow(c, aspect='auto', origin='lower', cmap='magma')
            y, x = np.nonzero(b['frame'].numpy().T)
            ax.scatter(x, y * 4 + 1.5, s=1, c='cyan', marker='s', alpha=.5)
            y, x = np.nonzero(b['onset'].numpy().T > 0.9)
            ax.scatter(x, y * 4 + 1.5, s=8, c='lime', marker='|')
            ax.set_title(f'{fuente} {i}: CQT con el piano-roll encima (cian = frame, verde = onset)')
            fig.savefig(out / f'alineacion_{fuente}_{i}.png', dpi=110); plt.close(fig)
    assert len(list(out.glob('alineacion_*.png'))) >= 6
