import time

import pytest
import torch

from medidas import anotar
from util import cargar_config
from modelo.pianotutorialnet import PianoTutorialNet, contar_parametros
from entrenamiento.perdidas import perdidas

CFG = cargar_config('modelo')
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'


def etiquetas_falsas(B, T):
    g = torch.Generator().manual_seed(0)
    y = {k: (torch.rand(B, T, 88, generator=g) > 0.97).float() for k in ('onset', 'frame', 'offset')}
    y['velocidad'] = torch.rand(B, T, 88, generator=g) * y['onset']
    y['mascara_vel'] = y['onset']
    return y


def test_formas_y_parametros():
    m = PianoTutorialNet(CFG).to(DEV).eval()
    with torch.no_grad():
        z = m(torch.randn(2, 1, 320000, device=DEV) * 0.1, 16000)
    for k, v in z.items():
        assert v.shape[0] == 2 and v.shape[2] == 88 and abs(v.shape[1] - 1000) <= 1, k
    n = contar_parametros(m)
    anotar('parametros_entrenables', n)
    assert 0.8e6 <= n <= 1.6e6, n


def test_etapas_fijas_sin_parametros():
    m = PianoTutorialNet(CFG, cargar_config('render'))
    for e in (m.etapa_a, m.etapa_d, m.etapa_e):
        assert sum(p.numel() for p in e.parameters()) == 0


def test_perdidas_de_frame_no_tocan_la_rama_onset():
    m = PianoTutorialNet(CFG).to(DEV).train()
    x = torch.randn(1, 1, 16000 * 4, device=DEV) * 0.1
    z = m(x, 16000)
    y = {k: v.to(DEV) for k, v in etiquetas_falsas(1, z['onset'].shape[1]).items()}
    p = perdidas(z, y)
    (p['frame'] + p['offset'] + p['velocidad']).backward()
    for q in list(m.rama_onset.parameters()) + list(m.cabezas['onset'].parameters()):
        assert q.grad is None or torch.count_nonzero(q.grad) == 0


def test_sobreajuste_de_un_batch(particion):
    """Con un batch real fijo (2 fragmentos de 5 s, sin aumentacion ni dropout) la perdida tiene que bajar > 90 %.
    Con etiquetas aleatorias no sirve: la red solo aprende la proporcion de unos y la perdida se queda en el piso."""
    from util import ruta_datos
    from datos.etiquetas import Fragmentos
    torch.manual_seed(0)
    tr = particion[(particion.split == 'train') & (particion.fuente == 'propio')]
    ds = Fragmentos(tr, ruta_datos(), segundos=5, semilla=3)
    lote = [ds[i] for i in range(2)]
    m = PianoTutorialNet(CFG).to(DEV)
    with torch.no_grad():
        cqt = torch.cat([m.etapa_a.eval()(b['audio'][None].to(DEV), b['sr']) for b in lote])
    y = {k: torch.stack([b[k] for b in lote]).to(DEV) for k in ('onset', 'frame', 'offset', 'velocidad', 'mascara_vel')}
    m.train()
    m.rama_onset.b5.p = m.rama_frame.b5.p = 0.0
    for c in m.cabezas.values():
        c.drop.p = 0.0
    opt = torch.optim.AdamW(m.parameters(), 1e-3)
    hist = []
    for i in range(300):
        p = perdidas(m.desde_cqt(cqt), y)
        opt.zero_grad(); p['total'].backward(); opt.step()
        hist.append(p['total'].item())
    anotar('sobreajuste_perdida_inicial_final', [round(hist[0], 4), round(hist[-1], 4)])
    assert hist[-1] < 0.1 * hist[0]


def test_cpu():
    m = PianoTutorialNet(CFG).eval()
    with torch.no_grad():
        z = m(torch.randn(1, 1, 16000 * 2) * 0.1, 16000)
    assert z['frame'].shape[2] == 88
