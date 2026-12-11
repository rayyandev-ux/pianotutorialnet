import time

import pytest
import torch

from conftest import anotar
from util import cargar_config
from entrenamiento.perdidas import perdidas
from modelo.pianotutorialnet import PianoTutorialNet


def _zy(valor):
    T = 10
    z = {k: torch.zeros(1, T, 88) for k in ('onset', 'frame', 'offset', 'velocidad')}
    y = {k: torch.full((1, T, 88), valor) for k in ('onset', 'frame', 'offset', 'velocidad')}
    y['mascara_vel'] = torch.zeros(1, T, 88)
    return z, y


def test_peso_de_positivos_duplica():
    z, y = _zy(1.0)
    assert torch.isclose(perdidas(z, y, 2.0)['onset'], 2 * perdidas(z, y, 1.0)['onset'])


def test_velocidad_cero_sin_mascara():
    z, y = _zy(0.5)
    assert perdidas(z, y)['velocidad'].item() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason='necesita la T4')
def test_memoria_y_velocidad_en_gpu():
    cfg_e = cargar_config('entrenamiento')
    m = PianoTutorialNet(cargar_config('modelo')).cuda().train()
    opt = torch.optim.AdamW(m.parameters(), 1e-4)
    scaler = torch.amp.GradScaler('cuda')
    B, N = cfg_e['batch'], cfg_e['fragmento_s'] * 44100
    x = [torch.randn(1, 1, N, device='cuda') * 0.1 for _ in range(B)]
    torch.cuda.reset_peak_memory_stats()
    for i in range(13):
        if i == 3:
            torch.cuda.synchronize(); t = time.time()
        cqt = torch.cat([m.etapa_a(a, 44100) for a in x])
        with torch.autocast('cuda', dtype=torch.float16):
            z = m.desde_cqt(cqt)
        y = {k: torch.zeros_like(z['onset'], dtype=torch.float32) for k in ('onset', 'frame', 'offset', 'velocidad', 'mascara_vel')}
        p = perdidas(z, y)
        opt.zero_grad(); scaler.scale(p['total']).backward(); scaler.step(opt); scaler.update()
    torch.cuda.synchronize()
    pps = 10 / (time.time() - t)
    anotar('gpu', torch.cuda.get_device_name(0))
    anotar('pasos_por_segundo_gpu', round(pps, 3))
    anotar('memoria_max_gb_batch', round(torch.cuda.max_memory_allocated() / 1e9, 2))


def test_reanudar_da_los_mismos_pesos(particion, tmp_path, monkeypatch):
    from entrenamiento import entrenar as E
    torch.use_deterministic_algorithms(True, warn_only=True)
    tr = particion[(particion.split == 'train') & (particion.fuente == 'propio')].head(16)
    va = particion[(particion.split == 'validation') & (particion.fuente == 'propio')].head(1)
    monkeypatch.setattr(E, 'RAIZ', tmp_path)
    sets = ['fragmento_s=2', 'batch=2', 'trabajadores=0', 'evaluar_cada=100000', 'checkpoint_cada=5', 'precision_mixta=false']
    m1, _ = E.entrenar('sin_corte', 'propio', sets=sets, pasos_max=10, filas_train=tr, filas_val=va, dev='cpu')
    E.entrenar('con_corte', 'propio', sets=sets, pasos_max=5, filas_train=tr, filas_val=va, dev='cpu')
    m2, _ = E.entrenar('con_corte', 'propio', sets=sets, pasos_max=10, filas_train=tr, filas_val=va, dev='cpu')
    for (k, a), (_, b) in zip(m1.state_dict().items(), m2.state_dict().items()):
        assert torch.allclose(a.float(), b.float(), atol=1e-5), k
