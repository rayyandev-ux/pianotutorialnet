import numpy as np
import pytest
import torch

from medidas import anotar
from util import cargar_config
from modelo.etapa_a import EtapaA

CFG = cargar_config('modelo')


@pytest.fixture(scope='module')
def a():
    return EtapaA(CFG)


def test_sin_parametros_entrenables(a):
    assert sum(p.numel() for p in a.parameters() if p.requires_grad) == 0


def test_forma_44k(a):
    x = torch.randn(1, 2, 20 * 44100) * 0.1
    y = a.eval()(x, 44100)
    assert y.shape[:3] == (1, 1, 352) and abs(y.shape[3] - 1000) <= 1


def test_la4_en_su_banda(a):
    t = torch.arange(16000 * 2) / 16000
    y = a.eval()(torch.sin(2 * np.pi * 440 * t)[None, None], 16000)
    banda = int(y[0, 0, :, 50].argmax())
    assert banda == (69 - 21) * 4, banda


def test_remuestreo_conserva_un_tono(a):
    t = np.arange(44100) / 44100
    w = a.a_16k(torch.tensor(np.sin(2 * np.pi * 1000 * t), dtype=torch.float32)[None, None], 44100)[0, 0].numpy()
    f = np.abs(np.fft.rfft(w[2000:14000] * np.hanning(12000)))
    assert abs(np.argmax(f) * 16000 / 12000 - 1000) < 3


def test_cqt_frente_a_referencia(a):
    """librosa.cqt(scale=False) devuelve cada banda multiplicada por el largo de su filtro; la nuestra normaliza por
    ese largo (amplitud fiel, como nnAudio). Se compara contra librosa / largo: la razon debe ser ~1 en cada octava."""
    librosa = pytest.importorskip('librosa')
    rng = np.random.default_rng(0)
    t = np.arange(16000 * 6) / 16000
    x = sum(np.sin(2 * np.pi * 27.5 * 2 ** (k / 12) * t) * (t > i * 0.4) for i, k in enumerate(rng.integers(10, 80, 12)))
    x = (x / np.abs(x).max()).astype(np.float32)
    nuestra = a.cqt(torch.from_numpy(x)[None, None])[0, 0].numpy()
    freqs = 27.5 * 2 ** (np.arange(352) / 48)
    L = librosa.filters.wavelet_lengths(freqs=freqs, sr=16000)[0]
    ref = np.abs(librosa.cqt(x, sr=16000, hop_length=320, fmin=27.5, n_bins=352, bins_per_octave=48, scale=False)) / L[:, None]
    T = min(ref.shape[1], nuestra.shape[1])
    n, r = nuestra[:, 70:T - 70], ref[:, 70:T - 70]          # sin los bordes (el nucleo mas largo dura 2,5 s)
    m = r > r.max() * 1e-3
    razones = [float(np.median((n / r)[o * 48:(o + 1) * 48][m[o * 48:(o + 1) * 48]])) for o in range(7)]
    c = float(np.corrcoef(np.log(n + 1e-5).ravel(), np.log(r + 1e-5).ravel())[0, 1])
    anotar('cqt_razon_por_octava_vs_librosa', [round(v, 4) for v in razones])
    anotar('cqt_correlacion_log_vs_librosa', round(c, 4))
    assert all(0.95 < v < 1.05 for v in razones), razones
    assert c > 0.98, c


def test_eval_determinista_train_aleatorio(a):
    x = torch.randn(1, 1, 16000 * 3) * 0.1
    a.eval()
    assert torch.equal(a(x, 16000), a(x, 16000))
    a.train()
    assert not torch.equal(a(x, 16000), a(x, 16000))
    a.eval()


def test_estandarizacion_media_0_desviacion_1(particion):
    """Fragmentos muestreados como en el entrenamiento (proporcional a la duracion): media ~0 y desviacion ~1.
    Tomar audios al azar sin ponderar no sirve: hay 272 audios propios cortos y 234 de MAESTRO largos."""
    from evaluacion.inferencia import crear_modelo
    from datos.etiquetas import Fragmentos
    from util import ruta_datos
    m = crear_modelo().etapa_a.eval()
    ds = Fragmentos(particion[particion.split == 'train'], ruta_datos(), segundos=20, semilla=5)
    v = torch.cat([m(b['audio'][None], b['sr']).flatten() for b in (ds[i] for i in range(60))])
    anotar('estandarizada_media_desv_60_fragmentos', [round(v.mean().item(), 3), round(v.std().item(), 3)])
    assert abs(v.mean()) < 0.25 and abs(v.std() - 1) < 0.25
