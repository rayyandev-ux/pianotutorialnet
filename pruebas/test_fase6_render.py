import json
import resource
import subprocess
import time

import numpy as np
import soundfile as sf

from conftest import anotar
from util import cargar_config
from modelo.etapa_e import EtapaE
from render.exportar import exportar_mp4

CFG = cargar_config('render')


def test_do4_toca_el_teclado_en_su_inicio_y_se_va_en_su_fin():
    e = EtapaE(CFG)
    notas = np.array([[60, 1.0, 2.0, 100]])
    x0, x1, _ = e.geo[60]
    col = int((x0 + x1) / 2)
    fondo = np.array(CFG['fondo'])

    def barra_toca(t):
        return not np.array_equal(e.frame(notas, t)[e.y_kb - 1, col], fondo)

    assert not barra_toca(29 / 30) and barra_toca(30 / 30)                # inicio en el frame 30 (t = 1 s)
    assert barra_toca(59 / 30) and not barra_toca(60 / 30)                # fin en el frame 60 (t = 2 s)
    assert e.frame(notas, 1.5)[e.y_kb + 5, col].tolist() == CFG['color_tecla_activa']


def test_mp4_dura_lo_que_el_audio_y_tiene_sonido(tmp_path):
    e = EtapaE(CFG)
    dur = 7.3
    sr = 16000
    sf.write(tmp_path / 'a.wav', (0.2 * np.sin(2 * np.pi * 262 * np.arange(int(dur * sr)) / sr)).astype(np.float32), sr)
    rng = np.random.default_rng(0)
    notas = np.array([[rng.integers(21, 109), t, t + 0.4, 90] for t in np.arange(0, 7, 0.25)])
    exportar_mp4(e.bloques(notas, dur), tmp_path / 'a.wav', tmp_path / 'v.mp4')
    info = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-show_streams', '-of', 'json', str(tmp_path / 'v.mp4')],
                                     capture_output=True, text=True).stdout)
    tipos = {s['codec_type']: s for s in info['streams']}
    assert 'audio' in tipos
    assert abs(float(tipos['video']['duration']) - dur) <= 1 / 30 + 1e-3


def test_memoria_y_tiempo_de_render_3_min(tmp_path):
    e = EtapaE(CFG)
    rng = np.random.default_rng(1)
    t0s = np.sort(rng.uniform(0, 178, 1500))
    notas = np.stack([rng.integers(36, 96, 1500), t0s, t0s + rng.uniform(0.1, 1.5, 1500), rng.integers(30, 120, 1500)], 1)
    antes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    t = time.time()
    n = 0
    for b in e.bloques(notas, 180):
        n += len(b)
    seg = time.time() - t
    mb = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - antes) / 1024
    anotar('render_s_por_minuto_sin_codificar', round(seg / 3, 1))
    anotar('render_memoria_extra_mb_3min', round(mb, 1))
    assert n == 180 * 30 and mb < 2000
