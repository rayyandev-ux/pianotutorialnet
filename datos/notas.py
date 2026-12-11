"""Notas desde MIDI y limpieza (fase 0). Una nota es (tecla MIDI, inicio s, fin s, velocidad 0-127)."""
import numpy as np

NOTA_MIN, NOTA_MAX = 21, 108


def notas_de_midi(pm, usar_pedal=True):
    """pretty_midi -> array [n, 4]. Con pedal: la nota se alarga mientras CC64 >= 64; si la misma tecla
    se vuelve a tocar antes, la anterior se corta ahi (Onsets and Frames). Devuelve (notas, cortadas)."""
    notas = []
    for ins in pm.instruments:
        if ins.is_drum or not ins.notes:
            continue
        ini = np.array([n.start for n in ins.notes])
        fin = np.array([n.end for n in ins.notes])
        tec = np.array([n.pitch for n in ins.notes])
        vel = np.array([n.velocity for n in ins.notes])
        if usar_pedal:
            a, b, abajo = [], [], None
            for cc in sorted([c for c in ins.control_changes if c.number == 64], key=lambda c: c.time):
                if cc.value >= 64 and abajo is None:
                    abajo = cc.time
                elif cc.value < 64 and abajo is not None:
                    a.append(abajo); b.append(cc.time); abajo = None
            if abajo is not None:
                a.append(abajo); b.append(pm.get_end_time())
            if a:
                a, b = np.array(a), np.array(b)
                k = np.searchsorted(a, fin, side='right') - 1
                kk = np.clip(k, 0, None)
                ok = (k >= 0) & (fin < b[kk])
                fin = np.where(ok, np.maximum(fin, b[kk]), fin)
        notas.append(np.stack([tec, ini, fin, vel], 1).astype(np.float64))
    notas = np.concatenate(notas) if notas else np.zeros((0, 4))
    notas = notas[np.lexsort((notas[:, 0], notas[:, 1]))]
    cortadas = 0
    for p in np.unique(notas[:, 0]):
        idx = np.where(notas[:, 0] == p)[0]
        for i, j in zip(idx[:-1], idx[1:]):
            if notas[i, 2] > notas[j, 1]:
                notas[i, 2] = notas[j, 1]
                cortadas += 1
    return notas, cortadas


def limpiar(notas, dur_audio):
    """Reglas 2-5 de la fase 0, en orden. Devuelve (notas limpias, reporte)."""
    rep = {}
    fuera = (notas[:, 0] < NOTA_MIN) | (notas[:, 0] > NOTA_MAX)
    rep['fuera_rango'] = int(fuera.sum())
    notas = notas[~fuera]
    cero = notas[:, 2] <= notas[:, 1]
    rep['dur_cero'] = int(cero.sum())
    notas = notas[~cero]
    rep['midi_mas_largo'] = bool(len(notas) and notas[:, 2].max() > dur_audio + 1.0)
    tarde = notas[:, 1] >= dur_audio
    rep['despues_del_final'] = int(tarde.sum())
    notas = notas[~tarde].copy()
    rep['recortadas'] = int((notas[:, 2] > dur_audio).sum())
    notas[:, 2] = np.minimum(notas[:, 2], dur_audio)
    return notas, rep
