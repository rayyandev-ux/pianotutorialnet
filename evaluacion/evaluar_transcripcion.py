"""
Evaluacion estandar de transcripcion de piano (protocolo mir_eval / Onsets and Frames).

Cada nota es (tecla_midi, inicio_s, fin_s, velocidad_0_127). Las notas de referencia y las estimadas pasan por la
MISMA regla de pedal antes de evaluar. Las metricas se calculan por pieza y despues se promedian.
Base: el archivo que escribio el grupo para la fase 5, completado con F1 por registro y recall por polifonia.
"""
import numpy as np
import mir_eval

FPS = 16000 / 320          # 50 frames por segundo: salto de 20 ms, igual que la etapa A
ONSET_TOL = 0.05           # +-50 ms
OFFSET_RATIO = 0.2         # el fin debe caer dentro de max(50 ms, 20 % de la duracion)
OFFSET_MIN = 0.05
ARMONICOS = (12, 19, 24)   # octava, octava + quinta, dos octavas
REGISTROS = {'grave': (21, 47), 'medio': (48, 71), 'agudo': (72, 108)}     # A0-B2, C3-B4, C5-C8
POLIFONIA = {'1': (1, 1), '2-3': (2, 3), '4-6': (4, 6), '7+': (7, 999)}


def _a_mir_eval(notas):
    """Lista de (tecla, ini, fin, vel) -> intervalos [N,2], frecuencias en Hz [N], velocidades [N]."""
    if len(notas) == 0:
        return np.zeros((0, 2)), np.zeros(0), np.zeros(0)
    n = np.asarray(notas, dtype=float)
    return n[:, 1:3], mir_eval.util.midi_to_hz(n[:, 0]), n[:, 3]


def _piano_roll(notas, n_frames):
    roll = np.zeros((n_frames, 88), dtype=bool)
    for tecla, ini, fin, _ in notas:
        a = int(round(ini * FPS))
        b = max(int(round(fin * FPS)), a + 1)
        roll[a:min(b, n_frames), int(tecla) - 21] = True
    return roll


def _prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def _nota(ref, est):
    """F1 de nota (tecla + inicio) sin warnings cuando una de las listas esta vacia"""
    if len(ref) == 0 or len(est) == 0:
        return 0.0, 0.0, 0.0
    ri, rp, _ = _a_mir_eval(ref)
    ei, ep, _ = _a_mir_eval(est)
    p, r, f, _ = mir_eval.transcription.precision_recall_f1_overlap(ri, rp, ei, ep, onset_tolerance=ONSET_TOL, offset_ratio=None)
    return p, r, f


def evaluar_pieza(ref, est, solo_nota=False):
    """Todas las metricas para UNA pieza."""
    ref = np.asarray(ref, dtype=float).reshape(-1, 4)
    est = np.asarray(est, dtype=float).reshape(-1, 4)
    m = {}
    p, r, f = _nota(ref, est)
    m.update(nota_P=p, nota_R=r, nota_F1=f)                  # 1) nota (principal): tecla + inicio +-50 ms
    if solo_nota:
        return m
    ref_i, ref_p, ref_v = _a_mir_eval(ref)
    est_i, est_p, est_v = _a_mir_eval(est)
    if len(ref) and len(est):
        # 2) nota con final: largo de la barra en el tutorial
        p, r, f, ov = mir_eval.transcription.precision_recall_f1_overlap(
            ref_i, ref_p, est_i, est_p, onset_tolerance=ONSET_TOL,
            offset_ratio=OFFSET_RATIO, offset_min_tolerance=OFFSET_MIN)
        m.update(nota_off_P=p, nota_off_R=r, nota_off_F1=f, overlap_ratio=ov)
        # 3) nota con final y velocidad
        p, r, f, _ = mir_eval.transcription_velocity.precision_recall_f1_overlap(
            ref_i, ref_p, ref_v, est_i, est_p, est_v, onset_tolerance=ONSET_TOL,
            offset_ratio=OFFSET_RATIO, offset_min_tolerance=OFFSET_MIN)
        m.update(nota_off_vel_P=p, nota_off_vel_R=r, nota_off_vel_F1=f)
        pares = mir_eval.transcription.match_notes(ref_i, ref_p, est_i, est_p, onset_tolerance=ONSET_TOL, offset_ratio=None)
    else:
        m.update(nota_off_P=0.0, nota_off_R=0.0, nota_off_F1=0.0, overlap_ratio=0.0,
                 nota_off_vel_P=0.0, nota_off_vel_R=0.0, nota_off_vel_F1=0.0)
        pares = []

    # 4) frame: celda tecla-frame a 50 fps
    fin_max = max([n[2] for n in list(ref) + list(est)] + [0.0])
    n_frames = int(np.ceil(fin_max * FPS)) + 1
    R, E = _piano_roll(ref, n_frames), _piano_roll(est, n_frames)
    tp = int(np.sum(R & E)); fp = int(np.sum(~R & E)); fn = int(np.sum(R & ~E))
    m["frame_P"], m["frame_R"], m["frame_F1"] = _prf(tp, fp, fn)

    # 5) diagnostico: falsos positivos que son errores de armonico
    usados = {j for _, j in pares}
    falsos = [k for k in range(len(est)) if k not in usados]
    armonicos = 0
    for k in falsos:
        tk, ik = est[k][0], est[k][1]
        if any(abs(ik - ri) <= ONSET_TOL and (tk - rt) in ARMONICOS for rt, ri, _, _ in ref):
            armonicos += 1
    m["fp_total"] = len(falsos)
    m["fp_armonicos"] = armonicos

    # 6) F1 de nota por registro (grave, medio, agudo); NaN si la pieza no tiene notas en ese registro
    for nom, (a, b) in REGISTROS.items():
        rr = ref[(ref[:, 0] >= a) & (ref[:, 0] <= b)]
        ee = est[(est[:, 0] >= a) & (est[:, 0] <= b)]
        m[f'F1_{nom}'] = _nota(rr, ee)[2] if len(rr) else float('nan')

    # 7) recall de nota por polifonia: cuantas teclas suenan en el instante en que empieza la nota de referencia
    acertadas = np.zeros(len(ref), bool)
    for i, _ in pares:
        acertadas[i] = True
    poli = np.array([int(np.sum((ref[:, 1] <= t) & (ref[:, 2] > t))) for t in ref[:, 1]]) if len(ref) else np.zeros(0)
    for nom, (a, b) in POLIFONIA.items():
        sel = (poli >= a) & (poli <= b)
        m[f'R_poli_{nom}'] = float(acertadas[sel].mean()) if sel.any() else float('nan')
        m[f'n_poli_{nom}'] = int(sel.sum())
    return m


def evaluar_conjunto(piezas):
    """piezas: lista de (ref, est). Promedio y desviacion POR PIEZA, como Onsets and Frames (ignora NaN)."""
    filas = [evaluar_pieza(r, e) for r, e in piezas]
    return {k: (float(np.nanmean([f[k] for f in filas])), float(np.nanstd([f[k] for f in filas])))
            for k in filas[0]}


if __name__ == "__main__":
    # Ejemplo: Do-Mi-Sol. El modelo acierta Do y Mi, llega 30 ms tarde a Sol,
    # corta Mi muy pronto y agrega un Do una octava arriba (error de armonico).
    # Esperado (calculado a mano): nota_F1 = 0,857, nota_off_F1 = 0,571, fp_armonicos = 1.
    ref = [(60, 0.00, 0.50, 80), (64, 0.50, 1.00, 80), (67, 1.00, 1.50, 80)]
    est = [(60, 0.01, 0.52, 78), (64, 0.52, 0.70, 82), (67, 1.03, 1.48, 80), (72, 0.00, 0.30, 40)]
    for k, v in evaluar_pieza(ref, est).items():
        print(f"{k:16s} {v:.3f}" if isinstance(v, float) else f"{k:16s} {v}")
