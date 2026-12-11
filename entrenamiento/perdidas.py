"""Fase 4: perdidas sobre los logits de la etapa C, en float32."""
import torch
import torch.nn.functional as F


def perdidas(z, y, w_onset=2.0):
    """z: dict de logits [B, T, 88]; y: dict de etiquetas [B, T, 88]. Devuelve dict con cada perdida y el total."""
    T = min(z['onset'].shape[1], y['onset'].shape[1])                 # diferencia maxima de 1 frame: se recorta
    zz = {k: v[:, :T].float() for k, v in z.items()}
    yy = {k: v[:, :T].float() for k, v in y.items()}
    p = {}
    p['onset'] = F.binary_cross_entropy_with_logits(
        zz['onset'], yy['onset'], pos_weight=torch.tensor(w_onset, device=zz['onset'].device))
    p['frame'] = F.binary_cross_entropy_with_logits(zz['frame'], yy['frame'])
    p['offset'] = F.binary_cross_entropy_with_logits(zz['offset'], yy['offset'])
    m = yy['mascara_vel']
    if m.sum() > 0:
        p['velocidad'] = ((torch.sigmoid(zz['velocidad']) - yy['velocidad']) ** 2 * m).sum() / m.sum()
    else:
        p['velocidad'] = zz['velocidad'].sum() * 0.0
    p['total'] = p['onset'] + p['frame'] + p['offset'] + p['velocidad']
    return p
