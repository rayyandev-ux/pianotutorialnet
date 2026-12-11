# Junta en un JSON compacto lo que citan el informe y las diapositivas (mismas claves que informe/recolectar.py).
# Uso: python herramientas/resumen_informe.py > runs/resumen_informe.json
import csv, json, sys
from pathlib import Path

R = Path(__file__).resolve().parents[1] / 'runs'


def j(p):
    p = R / p
    return json.load(open(p)) if p.exists() else None


def c(p, cada=1, cols=None):
    p = R / p
    if not p.exists():
        return []
    filas = list(csv.DictReader(open(p)))
    filas = [f for i, f in enumerate(filas) if i % cada == 0 or i == len(filas) - 1]
    return [{k: v for k, v in f.items() if cols is None or k in cols} for f in filas]


def redondear(x):
    if isinstance(x, float):
        return round(x, 4)
    if isinstance(x, dict):
        return {k: redondear(v) for k, v in x.items()}
    if isinstance(x, list):
        return [redondear(v) for v in x]
    return x


def val(n):
    v = j(f'{n}/validacion.json')
    return v and {'elegidos': v['elegidos'], 'fijos_0.4': {'umbrales': v['fijos_0.4']['umbrales'], 'por_grupo': v['fijos_0.4']['por_grupo']},
                  'decodificador': v['decodificador']}


out = dict(
    fase0=j('fase0/resumen.json'), norm=j('fase1/normalizacion.json'), pruebas=j('pruebas/valores.json') or {},
    c1=j('fase1_maestro/resumen.json'), c1_ev=c('fase1_maestro/evaluaciones.csv'),
    c1_met=c('fase1_maestro/metricas.csv', 4, ['paso', 'total', 'lr', 'pasos_s', 'potencia_w', 'energia_wh']),
    c2=j('fase2_ajuste/resumen.json'), c2_ev=c('fase2_ajuste/evaluaciones.csv'),
    c2_met=c('fase2_ajuste/metricas.csv', 2, ['paso', 'total', 'lr', 'pasos_s', 'potencia_w', 'energia_wh']),
    val1=val('fase1_maestro'), val2=val('fase2_ajuste'), barrido2=c('fase2_ajuste/barrido_umbrales.csv'),
    abl_base=j('abl_base/resumen.json'), abl_bin=j('abl_binarias/resumen.json'),
    abl_hd=j('abl_hd_cero/resumen.json'), abl_sinhd=j('abl_sin_hd_cero/resumen.json'),
    abl_base_val=val('abl_base'), abl_bin_val=val('abl_binarias'), abl_hd_val=val('abl_hd_cero'), abl_sinhd_val=val('abl_sin_hd_cero'),
    kong=j('externo_kong/validacion.json'),
    final=j('final/prueba.json'),
    final_piezas=c('final/prueba_por_pieza.csv', 1, ['id', 'grupo', 'piano', 'nota_F1', 'nota_off_F1', 'fp_total', 'fp_armonicos']),
)
json.dump(redondear(out), sys.stdout, ensure_ascii=True, separators=(',', ':'))
