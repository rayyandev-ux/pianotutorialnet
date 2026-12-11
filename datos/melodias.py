"""Dataset propio: 48 melodias en MIDI (16 tradicionales de dominio publico + 32 composiciones nuestras).
Copiado de la Unidad I sin cambios, para que las melodias y sus particiones sean las mismas."""
import numpy as np
import pretty_midi

# notacion: NOTA:duracion en tiempos (negra = 1). "_" es silencio. "|" separa compases (solo para leerlo mejor)
# cada cancion: (nombre, compas, tempo, melodia, acordes por compas). "F C" = dos acordes en el mismo compas
TRADICIONALES = [
    ('Estrellita', 4, 100,
     'C4 C4 G4 G4 | A4 A4 G4:2 | F4 F4 E4 E4 | D4 D4 C4:2 | G4 G4 F4 F4 | E4 E4 D4:2 | G4 G4 F4 F4 | E4 E4 D4:2 | C4 C4 G4 G4 | A4 A4 G4:2 | F4 F4 E4 E4 | D4 D4 C4:2',
     'C|F C|F C|G C|C F|C G|C F|C G|C|F C|F C|G C'),
    ('Oda a la alegria', 4, 110,
     'E4 E4 F4 G4 | G4 F4 E4 D4 | C4 C4 D4 E4 | E4:1.5 D4:0.5 D4:2 | E4 E4 F4 G4 | G4 F4 E4 D4 | C4 C4 D4 E4 | D4:1.5 C4:0.5 C4:2',
     'C|G|C|G|C|G|C|G C'),
    ('Cumpleanos feliz', 3, 100,
     '_:2 G4:0.75 G4:0.25 | A4 G4 C5 | B4:2 G4:0.75 G4:0.25 | A4 G4 D5 | C5:2 G4:0.75 G4:0.25 | G5 E5 C5 | B4 A4 F5:0.75 F5:0.25 | E5 C5 D5 | C5:3',
     'C|C|G|G|C|C|F|C G|C'),
    ('Martinillo', 4, 120,
     'C4 D4 E4 C4 | C4 D4 E4 C4 | E4 F4 G4:2 | E4 F4 G4:2 | G4:0.5 A4:0.5 G4:0.5 F4:0.5 E4 C4 | G4:0.5 A4:0.5 G4:0.5 F4:0.5 E4 C4 | C4 G3 C4:2 | C4 G3 C4:2',
     'C|C|C|C|C|C|C G|C G'),
    ('Mary had a little lamb', 4, 120,
     'E4 D4 C4 D4 | E4 E4 E4:2 | D4 D4 D4:2 | E4 G4 G4:2 | E4 D4 C4 D4 | E4 E4 E4 E4 | D4 D4 E4 D4 | C4:4',
     'C|C|G|C|C|C|G|C'),
    ('Jingle bells', 4, 130,
     'E4 E4 E4:2 | E4 E4 E4:2 | E4 G4 C4:1.5 D4:0.5 | E4:4 | F4 F4 F4:1.5 F4:0.5 | F4 E4 E4 E4:0.5 E4:0.5 | E4 D4 D4 E4 | D4:2 G4:2 | E4 E4 E4:2 | E4 E4 E4:2 | E4 G4 C4:1.5 D4:0.5 | E4:4 | F4 F4 F4 F4 | F4 E4 E4 E4:0.5 E4:0.5 | G4 G4 F4 D4 | C4:4',
     'C|C|C|C|F|C|D|G|C|C|C|C|F|C|G|C'),
    ('London bridge', 4, 110,
     'G4:1.5 A4:0.5 G4 F4 | E4 F4 G4:2 | D4 E4 F4:2 | E4 F4 G4:2 | G4:1.5 A4:0.5 G4 F4 | E4 F4 G4:2 | D4:2 G4:2 | E4 C4:3',
     'C|C|G|C|C|C|G|C'),
    ('Para Elisa (inicio)', 3, 70,
     '_:2 E5:0.5 D#5:0.5 | E5:0.5 D#5:0.5 E5:0.5 B4:0.5 D5:0.5 C5:0.5 | A4:1.5 C4:0.5 E4:0.5 A4:0.5 | B4:1.5 E4:0.5 G#4:0.5 B4:0.5 | C5:1.5 E4:0.5 E5:0.5 D#5:0.5 | E5:0.5 D#5:0.5 E5:0.5 B4:0.5 D5:0.5 C5:0.5 | A4:1.5 C4:0.5 E4:0.5 A4:0.5 | B4:1.5 E4:0.5 C5:0.5 B4:0.5 | A4:3',
     'Am|Am|Am|E|Am|Am|Am|E|Am'),
    ('Minueto en Sol', 3, 110,
     'D5 G4:0.5 A4:0.5 B4:0.5 C5:0.5 | D5 G4 G4 | E5 C5:0.5 D5:0.5 E5:0.5 F#5:0.5 | G5 G4 G4 | C5 D5:0.5 C5:0.5 B4:0.5 A4:0.5 | B4 C5:0.5 B4:0.5 A4:0.5 G4:0.5 | F#4 G4:0.5 A4:0.5 B4:0.5 G4:0.5 | A4:3 | D5 G4:0.5 A4:0.5 B4:0.5 C5:0.5 | D5 G4 G4 | E5 C5:0.5 D5:0.5 E5:0.5 F#5:0.5 | G5 G4 G4 | C5 D5:0.5 C5:0.5 B4:0.5 A4:0.5 | B4 C5:0.5 B4:0.5 A4:0.5 G4:0.5 | A4 B4:0.5 A4:0.5 G4:0.5 F#4:0.5 | G4:3',
     'G|G|C|G|C|G|D|D|G|G|C|G|C|G|D|G'),
    ('Amazing grace', 3, 80,
     '_:2 D4 | G4:2 B4:0.5 G4:0.5 | B4:2 A4 | G4:2 E4 | D4:2 D4 | G4:2 B4:0.5 G4:0.5 | B4:2 A4 | D5:3 | D5:2 B4 | D5:2 B4:0.5 G4:0.5 | B4:2 A4 | G4:2 E4 | D4:2 D4 | G4:2 B4:0.5 G4:0.5 | B4:2 A4 | G4:3',
     'G|G|G|C|G|G|G|D|D|G|G|C|G|G|D|G'),
    ('When the saints', 4, 120,
     '_ C4 E4 F4 | G4:4 | _ C4 E4 F4 | G4:4 | _ C4 E4 F4 | G4:2 E4:2 | C4:2 E4:2 | D4:4 | _ E4 E4 D4 | C4:3 C4 | E4:2 G4:2 | G4 F4:3 | _ E4 F4 G4 | E4:2 C4:2 | D4:4 | C4:4',
     'C|C|C|C|C|C|C|G|C|C|C|F|C|C|G|C'),
    ('Aura Lee', 4, 90,
     'D4 G4 F#4 G4 | A4 E4 A4:2 | G4 F#4 E4 F#4 | G4:4 | D4 G4 F#4 G4 | A4 E4 A4:2 | G4 F#4 E4 F#4 | G4:4',
     'G|A|D|G|G|A|D|G'),
    ('Auld lang syne', 4, 90,
     '_:3 D4 | G4:1.5 G4:0.5 G4 B4 | A4:1.5 G4:0.5 A4 B4 | G4:1.5 G4:0.5 B4 D5 | E5:3 E5 | D5:1.5 B4:0.5 B4 G4 | A4:1.5 G4:0.5 A4 B4 | G4:1.5 E4:0.5 E4 D4 | G4:4',
     'G|G|D|G|C|G|D|C|G'),
    ('Canon (Pachelbel)', 4, 70,
     'F#5:2 E5:2 | D5:2 C#5:2 | B4:2 A4:2 | B4:2 C#5:2 | D5:2 C#5:2 | B4:2 A4:2 | G4:2 F#4:2 | G4:2 E4:2 | D4:0.5 F#4:0.5 A4:0.5 G4:0.5 F#4:0.5 D4:0.5 F#4:0.5 E4:0.5 | D4:0.5 B3:0.5 D4:0.5 A4:0.5 G4:0.5 B4:0.5 A4:0.5 G4:0.5 | F#4:0.5 D4:0.5 E4:0.5 C#5:0.5 D5:0.5 F#5:0.5 A5:0.5 A4:0.5 | B4:0.5 G4:0.5 A4:0.5 F#4:0.5 D4:0.5 D5:0.5 D5:1',
     'D A|Bm F#m|G D|G A|D A|Bm F#m|G D|G A|D A|Bm F#m|G D|G A'),
    ('La cucaracha', 4, 120,
     'C4:0.5 C4:0.5 C4:0.5 F4:1.5 A4 | _ C4:0.5 C4:0.5 C4:0.5 F4:1.5 | A4:3 _ | F4:0.5 F4:0.5 E4:0.5 E4:0.5 D4:0.5 D4:0.5 C4 | C4:0.5 C4:0.5 C4:0.5 E4:1.5 G4 | _ C4:0.5 C4:0.5 C4:0.5 E4:1.5 | G4:3 _ | C5:0.5 D5:0.5 C5:0.5 A#4:0.5 A4:0.5 G4:0.5 F4',
     'F|F|F|C|C|C|C|F'),
    ('Escala y arpegios en Do', 4, 100,
     'C4:0.5 D4:0.5 E4:0.5 F4:0.5 G4:0.5 A4:0.5 B4:0.5 C5:0.5 | D5:0.5 C5:0.5 B4:0.5 A4:0.5 G4:0.5 F4:0.5 E4:0.5 D4:0.5 | C4:0.5 E4:0.5 G4:0.5 C5:0.5 E5:0.5 C5:0.5 G4:0.5 E4:0.5 | F4:0.5 A4:0.5 C5:0.5 F5:0.5 G4:0.5 B4:0.5 D5:0.5 G5:0.5 | C5:4',
     'C|G|C|F G|C'),
]

NOMBRES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']

def acorde(simbolo, octava=3):
    """'F#m' -> lista de teclas MIDI de la triada"""
    menor = simbolo.endswith('m')
    raiz = simbolo[:-1] if menor else simbolo
    r = NOMBRES.index(raiz) + 12 * (octava + 1)
    if r > 55: r -= 12
    return [r, r + (3 if menor else 4), r + 7]

def leer_melodia(texto):
    notas, t = [], 0.0
    for tok in texto.replace('|', ' ').split():
        n, _, d = tok.partition(':')
        d = float(d) if d else 1.0
        if n != '_':
            notas.append((pretty_midi.note_name_to_number(n), t, d))
        t += d
    return notas, t

def mano_izquierda(acordes, compas, patron, rng):
    """acompañamiento simple a partir de los acordes de cada compas"""
    notas = []
    for c, simb in enumerate(acordes.split('|')):
        partes = simb.split()
        largo = compas / len(partes)
        for k, s in enumerate(partes):
            t = c * compas + k * largo
            a = acorde(s)
            if patron == 'bloque':
                notas += [(p, t, largo) for p in a]
            elif patron == 'bajo_acorde':
                notas.append((a[0] - 12 if a[0] - 12 >= 36 else a[0], t, 1))
                for b in np.arange(1, largo, 1):
                    notas += [(p, t + b, 1) for p in a[1:]]
            elif patron == 'alberti':
                seq = [a[0], a[2], a[1], a[2]]
                for i, b in enumerate(np.arange(0, largo, 0.5)):
                    notas.append((seq[i % 4], t + b, 0.5))
            else:  # arpegio en negras
                seq = [a[0], a[1], a[2], a[1]]
                for i, b in enumerate(np.arange(0, largo, 1)):
                    notas.append((seq[i % 4], t + b, 1))
    return notas

ESCALAS = {'C': ('C', 'mayor'), 'G': ('G', 'mayor'), 'F': ('F', 'mayor'), 'D': ('D', 'mayor'),
           'Am': ('A', 'menor'), 'Em': ('E', 'menor'), 'Dm': ('D', 'menor')}
PROG_MAYOR = [[1, 5, 6, 4], [1, 4, 5, 1], [6, 4, 1, 5], [1, 6, 4, 5], [2, 5, 1, 1], [1, 4, 6, 5]]
PROG_MENOR = [[1, 4, 5, 1], [1, 6, 3, 7], [1, 7, 6, 5], [1, 4, 7, 3]]
RITMOS = {4: [[1, 1, 1, 1], [2, 1, 1], [1, 1, 2], [0.5, 0.5, 1, 1, 1], [1.5, 0.5, 1, 1], [0.5] * 8,
              [2, 2], [1, 0.5, 0.5, 2], [3, 1], [1, 1, 0.5, 0.5, 1]],
          3: [[1, 1, 1], [2, 1], [1, 0.5, 0.5, 1], [0.5] * 6, [1.5, 0.5, 1], [1, 2]]}

def componer(i):
    """composicion nuestra: progresion de acordes + melodia que pisa notas del acorde en los tiempos fuertes"""
    rng = np.random.default_rng(1000 + i)
    tono = rng.choice(list(ESCALAS))
    raiz, modo = ESCALAS[tono]
    pasos = [0, 2, 4, 5, 7, 9, 11] if modo == 'mayor' else [0, 2, 3, 5, 7, 8, 10]
    base = NOMBRES.index(raiz) + 60
    escala = [base + 12 * o + p for o in (-1, 0, 1) for p in pasos]
    escala = [p for p in escala if 57 <= p <= 84]
    compas = int(rng.choice([4, 4, 3]))
    tempo = int(rng.integers(70, 150))
    prog = PROG_MAYOR[rng.integers(len(PROG_MAYOR))] if modo == 'mayor' else PROG_MENOR[rng.integers(len(PROG_MENOR))]
    n_comp = int(rng.choice([8, 12, 16]))
    simbolos = []
    for c in range(n_comp):
        g = prog[c % 4] - 1
        r = base + pasos[g]
        tercera = (pasos[(g + 2) % 7] - pasos[g]) % 12
        simbolos.append(NOMBRES[r % 12] + ('m' if tercera == 3 else ''))
    simbolos[-1] = NOMBRES[base % 12] + ('m' if modo == 'menor' else '')
    melodia, t = [], 0.0
    actual = int(rng.integers(len(escala) // 3, 2 * len(escala) // 3))
    for c in range(n_comp):
        ritmo = RITMOS[compas][rng.integers(len(RITMOS[compas]))] if c < n_comp - 1 else [compas]
        tonos_acorde = [p for p in escala if p % 12 in [q % 12 for q in acorde(simbolos[c])]]
        for k, d in enumerate(ritmo):
            if k == 0 or rng.random() < 0.3:      # tiempo fuerte -> nota del acorde
                cerca = sorted(tonos_acorde, key=lambda p: abs(p - escala[actual]))[:2]
                actual = escala.index(cerca[rng.integers(len(cerca))])
            else:                                  # paso por grado conjunto
                actual = int(np.clip(actual + rng.choice([-2, -1, -1, 1, 1, 2]), 0, len(escala) - 1))
            if c == n_comp - 1:
                actual = min(range(len(escala)), key=lambda j: abs(escala[j] - base) if escala[j] % 12 == base % 12 else 99)
            if rng.random() < 0.08 and c < n_comp - 1:
                pass                                # silencio
            else:
                melodia.append((escala[actual], t, d))
                if rng.random() < 0.15 and actual >= 2:     # a veces una tercera abajo (dos notas a la vez)
                    melodia.append((escala[actual - 2], t, d))
            t += d
    return f'Composicion {i + 1:02d} ({tono})', compas, tempo, melodia, '|'.join(simbolos)

PATRONES = ['bloque', 'bajo_acorde', 'alberti', 'arpegio']
melodias = []
for i, (nom, compas, tempo, mel, acordes) in enumerate(TRADICIONALES):
    notas, _ = leer_melodia(mel)
    melodias.append(dict(id=i, nombre=nom, fuente='tradicional', compas=compas, tempo=tempo,
                         derecha=notas, acordes=acordes, patron=PATRONES[i % 4]))
for i in range(32):
    nom, compas, tempo, mel, acordes = componer(i)
    melodias.append(dict(id=len(melodias), nombre=nom, fuente='compuesta', compas=compas, tempo=tempo,
                         derecha=mel, acordes=acordes, patron=PATRONES[i % 4]))

def a_pretty_midi(m, programa=0):
    rng = np.random.default_rng(m['id'])
    seg = 60 / m['tempo']
    pm = pretty_midi.PrettyMIDI(initial_tempo=m['tempo'])
    ins = pretty_midi.Instrument(program=programa)
    izq = mano_izquierda(m['acordes'], m['compas'], m['patron'], rng)
    for (p, t, d), vel in [(n, 85) for n in m['derecha']] + [(n, 62) for n in izq]:
        v = int(np.clip(vel + rng.integers(-10, 11), 30, 120))
        ins.notes.append(pretty_midi.Note(velocity=v, pitch=int(p), start=0.5 + t * seg, end=0.5 + (t + d * 0.95) * seg))
    pm.instruments.append(ins)
    return pm

