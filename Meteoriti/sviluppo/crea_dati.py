"""Crea gli esempi per la rete del punteggio: oggetti disegnati in foto di terreni reali e passati dallo stesso rilevatore del programma.

Uso: python crea_dati.py USCITA.npz ESEMPI_PER_FOTO SEME < elenco_foto.txt
Usa anche la rete di ricerca: va quindi eseguito dopo averla addestrata e inserita nel programma.
"""
import math
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cercameteoriti as c
import meteoriti_sintetici as ms

# Più permissivo del programma, così la rete vede anche i casi dubbi.
PAR = c.Parametri(min_cm=6, max_cm=60, contrasto=2.0, contrasto_min=12, stacco_min=0.4, max_per_immagine=1000)
CERCA = c.cercatrice()
CERCA.soglia -= 0.5


def una(arg):
    percorso, quanti, seme = arg
    cv2.setNumThreads(1)
    r = np.random.default_rng(seme)
    im = cv2.imread(percorso, cv2.IMREAD_COLOR)
    if im is None:
        return None
    s = r.uniform(0.35, 1.0) if im.shape[1] > 2000 else r.uniform(0.6, 1.0)
    im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    if im.shape[1] > 2200:      # una porzione basta
        x = int(r.integers(im.shape[1] - 2199))
        y = int(r.integers(max(1, im.shape[0] - 1400)))
        im = im[y:y + 1400, x:x + 2200].copy()
    alto, largo = im.shape[:2]
    messi = []
    sole = ms.sole_a_caso(r)
    for _ in range(quanti * 3):
        if len(messi) >= quanti:
            break
        d = math.exp(r.uniform(math.log(6), math.log(55)))
        x, y = r.uniform(0, largo), r.uniform(0, alto)
        if any(math.hypot(x - a, y - b) < 3 * (d + e) for a, b, e, _ in messi):
            continue
        tipo = "meteorite" if r.random() < 0.55 else str(r.choice(ms.FALSI))
        if ms.disegna(im, x, y, d, r, tipo, sole):
            messi.append((x, y, d, tipo))
    im = ms.degrada(im, r)
    q = c.QuadroFoto(im)
    X, tipi, diam = [], [], []
    visti = set()
    naturali = 0
    for p in c.rileva(q.y, 10.0, PAR, CERCA):
        k = min(range(len(messi)), key=lambda i: math.hypot(p.x - messi[i][0], p.y - messi[i][1])) if messi else None
        dist = math.hypot(p.x - messi[k][0], p.y - messi[k][1]) if messi else 1e9
        if messi and dist < max(3, 0.5 * messi[k][2]) and k not in visti:
            tipo = messi[k][3]
            visti.add(k)
        elif messi and dist < 2.5 * messi[k][2] + 4:
            continue
        elif naturali < quanti:
            tipo = "naturale"
            naturali += 1
        else:
            continue
        X.append(c.ritaglio_rete(q, p))
        tipi.append(tipo)
        diam.append(p.diametro)
    n_met = sum(t == "meteorite" for *_, t in messi)
    return X, tipi, diam, n_met


if __name__ == "__main__":
    uscita, quanti, seme = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    foto = [f.strip() for f in sys.stdin if f.strip()]
    X, T, D, F, tot = [], [], [], [], 0
    with Pool() as pool:
        for i, e in enumerate(pool.imap(una, [(f, quanti, seme * 100003 + i) for i, f in enumerate(foto)], chunksize=4)):
            if e and e[0]:
                X += e[0]
                T += e[1]
                D += e[2]
                F += [i] * len(e[0])
                tot += e[3]
    np.savez(uscita, X=np.array(X, np.uint8), tipo=np.array(T), diametro=np.array(D, np.float32), foto=np.array(F))
    tipi, n = np.unique(T, return_counts=True)
    print(uscita, len(X), dict(zip(tipi.tolist(), n.tolist())), f"meteoriti rilevati {n[tipi == 'meteorite'].sum()}/{tot}")
