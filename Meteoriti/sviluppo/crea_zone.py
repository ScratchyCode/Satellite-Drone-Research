"""Crea gli esempi per la rete di ricerca: porzioni di terreno con meteoriti e falsi disegnati in punti noti.

Uso: python crea_zone.py USCITA.npz ZONE_PER_FOTO SEME < elenco_foto.txt
"""
import math
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import meteoriti_sintetici as ms

LATO, MASSIMO = 256, 4      # pixel della zona, meteoriti per zona


def una(arg):
    percorso, quante, seme = arg
    cv2.setNumThreads(1)
    r = np.random.default_rng(seme)
    intera = cv2.imread(percorso, cv2.IMREAD_COLOR)
    zone, veri = [], []
    for _ in range(quante if intera is not None else 0):
        s = math.exp(r.uniform(math.log(0.35), 0)) if intera.shape[1] > 2000 else r.uniform(0.6, 1.0)
        lato = LATO + 128       # bordo per gli oggetti tagliati a metà
        grande = int(lato / s) + 2
        if min(intera.shape[:2]) < grande:
            s, grande = lato / min(intera.shape[:2]), min(intera.shape[:2])
        x0, y0 = int(r.integers(intera.shape[1] - grande + 1)), int(r.integers(intera.shape[0] - grande + 1))
        im = cv2.resize(intera[y0:y0 + grande, x0:x0 + grande], (lato, lato),
                        interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        sole, messi, met = ms.sole_a_caso(r), [], []
        for k in range(24):
            tipo = "meteorite" if len(messi) % 2 == 0 else str(r.choice(ms.FALSI))
            if tipo == "meteorite" and len(met) == MASSIMO or len(messi) == 2 * MASSIMO:
                break
            d = math.exp(r.uniform(math.log(6.5), math.log(21)))
            x, y = r.uniform(66, lato - 66, 2)
            if any(math.hypot(x - a, y - b) < 2 * (d + e) for a, b, e in messi):
                continue
            if ms.disegna(im, x, y, d, r, tipo, sole):
                messi.append((x, y, d))
                if tipo == "meteorite":
                    met.append((x - 64, y - 64, d))
        im = ms.degrada(im, r)[64:64 + LATO, 64:64 + LATO]
        zone.append(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
        veri.append(met + [(-1, -1, 0)] * (MASSIMO - len(met)))
    return zone, veri


if __name__ == "__main__":
    uscita, quante, seme = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    foto = [f.strip() for f in sys.stdin if f.strip()]
    Z, V = [], []
    with Pool() as pool:
        for z, v in pool.imap(una, [(f, quante, seme * 100003 + i) for i, f in enumerate(foto)], chunksize=8):
            Z += z
            V += v
    np.savez(uscita, zone=np.array(Z, np.uint8), veri=np.array(V, np.float32))
    print(uscita, len(Z), "zone,", int((np.array(V)[..., 2] > 0).sum()), "meteoriti")
