"""Misura quanto il programma trova, con meteoriti disegnati su terreni mai usati nell'addestramento.

Uso: python banco_di_prova.py fotogrammi ELENCO.txt [ELENCO.txt ...]    resa per diametro in pixel e per luce
     python banco_di_prova.py voli VIDEO.mp4 [VIDEO.mp4 ...]            voli creati da volo_di_prova.py
Gli elenchi contengono un'immagine per riga. L'opzione --vecchia usa solo la ricerca per contrasto, senza rete.
"""
import json
import math
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cercameteoriti as c
import meteoriti_sintetici as ms
import volo_di_prova

LUCI = {"coperto": None, "sole a 10°": 10, "sole a 20°": 20, "sole a 45°": 45}
DIAMETRI = (8, 10, 12, 15, 18, 22)
MM = 2.65                    # 5 m di quota
VECCHIA = "--vecchia" in sys.argv


def _fotogramma(arg):
    seme, elenco, percorso = arg
    cv2.setNumThreads(1)
    rete, cerca = c.Rete(c.PESI), None if VECCHIA else c.cercatrice()
    intera = cv2.imread(percorso, cv2.IMREAD_COLOR)[:1530, :2720]
    par = c.Parametri(min_cm=2.1, max_cm=10.5)
    fuori = []
    for luce, gradi in LUCI.items():
        r, im, posti = np.random.default_rng(seme), intera.copy(), []
        posti_max = int(im.shape[0] * im.shape[1] / 180 ** 2 / 2)
        for k in range(20 * posti_max):
            x, y = r.uniform(70, im.shape[1] - 70), r.uniform(70, im.shape[0] - 70)
            d = DIAMETRI[(seme + len(posti)) % len(DIAMETRI)]
            if len(posti) < posti_max and all(math.hypot(x - a, y - b) > 130 for a, b, _ in posti):
                if ms.disegna(im, x, y, d, r, "meteorite", (r.uniform(0, 6.28), gradi and math.radians(gradi))):
                    posti.append((x, y, d))
        q = c.QuadroFoto(im)
        t = c.rileva(q.y, MM, par, cerca)
        p = np.array([(o.x, o.y) for o in t]).reshape(-1, 2)
        u = rete.uscite([c.ritaglio_rete(q, o) for o in t])
        libero = np.ones(len(t), bool)
        for x, y, d in posti:
            vicini = np.hypot(p[:, 0] - x, p[:, 1] - y) < max(4, 0.6 * d)
            fuori.append((elenco, luce, d, vicini.any(), bool((u[vicini] >= 0).any())))
            libero &= ~vicini
        fuori.append((elenco, luce, 0, libero.sum() / q.y.size * 1e6, (u[libero] >= 0).sum() / q.y.size * 1e6))
    return fuori


def fotogrammi(elenchi):
    lavori = []
    for f in elenchi:
        with open(f) as g:
            lavori += [(len(lavori) + i, os.path.basename(f), r.strip()) for i, r in enumerate(g) if r.strip()]
    with Pool() as pool:
        dati = sum(pool.map(_fotogramma, lavori, chunksize=1), [])
    print("percentuale di meteoriti trovati nel singolo fotogramma / con punteggio di almeno 50")
    print(f"{'terreno e luce':<28}" + "".join(f"{d:>4} px  " for d in DIAMETRI) + "  falsi per Mpx: trovati / da 50")
    for f in elenchi:
        for luce in LUCI:
            gruppo = [q for q in dati if q[:2] == (os.path.basename(f), luce)]
            celle = [np.mean([q[3:] for q in gruppo if q[2] == d], 0) for d in (*DIAMETRI, 0)]
            print(f"{os.path.basename(f)[:-4] + ', ' + luce:<28}"
                  + "".join(f"{100 * a:3.0f}/{100 * b:<3.0f}  " for a, b in celle[:-1]) + f"  {celle[-1][0]:.0f} / {celle[-1][1]:.0f}")


def confronta(video):
    """Esito del programma, oggetti veri, punteggio di ognuno (None se mancato) ed errore di posizione in metri."""
    e = c.analizza_video(video, c.Opzioni(c.Parametri(*c.limiti_da_massa(100, 700))), c.Rete(c.PESI),
                         None if VECCHIA else c.cercatrice())
    with open(os.path.splitext(video)[0] + "_veri.json") as f:
        volo = json.load(f)
    veri = volo.pop("oggetti")
    v = np.array([(o["x"], o["y"]) for o in veri])
    punti, errori, altri = [None] * len(veri), [], []
    for k in sorted(e.candidati, key=lambda q: -q.punteggio):
        A = cv2.invertAffineTransform(volo_di_prova.inquadratura(k.t, **volo))
        d = np.hypot(*(v - A @ (k.x, k.y, 1)).T) * volo["mm"] / 10
        j = int(d.argmin())
        if d[j] >= 0.6 * veri[j]["cm"]:
            altri.append(k.punteggio)
        elif punti[j] is None:
            punti[j] = k.punteggio
            if k.lat is not None:
                est, nord = c.in_metri(k.lat, k.lon, volo_di_prova.LAT0, volo_di_prova.LON0)
                errori.append(math.dist((est, nord), (v[j][0] * volo["mm"] / 1000, (volo["alto"] - v[j][1]) * volo["mm"] / 1000)))
    return e, veri, punti, errori, altri


def voli(video):
    with Pool(min(len(video), 2)) as pool:
        esiti = pool.map(confronta, video, chunksize=1)
    print(f"{'volo':<18}{'punteggio':>9}{'meteoriti trovati':>22}{'95%':>12}{'falsi disegnati':>17}{'altri per ettaro':>18}")
    for f, (e, veri, punti, errori, altri) in zip(video, esiti):
        area = c.area_esaminata([e], 3)[0] / 10000
        met = [q or 0 for o, q in zip(veri, punti) if o["tipo"] == "meteorite"]
        falsi = [q or 0 for o, q in zip(veri, punti) if o["tipo"] != "meteorite"]
        # Punteggio che lascia nel report 500 candidati per ettaro, circa mezz'ora di controllo a vista.
        gestibile = sorted(altri, reverse=True)[:max(1, round(500 * area))][-1] if altri else 50
        for minimo in (50, 80, round(gestibile)):
            n = sum(q >= minimo for q in met)
            a, b = c.intervallo(n, len(met))
            print(f"{os.path.basename(f)[:-4]:<18}{'da ' + str(minimo):>9}{f'{n} su {len(met)}, {100 * n / len(met):.0f}%':>22}"
                  f"{f'{100 * a:.0f}-{100 * b:.0f}%':>12}{f'{sum(q >= minimo for q in falsi)} su {len(falsi)}':>17}"
                  f"{sum(q >= minimo for q in altri) / area:>18.0f}")
        mancati = sorted(round(o["cm"], 1) for o, q in zip(veri, punti) if o["tipo"] == "meteorite" and q is None)
        print(f"  mancati (cm): {mancati}; errore di posizione {np.median(errori):.1f} m; area {10000 * area:.0f} m²", flush=True)


if __name__ == "__main__":
    argomenti = [a for a in sys.argv[2:] if a != "--vecchia"]
    {"fotogrammi": fotogrammi, "voli": voli}[sys.argv[1]](argomenti)
