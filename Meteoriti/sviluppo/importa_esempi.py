"""Raccoglie gli esempi veri in un solo file per riaddestra.py.

Uso: python importa_esempi.py USCITA.npz FILE_O_CARTELLA [...]
Accetta, anche insieme:
  - cartelle con i file esempi_*.npz creati dal programma e giudizi_*.json salvati dal report;
  - cartelle di fotografie, con sottocartelle "meteoriti" e "falsi" e un solo oggetto vicino al centro di ogni foto.
Con i giudizi Sì e Prova l'oggetto conta come meteorite, con No come falso; i Forse non si usano.
"""
import base64
import glob
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cercameteoriti as c

TIPI = {"si": "meteorite", "prova": "meteorite", "no": "naturale"}


def da_report(cartella):
    """(ritaglio, tipo, provenienza) dai voli analizzati."""
    giudizi = {}
    for f in sorted(glob.glob(os.path.join(glob.escape(cartella), "giudizi_*.json"))):
        with open(f, encoding="utf-8") as g:
            for q in json.load(g)["giudizi"]:
                giudizi[q["id"]] = q
    usati = set()
    for f in sorted(glob.glob(os.path.join(glob.escape(cartella), "esempi_*.npz"))):
        with np.load(f) as d:
            X, ident, sorgente = d["X"], d["id"], d["sorgente"]
        for x, i, s in zip(X, ident.tolist(), sorgente.tolist()):
            tipo = TIPI.get(giudizi[i]["giudizio"]) if i in giudizi else None if i else "naturale"
            if tipo:
                usati.add(i)
                yield x, tipo, s
    for i, q in giudizi.items():     # senza il file degli esempi restano le foto del report
        if i not in usati and q["giudizio"] in TIPI:
            im = cv2.imdecode(np.frombuffer(base64.b64decode(q["foto"].split(",")[1]), np.uint8), cv2.IMREAD_COLOR)
            x = da_foto(im)
            if x is not None:
                yield x, TIPI[q["giudizio"]], q["dati"][6]


def da_foto(im):
    """Ritaglio dell'oggetto più vicino al centro, None se non se ne riconosce uno."""
    s = 1000 / max(im.shape[:2])
    if s < 1:
        im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    q = c.QuadroFoto(im)
    trovati = c.rileva(q.y, 10.0, c.Parametri(min_cm=6, max_cm=0.6 * min(q.y.shape), contrasto=1.8, contrasto_min=10,
                                              stacco_min=0.3))
    meta = np.array([q.largo / 2, q.alto / 2])
    vicini = [r for r in trovati if np.hypot(*(meta - (r.x, r.y))) < max(0.12 * q.largo, 0.5 * r.diametro)]
    return c.ritaglio_rete(q, max(vicini, key=lambda r: r.diametro)) if vicini else None


def da_cartella(cartella):
    for nome in sorted(os.listdir(cartella)):
        sotto = os.path.join(cartella, nome)
        tipo = {"meteoriti": "meteorite", "dipinti": "meteorite", "falsi": "naturale"}.get(nome.lower())
        if not tipo or not os.path.isdir(sotto):
            continue
        saltate = 0
        for f in sorted(os.listdir(sotto)):
            if os.path.splitext(f)[1].lower() in c.FOTO:
                im = cv2.imdecode(np.fromfile(os.path.join(sotto, f), np.uint8), cv2.IMREAD_COLOR)
                x = da_foto(im) if im is not None else None
                if x is None:
                    saltate += 1
                else:
                    yield x, tipo, f"{nome}/{f}"
        if saltate:
            print(f"{sotto}: {saltate} foto saltate, nessun oggetto scuro riconoscibile vicino al centro")


if __name__ == "__main__":
    X, tipi, prov = [], [], []
    for cartella in sys.argv[2:]:
        for x, t, p in [*da_report(cartella), *da_cartella(cartella)]:
            X.append(x)
            tipi.append(t)
            prov.append(p)
    if not X:
        sys.exit("Nessun esempio trovato.")
    np.savez_compressed(sys.argv[1], X=np.array(X, np.uint8), tipo=np.array(tipi), provenienza=np.array(prov))
    print(sys.argv[1], dict(zip(*(v.tolist() for v in np.unique(tipi, return_counts=True)))), "ritagli da",
          len(set(prov)), "video o foto")
