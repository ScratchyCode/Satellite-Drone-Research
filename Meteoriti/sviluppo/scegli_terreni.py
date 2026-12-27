"""Sceglie in ogni fotografia la porzione più uniforme, se c'è: di solito è terreno ripreso da vicino.

Uso: python scegli_terreni.py CARTELLA_FOTO CARTELLA_USCITA
Serve a ricavare terreni di addestramento da raccolte generiche come Open Images, in cui le etichette "fango" o
"paglia" comprendono anche paesaggi, animali e persone.
"""
import glob
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np

LATO, SOGLIA = 448, 3.3


def scegli(percorso):
    cv2.setNumThreads(1)
    im = cv2.imread(percorso)
    if im is None or max(im.shape[:2]) < 900:
        return None
    lum = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    dettaglio = np.abs(lum - cv2.GaussianBlur(lum, (0, 0), 4))
    colore = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32)
    alto, largo = lum.shape
    migliore = None
    for y in range(alto // 4, alto - LATO + 1, 40):
        for x in range(0, largo - LATO + 1, 64):
            luce, fine, tinta = (cv2.resize(v[y:y + LATO, x:x + LATO], (6, 6), interpolation=cv2.INTER_AREA)
                                 for v in (lum, dettaglio, colore))
            if fine.min() < 2.5:      # cielo, acqua, sfocato
                continue
            voto = luce.std() / 12 + np.log(fine).std() * 3 + tinta[..., 1:].reshape(-1, 2).std(0).sum() / 4
            if migliore is None or voto < migliore[0]:
                migliore = voto, x, y
    return (percorso, *migliore[1:]) if migliore and migliore[0] < SOGLIA else None


if __name__ == "__main__":
    os.makedirs(sys.argv[2], exist_ok=True)
    with Pool() as pool:
        for r in pool.imap(scegli, sorted(glob.glob(os.path.join(glob.escape(sys.argv[1]), "*.jpg"))), chunksize=8):
            if r:
                f, x, y = r
                nome = os.path.join(sys.argv[2], os.path.splitext(os.path.basename(f))[0] + ".png")
                cv2.imwrite(nome, cv2.imread(f)[y:y + LATO, x:x + LATO])
                print(nome)
