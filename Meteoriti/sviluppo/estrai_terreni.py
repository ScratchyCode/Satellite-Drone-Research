"""Salva fotogrammi dei voli, da usare come terreno su cui disegnare i meteoriti di addestramento.

Uso: python estrai_terreni.py CARTELLA_VIDEO CARTELLA_USCITA [SECONDI_FRA_LE_IMMAGINI]
È il modo più economico di adattare le reti a un luogo nuovo: stesso terreno, stessa luce e stessa camera.
Stampa l'elenco delle immagini, che è l'ingresso di crea_dati.py e crea_zone.py.
"""
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cercameteoriti as c

if __name__ == "__main__":
    cartella, uscita = sys.argv[1:3]
    ogni = float(sys.argv[3]) if len(sys.argv) > 3 else 4.0
    os.makedirs(uscita, exist_ok=True)
    for nome in sorted(os.listdir(cartella)):
        base, est = os.path.splitext(nome)
        if est.lower() in c.VIDEO and not nome.startswith("."):
            for t, q in c.fotogrammi(os.path.join(cartella, nome), 1 / ogni, []):
                f = os.path.join(uscita, f"{base}_{t:06.1f}.png")
                cv2.imwrite(f, q.bgr(0, 0, q.largo, q.alto))
                print(f)
