"""Mette i pesi addestrati in fondo al programma.

Uso: python inserisci_pesi.py PESI.npz                rete che dà il punteggio (da addestra.py o riaddestra.py)
     python inserisci_pesi.py RICERCA.onnx SOGLIA     rete di ricerca (da addestra_ricerca.py)
"""
import base64
import os
import re
import sys
import textwrap
import zlib

FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cercameteoriti.py")


def sostituisci(testo, nome, dati):
    righe = "\n".join(textwrap.wrap(base64.b85encode(dati).decode(), 110, break_on_hyphens=False))
    nuovo, n = re.subn(rf'^{nome} = """\n.*?"""', lambda _: f'{nome} = """\n{righe}\n"""', testo, flags=re.M | re.S)
    if n != 1:
        sys.exit(f"{nome} non trovato in {FILE}")
    return nuovo


if __name__ == "__main__":
    with open(FILE, encoding="utf-8") as f:
        testo = f.read()
    with open(sys.argv[1], "rb") as f:
        dati = f.read()
    if sys.argv[1].endswith(".onnx"):
        testo = sostituisci(testo, "PESI_RICERCA", zlib.compress(dati, 9))
        testo = re.sub(r"^SOGLIA_RICERCA = .*$", f"SOGLIA_RICERCA = {float(sys.argv[2])}", testo, flags=re.M)
    else:
        testo = sostituisci(testo, "PESI", dati)
    with open(FILE, "w", encoding="utf-8") as f:
        f.write(testo)
