"""Mette i pesi addestrati in fondo al programma. Uso: python inserisci_pesi.py PESI.npz"""
import base64
import os
import sys
import textwrap

FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cercameteoriti.py")
SEGNO = "# Pesi della rete neurale, creati da sviluppo/addestra.py.\n"
with open(FILE, encoding="utf-8") as f:
    testo = f.read().split(SEGNO)[0].rstrip() + "\n\n\n"
with open(sys.argv[1], "rb") as f:
    dati = "\n".join(textwrap.wrap(base64.b85encode(f.read()).decode(), 110, break_on_hyphens=False))
with open(FILE, "w", encoding="utf-8") as f:
    f.write(f'{testo}{SEGNO}PESI = """\n{dati}\n"""\n\nif __name__ == "__main__":\n    sys.exit(main())\n')
