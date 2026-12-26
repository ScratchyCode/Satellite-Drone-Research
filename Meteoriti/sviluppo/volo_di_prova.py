"""Crea un volo simulato come quello di un Mavic Mini: video 2.7K, sottotitoli con GPS a 4 decimali, un punto al secondo.

Uso: python volo_di_prova.py USCITA.mp4 SEME FOTO1 MM1 [FOTO2 MM2 ...]
Le foto sono terreni reali con la loro scala in mm per pixel. Accanto al video scrive le posizioni vere (.csv).
"""
import csv
import math
import os
import subprocess
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import meteoriti_sintetici as ms

LARGO, ALTO, FPS, QUOTA, VELOCITA = 2720, 1530, 30, 8.0, 3.0
MM = QUOTA * 34.6 / 24 * 1000 / LARGO
LAT0, LON0 = 45.4567, 9.1234


def main():
    uscita, seme = sys.argv[1], int(sys.argv[2])
    r = np.random.default_rng(seme)
    pezzi = []
    for f, mm in zip(sys.argv[3::2], sys.argv[4::2]):
        im = cv2.imread(f, cv2.IMREAD_COLOR)
        s = float(mm) / MM
        im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        if im.shape[0] < 2100:
            im = np.vstack([im, im[::-1]])
        pezzi.append(im[:2100])
    suolo = np.hstack(pezzi)
    h, w = suolo.shape[:2]
    margine = 1600
    veri = []
    sole = (r.uniform(0, 6.28), math.radians(50))
    while len(veri) < 6 * len(pezzi):
        x, y, cm = r.uniform(margine, w - margine), r.uniform(700, h - 700), r.uniform(3.5, 12)
        tipo = "meteorite" if len(veri) % 3 < 2 else str(r.choice(ms.FALSI))
        if all(math.hypot(x - a, y - b) > 150 for a, b, _, _ in veri) and ms.disegna(suolo, x, y, cm * 10 / MM, r, tipo, sole):
            veri.append((x, y, cm, tipo))
    with open(os.path.splitext(uscita)[0] + "_veri.csv", "w", newline="") as f:
        out = csv.writer(f)
        for x, y, cm, tipo in veri:
            out.writerow([tipo, round(cm, 1), LAT0 + (h - y) * MM / 1000 / 111320,
                          LON0 + x * MM / 1000 / (111320 * math.cos(math.radians(LAT0)))])
    durata = (w - 2 * margine) * MM / 1000 / VELOCITA
    srt = os.path.splitext(uscita)[0] + "_tmp.srt"
    with open(srt, "w") as f:
        for i in range(int(durata) + 1):
            lat = LAT0 + (h / 2) * MM / 1000 / 111320
            lon = LON0 + (margine * MM / 1000 + i * VELOCITA) / (111320 * math.cos(math.radians(LAT0)))
            f.write(f"{i + 1}\n00:{i // 60:02d}:{i % 60:02d},000 --> 00:{(i + 1) // 60:02d}:{(i + 1) % 60:02d},000\n"
                    f"F/2.8, SS 1250.0, ISO 100, EV 0, DZOOM 1.000, GPS ({lon:.4f}, {lat:.4f}, 15), D 24.26m, "
                    f"H {QUOTA:.2f}m, H.S {VELOCITA:.2f}m/s, V.S 0.00m/s\n\n")
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{LARGO}x{ALTO}",
                          "-r", str(FPS), "-i", "-", "-i", srt, "-c:v", "libx264", "-preset", "veryfast", "-bf", "0", "-g", "30",
                          "-b:v", "40M", "-pix_fmt", "yuv420p", "-c:s", "mov_text", uscita], stdin=subprocess.PIPE)
    for i in range(int(durata * FPS)):
        t = i / FPS
        cx, cy = margine + VELOCITA * t * 1000 / MM, h / 2 + 25 * math.sin(t * 1.3)
        A = cv2.getRotationMatrix2D((cx, cy), 20 + 1.5 * math.sin(t), 1 + 0.01 * math.sin(t * 0.7))
        A[:, 2] += (LARGO / 2 - cx, ALTO / 2 - cy)
        p.stdin.write(cv2.warpAffine(suolo, A, (LARGO, ALTO), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT).tobytes())
    p.stdin.close()
    p.wait()
    os.remove(srt)
    print(uscita, f"{durata:.0f} s, {MM:.2f} mm per pixel, {len(veri)} oggetti")


main()
