"""Crea un volo simulato come quello di un Mavic Mini: video 2.7K, sottotitoli con GPS a 4 decimali, un punto al secondo.

Uso: python volo_di_prova.py USCITA.mp4 FOTO1 MM1 [FOTO2 MM2 ...] [--seme 1] [--quota 5] [--velocita 2]
                             [--massa 100 700] [--sole 18 | --coperto]
Le foto sono terreni reali con la loro scala in mm per pixel. Accanto al video scrive le posizioni vere (.json):
due terzi degli oggetti sono meteoriti, gli altri oggetti che possono trarre in inganno.
"""
import argparse
import json
import math
import os
import subprocess
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cercameteoriti as c
import meteoriti_sintetici as ms

LARGO, ALTO, FPS = 2720, 1530, 30
LAT0, LON0 = 45.4567, 9.1234


def inquadratura(t, mm, margine, velocita, alto):
    """Matrice che porta dai pixel del terreno a quelli del fotogramma all'istante t."""
    cx, cy = margine + velocita * t * 1000 / mm, alto / 2 + 25 * math.sin(t * 1.3)
    A = cv2.getRotationMatrix2D((cx, cy), 20 + 1.5 * math.sin(t), 1 + 0.01 * math.sin(t * 0.7))
    A[:, 2] += (LARGO / 2 - cx, ALTO / 2 - cy)
    return A


def main():
    p = argparse.ArgumentParser()
    p.add_argument("uscita")
    p.add_argument("foto", nargs="+", help="immagine e mm per pixel, alternati")
    p.add_argument("--seme", type=int, default=1)
    p.add_argument("--quota", type=float, default=5.0)
    p.add_argument("--velocita", type=float, default=2.0)
    p.add_argument("--massa", type=float, nargs=2, default=(100, 700))
    p.add_argument("--sole", type=float, default=18.0, help="gradi sull'orizzonte")
    p.add_argument("--coperto", action="store_true")
    p.add_argument("--ogni", type=float, default=1.3, help="metri di volo per ogni oggetto")
    a = p.parse_args()
    mm = c.mm_per_pixel(a.quota, LARGO)
    r = np.random.default_rng(a.seme)
    pezzi = []
    for f, scala in zip(a.foto[::2], a.foto[1::2]):
        im = cv2.imread(f, cv2.IMREAD_COLOR)
        s = float(scala) / mm
        im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        while im.shape[0] < 2100:
            im = np.vstack([im, im[::-1]])
        pezzi.append(im[:2100])
    suolo = np.hstack(pezzi)
    h, w = suolo.shape[:2]
    margine = 1600
    sole = (r.uniform(0, 6.28), None if a.coperto else math.radians(a.sole))
    veri, quanti = [], round((w - 2 * margine) * mm / 1000 / a.ogni)
    while len(veri) < quanti:
        x, y = r.uniform(margine, w - margine), r.uniform(700, h - 700)
        massa = math.exp(r.uniform(*np.log(a.massa)))
        cm = c.diametro_da_massa(massa)
        tipo = "meteorite" if len(veri) % 3 < 2 else str(r.choice(ms.FALSI))
        if all(math.hypot(x - u, y - v) > 110 for u, v, *_ in veri) and ms.disegna(suolo, x, y, cm * 10 / mm, r, tipo, sole):
            veri.append((x, y, cm, tipo))
    base = os.path.splitext(a.uscita)[0]
    with open(base + "_veri.json", "w") as f:
        json.dump({"mm": mm, "margine": margine, "velocita": a.velocita, "alto": h,
                   "oggetti": [{"tipo": tipo, "cm": round(cm, 2), "x": x, "y": y} for x, y, cm, tipo in veri]}, f)
    durata = (w - 2 * margine) * mm / 1000 / a.velocita
    with open(base + "_tmp.srt", "w") as f:
        for i in range(int(durata) + 1):
            lat = LAT0 + (h / 2) * mm / 1000 / c.METRI_PER_GRADO
            lon = LON0 + (margine * mm / 1000 + i * a.velocita) / (c.METRI_PER_GRADO * math.cos(math.radians(LAT0)))
            f.write(f"{i + 1}\n00:{i // 60:02d}:{i % 60:02d},000 --> 00:{(i + 1) // 60:02d}:{(i + 1) % 60:02d},000\n"
                    f"F/2.8, SS 1000.0, ISO 100, EV 0, DZOOM 1.000, GPS ({lon:.4f}, {lat:.4f}, 15), D 24.26m, "
                    f"H {a.quota:.2f}m, H.S {a.velocita:.2f}m/s, V.S 0.00m/s\n\n")
    video = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{LARGO}x{ALTO}", "-r", str(FPS),
         "-i", "-", "-i", base + "_tmp.srt", "-c:v", "libx264", "-preset", "veryfast", "-bf", "0", "-g", "30",
         "-b:v", "40M", "-pix_fmt", "yuv420p", "-c:s", "mov_text", a.uscita], stdin=subprocess.PIPE)
    for i in range(int(durata * FPS)):
        A = inquadratura(i / FPS, mm, margine, a.velocita, h)
        video.stdin.write(cv2.warpAffine(suolo, A, (LARGO, ALTO), flags=cv2.INTER_LINEAR,
                                         borderMode=cv2.BORDER_REFLECT).tobytes())
    video.stdin.close()
    video.wait()
    os.remove(base + "_tmp.srt")
    print(a.uscita, f"{durata:.0f} s, {mm:.2f} mm per pixel, {len(veri)} oggetti")


if __name__ == "__main__":
    main()
