"""Prove automatiche. Uso: python sviluppo/prove.py"""
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest

import av
import cv2
import numpy as np
from PIL import Image

QUI = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(QUI), QUI]
import cercameteoriti as c
import meteoriti_sintetici as ms

T = "1\n00:00:01,000 --> 00:00:01,033\n"
RETE = c.Rete(c.PESI)


def terreno(largo, alto, seme=0):
    r = np.random.default_rng(seme)
    somma = sum(cv2.resize(r.normal(size=(alto // p + 2, largo // p + 2)).astype(np.float32) * a, (largo, alto))
                for p, a in ((1, 7), (4, 8), (40, 9), (400, 12)))
    return np.clip(np.array([88, 132, 158]) + somma[..., None], 0, 255).astype(np.uint8)


PIETRE = [(2.4, 1.6, 8), (5.0, 2.6, 6), (8.0, 1.8, 10)]     # est, sud (m), diametro (cm)


def crea_video(percorso, testo=None, secondi=6, mm=5.0):
    """Volo verso est sopra tre pietre. `testo(t, est)` dà i sottotitoli interni."""
    suolo = terreno(2400, 900)
    r = np.random.default_rng(1)
    for e, s, cm in PIETRE:
        ms.disegna(suolo, e * 1000 / mm, s * 1000 / mm, cm * 10 / mm, r, "meteorite", (0.5, 1.2))
    with av.open(percorso, "w") as f:
        v = f.add_stream("libx264", rate=15, options={"crf": "16", "preset": "veryfast"})
        v.codec_context.width, v.codec_context.height, v.codec_context.pix_fmt = 960, 720, "yuv420p"
        for i in range(secondi * 15):
            x = 40 + i * 1300 // (secondi * 15)
            q = av.VideoFrame.from_ndarray(suolo[90:810, x:x + 960].copy(), format="bgr24")
            for p in v.encode(q):
                f.mux(p)
        for p in v.encode():
            f.mux(p)
    righe = []
    for i in range(secondi * 2 + 1):
        t = i / 2
        est = (40 + t * 1300 / secondi + 480) * mm / 1000
        a, b = (f"00:00:{int(q):02d},{round(q % 1 * 1000):03d}" for q in (t, t + 0.5))
        righe.append(f"{i + 1}\n{a} --> {b}\n{testo(est)}\n" if testo else "")
    return "\n".join(righe)


def dji(est):
    lon = 9.0 + est / (c.METRI_PER_GRADO * math.cos(math.radians(45)))
    return f"[focal_len: 24.00] [latitude: 45.0000000] [longitude: {lon:.7f}] [rel_alt: 3.330 abs_alt: 100.0]"


class Telemetria(unittest.TestCase):
    def controlla(self, testo, lat, lon, quota, **altro):
        p, = c.analizza_srt(T + testo + "\n")
        self.assertEqual((p.t, p.lat, p.lon, p.quota), (1.0, lat, lon, quota))
        for k, v in altro.items():
            self.assertEqual(getattr(p, k), v)

    def test_formati(self):
        self.controlla("[focal_len : 240] [latitude: 45.5] [longitude: 9.1] [rel_alt: 10.2 abs_alt: 142.7]</font>",
                       45.5, 9.1, 10.2, focale=24)
        self.controlla("[latitude: -31.5] [longtitude: 129.1] [rel_alt: 6.000 abs_alt: 1]", -31.5, 129.1, 6)
        self.controlla("GPS(36.6146,-6.1120,0.0M) BAROMETER:9.3M", 36.6146, -6.112, 9.3)
        # Mavic Mini: longitudine per prima, il terzo numero sono i satelliti
        self.controlla("F/2.8, SS 206.14, ISO 150, EV 0, GPS (12.4964, 41.9028, 15), D 24.26m, H 6.00m, H.S 0.00m/s",
                       41.9028, 12.4964, 6)
        self.controlla("F/2.8, GPS (-58.8517, -34.2379, 15), D 1.0m, H 85.80m", -34.2379, -58.8517, 85.8)
        self.controlla("[latitude: 0.000000] [longitude: 0.000000] [rel_alt: 5.0 abs_alt: 0]", None, None, 5)

    def test_airdata(self):
        testa = "time(millisecond),datetime(utc),latitude,longitude,height_above_takeoff(feet),isVideo,gimbal_pitch(degrees)\n"
        righe = [f"{t * 100},2026-12-26 10:{t // 600:02d}:{t // 10 % 60:02d},{45 + t * 1e-6:.6f},9.0,{32.8084},"
                 f"{int(100 <= t < 400 or 600 <= t < 1500)},-90\n" for t in range(2000)]
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "volo.csv"), "w") as f:
                f.write(testa + "".join(righe))
            t = c._da_airdata(d, 90.0, None)
            self.assertAlmostEqual(t.a(0).lat, 45.0006, 6)
            self.assertAlmostEqual(t.a(5).quota, 10, 3)
            self.assertFalse(c._da_airdata(d, 200.0, None))


class Video(unittest.TestCase):
    def test_programma(self):
        with tempfile.TemporaryDirectory() as d:
            srt = crea_video(os.path.join(d, "a.MP4"), dji)
            with open(os.path.join(d, "a.SRT"), "w") as f:
                f.write(srt)
            crea_video(os.path.join(d, "senza.mp4"))
            with open(os.path.join(d, "a.MP4"), "rb") as f, open(os.path.join(d, "rotto.mp4"), "wb") as g:
                g.write(f.read()[:2000])
            r = subprocess.run([sys.executable, os.path.join(os.path.dirname(QUI), "cercameteoriti.py"), d,
                                "--processi", "2"], capture_output=True, text=True, stdin=subprocess.DEVNULL)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("Quota di volo assente", r.stdout)
            self.assertIn("rotto.mp4: 0 candidati", r.stdout)
            nome, = [n for n in os.listdir(d) if n.endswith(".html")]
            with open(os.path.join(d, nome), encoding="utf-8") as f:
                testo = f.read()
        import html
        import re
        trovati = [json.loads(html.unescape(x)) for x in re.findall(r'data-x="([^"]*)"', testo)]
        for est, sud, cm in PIETRE:
            nord = 450 * 0.005 - sud
            vicini = [q for q in trovati if math.dist(c.in_metri(q[2], q[3], 45.0, 9.0), (est, nord)) < 0.3]
            self.assertEqual(len(vicini), 1, (est, sud, trovati))
            self.assertAlmostEqual(vicini[0][5], cm, delta=0.35 * cm)
        self.assertNotRegex(testo, "@[A-Z]+@")


class Foto(unittest.TestCase):
    def test_emisfero_sud(self):
        im = terreno(1600, 1000)
        ms.disegna(im, 800, 500, 20, np.random.default_rng(0), "meteorite", (1, 1.2))
        exif = Image.Exif()
        exif[0x8825] = {1: "S", 2: (31, 30, 0), 3: "E", 4: (129, 0, 0)}
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, "a.jpg")
            Image.fromarray(im[..., ::-1]).save(f, exif=exif, quality=95)
            e = c.analizza_foto(f, c.Opzioni(quota=4.5), RETE)
            self.assertTrue(c.analizza_foto(f, c.Opzioni(), RETE).avvisi)
        k, = [k for k in e.candidati if math.hypot(k.x - 800, k.y - 500) < 6]
        self.assertAlmostEqual(k.lat, -31.5)


if __name__ == "__main__":
    unittest.main()
