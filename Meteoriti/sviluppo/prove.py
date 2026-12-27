"""Prove automatiche. Uso: python sviluppo/prove.py"""
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree

import av
import cv2
import numpy as np
from PIL import Image

QUI = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(QUI), QUI]
import cercameteoriti as c
import meteoriti_sintetici as ms

T = "1\n00:00:01,000 --> 00:00:01,033\n"
RETE, CERCA = c.Rete(c.PESI), c.cercatrice()
PROGRAMMA = os.path.join(os.path.dirname(QUI), "cercameteoriti.py")


def lancia(*argomenti):
    return subprocess.run([sys.executable, PROGRAMMA, *argomenti], capture_output=True, text=True, stdin=subprocess.DEVNULL,
                          encoding="utf-8", env={**os.environ, "PYTHONIOENCODING": "utf-8"})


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
    return f"[focal_len: 24.00] [latitude: 45.0000000] [longitude: {lon:.7f}] [shutter : 1/1000.0] [rel_alt: 3.330 abs_alt: 100.0]"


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
                       41.9028, 12.4964, 6, scatto=1 / 206.14)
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
        """Dal video ai file di uscita, due volte: i risultati devono essere giusti e identici."""
        esiti = []
        with tempfile.TemporaryDirectory() as d:
            srt = crea_video(os.path.join(d, "a.MP4"), dji)
            with open(os.path.join(d, "a.SRT"), "w") as f:
                f.write(srt)
            crea_video(os.path.join(d, "senza.mp4"))
            with open(os.path.join(d, "a.MP4"), "rb") as f, open(os.path.join(d, "rotto.mp4"), "wb") as g:
                g.write(f.read()[:2000])
            for processi in ("1", "2"):
                uscita = os.path.join(d, "uscita" + processi)
                r = lancia(d, "--processi", processi, "-o", uscita)
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                self.assertIn("Quota di volo assente", r.stdout)
                self.assertIn("rotto.mp4: 0 candidati", r.stdout)
                file = {n.split("_")[0]: os.path.join(uscita, n) for n in os.listdir(uscita)}
                self.assertEqual(set(file), {"report", "mappa", "candidati", "analisi", "esempi"})
                with open(file["analisi"], encoding="utf-8") as f:
                    esiti.append(json.load(f))
            with open(file["report"], encoding="utf-8") as f:
                self.assertNotRegex(f.read(), "@[A-Z]+@")
            mappa = xml.etree.ElementTree.parse(file["mappa"])
            self.assertTrue(mappa.findall(".//{http://www.opengis.net/kml/2.2}Polygon"))
            with np.load(file["esempi"]) as z:
                self.assertEqual(z["X"].shape[1:], (c.LATO_RETE, c.LATO_RETE, 3))
                self.assertTrue(set(z["id"]) >= {k["id"] for k in esiti[1]["candidati"]})
            r = lancia("--controllo", d)
            self.assertEqual(r.returncode, 1)
            self.assertRegex(r.stdout, r"VA BENE +a\.MP4")
            self.assertRegex(r.stdout, r"DA RIFARE +senza\.mp4")
            impronta = c.impronta_file(os.path.join(d, "a.MP4"))
        for k in ("candidati", "file", "totali"):
            self.assertEqual(esiti[0][k], esiti[1][k])
        trovati = esiti[0]["candidati"]
        for est, sud, cm in PIETRE:
            nord = 450 * 0.005 - sud
            vicini = [q for q in trovati if math.dist(c.in_metri(q["lat"], q["lon"], 45.0, 9.0), (est, nord)) < 0.3]
            self.assertEqual(len(vicini), 1, (est, sud, trovati))
            self.assertAlmostEqual(vicini[0]["diametro_cm"], cm, delta=0.35 * cm)
        a = next(f for f in esiti[0]["file"] if f["nome"] == "a.MP4")
        self.assertEqual(a["sha256"], impronta)
        # Inquadratura di 4,8 x 3,6 m che avanza di 6,5 m, con un fotogramma esaminato ogni 0,43 m: la striscia è lunga
        # 11,3 m, ma i primi e gli ultimi due passi sono visti meno di 3 volte.
        self.assertAlmostEqual(esiti[0]["totali"]["area_esaminata_m2"], (11.3 - 4 * 0.43) * 3.6, delta=2.5)
        self.assertAlmostEqual(a["velocita_m_s"][1], 6.5 / 6, delta=0.05)
        self.assertAlmostEqual(a["strisciata_px"][1], 6.5 / 6 / 0.005 / 1000, delta=0.02)


class Valutazione(unittest.TestCase):
    def test_intervallo(self):     # valori di riferimento del metodo di Wilson
        for (k, n), (a, b) in {(9, 12): (0.468, 0.911), (0, 10): (0, 0.278), (10, 10): (0.722, 1)}.items():
            self.assertAlmostEqual(c.intervallo(k, n)[0], a, 3)
            self.assertAlmostEqual(c.intervallo(k, n)[1], b, 3)

    def test_pietre(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "pietre.csv"), "w") as f:
                f.write("etichetta;diametro_cm;terreno\nP1;4,5;arato\nP2;5;arato\nP3;7;prato\n")
            def g(n, punti, tipo, nota):
                return {"giudizio": tipo, "note": nota, "id": str(n), "dati": [n, punti]}
            dati = {"area_m2": 500, "punteggi": [99, 90, 80, 60],
                    "giudizi": [g(1, 99, "prova", "p1"), g(2, 90, "prova", " P3 "), g(3, 80, "prova", "P3"), g(4, 60, "no", "")]}
            with open(os.path.join(d, "g.json"), "w") as f:
                json.dump(dati, f)
            r = lancia("--valuta", os.path.join(d, "pietre.csv"), os.path.join(d, "g.json"))
            self.assertEqual(r.returncode, 0, r.stderr)
            nome, = [n for n in os.listdir(d) if n.startswith("valutazione")]
            with open(os.path.join(d, nome)) as f:
                e = json.load(f)
        gruppi = {q["gruppo"]: (q["posate"], q["trovate"]) for q in e["gruppi"]}
        self.assertEqual(gruppi, {"tutte": (3, 2), "da 4 a 6 cm": (2, 1), "da 6 a 8 cm": (1, 1), "arato": (2, 1), "prato": (1, 1)})
        self.assertEqual((e["non_trovate"], e["altri_candidati"], e["altri_candidati_per_ettaro"]), (["P2"], 1, 20))

    def test_massa(self):
        self.assertAlmostEqual(c.diametro_da_massa(100), 3.87, 2)
        r = lancia("--piano", "--massa", "100", "700")
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_vicini(self):
        def k(video, t, est, cm=5):
            lat, lon = c.in_gradi(est, 0, 45.0, 8.0)
            return c.Candidato(video, t, 0, 0, cm, 3, 3, b"", 50, lat, lon, "pietra")
        v = c.segna_vicini([k("a", 10, 0), k("a", 12, 1), k("b", 12, 0.5), k("a", 60, 0.2), k("b", 90, 0.2, 15), k("b", 1, 9)])
        self.assertEqual([q and q[0] for q in v], [None, None, 1, 1, None, None])

    def test_area(self):
        """Due strisce che lasciano scoperto il centro: il buco deve comparire nella mappa."""
        def quadro(x0, y0, x1, y1):
            return [c.in_gradi(x, y, 45.0, 8.0) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
        lati = [quadro(0, 0, 20, 5), quadro(0, 15, 20, 20), quadro(0, 0, 5, 20), quadro(15, 0, 20, 20)]
        area, contorni = c.area_esaminata([c.Esito("a", impronte=lati * 3 + [quadro(5, 5, 15, 15)] * 2)], 3)
        self.assertAlmostEqual(area, 300, delta=2)
        self.assertEqual([len(b) for _, b in contorni], [1])


class Foto(unittest.TestCase):
    def test_emisfero_sud(self):
        im = terreno(1600, 1000)
        ms.disegna(im, 800, 500, 20, np.random.default_rng(0), "meteorite", (1, 1.2))
        exif = Image.Exif()
        exif[0x8825] = {1: "S", 2: (31, 30, 0), 3: "E", 4: (129, 0, 0)}
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, "a.jpg")
            Image.fromarray(im[..., ::-1]).save(f, exif=exif, quality=95)
            e = c.analizza_foto(f, c.Opzioni(quota=4.5), RETE, CERCA)
            self.assertTrue(c.analizza_foto(f, c.Opzioni(), RETE, CERCA).avvisi)
        k, = [k for k in e.candidati if math.hypot(k.x - 800, k.y - 500) < 6]
        self.assertAlmostEqual(k.lat, -31.5)


if __name__ == "__main__":
    unittest.main()
