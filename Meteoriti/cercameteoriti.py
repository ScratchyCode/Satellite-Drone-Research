#!/usr/bin/env python3
"""Cerca possibili meteoriti nei video di un drone e crea un report HTML con le coordinate GPS.

Uso:
    pip install numpy opencv-python-headless av pillow
    python cercameteoriti.py --piano --massa 100 700          come volare per cercare pietre di quella massa
    python cercameteoriti.py --controllo CARTELLA             sul campo: i video sono utilizzabili?
    python cercameteoriti.py CARTELLA --massa 100 700         analisi e report
    python cercameteoriti.py --valuta PIETRE.csv GIUDIZI.json quante pietre di prova sono state trovate

Come funziona:
 1. legge i video e la telemetria (sottotitoli nel video, file SRT o CSV di AirData);
 2. cerca oggetti scuri e compatti delle dimensioni giuste, con una rete neurale e con il contrasto sul terreno;
 3. tiene solo quelli che ricompaiono nello stesso punto del terreno in più fotogrammi;
 4. una seconda rete neurale dà un punteggio a ogni candidato;
 5. salva report HTML, mappa KML con l'area esaminata, tabella CSV, registrazione dell'analisi (JSON) ed esempi
    per i futuri addestramenti (NPZ).
"""
import argparse
import base64
import bisect
import concurrent.futures as futures
import csv
import datetime
import glob
import hashlib
import html
import io
import json
import math
import os
import platform
import queue
import re
import sys
import threading
import time
import zlib
from collections import deque
from dataclasses import asdict, dataclass, field, replace

# Le matrici della rete sono piccole: più thread per moltiplicarle rallentano e basta. Va deciso prima di numpy.
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

try:
    import av
    import cv2
    import numpy as np
    from PIL import Image
except ImportError as errore:
    sys.exit(f"Manca una libreria ({errore.name}). Installare tutto con:\n"
             "    pip install numpy opencv-python-headless av pillow")

VERSIONE = "2.0.0"
VIDEO = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".mts"}
FOTO = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}

# Larghezza equivalente (mm) dell'inquadratura per un sensore 4:3 come quello del Mavic Mini. La focale
# equivalente è riferita alla diagonale del formato 35 mm: 43,27 mm * 4/5.
LARGHEZZA_EQ = 34.6
FOCALE_EQ = 24.0            # Mavic Mini, usata se la telemetria non la indica
METRI_PER_GRADO = 111320.0

LATO_RETE = 48              # pixel dell'immagine data alla rete
PIXEL_MINIMI = 6.0          # sotto questo diametro un oggetto non è riconoscibile
PIXEL_LAVORO = 9.0          # l'immagine viene ridotta finché la pietra minima misura così
PASSO_RICERCA = 4           # pixel per cella nell'uscita della rete di ricerca
FASCIA = 2.0                # rapporto fra pietra più grande e più piccola in ogni passata di ricerca


# ---------------------------------------------------------------------------------------------------------
# Telemetria
# ---------------------------------------------------------------------------------------------------------

@dataclass
class Punto:
    t: float = 0.0               # secondi dall'inizio del video
    lat: float | None = None
    lon: float | None = None
    quota: float | None = None   # metri sopra il punto di decollo
    focale: float | None = None  # mm equivalenti 35 mm
    pitch: float | None = None   # -90 = camera verso il basso
    yaw: float | None = None     # direzione del lato alto dell'immagine, gradi da nord
    passo_gps: float = 0.0       # risoluzione delle coordinate, in metri
    scatto: float | None = None  # tempo di esposizione, in secondi


NUM = r"([+-]?\d+(?:\.\d+)?)"
RE_TEMPO = re.compile(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->")
RE_GPS = re.compile(rf"GPS\s*\(\s*{NUM}\s*,\s*{NUM}\s*,\s*{NUM}\s*M?\s*\)", re.I)
RE_ALTEZZA = [re.compile(rf"\brel_alt\s*:\s*{NUM}", re.I),
              re.compile(rf"\bH\s*[=:]?\s*{NUM}\s*m\b"),
              re.compile(rf"BAROMETER\s*:\s*{NUM}", re.I)]
RE_SCATTO = re.compile(rf"(?:\bSS\s*|\bSHUTTER\s*:\s*)(1/)?{NUM}", re.I)
RE_GIMBAL = re.compile(rf"G\.PRY\s*\(\s*{NUM}°?\s*,\s*{NUM}°?\s*,\s*{NUM}")


def _campo(nome, testo):
    m = re.search(rf"\b{nome}\s*:\s*{NUM}", testo, re.I)
    return m.group(1) if m else None


def _lat_lon(a, b, testo):
    """Nel formato GPS(a, b, h) l'ordine cambia con il modello di drone."""
    x, y = float(a), float(b)
    if abs(x) > 90:
        return b, a
    if abs(y) > 90:
        return a, b
    if 6 <= x <= 19 and 35 <= y <= 48:   # Italia, longitudine per prima
        return b, a
    if 6 <= y <= 19 and 35 <= x <= 48:
        return a, b
    return (b, a) if "F/" in testo else (a, b)


def punto_da_testo(t, testo):
    p = Punto(t=t)
    lat = _campo("latitude", testo)
    lon = _campo("longitude", testo) or _campo("longtitude", testo)  # refuso di alcuni firmware DJI
    if lat is None or lon is None:
        m = RE_GPS.search(testo)
        lat, lon = _lat_lon(m.group(1), m.group(2), testo) if m else (None, None)
    if lat is not None and (float(lat) or float(lon)):   # 0, 0 = nessun segnale GPS
        p.lat, p.lon = float(lat), float(lon)
        cifre = max(len(v.partition(".")[2]) for v in (lat, lon))
        p.passo_gps = METRI_PER_GRADO * 10.0 ** -cifre
    for regola in RE_ALTEZZA:
        m = regola.search(testo)
        if m:
            p.quota = float(m.group(1))
            break
    f = float(_campo("focal_len", testo) or 0)
    if f:
        p.focale = f / 10 if f >= 200 else f   # alcuni modelli scrivono 240 per 24 mm
    m = RE_SCATTO.search(testo)
    if m and float(m.group(2)) > 0:    # "SS 206.14" e "shutter : 1/500.0" indicano entrambi una frazione di secondo
        p.scatto = 1 / float(m.group(2))
    for nome in ("pitch", "yaw"):
        v = _campo(f"gb_{nome}", testo)
        setattr(p, nome, float(v) if v else None)
    m = RE_GIMBAL.search(testo)
    if m:
        p.pitch, p.yaw = float(m.group(1)), float(m.group(3))
    return p


class Telemetria:
    """Punti ordinati nel tempo, interrogabili per istante."""

    def __init__(self, punti, fonte=""):
        self.punti = sorted((p for p in punti if p.lat is not None or p.quota is not None), key=lambda p: p.t)
        self.fonte = fonte
        self._t = [p.t for p in self.punti]
        self.passo_gps = max((p.passo_gps for p in self.punti), default=0.0)

    def __bool__(self):
        return bool(self.punti)

    def a(self, t):
        """Punto interpolato all'istante t, None se lontano dai dati disponibili."""
        if not self.punti:
            return None
        i = bisect.bisect_right(self._t, t)
        prima, dopo = self.punti[max(i - 1, 0)], self.punti[min(i, len(self.punti) - 1)]
        if min(abs(prima.t - t), abs(dopo.t - t)) > 3:
            return None
        if dopo.t <= prima.t:
            return prima
        w = min(max((t - prima.t) / (dopo.t - prima.t), 0), 1)

        def misto(x, y):
            return (x if y is None else y) if x is None or y is None else x + (y - x) * w

        return Punto(t, misto(prima.lat, dopo.lat), misto(prima.lon, dopo.lon), misto(prima.quota, dopo.quota),
                     prima.focale, prima.pitch, prima.yaw, prima.passo_gps, prima.scatto)


def analizza_srt(testo):
    punti = []
    for blocco in re.split(r"\r?\n\s*\r?\n", testo):
        m = RE_TEMPO.search(blocco)
        if m:
            h, mi, s, ms = m.groups()
            t = int(h) * 3600 + int(mi) * 60 + int(s) + float("0." + ms)
            punti.append(punto_da_testo(t, blocco[m.end():]))
    return punti


def _sottotitoli_interni(percorso):
    """Il Mavic Mini può scrivere la telemetria come sottotitoli dentro il video."""
    punti = []
    with av.open(percorso) as c:
        for flusso in c.streams.subtitles[:1]:
            for pacchetto in c.demux(flusso):
                dati = bytes(pacchetto)
                if pacchetto.pts is None or not dati:
                    continue
                if flusso.codec_context.name == "mov_text":   # due byte di lunghezza, poi il testo
                    dati = dati[2:2 + int.from_bytes(dati[:2], "big")]
                punti.append(punto_da_testo(float(pacchetto.pts * flusso.time_base),
                                            dati.decode("utf-8", "replace")))
    return punti


def _righe_airdata(percorso):
    """Righe di un CSV di AirData: (ms, ora UTC, in registrazione, Punto)."""
    with open(percorso, encoding="utf-8-sig", errors="replace", newline="") as f:
        lettore = csv.reader(f)
        nomi = [n.strip().lower() for n in next(lettore, [])]

        def colonna(inizio):
            return next((i for i, n in enumerate(nomi) if n.startswith(inizio)), None)

        c = {k: colonna(v) for k, v in dict(ms="time(millisecond)", ora="datetime(utc)", lat="latitude",
                                            lon="longitude", quota="height_above_takeoff", video="isvideo",
                                            yaw="gimbal_heading", pitch="gimbal_pitch").items()}
        if any(c[k] is None for k in ("ms", "lat", "lon", "quota", "video")):
            return []
        unita = 0.3048 if "feet" in nomi[c["quota"]] or "(ft" in nomi[c["quota"]] else 1.0
        righe = []
        for r in lettore:
            try:
                v = {k: r[i].strip() for k, i in c.items() if i is not None}
                p = Punto(0.0, float(v["lat"]), float(v["lon"]), float(v["quota"]) * unita,
                          yaw=float(v["yaw"]) if v.get("yaw") else None,
                          pitch=float(v["pitch"]) if v.get("pitch") else None, passo_gps=0.1)
                if p.lat or p.lon:
                    righe.append((float(v["ms"]), v.get("ora", ""), v["video"] == "1", p))
            except (ValueError, IndexError):
                continue
    return righe


def _da_airdata(cartella, durata, creato):
    """Abbina il video al tratto di registrazione con la stessa durata, il più vicino nell'ora."""
    migliore = None
    for percorso in glob.glob(os.path.join(glob.escape(cartella), "*.csv")):
        righe = _righe_airdata(percorso)
        tratti, tratto = [], []
        for r in righe + [(0, "", False, None)]:
            if r[2]:
                tratto.append(r)
            elif tratto:
                tratti.append(tratto)
                tratto = []
        for tratto in tratti:
            scarto = abs((tratto[-1][0] - tratto[0][0]) / 1000 - durata)
            if scarto > 3:
                continue
            lontano = 0.0
            if creato:
                try:
                    ora = datetime.datetime.fromisoformat(tratto[0][1])
                    # Alcuni droni scrivono l'ora locale: si confrontano solo minuti e secondi.
                    lontano = abs((ora - creato).total_seconds() + 1800) % 3600 - 1800
                    lontano = abs(lontano)
                except ValueError:
                    pass
            voto = scarto + lontano / 10
            if migliore is None or voto < migliore[0]:
                migliore = (voto, tratto, os.path.basename(percorso))
    if migliore is None:
        return Telemetria([])
    inizio = migliore[1][0][0]
    for ms, _, _, p in migliore[1]:
        p.t = (ms - inizio) / 1000
    return Telemetria([r[3] for r in migliore[1]], f"AirData ({migliore[2]})")


def leggi_telemetria(percorso, durata, creato):
    t = Telemetria([])
    base = os.path.splitext(percorso)[0]
    for est in (".SRT", ".srt", ".Srt"):
        if not t and os.path.exists(base + est):
            with open(base + est, encoding="utf-8", errors="replace") as f:
                t = Telemetria(analizza_srt(f.read()), "file SRT")
    t = t or Telemetria(_sottotitoli_interni(percorso), "sottotitoli nel video")
    if not t or not t.passo_gps or t.passo_gps > 2:   # il CSV di AirData ha coordinate più precise
        preciso = _da_airdata(os.path.dirname(os.path.abspath(percorso)), durata, creato)
        if preciso:
            for p in preciso.punti:
                q = t.a(p.t)
                p.scatto = q.scatto if q else None
            t = preciso
    return t


def _gradi(valori, riferimento):
    g, m, s = (float(v) for v in valori)
    d = g + m / 60 + s / 3600
    return -d if str(riferimento).strip("\x00 ").upper() in ("S", "W") else d


def telemetria_foto(percorso):
    p = Punto()
    try:
        with Image.open(percorso) as im:
            exif = im.getexif()
            gps = exif.get_ifd(0x8825)
            p.focale = float(exif.get_ifd(0x8769).get(0xA405) or 0) or None
        if 2 in gps and 4 in gps:
            p.lat, p.lon = _gradi(gps[2], gps.get(1, "N")), _gradi(gps[4], gps.get(3, "E"))
    except (OSError, ValueError, TypeError, ZeroDivisionError):
        pass
    with open(percorso, "rb") as f:
        testa = f.read(262144).decode("latin-1")

    def xmp(nome):
        m = re.search(rf'drone-dji:{nome}(?:="|>){NUM}', testa)
        return float(m.group(1)) if m else None

    p.quota, p.pitch, p.yaw = xmp("RelativeAltitude"), xmp("GimbalPitchDegree"), xmp("GimbalYawDegree")
    return p


# ---------------------------------------------------------------------------------------------------------
# Geometria
# ---------------------------------------------------------------------------------------------------------

def mm_per_pixel(quota, larghezza_px, focale=FOCALE_EQ):
    return quota * LARGHEZZA_EQ / focale * 1000 / larghezza_px


def in_metri(lat, lon, lat0, lon0):
    """Est, nord in metri rispetto a (lat0, lon0)."""
    return ((lon - lon0) * METRI_PER_GRADO * math.cos(math.radians(lat0)), (lat - lat0) * METRI_PER_GRADO)


def in_gradi(est, nord, lat0, lon0):
    return (lat0 + nord / METRI_PER_GRADO, lon0 + est / (METRI_PER_GRADO * math.cos(math.radians(lat0))))


def ruota(dx, dy, yaw):
    """Da destra/alto nell'immagine a est/nord."""
    a = math.radians(yaw)
    return dx * math.cos(a) + dy * math.sin(a), -dx * math.sin(a) + dy * math.cos(a)


def allinea(mosaico, metri):
    """Similitudine da punti del mosaico (complessi, y in basso) a (est, nord): w = a*conj(z) + b."""
    z, w = np.conj(np.asarray(mosaico)), np.asarray(metri)
    zc, wc = z - z.mean(), w - w.mean()
    den = float(np.sum(np.abs(zc) ** 2))
    if den < 1e-9:
        return None
    a = np.sum(np.conj(zc) * wc) / den
    b = w.mean() - a * z.mean()
    return a, b, float(np.sqrt(np.mean(np.abs(a * z + b - w) ** 2)))


def estensione(punti):
    p = np.asarray(punti)
    return float(np.abs(p - p[0]).max()) if len(p) else 0.0


def trasforma(H, x, y):
    v = H @ np.array([x, y, 1.0])
    return v[0] / v[2], v[1] / v[2]


# ---------------------------------------------------------------------------------------------------------
# Immagini. Si lavora sulla luminosità, già pronta nel video: il colore si calcola solo nei ritagli.
# ---------------------------------------------------------------------------------------------------------

class Quadro:
    def __init__(self, fotogramma):
        if fotogramma.format.name not in ("yuv420p", "yuvj420p"):
            fotogramma = fotogramma.reformat(format="yuv420p")
        self._f = fotogramma   # tiene in vita la memoria dei piani
        self.largo, self.alto = fotogramma.width, fotogramma.height
        self.pieno = fotogramma.format.name == "yuvj420p" or int(fotogramma.color_range or 0) == 2
        self.y, self.u, self.v = (
            np.frombuffer(p, np.uint8).reshape(-1, p.line_size)[:p.height, :p.width] for p in fotogramma.planes)

    def bgr(self, x0, y0, x1, y1):
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(self.largo, x1), min(self.alto, y1)
        xp, yp = x0 & ~1, y0 & ~1
        y = self.y[yp:y1, xp:x1].astype(np.float32)
        u, v = (np.repeat(np.repeat(c[yp // 2:(y1 + 1) // 2, xp // 2:(x1 + 1) // 2], 2, 0), 2, 1)
                [:y.shape[0], :y.shape[1]].astype(np.float32) - 128 for c in (self.u, self.v))
        k = 1.0 if self.pieno else 255 / 224
        if not self.pieno:
            y = (y - 16) * (255 / 219)
        im = np.dstack((y + 1.8556 * k * u, y - 0.1873 * k * u - 0.4681 * k * v, y + 1.5748 * k * v))
        return np.clip(im, 0, 255).astype(np.uint8)[y0 - yp:, x0 - xp:]


class QuadroFoto:
    def __init__(self, bgr):
        self._bgr = bgr
        self.alto, self.largo = bgr.shape[:2]
        self.y = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    def bgr(self, x0, y0, x1, y1):
        return self._bgr[max(0, y0):y1, max(0, x0):x1]


# ---------------------------------------------------------------------------------------------------------
# Ricerca nel singolo fotogramma
# ---------------------------------------------------------------------------------------------------------

@dataclass
class Parametri:
    min_cm: float = 3.0
    max_cm: float = 20.0
    contrasto: float = 2.3        # scarto dal terreno, in unità della sua variabilità
    contrasto_min: float = 14.0   # scarto minimo di luminosità (0-255)
    allungamento_max: float = 2.4
    solidita_min: float = 0.75
    stacco_min: float = 0.50      # 1 = bordo netto, 0 = macchia sfumata
    max_per_immagine: int = 300


@dataclass
class Rilevamento:
    x: float
    y: float
    diametro: float               # pixel dell'immagine originale
    contrasto: float
    da_rete: bool = False         # trovato dalla rete di ricerca e non dal contrasto


CROCE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def rileva(lum, mm_px, par, cercatrice=None):
    """Oggetti compatti più scuri del terreno intorno. `lum` è l'immagine di luminosità.

    Due ricerche indipendenti: la rete addestrata, che regge anche in mezzo all'erba e alle stoppie, e il contrasto
    locale, una regola fissa che non dipende dagli esempi visti in addestramento.
    """
    trovati = _rileva_contrasto(lum, mm_px, par)[:par.max_per_immagine]
    if cercatrice is not None:
        trovati += cercatrice.trova(lum, mm_px, par)
    if not trovati:
        return []
    # La stessa pietra può essere trovata più volte: resta il rilevamento della rete, che misura meglio il diametro.
    trovati.sort(key=lambda q: (not q.da_rete, -q.contrasto))
    v = np.array([(r.x, r.y, r.diametro) for r in trovati])
    vicini = np.triu(np.hypot(v[:, None, 0] - v[None, :, 0], v[:, None, 1] - v[None, :, 1])
                     < 0.4 * np.maximum(v[:, None, 2], v[None, :, 2]), 1)
    return [r for r, doppio in zip(trovati, vicini.any(0)) if not doppio]


def _rileva_contrasto(lum, mm_px, par):
    """Ricerca basata solo sul contrasto con il terreno.

    Si cerca una fascia di dimensioni alla volta, su immagini sempre più ridotte: la riduzione media l'erba e
    la ghiaia, più fini della pietra cercata, e lascia la pietra.
    """
    d = max(par.min_cm * 10 / mm_px, PIXEL_MINIMI)
    d_max = par.max_cm * 10 / mm_px
    trovati = []
    while d < d_max:
        fine = min(d * FASCIA, d_max)
        f = min(1.0, PIXEL_LAVORO / d)
        trovati += _rileva_fascia(lum, d, fine, f, par)
        d *= FASCIA
    return sorted(trovati, key=lambda q: -q.contrasto)


def _rileva_fascia(lum, d_min, d_max, f, par):
    if f < 1:
        lum = cv2.resize(lum, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    alto, largo = lum.shape
    lum = cv2.GaussianBlur(lum, (0, 0), max(0.6, d_min * f / 7))

    # Terreno circostante: mediana su una finestra pari a tre volte la pietra più grande.
    finestra = 3 * d_max * f
    g = min(1.0, 31 / finestra)
    dim = (max(8, round(largo * g)), max(8, round(alto * g)))
    k = max(5, int(round(finestra * g)) | 1)
    fondo_p = cv2.medianBlur(cv2.resize(lum, dim, interpolation=cv2.INTER_AREA), k)
    fondo = cv2.resize(fondo_p, (largo, alto), interpolation=cv2.INTER_LINEAR)
    diff = cv2.subtract(fondo, lum)
    scarto = cv2.medianBlur(cv2.resize(cv2.absdiff(lum, fondo), dim, interpolation=cv2.INTER_AREA), k)
    rumore = scarto.astype(np.float32) * 1.25 + 1.5
    soglia = np.clip(np.maximum(rumore * par.contrasto, par.contrasto_min), 0, 255).astype(np.uint8)
    maschera = cv2.compare(diff, cv2.resize(soglia, (largo, alto)), cv2.CMP_GT)

    n, etichette, stat, centri = cv2.connectedComponentsWithStats(maschera, connectivity=8)
    x, y, w, h, area = stat.T
    lato_max, lato_min = np.maximum(w, h), np.minimum(w, h)
    diam = 2 * np.sqrt(area / math.pi)
    # La soglia taglia il bordo sfumato: tolleranza del 25% sul diametro minimo.
    buoni = ((diam >= 0.75 * d_min * f) & (diam <= d_max * f) & (lato_max <= 1.6 * d_max * f)
             & (lato_max <= (par.allungamento_max + 0.6) * lato_min) & (area >= 0.33 * w * h)
             & (x > 0) & (y > 0) & (x + w < largo) & (y + h < alto))
    buoni[0] = False
    trovati = []
    for i in np.flatnonzero(buoni):
        xi, yi, wi, hi, a = (int(q) for q in stat[i])
        dentro = (etichette[yi:yi + hi, xi:xi + wi] == i).astype(np.uint8)
        contorno = max(cv2.findContours(dentro, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)
        (_, _), (l1, l2), _ = cv2.minAreaRect(contorno)
        if (max(l1, l2) + 1) / (min(l1, l2) + 1) > par.allungamento_max:
            continue
        guscio = cv2.fillConvexPoly(np.zeros((hi, wi), np.uint8), cv2.convexHull(contorno), 1)
        if a < par.solidita_min * int(guscio.sum()):
            continue
        interno = cv2.mean(diff[yi:yi + hi, xi:xi + wi], dentro)[0]
        if _stacco(diff, dentro, xi, yi, wi, hi, interno) < par.stacco_min:
            continue
        cx, cy = centri[i]
        r = float(rumore[min(int(cy * g), dim[1] - 1), min(int(cx * g), dim[0] - 1)])
        trovati.append(Rilevamento((cx + 0.5) / f, (cy + 0.5) / f, float(diam[i]) / f, interno / r))
    return trovati


def _stacco(diff, dentro, x, y, w, h, interno):
    """Quanto del contrasto si esaurisce appena fuori dal bordo dell'oggetto."""
    m = max(3, round(0.35 * max(w, h)))
    x0, y0 = max(0, x - m), max(0, y - m)
    zona = diff[y0:y + h + m, x0:x + w + m]
    pieno = np.zeros(zona.shape, np.uint8)
    pieno[y - y0:y - y0 + h, x - x0:x - x0 + w] = dentro
    vicino = cv2.dilate(pieno, CROCE, iterations=2)
    anello = cv2.dilate(vicino, CROCE, iterations=max(1, m - 2)) - vicino
    return 1 - cv2.mean(zona, anello)[0] / interno if interno > 0 else 0.0


def normalizza_ricerca(lum):
    """Luminosità rispetto al terreno intorno, che elimina ombre larghe e differenze di esposizione."""
    alto, largo = lum.shape
    piccola = cv2.resize(lum, (max(1, largo // 4), max(1, alto // 4)), interpolation=cv2.INTER_AREA)
    fondo = cv2.resize(cv2.blur(cv2.blur(piccola, (17, 17)), (17, 17)), (largo, alto), interpolation=cv2.INTER_LINEAR)
    x = lum.astype(np.float32)
    fondo = fondo.astype(np.float32)
    return np.clip((x - fondo) / (fondo + 10), -1, 2)


def punti_ricerca(uscita, soglia):
    """(x, y, diametro, uscita) dei massimi locali della mappa di presenza, in pixel dell'immagine data alla rete."""
    mappa = uscita[0]
    massimi = (mappa >= soglia) & (mappa >= cv2.dilate(mappa, np.ones((3, 3), np.uint8)))
    r, k = np.nonzero(massimi)
    dx, dy, d = uscita[1:, r, k]
    return list(zip((k + 0.5 + dx) * PASSO_RICERCA, (r + 0.5 + dy) * PASSO_RICERCA,
                    np.exp(np.minimum(d, 4)) * PASSO_RICERCA, mappa[r, k]))


def _contrasto_locale(lum, x, y, d):
    """Scarto fra il centro dell'oggetto e il terreno, in unità della variabilità del terreno."""
    m = max(6, round(1.5 * d))
    x0, y0 = max(0, int(x) - m), max(0, int(y) - m)
    zona = lum[y0:int(y) + m, x0:int(x) + m]
    c = max(1, round(0.25 * d))
    centro = lum[max(0, int(y) - c):int(y) + c, max(0, int(x) - c):int(x) + c]
    if zona.size == 0 or centro.size == 0:
        return 0.0
    passo = max(1, m // 16)
    zona = zona[::passo, ::passo].astype(np.float32)
    fondo = float(np.median(zona))
    return max(0.0, (fondo - float(centro.mean())) / (1.25 * float(np.abs(zona - fondo).mean()) + 1.5))


class Cercatrice:
    """Rete che guarda tutto il fotogramma e indica dove può esserci una pietra scura.

    I diametri fra 7,5 e 20 pixel si riconoscono direttamente; quelli maggiori su copie ridotte dell'immagine.
    """
    MINIMO, MASSIMO = 7.5, 20.0

    def __init__(self, dati, soglia):
        self.dati, self.soglia = dati, soglia
        self._locale = threading.local()    # una rete di OpenCV non può essere usata da due thread insieme

    def __getstate__(self):
        return self.dati, self.soglia

    def __setstate__(self, stato):
        self.__init__(*stato)

    def uscita(self, lum):
        rete = getattr(self._locale, "rete", None)
        if rete is None:
            rete = self._locale.rete = cv2.dnn.readNetFromONNX(np.frombuffer(self.dati, np.uint8))
        alto, largo = (v + 7 & ~7 for v in lum.shape)
        lum = cv2.copyMakeBorder(lum, 0, alto - lum.shape[0], 0, largo - lum.shape[1], cv2.BORDER_REPLICATE)
        rete.setInput(normalizza_ricerca(lum)[None, None])
        return rete.forward()[0]

    def trova(self, lum, mm_px, par):
        d_min, d_max = max(par.min_cm * 10 / mm_px, PIXEL_MINIMI), par.max_cm * 10 / mm_px
        f, trovati = min(1.0, self.MINIMO / d_min), []
        while True:
            im = lum if f == 1 else cv2.resize(lum, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
            if min(im.shape) < 48:
                break
            alto, largo = im.shape
            ultimo = d_max * f <= self.MASSIMO
            for x, y, d, u in punti_ricerca(self.uscita(im), self.soglia):
                if (0.7 * self.MINIMO <= d <= (1.2 * d_max * f if ultimo else self.MASSIMO)
                        and d / 2 < x < largo - d / 2 and d / 2 < y < alto - d / 2):
                    trovati.append((u, x, y, d, f, im))
            if ultimo:
                break
            f /= 2
        trovati.sort(key=lambda q: -q[0])
        return [Rilevamento(float(x / f), float(y / f), float(d / f), _contrasto_locale(im, x, y, d), True)
                for _, x, y, d, f, im in trovati[:par.max_per_immagine]]


def ritaglio_rete(quadro, r):
    """Oggetto e terreno intorno, alla dimensione della rete e con luminosità normalizzata."""
    lato = max(4.0 * r.diametro, 28.0)
    x0, y0 = r.x - lato / 2, r.y - lato / 2
    m = 2
    xi, yi, xf, yf = math.floor(x0) - m, math.floor(y0) - m, math.ceil(x0 + lato) + m, math.ceil(y0 + lato) + m
    im = quadro.bgr(xi, yi, xf, yf)
    sin, su = max(0, -xi), max(0, -yi)
    im = cv2.copyMakeBorder(im, su, yf - yi - su - im.shape[0], sin, xf - xi - sin - im.shape[1], cv2.BORDER_REFLECT_101)
    s = LATO_RETE / lato
    if s < 1:   # riduzione: prima una media, per non perdere dettagli
        im = cv2.blur(im, (max(1, round(1 / s)),) * 2)
    A = np.array([[s, 0, (xi - x0) * s], [0, s, (yi - y0) * s]], np.float32)
    im = cv2.warpAffine(im, A, (LATO_RETE, LATO_RETE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    return im


def normalizza(ritagli):
    x = np.asarray(ritagli, np.float32)
    lum = x @ np.array([0.114, 0.587, 0.299], np.float32)
    med = np.median(lum.reshape(len(x), -1), 1)
    return np.minimum(x / (med[:, None, None, None] + 8), 3.0) - 1.0


# ---------------------------------------------------------------------------------------------------------
# Rete neurale. I pesi (a 8 bit) sono in fondo al file; il calcolo usa solo numpy.
# ---------------------------------------------------------------------------------------------------------

PASSI_RETE = (2, 1, 2, 1, 2)


class Rete:
    def __init__(self, dati):
        with np.load(io.BytesIO(base64.b85decode("".join(dati.split())))) as z:
            d = {k: z[k] for k in z.files}
        self.strati = []
        for i in range(len(PASSI_RETE) + 1):
            w = d[f"w{i}"].reshape(len(d[f"w{i}"]), -1) * d[f"s{i}"][:, None]
            w = w.T.astype(np.float32)
            if i < len(PASSI_RETE):   # dall'ordine canale, riga, colonna a riga, colonna, canale
                w = w.reshape(-1, 9, w.shape[1]).transpose(1, 0, 2).reshape(w.shape)
            self.strati.append((w, d[f"b{i}"]))
        self.testa = d["testa"]
        self.soglia = float(d["soglia"])   # superata dal 95% dei meteoriti simulati su terreni mai visti

    def uscite(self, ritagli):
        """Un numero per ritaglio, positivo se supera la soglia."""
        blocchi = [np.zeros(0, np.float32)]
        for i in range(0, len(ritagli), 32):
            x = normalizza(ritagli[i:i + 32])
            for (w, b), passo in zip(self.strati, PASSI_RETE):   # convoluzioni 3x3
                n, lato, _, canali = x.shape
                p = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
                v = np.empty((n, (lato + passo - 1) // passo, (lato + passo - 1) // passo, 9, canali), np.float32)
                for k in range(9):
                    v[:, :, :, k] = p[:, k // 3:k // 3 + lato:passo, k % 3:k % 3 + lato:passo]
                x = np.maximum(v.reshape(-1, 9 * canali) @ w + b, 0).reshape(*v.shape[:3], -1)
            w, b = self.strati[-1]
            e = np.maximum(np.hstack((x.mean((1, 2)), x.max((1, 2)))) @ w + b, 0)
            blocchi.append(e @ self.testa[:-1] + self.testa[-1] - self.soglia)
        return np.concatenate(blocchi)


def punteggio(uscita):
    """Da 0 a 100; 50 corrisponde alla soglia della rete."""
    return 100 / (1 + math.exp(-min(max(float(uscita), -30), 30)))


# ---------------------------------------------------------------------------------------------------------
# Lettura dei video e movimento del terreno
# ---------------------------------------------------------------------------------------------------------

def fotogrammi(percorso, fps, avvisi):
    """(istante, Quadro) a `fps` fotogrammi al secondo. La decodifica procede in un thread separato."""
    coda = queue.Queue(maxsize=4)
    ferma = threading.Event()

    def metti(v):
        while not ferma.is_set():
            try:
                coda.put(v, timeout=0.2)
                return
            except queue.Full:
                pass

    def produci():
        ultimo = None
        try:
            with av.open(percorso) as c:
                flusso = c.streams.video[0]
                flusso.codec_context.thread_type = "AUTO"
                inizio = prossimo = None
                for f in c.decode(flusso):
                    if f.pts is None:
                        continue
                    t = float(f.pts * flusso.time_base)
                    if inizio is None:
                        inizio = prossimo = t
                    ultimo = t - inizio
                    if t + 1e-3 >= prossimo:
                        prossimo = max(prossimo + 1 / fps, t)
                        metti((ultimo, Quadro(f)))
                    if ferma.is_set():
                        return
        except av.error.FFmpegError:
            avvisi.append("File danneggiato: " + ("nessun fotogramma leggibile." if ultimo is None else
                                                  f"analizzato solo fino a {istante(ultimo)}."))
        except Exception as e:
            metti(e)
        finally:
            metti(None)

    filo = threading.Thread(target=produci, daemon=True)
    filo.start()
    try:
        while (v := coda.get()) is not None:
            if isinstance(v, Exception):
                raise v
            yield v
    finally:
        ferma.set()
        filo.join()


LARGHEZZA_MOTO = 960


class Registratore:
    """Spostamento del terreno fra due fotogrammi, su immagini ridotte."""

    def __init__(self):
        self.prec = None
        self.punti = None

    def passo(self, grigio, s):
        """Omografia e similitudine (in pixel originali) dal fotogramma precedente, o None."""
        prec, punti = self.prec, self.punti
        self.prec, self.punti = grigio, None
        if prec is None or prec.shape != grigio.shape:
            return None
        ris = self._stima(*self._flusso(prec, grigio, punti))
        if ris is None:   # spostamento ampio: confronto fra punti caratteristici
            ris = self._stima(*self._orb(prec, grigio))
        if ris is None:
            return None
        S, inv = np.diag([s, s, 1.0]), np.diag([1 / s, 1 / s, 1.0])
        return inv @ ris[0] @ S, inv @ ris[1] @ S

    @staticmethod
    def _flusso(a, b, p):
        p = cv2.goodFeaturesToTrack(a, 300, 0.01, 14)
        if p is None:
            return (), ()
        opz = dict(winSize=(21, 21), maxLevel=5)
        q, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, **opz)
        r, ok2, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **opz)
        buoni = (ok.ravel() == 1) & (ok2.ravel() == 1) & (np.abs(r - p).reshape(-1, 2).max(1) < 1)
        return p.reshape(-1, 2)[buoni], q.reshape(-1, 2)[buoni]

    @staticmethod
    def _orb(a, b):
        orb = cv2.ORB_create(3000)
        ka, da = orb.detectAndCompute(a, None)
        kb, db = orb.detectAndCompute(b, None)
        if da is None or db is None:
            return (), ()
        m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
        return (np.float32([ka[i.queryIdx].pt for i in m]).reshape(-1, 2),
                np.float32([kb[i.trainIdx].pt for i in m]).reshape(-1, 2))

    @staticmethod
    def _stima(p, q):
        if len(p) < 20:
            return None
        H, ok = cv2.findHomography(p, q, cv2.RANSAC, 2.0)
        if H is None or ok.sum() < max(15, 0.25 * len(p)):
            return None
        ok = ok.ravel() == 1
        A, _ = cv2.estimateAffinePartial2D(p[ok], q[ok], method=cv2.RANSAC, ransacReprojThreshold=4.0)
        if A is None or not 0.5 < np.hypot(A[0, 0], A[1, 0]) < 2:
            return None
        return H, np.vstack([A, [0, 0, 1]])


# ---------------------------------------------------------------------------------------------------------
# Analisi di un video o di una foto
# ---------------------------------------------------------------------------------------------------------

@dataclass
class Opzioni:
    ricerca: Parametri = field(default_factory=Parametri)
    fps: float = 5.0
    quota: float | None = None
    focale: float | None = None
    conferme: int = 3
    punteggio_min: float = 50.0
    quote_a_mano: dict = field(default_factory=dict)   # quota per i soli video che ne sono privi


@dataclass
class Candidato:
    sorgente: str
    t: float | None              # secondi, None per le foto
    x: int
    y: int
    diametro_cm: float
    conferme: int
    attesi: int
    ritaglio: bytes              # JPEG per il report
    punteggio: float
    lat: float | None = None
    lon: float | None = None
    posizione: str = ""          # "pietra" o "drone"
    contrasto: float = 0.0       # scarto dal terreno nella vista migliore
    da_rete: float = 0.0         # quota di conferme venute dalla rete di ricerca invece che dal contrasto
    viste: list = field(default_factory=list)   # ritagli dati alla rete, per i futuri addestramenti

    @property
    def id(self):
        return hashlib.sha1(f"{self.sorgente}|{self.t}|{self.x}|{self.y}".encode()).hexdigest()[:12]


@dataclass
class Esito:
    sorgente: str
    candidati: list = field(default_factory=list)
    avvisi: list = field(default_factory=list)
    percorso: list = field(default_factory=list)   # (lat, lon) del drone
    durata: float = 0.0
    esaminati: int = 0           # oggetti confermati e passati alla rete
    mm_px: float | None = None
    telemetria: str = ""
    impronte: list = field(default_factory=list)   # fotogrammi esaminati: quattro angoli (lat, lon)
    scartati: list = field(default_factory=list)   # (punteggio, viste) di un campione degli oggetti sotto soglia
    misure: dict = field(default_factory=dict)     # numeri per la registrazione dell'analisi


@dataclass
class _Fotogramma:
    t: float
    M: np.ndarray                # da pixel del fotogramma a mosaico
    centro: complex
    tratto: int
    pos: tuple | None
    passo_gps: float
    yaw: float | None
    mm_px: float


class _Traccia:
    __slots__ = ("oss", "attesi", "mancati", "xy", "migliore", "ritaglio", "viste")
    VISTE = 6

    def __init__(self):
        self.oss, self.viste = [], []
        self.attesi = self.mancati = 0
        self.xy = self.migliore = self.ritaglio = None

    def aggiungi(self, i, r, quadro, conferme):
        self.oss.append((i, r))
        self.attesi += 1
        self.mancati = 0
        self.xy = (r.x, r.y)
        n = len(self.oss)
        if n % 2 and len(self.viste) < self.VISTE:   # viste distanziate: la pietra si vede da angoli diversi
            self.viste.append(ritaglio_rete(quadro, r))
        # La foto per il report si prende solo quando l'oggetto è confermato, e si cambia se migliora.
        if n >= conferme and (self.migliore is None or r.contrasto > 1.15 * self.migliore[1].contrasto):
            self.migliore = (i, r)
            self.ritaglio = _ritaglio_report(quadro, r)


def _ritaglio_report(quadro, r):
    lato = int(min(max(10 * r.diametro, 120), 800)) // 2
    x = int(min(max(r.x, lato), max(quadro.largo - lato, lato)))
    y = int(min(max(r.y, lato), max(quadro.alto - lato, lato)))
    return quadro.bgr(x - lato, y - lato, x + lato, y + lato)


def _jpeg(im):
    lato = max(im.shape[:2])
    if lato > 360:
        im = cv2.resize(im, None, fx=360 / lato, fy=360 / lato, interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


def _valuta(rete, viste, minimo):
    """(indice, punteggio) degli oggetti con punteggio sufficiente, e degli altri.

    `viste` contiene i ritagli di ogni oggetto. Quelli chiaramente da scartare si riconoscono già dal primo.
    """
    prime = rete.uscite([v[0] for v in viste])
    resta = [i for i, u in enumerate(prime) if punteggio(u) >= minimo / 10]
    altre = rete.uscite([v for i in resta for v in viste[i][1:]])
    punti, k = [punteggio(u) for u in prime], 0
    for i in resta:
        n = len(viste[i]) - 1
        punti[i] = punteggio((prime[i] + altre[k:k + n].sum()) / (n + 1))
        k += n
    return ([(i, p) for i, p in enumerate(punti) if p >= minimo], [(i, p) for i, p in enumerate(punti) if p < minimo])


SCARTATI = 40    # oggetti sotto soglia conservati per ogni video come esempi di ciò che non interessa


def _conserva_scartati(e, scartati, viste, caso):
    """Campione casuale uniforme degli oggetti scartati, di dimensione fissa."""
    for i, p in scartati:
        n = e.misure["sotto_soglia"] = e.misure.get("sotto_soglia", 0) + 1
        k = len(e.scartati) if n <= SCARTATI else int(caso.integers(n))
        if n <= SCARTATI:
            e.scartati.append((p, viste[i][:2]))
        elif k < SCARTATI:
            e.scartati[k] = (p, viste[i][:2])


def impronta_file(percorso):
    """SHA-256 del file: permette di dimostrare in seguito quale video è stato analizzato."""
    h = hashlib.sha256()
    with open(percorso, "rb") as f:
        while blocco := f.read(1 << 22):
            h.update(blocco)
    return h.hexdigest()


def _avvisi_scala(par, mm_px, avvisi):
    minimo = PIXEL_MINIMI * mm_px / 10
    if minimo > par.max_cm:
        avvisi.append(f"Quota troppo alta ({mm_px:.0f} mm per pixel): nessuna pietra fino a {par.max_cm:g} cm "
                      "è riconoscibile.")
    elif minimo > par.min_cm * 1.05:
        avvisi.append(f"A questa quota le pietre sotto {minimo:.1f} cm sono troppo piccole per essere riconosciute.")


def _avviso_inclinazione(pitch, avvisi):
    if pitch is not None and abs(pitch + 90) > 20:
        avvisi.append(f"Camera inclinata ({pitch:.0f}°, verso il basso è -90°): dimensioni e posizioni sono "
                      "poco affidabili.")


def analizza_foto(percorso, opz, rete, cercatrice=None):
    e = Esito(os.path.basename(percorso), telemetria="dati della foto")
    im = cv2.imdecode(np.fromfile(percorso, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        e.avvisi.append("Immagine non leggibile, saltata.")
        return e
    p, q = telemetria_foto(percorso), QuadroFoto(im)
    quota = opz.quota or p.quota
    if p.lat is not None:
        e.percorso = [(p.lat, p.lon)]
    if not quota or quota <= 0.5:
        e.avvisi.append("Quota assente nei dati della foto: indicarla con --quota.")
        return e
    mm = e.mm_px = mm_per_pixel(quota, max(q.largo, q.alto), opz.focale or p.focale or FOCALE_EQ)
    _avvisi_scala(opz.ricerca, mm, e.avvisi)
    _avviso_inclinazione(p.pitch, e.avvisi)
    trovati = rileva(q.y, mm, opz.ricerca, cercatrice)
    e.esaminati = len(trovati)
    e.misure.update(larghezza=q.largo, altezza=q.alto, quota_m=round(quota, 2), fotogrammi_esaminati=1,
                    oggetti_nei_fotogrammi=len(trovati))
    viste = [[ritaglio_rete(q, r)] for r in trovati]
    tenuti, scartati = _valuta(rete, viste, opz.punteggio_min)
    _conserva_scartati(e, scartati, viste, np.random.default_rng(0))
    if p.lat is not None and p.yaw is not None:
        e.impronte.append([in_gradi(*(v * mm / 1000 for v in ruota(x * q.largo / 2, y * q.alto / 2, p.yaw)), p.lat, p.lon)
                           for x, y in ((-1, 1), (1, 1), (1, -1), (-1, -1))])
    for i, punti in tenuti:
        r = trovati[i]
        c = Candidato(e.sorgente, None, round(r.x), round(r.y), r.diametro * mm / 10, 1, 1,
                      _jpeg(_ritaglio_report(q, r)), punti, contrasto=r.contrasto, da_rete=float(r.da_rete), viste=viste[i])
        if p.lat is not None:
            c.lat, c.lon, c.posizione = p.lat, p.lon, "drone"
            if p.yaw is not None:
                est, nord = ruota(r.x - q.largo / 2, q.alto / 2 - r.y, p.yaw)
                c.lat, c.lon = in_gradi(est * mm / 1000, nord * mm / 1000, p.lat, p.lon)
                c.posizione = "pietra"
        e.candidati.append(c)
    return e


def _scala_da_gps(storia, f):
    """Millimetri reali per pixel ricavati dal percorso GPS, utile se il terreno sale o scende."""
    vicini = [g for g in storia if g.tratto == f.tratto and g.pos is not None and f.t - g.t < 40]
    if len(vicini) < 10:
        return None
    pos = [complex(*g.pos) for g in vicini]
    lungo = estensione(pos)
    if lungo < max(10, 8 * f.passo_gps):
        return None
    r = allinea([g.centro for g in vicini], pos)
    if r is None or r[2] > 0.1 * lungo:
        return None
    return abs(r[0]) * math.hypot(f.M[0, 0], f.M[1, 0]) * 1000


def info_video(percorso):
    """(durata in secondi, istante di creazione o None)."""
    with av.open(percorso) as c:
        if not c.streams.video:
            raise ValueError("nessuna traccia video")
        creato = c.metadata.get("creation_time")
        try:
            creato = datetime.datetime.fromisoformat(creato.replace("Z", "")[:19]) if creato else None
        except ValueError:
            creato = None
        return (c.duration or 0) / 1e6, creato


def analizza_video(percorso, opz, rete, cercatrice=None, avanzamento=lambda *_: None):
    cv2.setRNGSeed(0)    # la stima del movimento usa estrazioni casuali: così due analisi danno lo stesso risultato
    e = Esito(os.path.basename(percorso))
    try:
        e.durata, creato = info_video(percorso)
    except (av.error.FFmpegError, ValueError):
        e.avvisi.append("Video non leggibile, saltato.")
        return e
    tele = leggi_telemetria(percorso, e.durata, creato)
    e.telemetria = tele.fonte if tele else "assente"
    if not opz.quota and not any(p.quota is not None for p in tele.punti):
        e.avvisi.append("Quota di volo assente: indicarla con --quota.")
        return e

    par, reg = opz.ricerca, Registratore()
    storia, tracce, finite, tenute, pitch = [], [], [], [], []
    nitidezze, pendenti = deque(maxlen=30), deque()
    origine, tratto, M = None, 0, np.eye(3)
    H_da_ultimo, t_ultimo, nel_tratto = None, -9.0, 0   # movimento dall'ultimo fotogramma esaminato
    mossi = salti = corretti = senza_quota = analizzati = oggetti = 0
    scala_gps = 1.0
    esaminati, quote, strisciate, luci, velocita = [], [], [], [], []
    caso, prec = np.random.default_rng(0), None

    def associa():
        nonlocal tracce, oggetti
        futuro, i, H, q, d_max = pendenti.popleft()
        trovati = futuro.result()
        oggetti += len(trovati)
        tracce, chiuse = _associa(tracce, trovati, H, i, q, d_max, opz.conferme)
        concludi(chiuse)

    def concludi(chiuse, tutte=False):
        """Le tracce confermate passano alla rete a gruppi; le altre si dimenticano subito."""
        finite.extend(tr for tr in chiuse if len(tr.oss) >= opz.conferme and len(tr.oss) >= 0.4 * tr.attesi)
        if len(finite) >= 128 or tutte:
            e.esaminati += len(finite)
            viste = [tr.viste for tr in finite]
            tenuti, scartati = _valuta(rete, viste, opz.punteggio_min)
            _conserva_scartati(e, scartati, viste, caso)
            for i, punti in tenuti:
                tr = finite[i]
                tenute.append((tr, _jpeg(tr.ritaglio), punti))
            finite.clear()

    with futures.ThreadPoolExecutor(2) as pool:
        for t, q in fotogrammi(percorso, opz.fps, e.avvisi):
            avanzamento(t, e.durata)
            analizzati += 1
            s = min(1.0, LARGHEZZA_MOTO / q.largo)
            grigio = cv2.resize(q.y, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            nitidezza = cv2.Laplacian(grigio, cv2.CV_16S).var()
            mediana = float(np.median(nitidezze)) if len(nitidezze) >= 5 else 0
            nitidezze.append(nitidezza)
            if nitidezza < 0.35 * mediana:
                mossi += 1
                continue
            p = tele.a(t)
            quota = opz.quota or (p.quota if p else None)
            if not quota or quota <= 0.5:
                senza_quota += 1
                reg.prec = prec = None
                continue
            mm = mm_per_pixel(quota, max(q.largo, q.alto), opz.focale or (p and p.focale) or FOCALE_EQ)

            quote.append(quota)
            luci.append((float((grigio < 6).mean()), float((grigio > 249).mean())))
            moto = reg.passo(grigio, s)
            if moto is not None and prec is not None and t > prec:
                # Spostamento del centro dell'immagine: velocità sul terreno e strisciata durante lo scatto.
                pixel_s = math.dist((q.largo / 2, q.alto / 2), trasforma(moto[0], q.largo / 2, q.alto / 2)) / (t - prec)
                velocita.append(pixel_s * mm / 1000)
                if p and p.scatto:
                    strisciate.append(pixel_s * p.scatto)
            prec = t
            if moto is None:
                salti += bool(storia)
                tratto += 1
                M, H_da_ultimo, nel_tratto = np.eye(3), None, 0
            else:
                M = M @ np.linalg.inv(moto[1])
                H_da_ultimo = moto[0] if H_da_ultimo is None else moto[0] @ H_da_ultimo
            pos = None
            if p and p.lat is not None:
                origine = origine or (p.lat, p.lon)
                pos = in_metri(p.lat, p.lon, *origine)
                e.percorso.append((p.lat, p.lon))
            if p and p.pitch is not None:
                pitch.append(p.pitch)
            f = _Fotogramma(t, M, complex(*trasforma(M, q.largo / 2, q.alto / 2)), tratto, pos,
                            p.passo_gps if p else 0.0, p.yaw if p else None, mm)
            storia.append(f)
            if not opz.quota:
                if len(storia) % 5 == 0:
                    reale = _scala_da_gps(storia[-200:], f)
                    if reale:
                        scala_gps = reale / mm if not 0.75 < reale / mm < 1.33 else 1.0
                if scala_gps != 1.0:
                    f.mm_px = mm = mm * scala_gps
                    corretti += 1

            # Si cerca solo quando l'inquadratura è cambiata abbastanza: i fotogrammi quasi uguali costano
            # tempo e non aggiungono informazioni.
            if moto is not None and nel_tratto:
                angoli = [(0, 0), (q.largo, 0), (0, q.alto), (q.largo, q.alto)]
                spostato = max(math.dist(a, trasforma(H_da_ultimo, *a)) for a in angoli)
                if spostato < 0.10 * q.alto and not (nel_tratto < opz.conferme and t - t_ultimo >= 0.39):
                    continue
            nel_tratto += 1
            t_ultimo = t
            esaminati.append(len(storia) - 1)
            largo, alto = q.largo, q.alto
            pendenti.append((pool.submit(rileva, q.y, mm, par, cercatrice), len(storia) - 1, H_da_ultimo if nel_tratto > 1 else None,
                             q, par.max_cm * 10 / mm))
            H_da_ultimo = np.eye(3)
            while len(pendenti) > 3 or (pendenti and pendenti[0][0].done()):
                associa()
        while pendenti:
            associa()
    concludi(tracce, tutte=True)

    if not e.percorso:
        e.avvisi.append("Nessuna coordinata GPS trovata: i candidati di questo video non hanno posizione.")
    elif tele.passo_gps > 2:
        e.avvisi.append(f"Il GPS nel video è scritto a passi di {tele.passo_gps:.0f} m: le coordinate possono sbagliare "
                        "di una decina di metri. Con il CSV di AirData nella stessa cartella sono più precise.")
    if senza_quota:
        e.avvisi.append(f"{senza_quota} fotogrammi su {analizzati} senza quota (o a terra), non analizzati.")
    if mossi:
        e.avvisi.append(f"{mossi} fotogrammi su {analizzati} scartati perché mossi.")
    if not storia:
        return e
    e.mm_px = float(np.median([f.mm_px for f in storia]))
    _avvisi_scala(par, e.mm_px, e.avvisi)
    _avviso_inclinazione(float(np.median(pitch)) if pitch else None, e.avvisi)
    if corretti > 0.1 * len(storia):
        e.avvisi.append("Per parte del volo la quota indicata non torna con il percorso GPS (terreno in pendenza o "
                        "camera inclinata): la scala è stata ricavata dal GPS.")
    if salti:
        e.avvisi.append(f"In {salti} punti il movimento del drone non è stato ricostruito (movimento troppo rapido o "
                        "terreno uniforme): lì qualche pietra può mancare.")

    if strisciate and np.median(strisciate) > 0.2 * max(par.min_cm * 10 / e.mm_px, PIXEL_MINIMI):
        e.avvisi.append(f"Immagini strisciate di {np.median(strisciate):.1f} pixel per la velocità: volare più piano o "
                        "con un tempo di scatto più breve.")
    buio, bruciato = np.median(luci, 0)
    if buio > 0.15 or bruciato > 0.05:
        e.avvisi.append("Ripresa troppo scura: le pietre si confondono con le ombre." if buio > 0.15 else
                        "Ripresa sovraesposta: parte del terreno è bianco pieno.")
    aggancio = _Aggancio(storia)
    for i in esaminati:
        angoli = [aggancio.posizione(storia[i], x, y, largo, alto) for x, y in ((0, 0), (largo, 0), (largo, alto), (0, alto))]
        if all(a is not None and a[2] == "pietra" for a in angoli):
            e.impronte.append([in_gradi(a[0], a[1], *origine) for a in angoli])

    for tr, ritaglio, punti in tenute:
        (i, r), oss = tr.migliore, tr.oss
        f = storia[i]
        misurati = [(j, o) for j, o in oss if o.da_rete] or oss
        cm = float(np.median([o.diametro * storia[j].mm_px / 10 for j, o in misurati]))
        c = Candidato(e.sorgente, round(f.t, 2), round(r.x), round(r.y), cm, len(oss), tr.attesi, ritaglio, punti,
                      contrasto=r.contrasto, da_rete=float(np.mean([o.da_rete for _, o in oss])), viste=tr.viste)
        if (luogo := aggancio.posizione(f, r.x, r.y, largo, alto)) is not None:
            (c.lat, c.lon), c.posizione = in_gradi(luogo[0], luogo[1], *origine), luogo[2]
        e.candidati.append(c)

    def riassunto(v):
        return [round(float(q), 3) for q in np.percentile(v, (5, 50, 95))] if len(v) else None

    e.misure.update(larghezza=largo, altezza=alto, fotogrammi_letti=analizzati, fotogrammi_mossi=mossi,
                    fotogrammi_senza_quota=senza_quota, fotogrammi_esaminati=len(esaminati), interruzioni=salti,
                    fotogrammi_con_scala_da_gps=corretti, oggetti_nei_fotogrammi=oggetti,
                    passo_gps_m=round(tele.passo_gps, 2), quota_m=riassunto(quote), velocita_m_s=riassunto(velocita),
                    strisciata_px=riassunto(strisciate), mm_per_pixel=riassunto([f.mm_px for f in storia]))
    return e


def _associa(tracce, rilevati, H, i, quadro, margine, conferme):
    """Prevede dove ogni pietra deve ricomparire e cerca lì un rilevamento."""
    if H is None:             # movimento non ricostruito: le tracce precedenti finiscono qui
        chiuse, tracce = tracce, []
    else:
        chiuse = []
    largo, alto = quadro.largo, quadro.alto
    attive, liberi = [], np.ones(len(rilevati), bool)
    punti = np.array([(r.x, r.y) for r in rilevati]).reshape(-1, 2)
    for tr in sorted(tracce, key=lambda q: -len(q.oss)):
        x, y = tr.xy = trasforma(H, *tr.xy)
        if not (0 <= x < largo and 0 <= y < alto):
            chiuse.append(tr)
            continue
        scelto = None
        if liberi.any():
            d = np.where(liberi, np.hypot(punti[:, 0] - x, punti[:, 1] - y), np.inf)
            j = int(d.argmin())
            if d[j] <= max(0.5 * tr.oss[-1][1].diametro, 0.004 * largo):
                scelto = j
        if scelto is not None:
            liberi[scelto] = False
            tr.aggiungi(i, rilevati[scelto], quadro, conferme)
        elif margine < x < largo - margine and margine < y < alto - margine:
            tr.attesi += 1    # vicino al bordo può essere tagliata: lì la mancanza non conta
            tr.mancati += 1
        (chiuse if tr.mancati > max(2, len(tr.oss)) else attive).append(tr)
    for j in np.flatnonzero(liberi):
        tr = _Traccia()
        tr.aggiungi(i, rilevati[j], quadro, conferme)
        attive.append(tr)
    return attive, chiuse


class _Aggancio:
    """Posizione sul terreno dei punti dei fotogrammi: il mosaico viene appoggiato sul percorso GPS."""

    def __init__(self, storia):
        self.storia = storia
        self.tempi = [f.t for f in storia]
        self.fatti = {}

    def _calcola(self, f):
        """(a, b) che porta dal mosaico ai metri est, nord; None se il percorso è troppo corto."""
        for finestra in (15, 30, 60, 120):
            i, j = bisect.bisect_left(self.tempi, f.t - finestra), bisect.bisect_right(self.tempi, f.t + finestra)
            vicini = [g for g in self.storia[i:j] if g.tratto == f.tratto and g.pos is not None]
            pos = [complex(*g.pos) for g in vicini]
            lungo = estensione(pos)
            # Il Mavic Mini scrive il GPS a passi di circa 10 m: serve un percorso più lungo, che media l'errore.
            if len(vicini) < 5 or lungo < max(5, 2.5 * f.passo_gps):
                continue
            fit = allinea([g.centro for g in vicini], pos)
            if fit and fit[2] <= max(0.15 * lungo, 0.6 * f.passo_gps):
                a, b, _ = fit
                if f.passo_gps > 1:   # la scala ricavata dalla quota è più precisa di quella del GPS
                    a *= f.mm_px / 1000 / math.hypot(f.M[0, 0], f.M[1, 0]) / abs(a)
                    b = np.mean(pos) - a * np.mean([g.centro for g in vicini]).conjugate()
                return a, b
        return None

    def posizione(self, f, x, y, largo, alto):
        """(est, nord, "pietra" o "drone") del punto (x, y) del fotogramma, None senza GPS."""
        if f.pos is None:
            return None
        chiave = (f.tratto, int(f.t // 2))    # la trasformazione vale per tutto il tratto: basta rifarla ogni 2 secondi
        if chiave not in self.fatti:
            self.fatti[chiave] = self._calcola(f)
        if self.fatti[chiave] is not None:
            a, b = self.fatti[chiave]
            w = a * complex(*trasforma(f.M, x, y)).conjugate() + b
            return w.real, w.imag, "pietra"
        if f.yaw is None:
            return *f.pos, "drone"
        de, dn = ruota(x - largo / 2, alto / 2 - y, f.yaw)
        return f.pos[0] + de * f.mm_px / 1000, f.pos[1] + dn * f.mm_px / 1000, "pietra"


# ---------------------------------------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------------------------------------

def istante(t):
    if t is None:
        return "foto"
    t = int(t)
    return f"{t // 60}:{t % 60:02d}"


CELLA = 0.25     # metri: lato delle celle con cui si misura l'area esaminata


def area_esaminata(esiti, conferme):
    """(m², contorni in gradi) del terreno visto in almeno `conferme` fotogrammi, il minimo per dare un candidato."""
    impronte = [i for e in esiti for i in e.impronte]
    if not impronte:
        return 0.0, []
    lat0, lon0 = impronte[0][0]
    p = np.array([[in_metri(*v, lat0, lon0) for v in i] for i in impronte])
    p = p[np.abs(p - np.median(p, (0, 1))).max((1, 2)) < 20000]    # scarta posizioni assurde
    basso, alto = p.min((0, 1)), p.max((0, 1))
    cella = max(CELLA, float(np.sqrt(np.prod(alto - basso) / 1e8)))
    largo, lungo = (int(v) + 3 for v in (alto - basso) / cella)
    volte = np.zeros((lungo, largo), np.uint16)
    for q in (p - basso) / cella + 1:    # una cella è vista se il suo centro cade dentro il quadrilatero
        (x0, y0), (x1, y1) = np.floor(q.min(0)).astype(int), np.ceil(q.max(0)).astype(int)
        x, y = np.arange(x0, x1) + 0.5, np.arange(y0, y1)[:, None] + 0.5
        lati = [(b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]) for a, b in zip(q, np.roll(q, -1, 0))]
        volte[y0:y1, x0:x1] += np.all(np.sign(lati) >= 0, 0) | np.all(np.sign(lati) <= 0, 0)
    vista = (volte >= conferme).astype(np.uint8)
    linee, gerarchia = cv2.findContours(vista, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    contorni, posto = [], {}
    for i, k in enumerate(linee):    # prima i bordi esterni, poi i buchi: zone che il volo ha saltato
        k = cv2.approxPolyDP(k, 1.0, True)[:, 0]
        if len(k) < 3:
            continue
        gradi = [in_gradi(*((v - 0.5) * cella + basso), lat0, lon0) for v in k]
        padre = gerarchia[0][i][3]
        if padre < 0:
            posto[i] = len(contorni)
            contorni.append((gradi, []))
        elif cv2.contourArea(k) * cella ** 2 > 1:
            if padre in posto:
                contorni[posto[padre]][1].append(gradi)
    return float(vista.sum()) * cella ** 2, contorni


def scrivi_kml(percorso, candidati, esiti, contorni):
    esc = html.escape
    segni = "".join(
        f"<Placemark><name>{n} ({c.punteggio:.0f})</name><description>{esc(c.sorgente)}, {istante(c.t)}, circa "
        f"{c.diametro_cm:.0f} cm</description><Point><coordinates>{c.lon:.7f},{c.lat:.7f}</coordinates></Point>"
        "</Placemark>\n" for n, c in enumerate(candidati, 1) if c.lat is not None)

    def linea(punti):
        return " ".join(f"{lon:.7f},{lat:.7f}" for lat, lon in punti)

    voli = "".join(f"<Placemark><name>Volo {esc(e.sorgente)}</name><LineString><coordinates>{linea(e.percorso)}"
                   "</coordinates></LineString></Placemark>\n" for e in esiti if len(e.percorso) > 1)

    def anello(k, tipo):
        return f"<{tipo}><LinearRing><coordinates>{linea(k + k[:1])}</coordinates></LinearRing></{tipo}>"

    aree = "".join("<Placemark><name>Area esaminata</name><styleUrl>#area</styleUrl><Polygon>"
                   + anello(k, "outerBoundaryIs") + "".join(anello(b, "innerBoundaryIs") for b in buchi)
                   + "</Polygon></Placemark>\n" for k, buchi in contorni)
    stile = ('<Style id="area"><LineStyle><color>ff00aa00</color></LineStyle><PolyStyle><color>4000aa00</color></PolyStyle>'
             "</Style>")
    with open(percorso, "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n<kml xmlns="http://www.opengis.net/kml/2.2"><Document>\n'
                f"{stile}\n<Folder><name>Candidati</name>\n{segni}</Folder>\n<Folder><name>Voli</name>\n{voli}</Folder>\n"
                f"<Folder><name>Area esaminata</name>\n{aree}</Folder>\n</Document></kml>\n")


COLONNE = ("n", "id", "punteggio", "lat", "lon", "posizione", "diametro_cm", "sorgente", "t", "x", "y", "conferme",
           "attesi", "contrasto", "da_rete")


def _riga(n, c):
    v = {k: getattr(c, k) for k in COLONNE[1:]}
    for k, cifre in dict(punteggio=2, lat=7, lon=7, diametro_cm=2, contrasto=2, da_rete=2).items():
        v[k] = None if v[k] is None else round(float(v[k]), cifre)
    return {"n": n, **v}


def scrivi_csv(percorso, candidati):
    with open(percorso, "w", encoding="utf-8", newline="") as f:
        tabella = csv.DictWriter(f, COLONNE)
        tabella.writeheader()
        tabella.writerows(_riga(n, c) for n, c in enumerate(candidati, 1))


def scrivi_registro(percorso, candidati, esiti, opz, area, esclusi):
    """Tutto ciò che serve per rifare l'analisi e controllarla: programma, parametri, impronte dei file, conteggi."""
    parametri = asdict(replace(opz, quote_a_mano={}))
    parametri["quote_a_mano"] = {os.path.basename(k): v for k, v in opz.quote_a_mano.items()}
    dati = {
        "programma": {"nome": "cercameteoriti", "versione": VERSIONE, "sha256": impronta_file(os.path.abspath(__file__)),
                      "sha256_rete_punteggio": hashlib.sha256(PESI.encode()).hexdigest(),
                      "sha256_rete_ricerca": hashlib.sha256(PESI_RICERCA.encode()).hexdigest()},
        "ambiente": {"python": platform.python_version(), "sistema": platform.platform(), "numpy": np.__version__,
                     "opencv": cv2.__version__, "pyav": av.__version__},
        "data_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "parametri": parametri,
        "file": [{"nome": e.sorgente, "durata_s": round(e.durata, 2), "telemetria": e.telemetria, **e.misure,
                  "oggetti_confermati": e.esaminati, "candidati": len(e.candidati), "avvisi": e.avvisi} for e in esiti],
        "totali": {"oggetti_nei_fotogrammi": sum(e.misure.get("oggetti_nei_fotogrammi", 0) for e in esiti),
                   "oggetti_confermati": sum(e.esaminati for e in esiti),
                   "sopra_la_soglia": len(candidati) + max(esclusi, 0), "nel_report": len(candidati),
                   "area_esaminata_m2": round(area, 1)},
        "candidati": [_riga(n, c) for n, c in enumerate(candidati, 1)]}
    with open(percorso, "w", encoding="utf-8") as f:
        json.dump(dati, f, ensure_ascii=False, indent=1)


def scrivi_esempi(percorso, candidati, esiti):
    """Ritagli dei candidati e di un campione degli scartati: con i giudizi del report servono ad addestrare la rete."""
    gruppi = ([(n, c.id, c.punteggio, c.sorgente, c.viste) for n, c in enumerate(candidati, 1)]
              + [(0, "", p, e.sorgente, v) for e in esiti for p, v in e.scartati])
    righe = [(n, i, p, f, v) for n, i, p, f, viste in gruppi for v in viste]
    if righe:
        n, i, p, f, v = zip(*righe)
        np.savez_compressed(percorso, X=np.array(v, np.uint8), n=np.array(n), id=np.array(i),
                            punteggio=np.array(p, np.float32), sorgente=np.array(f))


def segna_vicini(candidati):
    """Per ogni candidato il più vicino con punteggio maggiore che può essere lo stesso oggetto, visto in un altro passaggio.

    Due candidati dello stesso video a pochi secondi di distanza erano inquadrati insieme: sono oggetti diversi.
    """
    vicini = [None] * len(candidati)
    con_gps = [(i, c) for i, c in enumerate(candidati) if c.lat is not None and c.posizione == "pietra"]
    if not con_gps:
        return vicini
    origine = con_gps[0][1].lat, con_gps[0][1].lon
    p = np.array([in_metri(c.lat, c.lon, *origine) for _, c in con_gps])
    d = np.array([c.diametro_cm for _, c in con_gps])
    video, t = np.array([c.sorgente for _, c in con_gps]), np.array([c.t or 0 for _, c in con_gps])
    for k in range(1, len(con_gps)):
        dist = np.hypot(*(p[:k] - p[k]).T)
        simili = ((dist < 3) & (np.maximum(d[:k], d[k]) < 1.6 * np.minimum(d[:k], d[k]))
                  & ((video[:k] != video[k]) | (np.abs(t[:k] - t[k]) > 15)))
        if simili.any():
            j = int(np.where(simili, dist, np.inf).argmin())
            vicini[con_gps[k][0]] = (con_gps[j][0] + 1, float(dist[j]))
    return vicini


def scrivi_report(percorso, candidati, esiti, par, esclusi=0, area=0.0):
    esc = html.escape
    vicini = segna_vicini(candidati)
    righe = []
    for n, c in enumerate(candidati, 1):
        if c.lat is None:
            luogo, dati = "non disponibile", ["", ""]
        else:
            dati = [round(c.lat, 7), round(c.lon, 7)]
            luogo = (f'<a href="https://www.google.com/maps/search/?api=1&amp;query={c.lat:.7f},{c.lon:.7f}" '
                     f'target="_blank" rel="noopener">{c.lat:.6f}, {c.lon:.6f}</a>'
                     + ("<br><small>posizione del drone</small>" if c.posizione == "drone" else ""))
            if vicini[n - 1]:
                luogo += f"<br><small>forse lo stesso del n. {vicini[n - 1][0]}, a {vicini[n - 1][1]:.1f} m</small>"
        excel = [n, round(c.punteggio), *dati, c.posizione, round(c.diametro_cm, 1), c.sorgente, istante(c.t), c.conferme]
        righe.append(
            f'<tr id="c{n}" data-id="{c.id}" data-p="{c.punteggio:.1f}" '
            f'data-x="{esc(json.dumps(excel, ensure_ascii=False))}">'
            f'<td class="foto"><img loading="lazy" src="data:image/jpeg;base64,{base64.b64encode(c.ritaglio).decode()}" alt="Candidato {n}"></td>'
            f'<td data-n="Candidato"><b>{n}</b></td><td data-n="Punteggio"><b>{c.punteggio:.0f}</b></td>'
            f'<td data-n="Coordinate GPS">{luogo}</td><td data-n="Dimensione">circa {c.diametro_cm:.0f} cm</td>'
            f'<td data-n="Video">{esc(c.sorgente)}<br><small>'
            + (f"al minuto {istante(c.t)}, visto in {c.conferme} fotogrammi" if c.t is not None else "foto singola")
            + '</small></td><td data-n="Giudizio" class="g"><button data-g="si">Sì</button><button data-g="forse">Forse'
            '</button><button data-g="no">No</button><button data-g="prova">Prova</button></td>'
            '<td data-n="Note"><input type="text" class="nota" aria-label="Note"></td></tr>')
    voli = []
    for e in esiti:
        v = f"<b>{esc(e.sorgente)}</b>: {len(e.candidati)} candidati"
        if e.mm_px:
            v += f", {e.mm_px:.1f} mm per pixel, telemetria: {esc(e.telemetria)}"
        if e.misure.get("velocita_m_s"):
            v += f", {e.misure['velocita_m_s'][1]:.1f} m/s"
        voli.append(f"<li>{v}" + "".join(f'<br><span class="avviso">{esc(a)}</span>' for a in e.avvisi) + "</li>")
    avvisi = sum(bool(e.avvisi) for e in esiti)
    alti = sum(c.punteggio >= 90 for c in candidati)
    durata = sum(e.durata for e in esiti)
    tempo = f"{durata / 60:.0f} minuti" if durata >= 90 else f"{durata:.0f} secondi"
    quanti = "1 file" if len(esiti) == 1 else f"{len(esiti)} file"
    esaminati = sum(e.esaminati for e in esiti)
    riassunto = (f"{len(candidati)} candidati, di cui {alti} con punteggio da 90 in su, scelti dalla rete fra {esaminati} "
                 f"oggetti scuri in {quanti} ({tempo} di video). Cercate pietre scure da {par.min_cm:g} a {par.max_cm:g} cm.")
    if area:
        riassunto += (f" Terreno esaminato: {area / 10000:.2f} ettari." if area >= 1000 else
                      f" Terreno esaminato: {area:.0f} m².")
    if esclusi > 0:
        riassunto += (f" Altri {esclusi}, con punteggio più basso, non sono mostrati: per vederli, "
                      f"--max-candidati {len(candidati) + esclusi}.")
    sostituzioni = {
        "@DATA@": time.strftime("%d/%m/%Y %H:%M"), "@RIASSUNTO@": esc(riassunto),
        "@APERTO@": "open" if avvisi or not candidati else "",
        "@VOLI@": "\n".join(voli), "@NVOLI@": quanti + (f", {avvisi} con avvisi" if avvisi else ""),
        "@CHIAVE@": f"meteoriti-{time.time_ns()}", "@AREA@": f"{area:.1f}", "@VERSIONE@": VERSIONE,
        "@RIGHE@": "\n".join(righe) or '<tr><td colspan="8">Nessun candidato trovato.</td></tr>'}
    testo = re.sub("|".join(sostituzioni), lambda m: sostituzioni[m.group()], MODELLO_REPORT)
    with open(percorso, "w", encoding="utf-8") as f:
        f.write(testo)


MODELLO_REPORT = r"""<!DOCTYPE html>
<html lang="it"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Possibili meteoriti @DATA@</title><style>
:root{color-scheme:light dark;--riga:light-dark(#ddd,#444);--testa:light-dark(#f2f2f2,#2a2a2a);--blu:light-dark(#0b5cad,#7db7ff)}
body{font:16px/1.4 system-ui,sans-serif;margin:0 auto;max-width:1300px;padding:16px;background:light-dark(#fff,#181818)}
h1{margin:0 0 4px;font-size:26px}a{color:var(--blu)}small{opacity:.75}
.avviso{color:light-dark(#9a4a00,#ffb066)}
.comandi{position:sticky;top:0;background:light-dark(#fff,#181818);padding:10px 0;display:flex;flex-wrap:wrap;gap:8px 16px;align-items:center;z-index:1}
button{font:inherit;padding:7px 12px;cursor:pointer;border:1px solid #888;border-radius:6px;background:var(--testa);color:inherit}
button.scelto{background:#0b5cad;color:#fff;border-color:#0b5cad}
table{width:100%;border-collapse:collapse}th{background:var(--testa);text-align:left}
th,td{padding:10px;border-bottom:1px solid var(--riga);vertical-align:middle}
td img{width:200px;height:200px;object-fit:contain;display:block;cursor:zoom-in}
td img.grande{width:min(90vw,600px);height:auto;cursor:zoom-out}
.g{white-space:nowrap}.g button{margin-right:4px}.nota{font:inherit;width:100%;min-width:130px;box-sizing:border-box;padding:6px}
[hidden]{display:none!important}
@media(max-width:800px){thead{display:none}tr{display:block;border-bottom:3px solid var(--riga);padding:8px 0}
td{display:flex;gap:10px;border:0;padding:5px 0}td::before{content:attr(data-n);flex:0 0 105px;opacity:.7}
td.foto::before{content:none}td img{width:100%;max-width:340px;height:auto}td>br{display:none}}
</style></head><body>
<h1>Possibili meteoriti</h1><p>@DATA@. @RIASSUNTO@</p>
<p><small>Il punteggio (0-100) viene dalla rete neurale e serve a ordinare: non è una probabilità. Le coordinate hanno
l'errore del GPS del drone, di solito alcuni metri. Solo l'analisi del campione stabilisce se è un meteorite.
Se hai posato pietre di prova, segnale con <b>Prova</b> e scrivi nella nota la loro etichetta (per esempio P3).</small></p>
<details @APERTO@><summary>@NVOLI@</summary><ul>@VOLI@</ul></details>
<div class="comandi"><label>Punteggio minimo <input type="range" id="soglia" min="0" max="100" value="0"> <b id="valore">0</b></label>
<label><input type="checkbox" id="nascondi"> Nascondi i No</label><span id="conta"></span>
<button id="excel">Salva in Excel</button><button id="giudizi">Salva i giudizi</button></div>
<table><thead><tr><th>Foto</th><th>N.</th><th>Punteggio</th><th>Coordinate GPS</th><th>Dimensione</th><th>Video</th><th>Giudizio</th><th>Note</th></tr></thead>
<tbody>
@RIGHE@
</tbody></table>
<script>
const CHIAVE="@CHIAVE@",$=i=>document.getElementById(i),righe=[...document.querySelectorAll("tr[data-id]")];
let S={};try{S=JSON.parse(localStorage.getItem(CHIAVE))||{}}catch(e){}
const salva=()=>{try{localStorage.setItem(CHIAVE,JSON.stringify(S))}catch(e){}};
function aggiorna(){const m=+$("soglia").value;$("valore").textContent=m;let n=0;
for(const r of righe){const s=S[r.dataset.id]||{};r.querySelectorAll("[data-g]").forEach(b=>b.classList.toggle("scelto",b.dataset.g===s.g));
r.querySelector(".nota").placeholder=s.g==="prova"?"Etichetta, es. P3":"";r.hidden=+r.dataset.p<m||($("nascondi").checked&&s.g==="no");n+=!r.hidden}
$("conta").textContent=n+" visibili"}
for(const r of righe){const s=S[r.dataset.id];if(s&&s.n)r.querySelector(".nota").value=s.n}
document.addEventListener("click",e=>{const t=e.target;if(t.matches("td img"))t.classList.toggle("grande");
if(!t.dataset||!t.dataset.g)return;const id=t.closest("tr").dataset.id,s=S[id]=S[id]||{};
if(s.g===t.dataset.g)delete s.g;else s.g=t.dataset.g;salva();aggiorna()});
document.addEventListener("input",e=>{if(e.target.className==="nota"){const id=e.target.closest("tr").dataset.id;(S[id]=S[id]||{}).n=e.target.value;salva()}});
$("soglia").oninput=$("nascondi").onchange=aggiorna;
function scarica(nome,dati,tipo){const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([dati],{type:tipo}));a.download=nome;
document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(a.href),9999)}
const oggi=()=>{const d=new Date(),z=n=>String(n).padStart(2,"0");return d.getFullYear()+z(d.getMonth()+1)+z(d.getDate())+"_"+z(d.getHours())+z(d.getMinutes())+z(d.getSeconds())};
$("giudizi").onclick=()=>{const g=righe.filter(r=>(S[r.dataset.id]||{}).g).map(r=>({giudizio:S[r.dataset.id].g,note:S[r.dataset.id].n||"",dati:JSON.parse(r.dataset.x),id:r.dataset.id,foto:r.querySelector("img").src}));
if(!g.length)return void($("conta").textContent="Nessun giudizio da salvare");
scarica("giudizi_"+oggi()+".json",JSON.stringify({programma:"@VERSIONE@",area_m2:@AREA@,mostrati:righe.length,punteggi:righe.map(r=>+r.dataset.p),giudizi:g}),"application/json")};
// File .xlsx minimo: un archivio zip senza compressione con un solo foglio.
const T=Array.from({length:256},(_,n)=>{for(let k=0;k<8;k++)n=n&1?0xEDB88320^n>>>1:n>>>1;return n>>>0});
const crc=b=>{let c=~0;for(const x of b)c=T[(c^x)&255]^c>>>8;return ~c>>>0};
function zip(file){const E=new TextEncoder(),P=[],C=[];let o=0;const u=(...v)=>{const a=[];for(const[n,l]of v)for(let i=0;i<l;i++)a.push(n/2**(8*i)&255);return new Uint8Array(a)};
for(const[n,t]of file){const N=E.encode(n),D=E.encode(t),c=crc(D),h=[[20,2],[2048,2],[0,2],[0,2],[33,2],[c,4],[D.length,4],[D.length,4],[N.length,2],[0,2]];
P.push(u([0x04034b50,4],...h),N,D);C.push(u([0x02014b50,4],[20,2],...h,[0,2],[0,2],[0,2],[0,4],[o,4]),N);o+=30+N.length+D.length}
const l=C.reduce((s,x)=>s+x.length,0);return new Blob([...P,...C,u([0x06054b50,4],[0,4],[file.length,2],[file.length,2],[l,4],[o,4],[0,2])])}
$("excel").onclick=()=>{const x=s=>String(s).replace(/[\x00-\x08\x0b\x0c\x0e-\x1f]/g,"").replace(/&/g,"&amp;").replace(/</g,"&lt;");
const cella=v=>typeof v==="number"?`<c><v>${v}</v></c>`:`<c t="inlineStr"><is><t xml:space="preserve">${x(v)}</t></is></c>`;
const R=[["N.","Punteggio","Latitudine","Longitudine","Posizione di","Diametro (cm)","Video","Istante","Fotogrammi","Giudizio","Note","Google Maps"]];
for(const r of righe){if(r.hidden)continue;const d=JSON.parse(r.dataset.x),s=S[r.dataset.id]||{};
R.push([...d,{si:"Sì",forse:"Forse",no:"No",prova:"Prova"}[s.g]||"",s.n||"",d[2]===""?"":`https://www.google.com/maps/search/?api=1&query=${d[2]},${d[3]}`])}
const X='<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',O="http://schemas.openxmlformats.org/",Q=O+"officeDocument/2006/relationships",K="application/vnd.openxmlformats-officedocument.spreadsheetml.";
scarica("meteoriti_"+oggi()+".xlsx",zip([
["[Content_Types].xml",X+`<Types xmlns="${O}package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Override PartName="/xl/workbook.xml" ContentType="${K}sheet.main+xml"/><Override PartName="/xl/worksheets/sheet1.xml" ContentType="${K}worksheet+xml"/></Types>`],
["_rels/.rels",X+`<Relationships xmlns="${O}package/2006/relationships"><Relationship Id="r1" Type="${Q}/officeDocument" Target="xl/workbook.xml"/></Relationships>`],
["xl/workbook.xml",X+`<workbook xmlns="${O}spreadsheetml/2006/main" xmlns:r="${Q}"><sheets><sheet name="Candidati" sheetId="1" r:id="r1"/></sheets></workbook>`],
["xl/_rels/workbook.xml.rels",X+`<Relationships xmlns="${O}package/2006/relationships"><Relationship Id="r1" Type="${Q}/worksheet" Target="worksheets/sheet1.xml"/></Relationships>`],
["xl/worksheets/sheet1.xml",X+`<worksheet xmlns="${O}spreadsheetml/2006/main"><sheetData>${R.map(r=>"<row>"+r.map(cella).join("")+"</row>").join("")}</sheetData></worksheet>`]]),K+"sheet")};
aggiorna();
</script></body></html>
"""


# ---------------------------------------------------------------------------------------------------------
# Prima e dopo il volo: piano, controllo dei video, valutazione con le pietre di prova
# ---------------------------------------------------------------------------------------------------------

DENSITA = 3.3               # g/cm³, condrite ordinaria: il tipo di meteorite più comune
PIXEL_NUDO, PIXEL_PRATO = 12.0, 18.0   # diametro in pixel da cui la ricerca rende bene (vedi METODO.md)
STRISCIATA_MAX = 1.5        # pixel
VIDEO_LARGO, VIDEO_ALTO = 2720, 1530


def diametro_da_massa(grammi):
    """Diametro (cm) della sfera di quella massa."""
    return (6 * grammi / (math.pi * DENSITA)) ** (1 / 3)


def limiti_da_massa(m1, m2):
    """Diametri da cercare: un meteorite non è una sfera e visto dall'alto può sembrare più piccolo o più grande."""
    return round(0.8 * diametro_da_massa(m1), 1), round(1.4 * diametro_da_massa(m2), 1)


def piano(masse, focale):
    piccolo, grande = (diametro_da_massa(m) for m in masse)
    nudo, prato = (max(3, math.floor(piccolo * 20 / px / mm_per_pixel(1, VIDEO_LARGO, focale)) / 2)
                   for px in (PIXEL_NUDO, PIXEL_PRATO))
    print(f"Pietre da {masse[0]:g} a {masse[1]:g} g: circa {piccolo:.1f}-{grande:.1f} cm di diametro.\n"
          f"Quota massima consigliata: {nudo:g} m su terreno nudo, {prato:g} m su prato (video 2.7K, camera verso il "
          "basso).\n\n"
          "quota   pietra più   striscia   distanza fra   velocità massima    ettari ogni 15 minuti\n"
          "  (m)   piccola (px)      (m)    strisce (m)   1/500 s  1/1000 s   (a 1/1000 s)")
    for quota in (3, 4, 5, 6, 8, 10):
        mm = mm_per_pixel(quota, VIDEO_LARGO, focale)
        larga = mm * VIDEO_LARGO / 1000
        passo = 0.7 * larga     # sovrapposizione del 30%: il GPS del drone sbaglia di qualche metro
        v = [min(STRISCIATA_MAX * mm / 1000 * n, 0.25 * mm * VIDEO_ALTO / 1000 * 5, 4) for n in (500, 1000)]
        print(f"{quota:5g}   {piccolo * 10 / mm:12.0f}   {larga:6.1f}   {passo:12.1f}   {v[0]:5.1f} m/s {v[1]:5.1f} m/s"
              f"   {v[1] * passo * 900 / 10000:12.1f}")


def controlla_video(percorso, opz, campioni=12):
    """Controllo veloce, da fare sul campo: (dati, problemi) da pochi fotogrammi sparsi nel video."""
    durata, creato = info_video(percorso)
    tele = leggi_telemetria(percorso, durata, creato)
    dati, problemi = {}, []
    quote = [p.quota for p in tele.punti if p.quota is not None and p.quota > 1.5]
    quota = opz.quota or (float(np.median(quote)) if quote else None)
    if not quota:
        problemi.append("manca la quota: attivare i sottotitoli del video in DJI Fly, o segnarla e usare --quota")
    con_gps = [p for p in tele.punti if p.lat is not None]
    if not con_gps:
        problemi.append("manca il GPS: attivare i sottotitoli del video in DJI Fly, altrimenti servirà il CSV di AirData")
    elif tele.passo_gps > 2:
        dati["GPS"] = f"a passi di {tele.passo_gps:.0f} m, con il CSV di AirData è più preciso"
    else:
        dati["GPS"] = "buono"
    pitch = [p.pitch for p in tele.punti if p.pitch is not None]
    if pitch and abs(np.median(pitch) + 90) > 10:
        problemi.append(f"camera inclinata a {np.median(pitch):.0f}°: deve essere a -90°, verso il basso")
    luci, pixel_s, largo = [], [], 0
    with av.open(percorso) as c:
        flusso = c.streams.video[0]
        for t in np.linspace(0.05, 0.92, campioni) * durata:
            c.seek(int(t / flusso.time_base) + (flusso.start_time or 0), stream=flusso)
            reg, primo = Registratore(), None
            for f in c.decode(flusso):
                if f.pts is None:
                    continue
                ora = float(f.pts * flusso.time_base)
                if primo is not None and ora - primo < 0.15:
                    continue
                q = Quadro(f)
                largo, s = max(q.largo, q.alto), min(1.0, LARGHEZZA_MOTO / q.largo)
                grigio = cv2.resize(q.y, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                moto = reg.passo(grigio, s)
                if primo is None:
                    primo = ora
                    luci.append(((grigio < 6).mean(), (grigio > 249).mean()))
                    continue
                if moto is not None:
                    centro = q.largo / 2, q.alto / 2
                    pixel_s.append(math.dist(centro, trasforma(moto[0], *centro)) / (ora - primo))
                break
    if quota:
        mm = mm_per_pixel(quota, largo, opz.focale or FOCALE_EQ)
        minimo = opz.ricerca.min_cm * 10 / mm
        dati["quota"] = f"{quota:.1f} m, {mm:.1f} mm per pixel"
        dati["pietra minima"] = f"{opz.ricerca.min_cm:g} cm = {minimo:.0f} pixel"
        if minimo < 0.95 * PIXEL_MINIMI:
            problemi.append(f"quota troppo alta per pietre di {opz.ricerca.min_cm:g} cm: scendere sotto "
                            f"{quota * minimo / PIXEL_MINIMI:.1f} m")
        if pixel_s:
            dati["velocità"] = f"{np.median(pixel_s) * mm / 1000:.1f} m/s"
    scatti = [p.scatto for p in tele.punti if p.scatto]
    if scatti and pixel_s:
        striscia = float(np.median(pixel_s) * np.median(scatti))
        dati["strisciata"] = f"{striscia:.1f} pixel, scatto 1/{1 / np.median(scatti):.0f} s"
        if striscia > 1.33 * STRISCIATA_MAX:
            problemi.append("immagini strisciate: volare più piano o accorciare il tempo di scatto")
    if len(pixel_s) < 0.5 * len(luci):
        problemi.append("movimento del terreno non ricostruibile in molti punti: volare più piano, o il terreno è "
                        "troppo uniforme")
    if luci:
        buio, bruciato = np.median(luci, 0)
        if buio > 0.15:
            problemi.append("ripresa troppo scura")
        if bruciato > 0.05:
            problemi.append("ripresa sovraesposta")
    return dati, problemi


def controllo(percorsi, opz):
    guasti = 0
    for f in percorsi:
        try:
            dati, problemi = controlla_video(f, opz)
        except (av.error.FFmpegError, ValueError, OSError) as e:
            dati, problemi = {}, [f"video non leggibile ({e})"]
        guasti += bool(problemi)
        print(f"{'DA RIFARE' if problemi else 'VA BENE  '}  {os.path.basename(f)}")
        for k, v in dati.items():
            print(f"    {k}: {v}")
        for q in problemi:
            print(f"    PROBLEMA: {q}")
    print(f"\n{len(percorsi) - guasti} video su {len(percorsi)} vanno bene.")
    return 1 if guasti else 0


def intervallo(trovate, totale):
    """Intervallo di confidenza al 95% di una frazione (Wilson)."""
    if not totale:
        return 0.0, 1.0
    z, p = 1.96, trovate / totale
    m = z / (1 + z * z / totale)
    centro = (p + z * z / (2 * totale)) / (1 + z * z / totale)
    d = m * math.sqrt(p * (1 - p) / totale + z * z / (4 * totale ** 2))
    return max(0.0, centro - d), min(1.0, centro + d)


def valuta(pietre, giudizi):
    """Efficacia della ricerca, misurata con pietre di prova posate sul campo.

    `pietre`: CSV con le colonne etichetta e diametro_cm (altre colonne, come terreno, sono facoltative).
    `giudizi`: file salvati dal report, con le pietre riconosciute segnate "Prova" e l'etichetta nella nota.
    """
    with open(pietre, encoding="utf-8-sig", newline="") as f:
        testo = f.read()
    separatore = ";" if testo.partition("\n")[0].count(";") else ","
    posate = {}
    for riga in csv.DictReader(io.StringIO(testo), delimiter=separatore):
        riga = {(k or "").strip().lower(): (v or "").strip() for k, v in riga.items() if not isinstance(v, list)}
        if riga.get("etichetta"):
            posate[riga["etichetta"].upper()] = riga
    if not posate or any("diametro_cm" not in q for q in posate.values()):
        sys.exit(f"{pietre}: servono le colonne etichetta e diametro_cm.")
    trovate, ignote, area, altri = {}, set(), 0.0, []
    for nome in giudizi:
        with open(nome, encoding="utf-8") as f:
            dati = json.load(f)
        area += dati["area_m2"]
        punti = sorted(dati["punteggi"], reverse=True)
        prove = [g for g in dati["giudizi"] if g["giudizio"] == "prova"]
        for g in prove:
            etichetta = g["note"].strip().upper()
            if etichetta in posate:
                trovate[etichetta] = max(trovate.get(etichetta, 0), g["dati"][1])
            else:
                ignote.add(g["note"].strip() or f"candidato {g['dati'][0]} senza etichetta")
        altri += [len(punti) - len(prove)]
    righe = []

    def riga(nome, etichette):
        k = sum(e in trovate for e in etichette)
        a, b = intervallo(k, len(etichette))
        righe.append({"gruppo": nome, "posate": len(etichette), "trovate": k, "efficacia": round(k / len(etichette), 3),
                      "minimo_95": round(a, 3), "massimo_95": round(b, 3)})

    riga("tutte", list(posate))
    diametri = {e: float(q["diametro_cm"].replace(",", ".")) for e, q in posate.items()}
    for a, b in ((0, 4), (4, 6), (6, 8), (8, 1e9)):
        gruppo = [e for e, d in diametri.items() if a <= d < b]
        if gruppo:
            riga(f"da {a} a {b} cm" if b < 1e9 else f"oltre {a} cm", gruppo)
    for terreno in sorted({q.get("terreno", "") for q in posate.values()} - {""}):
        riga(terreno, [e for e, q in posate.items() if q.get("terreno") == terreno])
    print("gruppo              posate  trovate  efficacia  intervallo al 95%")
    for q in righe:
        print(f"{q['gruppo']:<20}{q['posate']:>5}{q['trovate']:>9}{100 * q['efficacia']:>10.0f}%"
              f"{100 * q['minimo_95']:>10.0f}-{100 * q['massimo_95']:.0f}%")
    mancate = sorted(set(posate) - set(trovate))
    if mancate:
        print("Non trovate: " + ", ".join(mancate))
    if ignote:
        print("Attenzione, etichette non presenti nel CSV: " + ", ".join(sorted(ignote)))
    esito = {"programma": VERSIONE, "pietre": os.path.basename(pietre), "giudizi": [os.path.basename(g) for g in giudizi],
             "gruppi": righe, "non_trovate": mancate, "altri_candidati": sum(altri), "area_m2": round(area, 1)}
    if area:
        print(f"Altri candidati da controllare: {sum(altri)}, cioè {10000 * sum(altri) / area:.0f} per ettaro.")
        esito["altri_candidati_per_ettaro"] = round(10000 * sum(altri) / area, 1)
    uscita = os.path.join(os.path.dirname(os.path.abspath(giudizi[0])), time.strftime("valutazione_%Y%m%d_%H%M%S.json"))
    with open(uscita, "w", encoding="utf-8") as f:
        json.dump(esito, f, ensure_ascii=False, indent=1)
    print(f"Salvato in {uscita}")
    return 0


# ---------------------------------------------------------------------------------------------------------
# Programma
# ---------------------------------------------------------------------------------------------------------

def _positivo(v):
    x = float(v)
    if not 0 < x < float("inf"):
        raise argparse.ArgumentTypeError("deve essere maggiore di zero")
    return x


def argomenti():
    d = Parametri()
    p = argparse.ArgumentParser(description="Cerca possibili meteoriti nei video di un drone e crea un report con le "
                                "coordinate GPS.")
    p.add_argument("cartella", nargs="?", help="cartella con i video dei voli (o un singolo video)")
    p.add_argument("-o", "--uscita", help="cartella del report (predefinita: quella dei video)")
    p.add_argument("--quota", type=_positivo, help="altezza dal terreno in metri, se manca nei video o per sostituirla")
    p.add_argument("--focale", type=_positivo, help="focale equivalente 35 mm (predefinita: 24, Mavic Mini)")
    p.add_argument("--massa", type=_positivo, nargs=2, metavar=("MIN", "MAX"),
                   help="masse attese in grammi, per esempio 100 700: da qui le dimensioni da cercare")
    p.add_argument("--min-cm", type=_positivo, help=f"diametro minimo (predefinito: {d.min_cm:g})")
    p.add_argument("--max-cm", type=_positivo, help=f"diametro massimo (predefinito: {d.max_cm:g})")
    p.add_argument("--piano", action="store_true", help="stampa quota, velocità e distanza fra le strisce, senza analizzare")
    p.add_argument("--controllo", action="store_true", help="controlla in pochi secondi se i video sono utilizzabili")
    p.add_argument("--valuta", nargs="+", metavar="FILE",
                   help="CSV delle pietre di prova seguito dai file dei giudizi: misura quante ne sono state trovate")
    p.add_argument("--contrasto", type=_positivo, default=d.contrasto,
                   help="più basso = più candidati e più falsi allarmi (predefinito: %(default)s)")
    p.add_argument("--fps", type=_positivo, default=5.0, help="fotogrammi letti al secondo (predefinito: %(default)s)")
    p.add_argument("--conferme", type=int, default=3, help="fotogrammi minimi per un candidato (predefinito: %(default)s)")
    p.add_argument("--punteggio-min", type=float, default=50.0,
                   help="punteggio minimo (0-100) per entrare nel report (predefinito: %(default)s)")
    p.add_argument("--max-candidati", type=int, default=500,
                   help="righe del report, dalle più probabili (predefinito: %(default)s)")
    p.add_argument("--processi", type=int, help="video analizzati insieme (predefinito: secondo il computer)")
    p.add_argument("--version", action="version", version=VERSIONE)
    a = p.parse_args()
    if a.valuta:
        if len(a.valuta) < 2:
            p.error("--valuta richiede il CSV delle pietre e almeno un file di giudizi")
        for f in a.valuta:
            if not os.path.isfile(f):
                p.error(f"file non trovato: {f}")
        return p, a
    if a.massa and a.massa[0] >= a.massa[1]:
        p.error("--massa: prima la minima, poi la massima")
    da_massa = limiti_da_massa(*a.massa) if a.massa else (d.min_cm, d.max_cm)
    a.min_cm, a.max_cm = a.min_cm or da_massa[0], a.max_cm or da_massa[1]
    if a.max_cm <= a.min_cm:
        p.error("--max-cm deve essere maggiore di --min-cm")
    if a.conferme < 1 or (a.processi is not None and a.processi < 1):
        p.error("--conferme e --processi devono essere almeno 1")
    if a.max_candidati < 1:
        p.error("--max-candidati deve essere almeno 1")
    if not 0 <= a.punteggio_min < 100:
        p.error("--punteggio-min deve essere fra 0 e 99")
    if a.piano:
        return p, a
    if not a.cartella:
        a.cartella = input("Cartella dei video: ").strip().strip("\"'")
    a.cartella = os.path.expanduser(a.cartella)
    if not os.path.exists(a.cartella):
        p.error(f"cartella non trovata: {a.cartella}")
    return p, a


def _senza_quota(percorso):
    """True se il video è leggibile ma non contiene la quota."""
    try:
        return not any(q.quota is not None for q in leggi_telemetria(percorso, *info_video(percorso)).punti)
    except (av.error.FFmpegError, ValueError, OSError):
        return False


def _uno(percorso, opz, reti, fili, mostra=False):
    """Analizza un file. Un errore imprevisto non ferma gli altri video."""
    cv2.setNumThreads(fili)
    opz = replace(opz, quota=opz.quote_a_mano.get(percorso, opz.quota))
    ultimo = 0.0

    def avanzamento(t, durata):
        nonlocal ultimo
        if mostra and durata and time.monotonic() - ultimo > 0.5:
            ultimo = time.monotonic()
            print(f"\r  {min(100 * t / durata, 100):3.0f}%", end="", flush=True)

    try:
        if os.path.splitext(percorso)[1].lower() in FOTO:
            e = analizza_foto(percorso, opz, *reti)
        else:
            e = analizza_video(percorso, opz, *reti, avanzamento)
        e.misure = {"byte": os.path.getsize(percorso), "sha256": impronta_file(percorso), **e.misure}
        return e
    except Exception as e:
        return Esito(os.path.basename(percorso), avvisi=[f"Errore imprevisto, file saltato: {type(e).__name__}: {e}"])
    finally:
        if mostra and ultimo:
            print("\r       \r", end="")


def analizza_tutti(percorsi, opz, reti, processi):
    """Esiti nell'ordine dei file, mostrando l'avanzamento."""
    nuclei = os.cpu_count() or 4
    processi = min(processi or min(max(1, nuclei // 2), 6), len(percorsi))
    fili = max(1, nuclei // processi)
    esiti = {}

    def fatto(f, e):
        esiti[f] = e
        print(f"[{len(esiti)}/{len(percorsi)}] {e.sorgente}: {len(e.candidati)} candidati", flush=True)
        for a in e.avvisi:
            print(f"    Attenzione: {a}")

    if processi == 1:
        for f in percorsi:
            fatto(f, _uno(f, opz, reti, fili, sys.stdout.isatty()))
    else:
        print(f"Analisi di {len(percorsi)} file, {processi} alla volta...", flush=True)
        with futures.ProcessPoolExecutor(processi) as pool:
            lavori = {pool.submit(_uno, f, opz, reti, fili): f for f in percorsi}
            for l in futures.as_completed(lavori):
                fatto(lavori[l], l.result())
    return [esiti[f] for f in percorsi]


def main():
    p, a = argomenti()
    if a.valuta:
        return valuta(a.valuta[0], a.valuta[1:])
    if a.piano:
        piano(a.massa or (100, 700), a.focale or FOCALE_EQ)
        return 0
    inizio = time.monotonic()
    if os.path.isdir(a.cartella):
        percorsi = [os.path.join(a.cartella, n) for n in sorted(os.listdir(a.cartella))
                    if os.path.splitext(n)[1].lower() in VIDEO | FOTO and not n.startswith(".")]
        cartella = a.cartella
    else:
        percorsi, cartella = [a.cartella], os.path.dirname(os.path.abspath(a.cartella))
        if os.path.splitext(a.cartella)[1].lower() not in VIDEO | FOTO:
            p.error(f"tipo di file non riconosciuto: {a.cartella}")
    if not percorsi:
        p.error(f"nessun video o foto in {a.cartella}")
    opz = Opzioni(Parametri(min_cm=a.min_cm, max_cm=a.max_cm, contrasto=a.contrasto), fps=a.fps, quota=a.quota,
                  focale=a.focale, conferme=a.conferme, punteggio_min=a.punteggio_min)
    if a.controllo:
        video = [f for f in percorsi if os.path.splitext(f)[1].lower() in VIDEO]
        return controllo(video, opz) if video else p.error(f"nessun video in {a.cartella}")
    uscita = a.uscita or cartella
    os.makedirs(uscita, exist_ok=True)
    reti = Rete(PESI), cercatrice()
    if not a.quota and sys.stdin.isatty():
        senza = [f for f in percorsi if os.path.splitext(f)[1].lower() in VIDEO and _senza_quota(f)]
        if senza:
            print(f"{len(senza)} video su {len(percorsi)} non contengono la quota di volo.")
            risposta = input("A quanti metri dal terreno volava il drone in questi video? (Invio per saltarli) ")
            try:
                quota = float(risposta.replace(",", "."))
            except ValueError:
                quota = 0
            if quota > 0:
                opz.quote_a_mano = {f: quota for f in senza}

    esiti = analizza_tutti(percorsi, opz, reti, a.processi)
    candidati = sorted((c for e in esiti for c in e.candidati), key=lambda c: -c.punteggio)
    esclusi = len(candidati) - a.max_candidati
    candidati = candidati[:a.max_candidati]
    area, contorni = area_esaminata(esiti, opz.conferme)
    data = time.strftime("%Y%m%d_%H%M%S")

    def nome(tipo, estensione):
        return os.path.join(uscita, f"{tipo}_{data}.{estensione}")

    report = nome("report_meteoriti", "html")
    scrivi_report(report, candidati, esiti, opz.ricerca, esclusi, area)
    if any(e.percorso for e in esiti):
        scrivi_kml(nome("mappa", "kml"), candidati, esiti, contorni)
    scrivi_csv(nome("candidati", "csv"), candidati)
    scrivi_registro(nome("analisi", "json"), candidati, esiti, opz, area, esclusi)
    scrivi_esempi(nome("esempi", "npz"), candidati, esiti)
    con_gps = sum(c.lat is not None for c in candidati)
    print(f"\n{len(candidati)} candidati nel report, {con_gps} con coordinate GPS, in {time.monotonic() - inizio:.0f} secondi."
          + (f" Terreno esaminato: {area:.0f} m²." if area else ""))
    print(f"Report: {report}")
    return 0 if any(e.mm_px for e in esiti) else 1


# Pesi della rete che dà il punteggio, creati da sviluppo/addestra.py.
PESI = """
P)h>@EdT%j2mk;8Apk>Xk>daV|NsC0|NjO66aaTHE^csn0RRvH2m=5B00000^#T9@00000o9q|r8xYCJP{vTLo|0OeT%>NLpk9+{sIH@+o|a!!
Qk0k%pI?-c3KDlq%qdO<iWg@j7Ni3C8b&5M3dRtmsiRP<Ksw-JmfE@Vk|MJ&|GOQR8|Pho%BOSvrIjl~)_<*vwMT#Le7AdVW8+%~GZpS1qNi@X
HMRXFVCyO`k}M*@d}fxL*jkNnW<~Zdfm^mX7kZ}uZxr3q=o0u)p6SoE_j`2R1I+Hek^g)AQIOaDdpplI&g2&Ou6N4A_c()tdw`d=WY9gPEsL);
PWiNPt*o>>r+t7&R=N1Hosu`_G_IU~-q!e_&4F{@KHY9y$1&}w&3vZ9*8wJ*%p~qRKmYN~;;oGOliv?~>kGGhdb53|!c$dqhDk5Bf8YqSSAKDk
_v(rND|SUSzADqVcr38$?Wy;oMb5UG`*l`dk=64*$)kB!`xM*HCvsvZ5A1Dxuy@G;3u9}IpT87s6<%#^WZN@S=M94d%l+>f?55nZKR;d)Vf(=H
S^lxR^PjEjs{gM4t{HKw@vYKvC5;<W(kEY7>|&8r|Nlqn`R*$Qwo;;M^$}nAMNP~fX*-%7k>hcDrY_I_NaOVHbB$*mnXUY<Jiom-_T<TD&wR2%
ON|wZ9X#qyG(NHL{5|*np{yRmNn?XA-<$=vR#Y!B{`WRSVa*SjIX~(duNkV_9$h-;uJlF;&NEB)Jlyzi$*zTG`IpOHWBPnFJ*+%}zuq`r{KFk{
#T)V-I_K_4)W_NLn4H<K^f>zFlf&*p<|>a5iM~2w@Lo=E&V>5lsnKaRW*hFCyuN?S?6$I$?(47S+^RAPOOBr9cqj6!sI+Ut^2QT4u511h{qmH>
=&rm<!1hMVgLfoF<t&(Yym-p<#Fp2-F1Ef%Ptd0DK=*TjEfe}~AG*WJqo?z7$7Vx2o7KM7mmjdLFP1*!|E*C`Wu?mF3kE!ME#&rVh};mplX!QE
nUTDvE*Hmz#s@#Pp0fIP-S2!L08mQ<1T6pn00;m803iUz&C34&|NsC0|Ns9602BaoFfMLzc>w?r0N?-s000000I2`~000000GsR=>KhQr$WX>m
t)7xvoLr=CrJ!z;W}>d6pq`drR8o|f7oT60k_r-cOUx-w1&SAEBo?Fs`5HzhI+{8PwF=||F4><9HYS&sTmR5iv#GC@w@KZ|W^?4(4eO0=@-`0{
%xoSSHQMmsX0WMw!)P-#A=KvFpDEU-G}qXyZ#1wLs@JvY^>}J6r1IRlT}R&Lxx!EDwd%WVf+jDr-tt1uX5zn-HULmd0|YGq000O8001EXw&n8W
|NsC0|NsC01^^TQVlXalaCrd$5CGr+000000068200000005ip7wQ`j$;eQ~P_3SlTAW;@Zl$1ZlV+l>qoAIaUsO_*m=~X4l#&V(cT3DEP6dh=
XCxM+0{I$7COVor3bhL41Fl;?yY_{$`tQ$wJ!vmbU%=jfTsQZn%=ELHxJq;X@#2kk2WqQqk4<6Ox8QHbezX1S_ubHYV-u3S*3M&%vfcNRjdo|}
@a|u8%ggrL)4zKzt$eq4j)Iu|Ol^Mqq*XF|-8N|10RT`-0|YGq000O8001EXs#nSx|NsC0|NsC01^^TQcQGz*aCrd$5CDK100000006KV00000
005PD_j4NumL@`@(Fl#4GeLp`n86@YlqiW-vMkGTnDwmJ>zVb;*dEVLt+zaPTX(bTa&h*&bD?(ce74u)bmMW7CCidEvSbB{q9}=Cj>s8kB4;$v
KsV69>HdU!^?rF@)%)qI_kG`c=ZU{K_2hF@%0E#4vFjHv{pRPdcTE_&{^?a~SFfS#<=0;S53j%YcRzjY^<TX7|L|ik{`xmBJ;Z<W%NPItrH8Y5
c&OJfG}3Dre%O{?!yAVG?_zIW^Zx$*#gBhDR&)Tipe`$#l<y7kr*GeXXS|{SJO!(G-?2lZ9XSN#d>fRhVtTEJfH<LD&zTPu?|e11xDyQ9jcV&F
xr?(OUsKrE|B<G)iu$yB`>n3E*wt(m?>UOJ$_uG(y?m50GHR!57bW@(4Oj{>e;~R#Ky#`qvCbvs`6d7LXw1zxE+{rWc|UQ^i4T&fY#<JDfA<CD
-|lj-wwEBN7;zMRb#b{S_JDCOWFbpbq>7+ufJ)uecRX8X{nI>HEH7$L$e&U{dS)U`*Ta+oXD>HW<b-xcUIAA@UAx!4Ib?0-VO1FLmpXX%1-UG%
=KwLjoOJ4_N*44Wq}JV^7WEZB5$*?Cm3_iLJ4K^+d5jKaILhZ2RR@H3yh?dN_*v?eo-bLF$C@FK5^_e^wfWqEuIOjF-qMYhn8p-Wb$lumGmfc0
3m;}G=wZ1ecDc&2)2ApdOk>(w?Q;jHdN6vGtu@6Nl@Sggd!9Cf479xuc8AW0CPYhF8Srb#{0=DRBFT5qA=Pd6AZ_ugJzLUrSyR<=S<t}uDl<Et
RCGfxp~MRcV&^lWN4RjvgdF4{a&E8%vXTj)6y+18rkb^7c+nS-j&4sYGn$l(7TkRR8pdtTy4HV}C!~NRcDpVvFq7o~-;3ND8ttU(Nf4$Al<`o-
T)+-JkzOn{7>!0Y+D%3>vTou&k5AiVx7KCYu31YXrDTziMMC_Z@|<h3h9C?DeFG$DZaae4gZX3fg+{xY+F8d+pj-)S9EnaES<2;`MnR^@HR}pK
bFpTmU{XCnX<!hu=7tRtTZz8v@(UH_tk>(cFLV^wB>0j}h`^^`$aI~)n&L59GX82Zx8dAWJ$)roxO)3yhNf=i$1=$-#lauLtf6}uQY_(5nyfm5
G0v3XMfTQ4uqD?wICVyWNWpTd@x@S`>#}d8V!?7OxSrrSvVeQ7Lff&cBfc?CzR1%-1QbFkdVXf#o-~u+$mn$PiRaigN>mN>zu9Gr6>3RGGn%Z@
)15}5&fG~{IxE1tk&Rf==}+m5cbbAtr%Y@TbygR4w(g>UB9UL~+v)YdImM6Wj>cz!s%xnC)~Wq(-<!?F&4YM<k5x~9)DvTreh>#6;lraFn5u47
D~-lHw2{vWKhT^wlU7c_z6R`5$1V`-b$=Jc%D9Q$WOMM5DAd_exJ-AkeTSy%IP-3lxv~qifAv32bFgSoXPJ7UXY;;#{as3c*J8Fe(&*0sO4-NH
6c^k6IPKZ1QJ-uX=CE(Ok5$^}_Zqx1vn&+zTf&`+wlw09E%2WE^ig}lTmiDn=9A(rA|_R{acZ6xbI|}^y+ISF(s@TJwXq`)><Tcfnet>)3CidJ
#*?S3Bg*z&asILkMj5$AOu}Q2j)<y>GM=D6q8efMsM=qiK=)9ZQEF^A8wk`f>d1CMPhrCn2E_9v$XqZ-+BzjAwj@t)uz>8t>#yUXERUvwH9GoJ
`q4L!!AHk=j4D(GvgNX_kmdwd%sg!_oi7y7T9e*jBQlGJr;Hh&Q5}3~%Cuhv!JKM%yGd^e_C12q8rvb{06(}_ax1p6Wg0OSP;AM)OzBRlZhs>4
yq5r)v7!jaZaX%sRSKvtwwvx>_=iE;8;|6f9egAvPT%EHmp9q+&92sia+Q<2g%Z)m)MR98kCQ+5an5jZStR{~od;&oW~DsuUei*@GQH(SYWSs_
WAKL-Fzd^#lyEyEN}YcHQ$(tGwfiSO{kfqyp8ewd1;Wk@=Tl{dbPhdkK+DIE_gwyXft{#Y2$dIu_5f$(oNKfTA3Ppi`>h<hgv;E~dGd5^&(Yrc
tu$F*mkF<kdv-bd@`t;Wzx}((U%zJH3gIqGqEniu=80YRE)hadU&5bXrIZ#EJIxgv!_i0z`5d0CHT9&GBB4uZT}=*IsY7W|ccy2eNJ*Lg(r9{w
z3<WSlh(1vdxniXj)bNzw74!?E}u?^3clV>Zd)ZJAl7m$DgZELG<HUFYHgExX;*p<d2sN}&I7MtB1V{AOjZ+gs{nv0aut&u_W4}lXvK%X5S!g<
s}$8kM_xVH_uR-+zZA;bicDrQ)f9C0`e`FRf8DXesOURQY}Vi~l2r>+3EiKr+qZ9DnyP-WZ=dAz&s<A$1z(l%?xJCiG<)X=S_Y|*EV{KAmzfGk
UHN?bwOgfy3%k+i&F?msf!e!O9z-HwlMN{9k@kVwPJ*G|=iDY+-Wh*BatDmtyg44{%68W;!~%}0DYcPo0fR@bjR!6x!YJv!)r5byPM~(BK$hgO
<!BkY{?FHJ2(j{B6Y^t{_FRDl&EMirc9Rm6{lyG4d#9G;ne3}}k~fXE<9>^<>iS+T!;n;}tw%B})G;6OfTL@X@a3I&=q7@uM>*w`NEoK6(hUVs
z}SRFN~C8+jNsu>0Zre7F!ww(xF8XuDS~ji<^ZCJ4yY=taMSh)#rAW;P*SoK@CSmivJG>V!B~LHiEe!}_rv8~9B)9&t6Eo>oAWPS=cH@7boC<E
?!b>o1=d!$0QheQmeaZ7L$^io3X$)0`gVoW|045~AyS{_aTy?IQ`?VejIp&@$F48i&xFJB+H%djsk9b(*O|(PqRfb8F|Z=m(wfm?BVEmv*xA{9
V(x}Be7%;fBH?fuv6n=ZO$!`1_pk;J$vTv5F|FV!_paG&cjgM-Y#|j&t|1#<-cS+jQAQ2QL(=vxQeEE=s9B(bNn_F?vLxQ1#fw!xB^NI>pcoiY
!4;DrK*VC623jHzjGhP8Knt(92-c;|<Mrhe24$6&Xwlf9NZo1uEC$T9k~aQ$H-*oyHk-;rJ7Cv++_TcS`?<2Rt%6-ftD}<nu(>=f)UNWlRd#a2
xS_g!m#0=G8FIKI%WNhEsa5N4G-6ub{{@|4_(|y4`!Os%5zTVpn`tqvr0$E92(Ty2Q(t>D(}tw%`tVB)GjisJ;Y#nyvw>gjQ120$Qz*<tIatfq
4)x}<-({=V9`VEs(zfX~b}>j*uA2=lEOA=ah_G(ULFszKX_aBl2c67z0_E_qyBz2;vjzlFQL~CBEz;;3`>JlY(6dEf0lV3g>$(#5wnEo=3|S((
t3(xF6y!wAZZo2uJ~&_K%e;y(V}Tx?Rc#~YU5PF!mT&^JwJ)A2wa9k}{jG1P+gr0&)1dRRoJTXJ_$G_<in{-b|3|kR`qTQxUT+iI*xbktOrK?W
=U0Xfv)Omk#*Ol#=J@rc-g7fP0V^=K=(u^oVN3aL{40)aE@#NRaLFT1-<I|oH=~wSw>IZa5{)GuS_yjpy0oU|khMKe{tSf=&i{EvW0cWK4R&e~
qTJ&u<>7n>2dOQumaczRF6%4vkF|XunV`TwEAJbTOqnPWYMm;+?oy8=P6cjwB%&26<RfAjzP(OY7`5$GDW{rTBa?J<Uk3O(TKi7gQC1j1hPK7h
6oE#}6ZZ2Zyq<A#46H$APqR+(r#+1x!f^Or_&axiEQhxEcS0e8U*+sQGIl^D*Kp{`binV92=cscC0Fhaq!56$U%G6$)LOB1!FUp-1woPuDsOAj
3)S6XLa6M}@y*aqN25%!SE_OTDP>526Pld<2<pVI3TMh{we!a3D~8L;=Obj6uA`Fjnrj<&>MUxrK0Y1a0R)X9V_enTU^UB(PCE|88k~xdVr=Lt
Y0kyw4h4x)7wR>MDk(#X^qGppZ)FvStg;$`WQWB;E#;ac;q47C50&B?o;#J^KJ;Kg1WMF?s2`*2p$ec2q-rqSYPB_@61Q#8$C%P<&8l^R7d89b
<L8zhcP{W)fhzn-rtGl-=@ao_Ke=_A|J^L49#kb8;*7YJZjkrePPY5UTTBnb5cGC98f{DgzpUJJx94kX>sYo0iP*s5F#OuJ=Z!PdOZ)GwJn0U}
DXgA0peMMzj@FST!%OeC0CFyapofX*Tix0@+l3p67bvMY6n51g5sDuhaR`aIEwth+oJfGhbd#bt#jM{>SI3X14)i5EBitJck32@FKUm%r3CKD)
MOT2e8ft*}U#>%Yl`M3(LMdInqsQ^c<WqR~#%-Ba*<@4wX?a3CKvnF{$AIs?F$=QLkL7+y0JpXa*+{lga!QanKCvI{?LIPmbL&rA4Q}oD#Jugl
aMUT3N|9&=y0jza#bq_y!iV-ay-PBNrFNpb_ux*k5rvgh7_THC2*nh{FLt9^+YLz)*Dv99!l+17$xBGp8~5ew4WS5N2*!JXABiK6R$Op1AuQGe
{X9+CVfoj!R*YTYhXx6u2GHQe0<gMac7@n^-oPAF7Qsr%7C*xn;xm8}RZ$g~JawcFDYz2MtchU~-5!6}P?81lT%X?b|LFk+0o5#zo25-J1WI1l
vn4eQgp75YG)6XoA~jaEc(`~jo+|j|<(<I!+16X?6QBNtq>(fr0ct@J*3kn~V%WcZiR^qQb7CiYNV+9BtS2|mU)tLE#$4Bnw8I;~y)`Il)b;$O
JTaB{bTs$gl|tZ4Ywe<vPCfGP3{J$p<4tVj>yLeWaB@S`7V4;c?Ed<bOgga^G3(5t0)4v;RZ;?m?>2GFH5=ZzVdUaHW9wqU(%0VLJjSe)EQYZ!
qtBgD>3+XH@UwrD{A$t8!oizB(I-V0x6Y@HKTHO{d$TO`>-B#+D!$o|P$r94j$L-QjVZb~Ivt-maA9WhTLSw1ABl}WH!s+aTrTR%=SL-1j||N`
MxB4goEc}`5^cEi_m+J~E#%Wg6S6>^U$CQv@Uob!Ex7CRE+8|@)ByfABYo6NGP*<n*a-(<iApkJ;v0<ePD}ix+-;?YsMLGI9i?6smMgL<IRVCD
f+>GE8?J4C6Hi554hL}`TU}2gkpLQweUUlzJMR;hkiC=G^j_B69fJQxHh^@x=nXm3-edyuP~g&4m;CIG>|PiQD{3irvxSbke2TRQvyjka@EGC@
Mi9;r&jjTlET@Z$HHd*QDO2`>cYF1isCkMD+u7LD`+CHTkw0*Y*L)A8R6|FurVd2-Z#)<I8_BJmKfIsM4BXG3C<%4yKJtYA0rAoF)r#hl{({o-
K%{1|*qhCZtKa1CZ7z+6kK~S)h~6#uI#6jkOT~@v!(pMWC^~*a!+D3^K=6c14&=0Z^?-m`wRyhwo%|4Zt*RXatF&eviAFZ!&4CutF8%V5LPE2c
R%MiT)vaC*bg^>nx_ZpWptnMv1>P|!<%i?{e(qIL69%<7v@{xDgaQ}8X}c4}uka~x7sy>20DcmjG34J1P#I&W>)9q95;OJOa;wL%9{Q`{TT}n}
ORltZ7GM4JBhTCSOP7EA;6vm0-}M1s8HUe(W!b6~qEDlV*QosGEA1Sl05=%N5?I^iyGKx)sGe5RYh}qMbzaix+J5EE?x`{}m8o$W2~Ook5BBj_
)un63R*>VEezg2<92y9%s*p{#H@7((M$^TEg0i8Wm{{ZW$PO-lx^HZgb}AjsQ5b>P(iz7Sg7XLe<DHSep{|OXIRK>9eQw>1nwjh8*BSGDxnLW!
D{ZRm3`N_|sQo%G$b4t`mNcs_5Uk~~y)fF#FG56R3s5dwz)TO>mk6^)T^&R<8BNw{1-UDGY>m6e5Pq^2&Y(DvX6wDi(b5k+zJPU(iPfq^ia}rq
*O-)3XO93*Q;U&uW~$gaMIO7lm&iVwWq{1}&y2UPywKUNO=ZhOIo#Z3{J9v1V0$1DWSf?rt|yKr3@Z3`e;SwGmr|%gd>c(EM0+sl$Qh>h^ZI^Y
;q-K?dE>;yP<JFlU)@zzeatI26<b%bE!b%{IclAOR3&zs1UopK3PF!0btvhPm@ha~w`_U~z*6LFo!nWzi0b_xf7m-wsZH+HD0s43c7GSVFzvED
G_FeA??${|hp=!fc+RJfHPwo0w}vUC0jaM3v{5p@B5tK}XqoO6^PG(n*(`%*ZTo2hBtAGNp81xkY-8}0ETGonw2D-b2p6!pT-)yQ?M2dZ8fxi8
=da0J6<Ua?vBAd8c8x9nM2I*B2iH(fQy>7#%na=k+J!>998D!JAJc-C;}zC_zdRu%zfH;<-Yv#ym3x7fUIZ9H>iCfs1o87Z)Eqec*#GfBj$+RC
LTnD91LyA{xsCr_R2)_H^zFgou#Q1;3clrBP0Xm;jl(-vMAfh-Nvnv7%mKz4?G;Cax5sG<2c0YJir|UP?Rw*l$Io8V)fboUIGbzvNAyNq$l9f5
D_Qrz;S1_VhNcQ}ovJKg)MYg3iN3SI<ip)mY5GHqc~>fcNzFN-)PQ@^{(sSm{AG=J&=cJzgb$TLE2Q#GLPeiR(}S)~K+C4?%@<Cpb(3T#Z=R+Q
Dfd}8CN0<uzVdV0tFJ=^vQl6VDJP#*9cpy{x~>10!feqVV}iUIn*;BhdfD*On|e;#*Chsynsn_bsn?|khib`mF+|Pg%lPH3D?;3BI9S_Qk8b(V
<+Z>DmBMI0BpT|A*N{q?L(=Lc&!&*(B9zo?&g>04Aun8R#Jz_{%X_Cr7yTazi=RI;{Ov+vlPM74U<tT(dq1P{+-dq#?K?V7yrUhj#Fj%?q?gCF
96namJmXh;2ZzOv4)&<r8HwR>{xg3oF*GRZQPYd3TZcMAAI&vpKJA(-oU_W7-#GT+aaCLYWQyjZ-dUwntbRl121~@abUiWs?(*4lQ$Ii4_n(Fp
`wt%AAS_u1kQBrvsYNa$KohPOh_V(VAr3@R!7XfETbZZ^R8Ugg=6hk1H43D_6t|gc7x5W{m{mL|3>!MuN~VdyNu!3>Oc!ZsUdhv$!_|iQ4e>RB
5|dG=fJD?kG<d*oJIiZQhG_daHJIlk$kvhR|GNIqXMI6;4$upVh5-X@xHhD19qO5rrIk+%TAnx-GXpOVH%{(H3!y*WbO|GO=ri{kO0fga)pXpt
tl28Z7+|qhajcZqzNgx^d_mk1wCAg3mXOr(cr8^;CYT!H>4yiqQbH&$Y_E#O5pN+HN0_{Lx860-UCIT%*dy4}61C~XqfB~(ZiLmcHgLZ=r)8r!
a-xIYf4IWdr433OCzmi{?#E8L4_Ikw+FcBVB`m$lDxn1~Dk=95_SH;JL%e6|Wzhnzlx!7J{+TnKRz=HfrCI-q<J-x0;QOEI2m7jxny6lB80vLd
wlSc~=>N9k>7(*TEj|prL1U(V)uqsn57^D!yMY_M%1qT$s;r0&W&Z9RZ|?0ody{2yGgqZ>o__8)b6^68$83V{>728o^gVCLy^9oWp^~HN^3y>$
lQ{I0l_@Khn9V`GS;8B`BU;Pwo3xJo=gtU{o@kz1u8>*TLoOUl?uYT1FLmF2waNm1`{YyI#?wgsuluBF*-EaZeR8OI@yXfkmnV5kA1x^2HWpN4
Ux6`yPpOCHd63cMQYE}oxRx@PLM=uEyObxd=GBn8KK~ZnwpmfuESq;9huzHqQ=WA6+_ure&hXpY<O7#kFg}mUmgX%roVWZ5-1|eL)gf+H>+Ic9
t-`xMs{%iF><dTmW}`}tW*4(VyYtWR*3kp->|5VxZp{4l@xkIsGdLfM$8uRVzv+KgFPJEQyX!m?Vg|Qut(DoYL3yl0qiyaH;q6v@qc!d<y(y#b
qkfPYtxw<z>xJu_>9-s2eIU%{xS>GH-2^%ZEDdKc8FFDlfn=z?rIF3}qOu<y8T|Vxb{%20DkvFBatxrBp9cs9#FEpnOqyEGbAgtsiueTiiMcC*
`|qsc^rm*dUS*KWsYUI>K+M9rG;Qpbm?mUjPVgKQSxmj(B<*k489RkKIJMm;06=-TTXiyi&%d}bht{|ZkZ!2bNEXT5P1h?sN+U2ZCY|VI(wWj+
46HZmc(p=#n8Ssl)Mh34V4Hn++p!U<6IG*7v13bSGt4kvMk_!Sr2s&lQFkVwKq&QqQjOsCJlLv4mm`t$*Q0Zbkbuw7(Fh8RbLe;pC2@=+Yzi!p
q>n4~1WA<N<O|q>c7++@@nj52K8Hk^xkf`uq07W#P4VGJfaeQH0VgW8dL76~pc1Q07dPAuW+o4TG&WE#t)IWPF#W&QKl(b_Y!+)cR4lnsI}Mvv
L0*`{Dr#{CmqBf?DLT9+#J1KJ=D%HCSzc+;-2wos)$U8_c#}yK#jIhTU$l`;C#3Z%7vG`oRo5u+#=#%vf-}>ikxBGZC_dIbOb(c4@3d`3L4`2h
>dgqyok&wp|LSr2HU~ZdU$j-)#8G2w@X9I^eg=@SI!Y`h9Zt}qnRFQrCIo{5#YGUTvhD>~w5Ifl-l>=jl{B9Q??$fKckv*zUnU874)aRq2gS~Q
b|!jjL+OcRBK%;6-6Z61*}SFl!O;$q)m2qtBt2MbGS(QT@$ejnmklGgY#6o$u71<G%~Z1(6>MPWY(!b>`oB<10|YGq000O8001EX4A#7P|NsC0
|NsC01^^TQb1^P%aCrd$5C8xH00000007GX00000005ip7wQ`j$;eQ~P_3SlTAW;@Zl$1ZlV+l>qoAIaUsO_*m=~X4l#&V(cT3DEP6dh=XCxM+
0{I%oMmm~03bhL41FkFUFI#<=cC;2-=3>1q=Bm~C&|K@sKBufS6j`jrUpHHop4w#<%y87oTKc@z`ajXuBHgpCCS{$p;#_NKy_H49I`gH9wa~p~
RzGBRSiQ2<u>N*zww3HE8S7k)I;$JD0@l0BN~|_*?XuE!e{JO}*=&`cv&qV1-U_SFrL(OhzgSrV08mQ<1T6pn00;m803iT#xw{Pi|NsC0|Ns96
02BaXF)nU!c>w?r00031000000LuUX000000GsR=>KhQr$WX>mt)7xvoLr=CrJ!z;W}>d6pq`drR8o|f7oT60k_r-cOUx-w1&SAEBo?Fs`5MMX
I+{8PwF=||uCU*__S?8x>~eMs+s6ewwyo*hXWQ~Od;cSSHTy}LDf>-!m)P%Y*0(qFG_l{r&uCY_M#<j&z!JMf=DX~gR%F^;E4XF1(Nxvm_|bp6
oRYV8Cyl?^)t#Sb$I^YoPVVV?yBeLT`=4Ex+@GD&zwgxJyZdCq?d^+Vne3M5zObA9+}IufP)h>@EdT%j2mk;8Apq_e=LG-%|NsC0|NjO66aaTJ
E^csn0RRvHfHnXC00000oiYFb00000mABWI9M_fZ84($o8R@<EnUz_U<$V>ZPyh;^1WC|~5~Zd@QEs)=tt)lwu9@jOT(~nmy>3hDR*Nl(WJ?q&
ik<{$;88H;y-V-C_dX(B<Y4}UIqRH<y&ulQ-s{`@`@QzWbB{mybrARk@PBl_^1Yvb_h;QR>h6E~(MWf{y8HWo|FeJi*?0c#rN95#E8qM7@@K#E
<DY-;VgBbo{LW9m_b~1mpYB(WjXr!2ud!eKKh*!f4|SnIKZL~z9O`5B_Vh3u7>QN1i8#6A^rql`W6LSqq|5HO!FVD3(MRTX6)KZBG>T3|-D~9!
8!c}WRUsrTn>{lmt@7l2nw~Cknz7ZbtU1TNnM}V0-hGqRaHy(&e0MR;1DG>>!FhSrqf+^GeQ`m1{MrNKUjfk}VOr^yCbnF6UDM>yd4lJt-`mY8
^PniX6UryUwVbnBZD($*#XsFJZGK|U5mT~4wvVxQDZBbQ&+$p}2)Wq<KxZliZKZ8&*V%qy%|a1pB>Whcg7BGmi_)ay1b{=S@{w332g7Apnoald
nZ5D@xg^NN*+8oTrBYQ3C9qG+nX6|X**(rN>lh*v`@qEyXHO<ln(@Gs-8q_Yg-p3$$^3`3;0DAydD1oleFDVZEonZ<i{hPlv)m{rAyS)&qCl&o
TS`xTg$`Tl((+KG&{MwGL-A5EpGX@qPHfe4860&JY8mP%xo^ac_H4^@3u^mKBYL1G?oalo^gWw0zq=pXVlXP8*o+y_TJyldiPel)R%)uW-5_d)
C>F5bCpJ7CHdjFf;SvpCEP&~4Wqd^&Tm@?;s%=LE{};S-iHZM35{r?m6&xtCiEt1sy4a17v{+R-VZA@fSxVI{)zU#6S?gf8NcH<n?ER|sK|OM{
o`}NHU<xeM@Nlc_XZRhW{Pr5d;=scNXEp6r_&4Q|&ugu3`6e;rGgYz_63ey)Q=|^F#b^_AZ1XE;|E<@Mo^zCL-l2W^VK#RtA?t)xE)6Y^Ganpm
?Jj20Xbxw%Ck8A7M}aO@9935n>7tv?p$J>kl_+2Go^-73>hG88C#p$$?r=(XkLNAsqZA{-^5{u8QcD!Ja@VbaJl9asOLEV%-)^QsVH(o(-(@tl
SaRI?`50><N@+L}cr-fI+mZ2Wj{f`qlg+-wqb%tR&Y3JCCu}i^kzaWkXkM0w!U&n7R2RZjAbB;pc0bg}z%24W>%OwQQZ9s)rCZI!O(*R##$K26
g5vdkj@iYfLG$$qMncA@b<4ed8V8yL7&kl2PPmjc?d|vV0{>*bG?9Ewa_jQo;&q}EJY|dlaJg!BKnw5Pe#?4z>+02w`ffl;Fiz4Sdlq#Qfx{19
+uU7_M49UE$g;!iRKC2&Ak=G|a;y?K$rB&r3m<+UloQFUIVw)l@%d;r5V1xuNYd(zru&`}!(}1J#B4#4ADl3j5us_Qt1?%_c;F6_a3%@GaJUt>
D~hfLlA=~s(x9Zn5H^uo)E-#6`Ir52fLn}6uxQaBWeA#^TyAaR_~=WLy1vm?aC1%5mCCKlwgkbJmUX}(zXNb*WsI>??qp=^b1Y-6*2&ujd%%bV
%+^9Y)lHQS&gi)cK}HbsOt6YaS3^{g?#5^BXD3Y(-NCzWl4m{@{`f*TA7AMCI{oCu#YXpSYQJmttZnq~GH%RmDhRV5%@8je6bX~3l`5^_JX$q<
z004WrBSkV%W~;GN`Ru2u*F1-NGL7S%8Mf92jt1|so};=3rOFO12K&5qlvi@7_Tvh;|+$1^=Rm&{}a7!sNI8nizBJc_7p0et4W3Lznwu8Xprmu
e1$tyQH~eLXN0X#-y8px-rO=U#}tW+-TUYJ9p7XAUU_!w5NKCQAvzgxaSwgUH)HbFh%8Qj;#RUdbc2i}!)oW|0J$^L<>{xqKh~3ON3IKYy&|H!
iU_1MnIns^7p{!(w?~guqhaY{ZtR8+YsH6SenngCpfWFUhwnh=lKEpK)f}ghQ&NT8wKx)stEKjv9oG_G0rB6O8o!~|c4@%|{7IaBwW0+17)B~L
@KVg*acrWgB;VLou8@3wB;BT)nuc;@5X5TDc-0xGn&n%Y<NA_n0`Uk_K@MVWPULFwgKXNRGk(mgdsuRmrO<tPhnw1`orxPaGm{&AE$hreS>O;r
E<sz{fXl%~!c6QC-S!jPw7H0%<mC2N4k;zi2KkRYa?ecPKH$HSYajBeg1V`0XcDk|yIBE>9Xd&rh~v9}eACuJD)nfFdC$Qt<~F>|$ZjdIf=XP$
$8F6Q5}3$YK~hyhl^7H?)-+N3*S^H27Zjm_zF0Svr|J5WC(_UU$ob?CJt|?CJn&l>#&$MjV`NvYs7Zvrd0;tu^OF1OpBi1`+gA4W18J7Yjk24a
MBThkxcO0g$E@J@o~v~A)l4D&;AC!C>=Sg#UDHmC0LN^zkrl0R)%l3v%BW~vMGg_e=f%wd-|gx;@89C%tZhh4lMHOf*#C0L@HoONuYSWAc#+F>
-y?<hA+W;+)*blO#r9hZNIHIfDpGxkcED57pE_6Vs71de-o2x1W84p_gnNbi!5)jtsPw)vaG$~|1BGrzP0$;2LqmVMPriDKCDHQ3ZR*N4W4fOz
VKK8{C<0aee*#-BFk-F0y?C&-w8dv(7bXHDr}C%STTi|WIQ$&AavZrmc!4nU_mAqcUB9{JS+VI48)2AP08P_#U;NU$_m$W5n)3@&{OUddXNay6
2fWh$34&`_kNDBzy*wiZO+%bn#mbRa1gR-y`+Tr+%<I&LYBu9Dw-&3MTVEVrzq$E`YW$8vNrl_tQaNdV;D=v#>Kp?njh}rrdhpx9i4VVwzLH%0
QuKaMmR`aiiHe@^kKxog3Up+ET5|aJ1Nk*uQNn%pW%I~LK`)sl#W_tqPDyh_wF9WH-r%W6!of=N&h7NmN6ib!47S@FU!QMZo(R87f{B5CWBSNI
M?39ip8qOI_U^$AjAQQ^ef0@^VuYbOp@xTgifW~UB3AGKIN>tlW$1a<7DHC(KcZ?cb!Bas?a=OM_$jEeowGN?TuQkv3I_rv7*D8lnn!w-kNt4|
ColgZjtZ}Nd;WYIVe8Za&QJjYw=KS%$j%oVJ8@5QEsN0^Tm)!?I2^M$<8BVvtgx!tR!o^9@^<YNkCV|Ng<23L5i#xI-p%xWxl}@G#AupGg+j!F
j|A|m>~>x_&=E<vVwsR9tTVY)LarDwE#CP&K?;@{n1w@&CwG|bJ9JJ9NhZ9B5Yv*xnuv;x40dzAxaDjuKWNgSe|!DX(u23}-CStKeOUc|D|+Zn
SoZf_woX^6StM5)TnTc2>1Luof%&|P*OpA{kt)uo<Z~23txatwI^|t_A#bx3-V?~)MlX`G)UnnbWtJL91{w!Im7X>!o2{zhMrOd-ZtoCMtEzaA
Um}j)E6TkIF1yod6V&k<KU-kN(j+87Wo<ORj<19!vz!7>&y(5gT9`RwTumJ>M%Pzj)=MirvZ%XVB(k7P+mLXwqPbL-P9IEv*$}UVE;OU-vgmC9
ztO3|yKW<6Pt$`W*>!4SPXe)6Wg!k2kOb2@gPMi581_kVw&pQTH5uU$K)WmM?=M@)!bGL(hKu>GyQ=@)@C#QlMGj+9N?9(m4x$Mh?U0x`@!)P#
@7&@=T78EJ=rBSf%C;k5El^;kl-M4VRWGXyLV$=g*_!?ZNwj1-({%NAxQ2R@UQIf*0@mnvj*?}{CL^Qn=kYnvi6>6aeeI}lxQoUm)XXVUDGt_b
j3!p@L@c-}mgCtRFew`-m#bU~W@!=*(m*`Q0$~SUDHrzhT(ywOlO{?1={xboOQ!OQON=C>YN8Opb0SS@*Wua<^*u*|hm!#;_j#Ik8=8+6x-mo)
ud}yy)*W>ukb{d^kQ8^15r9dxbf?nv+iCHlVMNG3YN+cwVSeU5Cs-EJ0YVanxO`59hL&5}*?zT7-+An5OrhQ`6Iu<Z)k?v{THaQ2_-X}E0@VsY
bYF&AB?gTOHWV@>tc*7)B$}kVLvEl=6;|&&Bm*(%pBxmm*$L0aUMZIAUwp9LI$S#>J|%5(CXcWL^PD=3RTK^=X!D}#Sjjn?i-lV@;KD?<w~NqX
2u3D6FgN0-?)iAAt4-*cj8xdA2)Ci2!19NakZ~|bUM1>sxuM+e?;Lz^sT|17kv9mMBuB4gn3I(1nk=6s^gkBK;b>a;r}t9c&rSS0duN**-NByR
wip!+1(WT1NmD{NZA=8x`CQ*F)e;>gXqnvGO`TJuQ<OQ@$iCmeP)p3Q(?!!5_^`U0z+{8Qn;q8o8(?CN39wiawy;7aFyj!F(@*6c6L_!R1P`yt
$N_#P515@@<;$I!ei9!kCYK;NA7U}sh}dY4j4Jb^I<3T>pWj$KK60&m)=z%*A9<ltyMMg<)|3Az3`UxY%7(j}w%G!|F*ZE-I34O_uUO6QwRM<_
IY%B><OhzEa7JOX7+MG64c;8^KsrNWb+w+=a(jdgifRIkHRzU4o<B1v=zoNCBKmucFv9Mclav%C>JRc^vUQIUw};S9ktI}8e~f@vxS6mejx+oN
+9pSs;KO{nLZhJZWWuJFd2OAYoa`5}s26otDFR}W|2=_^GBdiitZ;j`pow8cok}T&S4I^Je-Iuee3){)aqi^S<I@y{rtDXDZg<+dEWAL65S6-x
dQqk))*!Iy@jfm_4NFBL4`)<WEO$jSdDeQIl=RdeL0cZhbL9<?r6J&zR{ZYuyYV;P{p`}^C9qQkeMLCivA@5(<*Y2PM$%+{l?)W31)Rby@ni%B
rygeu2sjOpF%TkAf;8J=AeHaOi8!BCA*b4Sg<8!-uHA-wn~m7k(u0+RdDHs(p{Uc6G}2QrGO4GCD+LiH-SAkd;e7&~gaMRRyJe(OYAl|sg03X+
asw?=>11+aNM2)0)I_N?T82RiU*v7oQE#qM<OOX7o1aCZH`_THNT3smG6J-=v$gp7NAEAMi`WxXk%kL0f*DUKTj5FC5;2`ZRcKknj>k%j*&9xi
{N#BN$SmJ=X&Gb<ERxEUX$o(*N?5d_%ZE{0ky724T)DnxdGOKVEt{40@;9xFMvyS_-MPUL-q)X<`t;u0o$!{)EvK@XGC&Q}M|sa^dY?Y><8Kdb
+*^r+cSjI``s;I#JpYaFf9sjJlj9Kswqz<1Pg}%na$nsP!9Ta5f!+77%<)J1pMLT0pB;Kt{p#@a<lJ}_R)R!>DRcV&=^I?u{O~qGv-82$R)e!M
GT-6SOOcpwbHu`U`QI}y-5xzNRVfb_C>+i3FP)>m?|xqJgCAvq>!F4<lf5G{Hflyh@MO;uQr#mLpBJdk(|L%|kUQ52jLFy&W8xH%eevfnzWlfI
kDY(<Yr1*;(=#PQ_ct%_W=_rMfAPOpdM1V#CkcvE-`CP-)0ncl@Q(jix6)s}_Q_R4#&JIXfZf7_dl_c~Ue?eA-2?0=+Fd_?vh<kpf%;oC&CGME
VIE(n9C(UAxJ_m&@@3Ok@(%R;iK!ndp&X@1oDg$0n)&CB{<l+eKYYe;JRX)_+k5->&O{}vR>29PfTt8?$H)gV<0BLf>$_#iD}ADZ{Kb<`{`4Q2
M*}}QuO(^-&x_N)=;k6N&?ZOfy-l@R%*Z->MPaH05JK{~dH4w_*+-vZPd*Bt_>n=KP@g<h0t%`oTb~_7bkF=$6+hXc$5M<E<=$J<e9D-CJlPBz
;C8zAo8LbFkN@zqmtOrJ#ZfYEoIm^0>DzW|MW<$*Rj#jny0EbJ=fjGAUOjt4=hhA;3q{1xt`DZFjxSQ5?<TfP7)bE6VWdL@A01Rmh3InbZj4IU
_@IjzUHiZdnXQyyBp-~SR6L)I%@z)0Y3iZau=QGb_rs>Xtq9QBad$nJD7M@|R*|6RiLbYicao3{PTy~^ZFJCXOPBLCJ|j&?)MNwTYsMGtD8*Gu
ed^gkP2Os%mT(((k*B#mB%_90t=@R=>V3w=*;1coek{*ddzSG!l_y9dw0tEu!of87fd*OK6;n64BUCnDAwCV$RM~yAju)gt159V;?TzIO+tnn3
>FF6yMa8gLFmk<^a6XiJ)m6=HyPNTJYWE=YA3Kq)aKHz}>w<i|ed%9UEK9L$g1P*GM^IpKIdU17BvoZ&V56&_<8EwaHzSj6-|4Q>IpefVqkcPr
zVTIJIA2TEb0bAqk=YZc59frpsrEfVc$vyyk#fa{t?*7V>Z6T$u%2q3(vH|`@uCc-fXbo!3GBw2V@x-W5VTnZR>8>J7OPi~Ypi|N3q+fodr%DP
cgG+XiJG}}oS#BVx%VOvlPMk_6@K;R;k$d6DH@^=0a8pTHK_Q*CtDRfrbmQRO69DMc2w2(ktxm_Q0qr0QuaHlf%tJaZU4)z5DmTbI9QA}(PB&u
>?i0_yMW)M_I&5*=YI0)H@@|)@2AoLoXnwZu0M-MT4bOyB0&lWo}e>H4<ZK;R%{pmKc*}ND_||rql1OCI3i4OTVx_twnKuwyRo`UUa9JHN@Q_`
xEm92CBwq3a-fB3Xf3GGA!51d7w2ZqYVteFJnZ%V{uAu$e_K|}JjIwea>US^>a<u=Mu)<g(G0At=MKKGYlRxQL{rY{jy$49270k-4~IJpm}<by
MEBU~;m$E_stUN3bac>Lm*C_Umqp?zsZF)?PusM3gu)OCz$zY&o4V(9{pY8Rnw}>02&~r2x{Y|-P!Q;Z+83I|Dp(n1)VcH~lney4fY5mCahYJ4
Scj-n0~NnKmTOF?rlg8dn(hd-RadJ^JYl1WEzf^T^u1SqP_NTVAYX~dY+QC$dr^JjyL6uW%t@FmU9OV}dA~Q1%rFEP9f0}xej~C89KJm!SvQ>R
Gdw$eM2OdKeEt(`;l)13LsT-LpAPW1PS8!N`#XEvG3Df}Q>^{ZE6!ml`P5M<moY?aP^tj}C+uJP@O5SEH*#v5J5?sZA*X_GbGL499klJ$M`bR?
ec$HL#RfgAE8abKI)GX;?)UEpcUKU8Pt80~B!2(loYS%vXL1^%Xi6_RdSp<U!07ojkzfAl$pPh0r&2$V>#DRYTE>MF|A6|;tkCPT+P8B%*4(AS
RNr&*{*f73TSLb}?l9eJ8kuj)qaFjr(&p|W$|GsgSfWPH5_+m#lPPc@nN8)0eoww6J*i+xiDSrAgg3B7lWyH&f!KjEca4^@LcY+qGp@7cd$z(x
Oq5oinYPRxFAodov=T{Avowe{Y*PYx8p@2VUYm&Tp1xKjWa}N~(C!xVmW@Q~wj+IY0Z@qB($?GU$X9#i!8*gB%6}rO^^gunRo3n)NCB1U1wTep
i32mFpmmHN7tz+#uv=T#_)O7lX3o#b?s6*c4bL1NpDpHU(XC7lh&Ry-_|0eIq0Hh?`|W{d?u4#Eu9Z2Z?R*D80J?r}nD06$<Gn21s~X0>7P?A$
r*r%sNQ+Sc&$j&`cZN=Q8<P>JQU@CZ4v-YHL7xj;TtG#by<|=JmLBjZ5v-m{akB_4SY9ubw*(rDSYHpstQAQpL1eOV23!j7oYTFh?Of&$m?p-s
i>JKQo~Z}QvBj+6M$_m@bv43?-`)Pu<NqTSc?Y=W9ygY!UdoEbr<V3~*Z!3#YUK%F&x&2u&+bC(F40z@Q1<gi3V(ssB7?F*lT|wO5AS7Getn&j
*+lBgs-7nCsb}_-$Q>3vE>($@Ti==R&?0}d#45?C9n$t`8lj(XF8#xhw@?%92HVN$d6F{-uxf0rzSVsZAu`8N=rQq~rzc$U9^Szp-{Q$0oan0l
^4~sQzkK_cL1(F!>rGy+g)bnc{e+!D(VsZZKhrBPjQ8pp(#&r5!HVO!nrR3W;JZl{RH?STglIX3f@rXV+MBw*nX6yoi=Wg$w5Ft#)cx9E$*qu?
lOv)^IoIDG;xqDZE)>pe(FtP*<x6)oq`&f&cq<%e=i7CnW^IY+@Db|mF7HyR;Bz;8_AsF$?;;af^$>~NmXLFqnrVA)2WeE~aA_+vFXV_QMVNt%
OA}=|_Rc$++^?ARt5@K6KAHn=usJ2qzr3C0Rbv>T=LsJ^QP@ni{(a@}_ksN4N2Ds7T97_dEE+rt+`_HKo59=beyM<};j~xXhq3Us67xL7=zi{9
{v(AW#agausuJvXFK;7-NG?Wht!N%K?IIedGqCMw*5XNQW7D1xW(~vqtl3XXyP0s^;fS%s4fcp+<MPtD;aF3{UG@j)RFMH?7E5lNBPA$lF8^ro
PlsY*yq+pGYWg-lR4>2!)hh4keilw@4|aImGL<A#)`+@tFJG-`&AudPFk{_99^FxD)$G1R;%=H0*o$RK$$ESpwpch){e7h8MgXl>sJ>#oVMW=|
&ciZEyOF0~8hZIGaWFDQObEykB{|7uO!N$n^<@__)pU|7q71z}rFi8De;^*D??MMzMNikcXUF7`{T@n<s?zUY`Q7e&|6H`ZIrq26&P~g(dSAW7
rPt>vw4q^TX8zH5_Y+kKp5O%!=_%KM?uD(&SWs-tqyszQ^s*-^HOwgs0%a4Nm>5(k!19AVeUG+pSktdFu*5`q)-DV^NbMeOEdABF{=P!49z4~f
8+(*Z9?*||Ez0K?^Y4m#Z;04?rZH5RLM3|(vP?_pclY84<A?Q;#HZxK@7NK>v2})EyWypr_`uxvAS0Hj!(4H*+Ts;M-AP}&8K48`UGS;wHJAZ%
ufX%`!EXV@0%=OJNk4g~vwwrmdslwKJ<Sy=Ye$LzoxT~uywyZLyfOM9c&fZUuTT7C+h{Yx8ML;=nzT!1ZS0NFl$9?qwT&}E;(R$bMJxe5@w6_t
D@~D5<uN$V&c*N0Y>O}YB0o!3!c;W2l*OE62X?+^TR3&e09A@$+22aBS=3~nu<HR>5WT#gP3_qk!D<T&I59JTAn|q=76wWce#|N5v@|U+icl<6
f#vvLd;aOqrQU-*&+B*iP<4CTy`F0C-miXaPAnyJ>wS$qvb^NeMDESyyy`Dk8eEovK@WTu!c0^dT`-!>du&{mD@j^9%#_L!p^gpUeu30UCS>^=
pPW;H@qKgj004?anzKq?yFVi-oRKm<UR>KOI6Go+dCjJJ^dg&Gr}TM82U1PKwJ$G~)TtVko~koe#s(`is)++MlyE@UaKu&vlstf;iPm;bXo(>8
GKPg}N-U%%sEWxWQfMS*z4y9zh|cO`G6g8CWb!f<y$T9QXb=W5m+Kr?m5-{WADVO7wj7mAF8z6pTVbVFMQh8}`MxvVG{L<RXqL>@VU-}hKAuGz
0UMJ-VCuAR7ttIr#~zVtr<MEF@rd+nrqbG*=;a+zucbEmMiM@)-f(z;QJl=m9Hv5Tpo4oWw2lCy5<4-dm{^NPJUCY4F{QC%vu(|jzDsu*N^J&#
UD=8N$nto3aU;8-C<kMaje6GtFXxtVd`VY(kl<N$TlmM9;;!1ZpTU(-xUscmlP4Lp9<b;GLK-veu%}|4Vkg0?<%3W@NvW1fZC{x{55mWj2*?-}
B_DddgMU$i4{|)76|?OY+6+wtnQj%&bl)MWvrQ;h1_n5UR+GEp;W+GaLaPGSp*mTRsi)J#GEoU;Q|kNM?ua{Q_qYykdD0kL#^S*|cD1*gfkdHi
$!;zAPaPu+vG4FS2kOVqeK_<Sec8WWZ4m~J59lSoxwbT>2Peg8R_BRV`u|{m<JQcP=dC5=#x1Z}jc`t$yXIjO6U-YoYLy`E%d3~Z@jY#QeDVY_
JVfn06v{(}@$GJ&0t)>-%%f+M5INM5^fNf}V%NkICu<_e`qu(L1^VCozt#f_S%D<?V%LH&VRAW(YX|$nj#XevHexoE49ocA!Uo;gVQ`|ZQqWzR
qi2eZvSpR6l)Sze4*YKA_&yg>lR+w(MF>a8na|eOd!9dylA?Ik6EQnkOlmWq_D9H4P-XG7VqZ8lIKtE^TlFxnw;u4Y-`b5*a<apNqJ1BOq+$b0
FpYL@edamFcRe{)W8Qb3kKa|fqa?Lt?_=!XQk%Lz%1A0|5gOf#v2L>I<|gpOS)OhzM()|{KJhm9;-3ifUED@X*fAl)+fmW&il|vN9w(N&6n8P&
zA<6B;J-hTStf29g?DMwEBSG-JeS`)DTP4)96&vP&@iYwN^4cezR*RPI~+Oo@jUHHY=?tZio*paU2Gd8Y?aGywW>MySo)RT4k0jrekl~Lll4*Z
3$@V6PO8VsKasHr;#uu#eo9b&MfzqeH(PT7CU2bUpZi)=Kr{P<l_tz098k*zhVg!7=xVb2L22f*=CNNENAbF36+l))jqzhxpb{C4=a<I@E{o;@
g44A4+C!4+>>Y;nbXk=bHkONe9!<lbGyM5L#P*K+t9=W)nWKcGup<cP`Ar_RWTb!Ph-xpKppHUGy9p{;<kYw-T~-sP9;FLV^B&!rXjh7ZQO8n@
g@uGPif;Ifrh5uW$2nk489#pVvP<W9_3Ta*v3U17)Pkb$MNM2WJj*tAUH$bxr`M{~>Z$2_*M5EQx@k+yF1@ug1?Wmg`gh$vNX<(<s@GDhXTZ4J
`Pu)yf51IUf;8m(AW3iv)G*B-ypP;}dQN;nvc3N~z^OuAAU)j;LG5)%C!8WdQo2kd5f@BgB*;j^NWLue1cga}1RO9GDBbQ@H!V$Q^?h9H^?Tb{
H&ADiYMoxTR+6PP2M&wX8>e3TqxN+d=e;fY-W6i^PrmBRlRD0M#fjs?()oG7BRDK-+e&eXto(xsjdqCzY;Aq*WbvKz+{GTmHeg`PPYU|g50uoK
Na3otp3W|8Rx^z|o9O3MeSNS`O`R0eAD4M`gStlH%n9u0r?+tiqj3u74$zq=fhbQx1jlzqnk%u7?n*^xalu2t?3QARYI_GT-^@Jpy6Be2bhtfp
UUPhUcKn=b@3l)`T=^=dUAgBIJ#ch+oc-lrUx<G6bo|C(_#{Who_usjUqNxQV`g|mR!jxDXsk>LoG4^9@pW~2l|jx3h*7;d2?I`EyvTvA#N($n
gpcL1@oouS)3%O@JKHwl!A{Sua35_l1d6w3as3;6OV?<9mFXASkGF!JOgc_9&y5FH_C5-bp8K1}*}1!yez}sW#NUWp@Ol2)N;q<W5`rXZHWygh
tCo>MHG&l|Ll=MQn=dHTo9<h$h2zD9y-;b1;ND^5<6VCDTIb`vD<ld|^_ja%QG&xaS$n+_t(}}H38Vn0#idG63HS2ZACaC=z4xg-7H<G1?GCPs
;r%o=Gu7VjG`$oSL4A~MdbF3u0<L8~$f%-ToJE~KMjty)h&%i>wEAtfYk-1wv*^c<JjH@r<T|x-+vT=~sPb5Z-{1*g2>N2J>8xs*990s|?tXO$
;hk+^sWEw~PME@bd02zgtb{2l638Ny@`;9UbS}vNMFnpDE)lT0&>(w2ccin^9sXbre{iJbN~H4Ve<J-xKjkPR{QRu^>!Z^RN$!>pw5GZdI*&JS
Mm#aY77S!dl~fY|P%1$5w<`BGmzNoGfoSAtEnUr+s6%~SDq(xfC;$hU9lVH3ZNdR{&$Mc0xYIjXEpZ+aJ6}VX^#qy=x1;d4#MD>XxNd?<n9o!B
VRJ_$Jjxo;llL5qX3kKcT^-KxURCtJSY(LTrQKCZ6Rif3KH-QcQ03L5Lr*gwe^JmNrP;K2lV5uLZ_dB)!syJrD$~LfF(NErU%9?+3IOEuk2UZ-
R`Y~RW*lKnT)dcU!q=UVc8lMCVUALv^-@_-IF>Hp$vjd?a4pOGYxUzK)r;1o@ZSS}6SL^<LW0k?$y~p+Z|<2gNs$Sm^*PByGw=V)_B>m}bnZYt
?0!fFBuD(EU2fEtb^b5u)+G~rCL|ti?);IS5J>@j$fFqK4NI}^J`&RPq>eF|X%t3p(p9#23y)aw`JQ>Yf>eR+=B43o-_U@#TPP20e9GOR{^wQ^
e_8o>my9pZ9^+ReEm%g4iO6<QbFrHp5NxpDSUv0a#dE|ban6e)Jv+mGuPj*HW3}(>?H;bAELQLiaqP0^Z^{hu-hn%Y#uO46Ytva-{B16o3a5eM
O?N8~w>*vxRAQskws^&IJ<$R<aMQvul1o5Q!0QnSCO)&7HeOQNMQE}pcdZH1X}{#0B;toEAu4?2QMUXWtf=GTn}NF~a;vekUrSVE_E0R;NIBb#
9Ht>3Tz>C^g^#b>J}YgmD2>gYnMo<xO)7TWIWuc32&bZjNVK8jIU-Qhzx)%qdj8cJ<jI#Ju;|cE-TUP7L%L0wcT3Vra5F~RjCa|>29|Q%u+e{_
k^G%?#AD&aOEe5Jf@C1(=FrGZ`Y=`1*Q=qCp&GY~9+c{xyGqARb2o#<o8l9DfQCW?;+3MaR_p8a`{dDs8_D$@`%NeO=?CSdcgb-2+z_jqpTfxd
CGQoI<C?sA-_YCiBOIh2<{C?4`(<Z745UjS6^1+YiZ@7=AbjDIdKa&(>$h~KvLxW0PsAJM<B?}yg6s*yqjUIAW{O!qtEZ*?(Q)vZI&G$sTu1)5
zQEss*Jg5ec|AX69{HyNlT`|A5#5XQyffX>n}>e*8h%V9?<b3nY}sI9bb&rBojCEm!^WJ=(&O~CIAQB#;v@cOy!O=DfVS_hO(tOiG-4SkdBaDl
^ov8#=($RB>JNvtn=7d)HAy-#F|8eI5!>CglD<zy9Ab~0__}W9+gvinpOXSpm@jaN61dkr{Iw3cSEKr>NN4kt+c;c9zwy}7xv#N~^|=eF9=t^J
c$Cb{6ij`J<(L$dLku*L!Ls&inkS9&Cubt2;>+Ak&Cc&b>+jkU$Xe%gn50=VLluIn_=swVB|XI^)5<sd3|ZEzfA`iZHBX4Wwd&DAWh<kw?%f@z
muntmvS@w*%1(}r5)t(sE0Mv_OiavHPYy`?#CBik-mOT+yR!1`I~V_n%|<d4!e~VVAra=iN+cI7h+Da*2)71jP2(r1shWt8EQsjxewxx33jihL
frVhb4ykx2xE)+UG{cPQq8Fh!AL0<v6{E$7mIIv6plGU#ZgHgO+N6Yyg?JGyE!HL~>1IW?`1%fT?M{>sNSE;aLn|2EPsC}$hg`UC>4q&4AjuU<
D^TUC*V@k};s6@jh@=Y;&_yjp%Nl`$GRV7emmz|rc@lhoFKFILlTtZV<KZOFJFc&PR~*HFTB8*XnWBxq-1e{T5Ik<O$zR@S`3~<fjF6siz#tw@
F@4{x+lLBQzg&rVHQI*qM7!8#<;yA&JK-cWla;ublQ$TW)q3sWR_+@RY8Y{1TK?EEri|K&N4_}<4oxkR61QBgKquMe@#9Z`Vw^>n(YT>PmzN~N
sJTl7`O~tB4*rlFde|&JONv<2$RI&Dgj?0jGztYX`LtV6(2#9L(;YNnZY{g1^+Vw!d<J+eVExz?$0Wq|Bwt{6Ld*Lm>zc)K;CH8yYAsf*(Tj(H
T?c00${rk2Ac8To3w7)@E?bo{n?s#ALX^N|B-zvmWa3~YC8@XDKp|4?0GzX2T-R#T^M`nKb+h-OVa1^bA8gkX&SoxnltsIH@8%!h|Md5l-ga&5
Ep1y4Z>==QP@_$!z$77Fr@$y&jS^6R4lyWAUYp!d3$$}e30y(j4H~h=Y}ZNxDuQDb_on;Wo)!F)S5!u+&VZy`F45(5p+-!sew>JZ=u2ESg<C+;
9ZodvAB>*VtH%_)F4b1p84Q&g<)Q&Bj%b8Ox_MrY2Z<Qa#c0zWipJxGm@V%vle|@CJ}Z+@=$W<vXYQ=6?(JBkU+q;6cH(QkmdA_MaC)ktgkY>(
D5ax#+D@i4o24q2EC~d0x&X^}nzIJZ!yPfLkfIDeN)qR)U@VF5B*?jDXK>_bvDR=`8(#+fdtbf7I$XC1GZ?9s7iN+y?%=4R?2kzG0NM*TVNo%R
#hHpW4+)Y0#*kvkTkyc#Tp8bMwY>($kylUDPRLLxTV)s~3)o;=qB?U5QPZIDbEX>cJ#)6CtiU}<aD)!lP=6ERgW}NM(qI4QhizB-&*rR8_AG}^
y7FZr7)mi1XdvWUTWNf8nA)Q<T%~5XPz@x&0FVEPz2T!r4;H@6?^|yk9N8;@g_Or7DED1pj?VTTy1e%H*N9{SLnnpkruvSFTSz6*XgP|;lDVqq
p)Vq2t6daa@2d|w??#-rBc7WfA_x{FAX_NQs^z`M4O4T1*Ugdb`<2rJNB_(^Uw`DqT%-;Zk9Xt91%}7Eh4Hi7kI~ZYk~vk075VL_W;c&jOdMPC
A(~|W>)}op<lCJ#>`*GXUi0miX+zd(;yi$}xC60x*McNp=0$J9*k_Lohg!9ATV{wx^8GtaU15!#UU|Unu!neiCo;l&v8k!m!)YSx=4MdA+D0Ne
xADhA--UnhthfHr=en(IXOD%3pw{wTmFaR%`zBH&zT=!|XlF6wXbVxdw)fAxbBp_CpVE)mu07cLz*nG*`4ws}PtFawGWk%gVyAI(kvPM?SOa67
p^k^UYzIBtA&)Q;?V?jV{!1Ub*S1;2b=O~4o1PAjJjEdKG+q3XoYeP=P=T~9Td`UlbQ4QR(<%IO=bGK8Pieh7{<dy^<$0lx3~Y-S={AQf5qJ37
!(uSu|I&Q>Uw@r>^BN*DTH=X}E9^N4_<niS`{|BM#wi^i_FDy+D*FmZjg)DfWw(&xW%d$>CS|=(_g_)Z1RQAaAj<Pr#ztXzMPA4nAp#%aQAr#n
n?)iS(?u=W$OK3AxI#*>2bysYv=WyOwGna1t8}fn=!z{7Yl+e&vV?dbMU1rB+dEQXn$JA7VmpZ0mg=i31f<%llfk_`9lT=6hU4xyUD_R9;@tZp
5xVE{{psHNl}i#ykKGzuzPneoHV@z0-MM@iTs3X}`_;(Di!?r_P;sDcLqCr;q3K8%P^Z;QUp9Ba4QN$;a?+J^floc&R{i&>FMqYm6?Vw-p4AWj
tSad%89rYoA|L*XhLs#s>9%dDSSXQYz^&v1oE<hA*iTNu^?_69;xeB~LrEzhNgX4r@hRD&4Vn$mpK-+@YK_FJU<Q1vQ>GO2wJ#4Y&U|~(5l7zG
?am2{sdIjZ`qaX^*FKRfFL$D?sLvk}rE9aL)VO|MdxoQ(nxa+8N@;02_PHp%r#IZ~9Ja(ckMx3=HJlW}Qc9!FspOx^gjFvnFI`>VKQ(c~>#O5i
p)cN%6aC%O2Hx%WnTZ4b%!DNTzVz_kX_Z2+oF^8^!_~Yq3Rk&(tf|4)>|-tpXLlPn2Eyte4c>8unA$EXU)li)8<(~hK1D&GKeCevgxW<Ei;_h-
3Y#V+i5@nUL~)t3M|iHG&Ru0`*B|Alvm7QM>BPcSv<YW`TvofWQnmWgSb^QnqMb-K7<U$V6i`IQ#&m(aEa*TfMNHj9v^0<-<BG-HIs~srZPgP(
+N>fWReFGdP=Sp>6h^mzM#D+%EYw9|Dp^ztLqw>{gz!U6#7Jzc!(t#XUqB{sidA`rttEmTw17wGc!@|1cwAn~GSX^dHN}yZULT;))RZOxEmw18
Bb-pw{T#ZDO6DWACX_;nq<TdH)Jb)Ec#B(E=D{%!Mk=(pC?L#$J;}T_V@>Ls#YV?yhXCfR`l+XsO2DY#%k#7fza+-BwQQ!|!5iOvMflt-OpRd#
8YKp^VmM4HB%%*ii=X`_(af3R1gM2ZQ?5I=@9da%0y}oE&$PO=Qi?h@W8TDWs&!g8WME0N+S=fm7Jn#H?joAwpIJCdZds%1lT*9|(e})%vy3TG
{emEucbCA3Ew+_$rpg3=jU4u@C*vFYwUARst0w_71e8VjO4H(LZ&ElMl$zbbGWLt-^%EmAaJL5SkW#H8EfTi)HwwE8_x|!;9_Du1xgyriis~Ic
GXvAR^xgQ8p^Q>3uI-LUgo??zjAbVcSvqhlv$~R6xxM?@=hGuBOaV5Ed7%NL(#zc%mo~N^yuPsg`o|Y4b%7TmB!yvXHJ&dMs&y($$&3T6jGfnP
ln5EL?w^~TiZd&$KH<uPFLxF;zPh|ifqCUDIop(vNyZ2GJkAJ#+A{-|$b6E{cDHr&(jQ_Uz4MHS^GH4g)_mNWClxAk!xgH(<{`+4G#1DZ1kF5W
I3nWo)-ys<i^3Z=3VQmn{yr?b1-thv^;I5csE#mY(rFE)B_X#&vP=-|G*hd?V6MO3pshPPj%dl0qBdc$UDyaaeQ|eiZDk|CU9=`W$*{d#4&^a2
L+E^WFYxK-+czHcDw`tIq)zWA=o})I#-|iGB#oZWp3<{&o<iQ6p+b3>H!S2H0VMNV{0ZBCi3p+CyRUN&{`D`u{YxbrY_K_XT8ky~Q;z2<<Nio0
Su{rr8E>+Q-Lwb&%i+r62IjVKbIoKGw9$GZ7?$>T;_<X|J4?jr`DTXPjsU6*??qV%=j?pEYJcNH-^M#Uev1bs>z0m|%T=kkS~07RbNP~ZnbkNZ
D9?|pwNpJpe~Uv%Hvyj{aR^!OCG(3FAl+7HX!!y}C#nf*v`SZV0*qm-)t7MGUvzx>{?5&tHOdjRt*g_y@hq0gL)J_PN(jp-GTT$(<{Rmd1NHdC
tzl+7g6)*->8k(3uTuZHT3+|&gFZI9+BeOA^x~N0_y9*GruCddsoa8bJOvAVJ1*WRd;UUI^C;vY#{_+TBcnjk3)|#}T1UIucmD7n*RD5h@n8K;
?b)9h>jPr+&O@*#kgJw$1n~EZnN8tfB$rp|*!eWjYN%QMl3YQdg6dqPU|B8vGv)NP4WN=+ivkv>(_g4}e!bziW|DFHG&(xGbbog%j=o!;I4~-v
zcxZ9=69EJwH3NEL=PWiyR>zUo{B*9PglW9akeX4P@dO=oNDNfRf*6&;<-webvLwbBW%P;eCnCU1zHjqwYCZEM%^VOcv>+ckPOm@ME$+%<-2<t
g|y<_EAA&H-0ZIPcN+_yawCQXTuP2|^6XjKP(LUVc#}-l1u~f201CkW3s6e~1T6pn00;m803iV5+7eO!|NsC0|Ns9602BaoGA?d#c>w?r06+l%
0000001W{E000000GsR=>KhQr$WX>mt)7xvoLr=CrJ!z;W}>d6pq`drR8o|f7oT60k_r-cOUx-w1&SAEBo?Fs`5Gn`I+{8PwF=||u7i`;S<UPc
wzj%D&uU@)D=U@V+}2T%;?|r~?pW#NU$x?m-fpG%TGu)wP1u@c@@Fg8;#pR{5BjX;p8RC_`$LD7sfMVvhUQPJAHt8UYCDcvt(eMb9Z~w<D#)4B
T4>Q`tDwug);I5qSr^wES+5SdZq>;qWbHGD$y#sQ2`k5)tE|@c{kCe16tKRSam>nO$z`iA_P?y!Y~NW0s4cKs%6{4^Kv2orZ{l1l3Acw<`)$ju
r@Jk%N<TWus>tD<)u(1*YXDG70|YGq000O8001EXqcQ->|NsC0|NsC01^^TQVlpmnaCrd$5CA{{00000000jG00000005ip7wQ`j$;eQ~P_3Sl
TAW;@Zl$1ZlV+l>qoAIaUsO_*m=~X4l#&V(cT3DEP6dh=XCxM+0{I#y7CM?b3bhL411{H17wpn_XV~vpowj$Cw4A+_+Xq`8jd1%0pZT_v-m2J|
cDL9|z7Dg`;<Mk+#rJ9N!If|Kb*SF36XEvX&-?1mexHIB_Aefq?F(4;c)!`h1N&wQKe9`?Gr?|C+ctZxmwx-xr%kdu7pP}n@hH;X=H7(8ElzLu
T>Ew3&h6gneO|`mb~FB7*}s*Q$DYfI-QIoM&i&0n9QJ~d_V(4$G4{XDirG(kZfb8LxyY_GWbxiNt1sC4xTM<N75!zmtSHDnoXgW508mQ<1T6pn
00;m803iUrO65}j|NsC0|Ns9602BasGcIm$c>w?r0Dx=&0000001spU000000F=6Cmm|lSpo`1|5()3UHw9Foe07&=Z`f>7bdpF)BqfbTGo#tj
+}WAEnw{Ny@9e!gJ-g#~Ww}F&q(pC;>?Yf>O|>cSPzF^6Tkzg{lSm+u!1n%x8z;U*e25b#-iY^oo^#?i&%gZKH(v!v|B3Xs=0ExIU;pt>&BwIn
|MHV@^N`m3r+@X+|M=4%{pAn;>ZgD5<NrPX<d6R1uYde_{;&V+NB`l+kH`H}M~AdWXNI&#9`}JE?f<L&|J~>SrM0s7^Q)V`^c-0C6MNC>CX*_V
DTGud2haTL1Am6ktf$%E9i4*2H7$c*t7aOvF6}h3`MqL!{m!~zuzyvSK4<kzFv(eJd*>F4N;AzTii?M($aX=dCV(vHbIpY!!NaOAPot4cVuY-2
9NgLe;_Bt)du1X3r>{6ae(UPzAAJ0qUw`uXZ(wgsY7oL^Ml70d7p#fOLJo}|e7RD{<XryW*XzE0TjVGe4)5A!)g7psU`<MbVxZ{WZ5HRgE@n5f
jr9zr74d1XDvcZo?_OUIV5^Mgwl(VORESibQI4lFjtWz%r_iPSEezx6<7`Zf#JCLx<cPwiByQc0r@Gdj3ls@yMB9^JEoA|sK}WekSc(Q0C(pkM
vqnfj7-pY0K6ygU8x3X%iA9s~nzaP?rkxXK)F>H8^5HJBw$)yK@3!?3<nwXR7`uiyqNJlhM|+%5Pw^(EW(8#`qHcrCj)|j?<=FPmt}ox5yR&uA
G+pZBumoITy&P-y=vcG9_E9i;^>RLThb<2D+$(cm`$;Q^CJ1x;`j`-hn`(5}T(-%rYo*M+u2y%%3MJoN8TE#fXhVzfGa95aV?scKBpkUZRmSdN
k?U7(e;W0s_b^RZVyf=3Ttr*?QiT2omE7~#2z@t5al~xPi}CHmF4lG%1{GTAp-`Xoe(|q2-+FI3a_fJ5cKOZE-@fzVn~LV<`K|a5hdX%OW~oq=
vdr=W+ixE&rmS;OW_g$XCGJ|_@DU^yPuILWXB1=FDaWwSmiVoNW#W?$w9rE=I=A_Nh<(0~{kQwr2X`p8mE)+DcHh<@<9*_zyE{L?u-0OTHaR`n
-CjH1{_xZd%A>c|9%d+Suhz(t=k~~xrI88Ly#vvn#`%+vR^IwzdGoFO{E<gh{Vuzdv5+BF2<{&6r{^+AVuQ~>C6^8i>s(>C*<ZHbS|~2lLnM&a
OIxZz9xEQ-t@4|%{qgbWy{2ImJ(XjOGrT8hhRMN}FC+d1cj(abZB_ULKY1M5qdEP*b>KVEQVG;_$+9|6;WF0Uvt`p?&^6{GV_-+klm6x0TH`k9
`TX}!QO<Fy&l(#)?gz?176PI<Kqjd3%m#pqmDf_&_XAddNB#y(P{A~Nko8)Z-d1`dl6aQYeYkPtm6>LLf4*NC;#7z6j-c$|ogJg4F-q4J-uET~
ITJ_{$i>zTt>&;8A#on9g?%nmCs6+Gy%o=5N;W>WmclZJyn&OaO*5K8@i2W*+a)R9TiT@2x!`7QRN9$+<tbkls-PlmpCP8=_QH~_3b&GuwxI|A
_WPThjyUkyGK2K*qKq*W*ij4%^!)0^n`QVL-%sesrM69Npq3ly=h{%k(o8{Um1&Fp&Rr3SuYPE4E6nxLp;9k5dS-x`*Lwp_AKkP&4WB)J-qT=I
P-F}4(RfNuT`yNb+)i1}=y36o26c>g;7Rfic>LDguNqM?`?s$<^TYD&)Jb+>|BE&3(L9VR2jRb=PyFn8&UE|bSzcmSxv%H*IFPuh+_hH<8xJlV
Y1Bq(z&`4!+BiHhl&5giMi$?gU*q6`W*)0SO1-WCYTNDO=i5Lao`Mt~?NEJ9JOjudo|+Dg%`QyJ7gOk*JKY=*w^u+mr+;GPnPq|V^UeJ<b?T!v
^;QbpDk#@`CXde_&LL~C&gRivx*`6p56!fqDP4d(Q~`Uo4FMR8b3E>_D<nLT;G?A|mP_B+3~t|E|KO`~ELJF$X#gAbujNbbwSH2T(y3r*nghG4
Q?m_)N%_MIColfFMRd|)P>|XTQ@Y3%yL4ii?Y1NEd4Sp*fG^8J*uY2+$IBhAjZuxR53(e&N5VTXV$H|paalBT4Cc5$s#1T=7NQz{?XUW-ti}o(
M*D6bw!2l_M>fCM-&GENr63+YFD^>ik|(J@<aZOk50iz0H``3(1fCh#t~?`bkjWVoG?BVB(c`DGWBT3)UwG!;MXp_II`=8}9J2Q|X%7#j_IpHV
(_YCX8aRpZQh6Z-*1MK?q7*2`v}2=&KN8;*^(#HY{%C)=Bc*nPeS+E0n{NiMF6>p&>9ZsK$O*`BrjjKBDbVWac%vLfOKmhk48=1&+OZ2tmHOC>
y2?yT^(PVDM5f%lw}3O5?Mh3=&*n1aQoY-YRD`5<9$<X*&b?Y4gv6?_n^EibbLstD{gQIpNMO7mxxpqgTPe=^rMo#?5wh;rT-L+l@T1L6G5~@E
DirX&4~k7rhTLkvjApynWrY1pJNYhR0L8ROID$|lcrCfQcw53_aM^9|yaN_-A*r<4?TKU}qt2inW)JE(y;=oNS_yJhMi+!*l{Sf<jYv`j4oYXq
`Lq(i0>FlMnN_Q__^fUbrd_$^!0B?7I!dOX0slV06sNLDE?ZJSx!FS^3pA7Y&Q`(3<#1%tcD$PE(KAm{1pIcVtP>ZEG;b;=V*0cB$fviL8qMS|
zf%bNay`MmH6Gq4zP{tB*dp&=eJfKfupmaEl1>9qvr7pQ(H`#0waRmcM6-P?UjPnnIC{sJ1+;oQ<JHnCW)577El@1Fa#@y-CD`5aa@_X%asn!l
_3}OwiLU~(3Qf|v_f<Y*3Cwk_-uz(rxJlS$5UHBnLPcgRyIVC)N+c|Rvs^<cQ4gdk5Ax%W(@w~HP+Z)g2T4SWd-2E<mll8j{<~L7>jk4OEHB`?
440DTAt|z$hgjg3H+<tEe>@W~R#0&dgq7#CY@5cLBQJlxMBV&q$QR-h9i)p)Ar_xMRl1E@J^rzwNu6SHa7@i7)ANaV5Pf_ir8veZ(R8VLHbnz#
Od)QrJNZ+5voRN{^$IM2ChbNP+XqCvQh!-Fh^IMNHk8cd?e|O@^ZpKX8+2|1sakV0e$&6{IS5L=mCDDiv=0x~iXvN!U(Z66yky-*iDh^pTLIX`
q=2f8)BHBheiOKs3$1h`STS8BY}85vE5kpZ6FIsCKCAk5dMTMc07IUs#>B@)C^DU(cAH2AZs+RjR|7Y0<jA@9=BMt#aG`RL*o>1%BT0cCKY8|v
7B<>yk@9GQ!74p-%FtPLF}BcRq1L`xtlc_L)PNh-?84`F*UQd!k(rgC6EbPMpo421-tbw_G$XB>HIn{HiB##xIf`+Rgz~qEniJ47{c1xk>##5O
2E7Q$)l799o3dV^8KDMNt|ub2Ta}3amnk{?YArU{xLj=}&yl%z!*4lvdK2U0Df3sXj|l1&ahI6bUX43bG%jNsu8Kz^BShe{j=w?!L{b84@|y1H
)6M+?*PAm{klx83PRdC!6U)h?!wPYakxZrHc)nCQbf9*@TFyYLx*V$=Fdhdh_pgYj2|;U42xV(N);_tGi9Q4mMEg7gz=|RrXnm8DET+?oHaeqj
c}BSrFQ%wO=<;^spE^+IB1pLN5l6wvE$<w%nz}b)GCE8&ndcH$J4BPZdvGuLsUq=UXIlQ&v52hmOBXwfsV?*vY9_Kox#mINkNqh5t1nh|5$nVJ
A&Td}HDTvgU~#M`Ls}%}R#ksZ!Y|<+8hzUTM#Jk&;m^eM?5x-&?z3nN6zgblBY#92r`r8yiEnl7)2Y|e_E=)0RaXyUIE|JBF1_2lJ);+-(a~AP
!3P!mR?>}zACaOkZ)X}_?lT9=&@K)&25q4`E5u!RvO54UaXQ|rQPbVu!Xv+;7(Zk+t934bN=LLhWOr`!i+YW%w=doY+hdYrf8(ptmU?_QXQ&6N
!<+#~ZK7-!LT#46Dvsw4a@)H#v`CJIWe5GrCgS_WC-YcaAwLCI8;h|FjDm+53QU&*vcdjwl}yA2A{7C5SXyeR!VgTaisq{1qUGISC|78jS(3v_
k190BIKwKk685fwo3>s{QlR&T;#8K4){{tyhOEWaG|9C1iD%}n{w^CrpK1)Jh!#&RPz-2+Q2a2}*VY@}{P<EMR?lm{lgq&e)y_ddhO&fJF+WAp
ib*!FpMIyIE^oYfs@<Y!o*yXG4On5KwmZZWHeqp1hTofiu!$itqk!F{E7h2Bglo;>)CvdIjx`wwfmjflC__=%@=U@w*loE0?-D&;96V;SkdvvE
M|)tW+uqtp?a0XNQhHEI*O1v1mg1Wx@p1ZtR2V2^$dYcsGtN>fdpgj;^v~shWQipOdCUYO?QS9Y5va!&vcBF*y%UNFr%$LQ)n=r@Ez8r1etHHg
=BoTjZ<<Bol3*4r?BvWOiuvVg%*X1tS4A3|=G#jh0}>E3<;UDA4S_N{9J%TedRCq3MwqfzC-;coU<g%f3woM{`(ayABsWLQ+kQ4_!F`-GdPP1K
E>ea7J{h58;w(}fsnx5s4PCFts~`byPDH78U+Q@(Qmu!+E1=dNwT>e@vP7;Yi<BWLwF}HfD`Z+;2#Ur%P_sWZU)0M#q>T9vhXuvl)S|u9=&%^U
Cbgc=BQ4dyyjxAWO7YM_{_;%oU{gwmw!j#*5-C8>+0|lSExn~Xu@D&SV^}4`!w3Cm^Y_L;8p;juGZGN5@3RKM4NFwoMP2<*xR^PucDqaKu{ynE
k_J@R+F9mM$tM!1ld{)78#-;pk5o~RE%Xqxytx0Uh(02kA5rY=cc~DC&+(=?<Fh+?3M<jgXeqT8U*CcaI|rdYSD4P1Pl3M@8+>=YoMtDIku>%Q
1G26hjN}bfk3Q<p3FIYIF9}tuU7lE@U4%#HMU))-e&OH|s$6J@#RNNzMLS$|cPdr1NLV!8(4}~Ko(oyo%cFr<@hDglqcfn{MWIz`C4B10178Sr
I9&IQ{YGGD3i!Lh)7^9u?H;8SESl!%RNa&#O>NeOl))<jy!%Eu?T=~^v6^fdpFKs&2P4jk6zq%cgbtQ#@hU@1MjLdAGkunOwy*L~zep#?z6gZU
8#T7>GLe4!tAqRo+B%VJIw;h9^}rIk5~2AT9ok#!=Na_x9&zAR;*PV$V(2Rxdifs^;Oe!+jdpkS6!LpP^E{;t>2(nHYiw=t%j$MGePgR=ziwJs
GQoH=hK_@R?>4uSRC_6~liJaU_UeUVcQgv8KFvVZhsGhUa1hoRIJD$^VAes5NT(9PYw^fo+@AQm%Xh<@fh+g#w|C3)AZa%Y1Bz38{lwYhEW2h+
`R|UBPoKg@36}&b6a-#9sfo+9a@K)thhMl%*OZ@VrhIyeht5X<C0vAC=-5<RdO;1&UKj)gXu71+iw0X}ozPSf!qe*%Y+J*5)c>tkNko<EX;}@J
2l$POsC6)0^2)IM2|+i6ujamPtj$Z@6Hd7yjmr0=F!8j=e!|#!$nJ)=8O-c|{_=Giw8syWw}17D;%h+_bIPUL?T$Yb`@C1`PIo&KW$Mdh!bnR>
6<xiL$u4FGo8(yxJhHrPEV8Ga^{MNwsUBsfRcxtfxFHeFdeCTXu~Asc#GiFLM<D(=EmhuMud;+k^myR{XoYA^dDYuj@QuLlwPvmQAx0UJOtmf)
Y{($9lztxEGKJ==j%8QeV=@3k{ZG*0^J^)Vx7=4E>r!a7SuTo6_fDx7_3EX=b_T6mrk$9(5#34F)7bPw8QL9q{(`YkN~l_fi(Q6pNsPPGBSgXF
=s6z|%Dh<P9*4IK@me1V1^E)*UF4;pt8}1a^DPG%Ny6*P?#BwebX(pMa}Keoc>QM}Z32$HnAsbuJQ5dg&E4tDxEMVj`_Aunyq9xjf0a7+mxcUm
p!Uh#Ry9^2WwXF!6Q05-)6@s@&D|GPmdXEkYtb)*P{rp3MsO(UW>@#+NX;dn^$I{=o>WX}_+CpN>0jSBpkI!<ZU%Nup-fAbjA&Uzm?J8Zp&<d8
$KEn@u9T&6=F};?HeIU1-<sHX;*6(Z^^~iQbpiBtP7ByqDU$H*$K^6pV5pi*fI}jvT5qHeCF1lnp91OO?7l3LL-=&XZMS5ULK|R<;Cy?4DHh84
M6c{*%&>*x0f`U5^F%46L~>*$G~eX+#c|`V;j}$zoRQsDJ^k>S&h0rM1>4cch8QYRxrsyJ*)}Mzs-w-*N9dUkSO>jAtva60_X-tyb+~jOAZc9N
&oH`RMgv8ql887r>7nPE&GC^>xO;y;d8CI2y$SdLGO~^$k#>ViTHzM*5ks=6sfaj~MxpRA7g=j4(~|6Rkldljm&9CZ_LwnYxaiA`e6&A4^)0Mt
-tYb_*1AGgn0N4CmciD9nNfK%7GYtH;s#*2Qut!ikld1T9Vkhat@S);E0Chm57h}09kDwK>J;3xFGV+rBU_Kbtduo_xVa;y{|qVoLH_VhbF?<t
0BUHjRU1v2Bn?%TOu~^`5uivKly8bO11WATB^_bajm-|+Ko=qN=NU~P!6$M0inOdFo6ZP&g=}>%k5(wnuY*0?V*nwDV4I!ka=L_Nm%-Rg5aE0@
R8Hpss9Z__#jF?56HP3MlRH&%9}S0<Trt0d0BsZx#@lE-mBwobgpC)8LM2B@*MPRDUheW?o(v-+%)B68q?^vj?7hUU6CqOw84rb-gv0=KNN}lw
ynN;YYJ|PA>=gYzt%YdlfY<xjm1u_qgT&`0MDQA%S6Ot5sTLdY5?H;c?U1SgRhlpGkOpB!A5JKvopgnSFqu6Js>>@as>mUtrJMOAmuR43prAe|
GK1K_ew&Px06K#!<Mfgw_oGUAFNpIJ0K1Bba!Q$4FVo3-5*ka^1louI8gjRQ-3HxCrMJ6vn7TvZuz4gifm1NDFb<NoTFHPbqLs2NLvjs+dR|6i
QAk9MM7NQkEkZ_?)Tu(RvsL2eNvd+HE-6#^9tPB+$l;jT2oGI%=%XFX*gxJ^tz%qyXu1qwsa^xS`2hfz$#nD2hE6@#F(K<IuPVkXwh#~ZTlyw;
SQD&uIb-!;l$G4AQK%krv)<&w3Z5fI+46I}K7NJhPn5ck3DutIt+=^diS+rg_6ANRXEMAzP__c3w)pUXTn)nMu752#BiCuEirr$J9G8Ofd{s=<
k1#7K>Hqhae~}EYUdc>sIovcgq7=(p43j>w&HLl;{p7i4IQh#KJo=?Aq&aWgjRp3$*pgWqHI1|~ECvQ}RQjTP9Jb!7Q;Y*G7Yo?b60OA=C61aX
#3YNxZf3HSA_(!wRh>YFG;+>80QZR)Q)r11PYe(}?U^R%Wh=e*IR6-Ry{4EfB+dv(^7I1}J=|w7^C5|(>_72e&SaNGWq~k3!+|zuML-V)OX?Fm
C-W33S`D<?v{)m`7xD$9R)ALzB*N`X&cu#ubF`AD&aF!NDAWo`Y@Ru1%pBJj&#C~mMaJnflc|IEmTk_(TQ?fnTn8c?i8e<1xPA%h{+oLH_fiF)
EYQ)Ia4zZZk>c4{@p!qI4mG-|)Hh8h6%d2d&i7YgA?k)J?!~Q@d)HS#UcMn$h>Oh%t?@XQ?UAtqJS>>*(=sVinTST#Di~Y=ja4t%sT+>k&Owk!
WvX@;OeQ~E+WPeR_I#|Oz%e2cY3w9QoKA3qXvG>mMx5Dh8mnpN&Zd9<z!SDJCue$KU8Jbd#4ftr%0Y`=4LRS)@(AqI;E-%5t}Za$?qtYE_c$M~
5sPGs9ajTs%;6=J(yhW%lU}bQ7Y_q1KhO(fpnw#Ll2;CE-o}20*xb1H#g&_b@*JC<<Cn5Hokmc+hEl|{ZN2?y<@Se8&6GqjB4CdR!!3Qprq8#K
KRti$g1K+7kH*j+Wz<eE^MgGA+>J+SzNo8EycfK`lk^=_^07HZX8Um!aHnE-50jr>99PIEm?Js{3o!E7dJ&10LRvUhcA(pj?3@*AV=qUW7O0-A
&ItD@+Q&q5wrM$;?eZc_au5&~TlM_B!;z0eC%JrS&B%>+sQCg`d_Yru1%P-jCZ(`M%nrpAVHKg4>8XM7Kh{VGP`v-q3xY`D1eL8QAyo2&2rN$>
?eM$h@{-=tCuM5|W0r;OTZx3%YTI6`;n`Np<#^;z3!prdbi3RSx3+Gr?T0t(OfjV6m!NK5b)qzNdOeSoL?*UEAm%A(WD{P;$HAJSORfim!z`sq
VX&y`gTXa=H<pdFxD!t?;X#aw)P!w?bMFNpH@zR?b7}z49^;mq%p$W^B}o}9-17|>=821^22F|K=ct3{@OW1#d8UvYfCXqg?WPWlrgTqsRnv4<
|Dd2Zu<cNET5Nu`Uu)JWPNT58t2oM1zJRydbgmJbeQxZ@bNwbL(m9M+ZTgA?^7~0rtXtYCr`BnSRNa-&CcJn5=^xjBd#Rbc$s4#>6C)iatmi0c
OaaC`eQNsj@Z>qe?9&TNJLyJj!+T@>*8Rn`gQ&;V;fhL;L@BbW<Yv{%D$jQ9l23bstomJ=M8a}lo5bK#R4b8yU*IecWC9?)Y&xL}W<GBey#t3`
qU;tU<UW>~-Yi>jpk+^+(B^iry%prdYVI^yAn6`aE?5gY<tOO6iA1T_C}1XGo#{(<pvM@1(kA;wYCzP+l`U8YU?v6xu`zl&$j`x1HPEesOc1bU
c?nbz&p<G<3WeR8WQLLA!=)w!brfM($1!10qiyAPa!69%pY-g~MTo>w>elFN4qFC6f(P4Bijv|3P4|veQDp?AsmSc3-UNvyIaUY6zIGYrBP7=(
L;z)EsOK|QXorFN5k-Ay#6{`uw(8V!EaMJ|uuwfSCr=Q4S)iMm#sLYrR|^gFcL0;POEzUvWcUb2lV+8Jm8@P<6{OE+6G(z39ps&mduhSt5C`+z
YdcbWu*7RIBr*li%Ud8&z%+@VozP~E-IPk$JSLCAuC-D$q9seT3n`4rN-Cw*R?RJ>K{5oQkz@zk9eegHG&)EnPsRc<%+@3@aS}Si28Dn)pUNO-
Wz*40H{O=06el#igKJkl5X^#<E}X^Xt%>LJs8LJiJ@wox9qXvyNBHT_DuEU=PGZA@uR4T#i%)^T6SHXU?MH9t;V5fVTddJmoDkrV7-cn*Zkoc>
x3g^bu3RM^!_u9^?d?&)Kx{6IEqd=AB!ai^&FD?`2cH^Bds9ay2Kg+)UFm#iBPe-5GF4}c1rw`1>33+_6XoRIG!`2E;Y_F%|Aiams#MJ~MQ2IN
Rh0r8{$!u6JOAC!uf3Q1)u*pa{&hOD*URqb0H`VvoIKGb*vjKYX>}*VG5mYS=U=gx{!Kpnj7~+zHaApXJpeuPBP3K>y0K()x3?Efa-+KLmVtLq
Sjy@8spwWwQkUb1ABFdkp}LVW%RS06o;?bY4Z@xl>(c7Segx`fZXa@c^zTg>l-=#OVLTCVt&cu=5-50?e6mh?($_3&n*O^F(~*@cg`G<iY8!&I
@@}N*ucm0zf%1#K>$F_JYXt5eH4q&={dV)d=-UWeS3n2qVVE0s68k%reUvyF*=rqXv??6t6oj)>zHCHhBls_t=Y#Q}p#`&khO!!tZv+1P(_yEV
;MZL)yX-G)>-91!Dvd&|VMu_;_ri#)m9hZjo!cO3{l1PnzjSXh)f;1ic7Q&TQOg*h0>R{D7RuEHIL8THv69_u)mn^tU&~eh###RA0aDzG^lO(H
f!>EXMd*&$05@3n$IQqQ53v50FZ>szamWRp*uu?%io)FcNHjdWb<eXXKWn@l(M`$e7E1NxdIJgBsiZJQ<(KXL_$wpHe^XO*jVMTmvt%Ck2xe|c
g`DQLfA~4{J^83|Yx}WHQ}`R7-U`XMl?)54Clo`7AD41zXv91v^M|>+80h5W`hrZ7@fN9&g9P_sNjr%u#5pWU?$?y?<fy3?DJjRwX1#(ro8K*I
ilR84<&haN)~nxiUydq_?OX(@CF`1-^vTlO{^z>7bba$Xjco0(z1Jw#ids)hlj_vj{;UjAn;Ks;Euv7GilfvKsm-%1fYE7)p)6LOVoA)!#<vo|
jUdhCj+f%j-o7ushDT*}Bui$5`UUsh%z|Cms-_#m$t8P>)5wuD@_R%j>;aRqzB<3Z<cHuiKmS6<LsJt5PsMkQeFpD8QGWLR=70ighl?Pi-0(!0
h?E?+02@bHWdbAd8m$3?AQ=jC9?pqN2kJN(b=^`U_28bfT=~Sg6T<uPh8NXV$h7!JtN0RRUtkrz-igd%v0d4vry6&VVn8w~w{43J>$Zgot3#$B
l?XZHxRc3~(e$4QjQr^SFp0?C4L5Sr9pamsHB}IfLkyaD@32h{^+FYa+A^~E&l9ZsBm?yr2WA^u%t8gcp`tZLYj>8`S8o&hVT0?KlxNP7nluj~
9g^v$C%<Tn6y_mG=|PbRpw4LF44+Q1!ev`c5`W?e&qXdulZlS-J4Q!hxT{nawc4HErNq`+6)dBh-Ao?Mz2QV(0vHBQU7XqO9Jzf-3a~qQ5RwY3
jO}u#n<ANZ!u3jTPtA+FL(WELns#2v7yE;yz4)%}%f9AqQ{%>&4xhS|ih_<BogsmI8LP7i<XMj3QD@}-D$^p%5lda#gNY*sj8|ztlfHKbTqb_m
nBKfgTni5?uzV^0EFSpoMp)^u0UQRG)x-zXnZ(T0b%f45DA8KcPXzrR;G|~Mnv^sNdazJl3k$o6c-Wr|Cp26uX1FdXjb}+VMl-S;s&&9J+-gAF
829lN4maxj>#;Jf{AM4~K5(k)fmS15bFq2Ws>azkMSAnm&$|st@Aj5XS&{KX0C{h_{-|TDBm9VJe8-{rF6_As8VT$}MhSBjGwtjd&xSH_Q*^z8
7?$m#PT~G|j5eGjIw9`?7d!}UbTo}Tv{w~ih;hBFv)H$Yq@|Rl^(*2SWpcGt^D+(Vt&A&piRYr^lRMi@@J_m^*$LWO3m`Aslq#r?1n%U;*`UG+
&<pg(K<vy>x)mWQ<(pEx@iiP0-h`VXx*>EU%@EF463L>8?NcIaMtnU>-`TBJOx!5=0ia-|9-D-~AP^{%V_N<3^%^%emS9eP9v6l&UO$TZK*vE(
Sas_ca^JP<RnQ;)-!;k}+xcN{p2^=)0zB0<H5e_xg^Hb@J#RHVz<$)*-26E9>WMVOJMqc$jMrYzIE6;VjAWLKYl~5T`b7APns627oEFF&opeYd
<ua-9QL4gN+!5TpRm*{eVt)CCi?eQ*qUGBXUGYw3y^ylLJ726kXubJXAQ9QFz&jD#fAvxh^I*@Oi2rxHzq0*zd2Q<O)ADZN>5bZpFWzoWeFp#N
Z^+yIWF~i-_e}Yt>O}H=@B6z(2XuVb`cE7!mZ{T}$d}Mrm3_T!%@Eggz%Jo^XLsk^(XZ~tdiKcwaaJm%`txtE(m7Rc;|F~s=4;_|AKj)qIyTa`
j&H;AW{%*uNyfoGiMh9EVSZY?TB7eH=l-B<3|22=rw{$E;)(d~<P-EUBaQtZzc&_Na(d0L+L>p9Ez?y4viXU;V4N=PrK2jBQ*8o{Gvm{eirn~f
cJS+_<JBXlRiISj<Bg^hI%Qs9y4cp@F1y-T7LZ_W;pEHQZf=DCrTU#sUl{(U1pn6|*$oDyl#iMWg>+Lm-)C_fk2lTF%Pum{a~|Y>`N>rqj{Bml
))bXJCFhDstvVZcEY&vh*!;rcZ)JPdT0AQDKF;}>nC~-^E^}d~JTP&GMG>4TZw|`RM6b))E%&JT8N(3AV?L?4(0;Joxn7V{rh%wu$CksYJe@&{
ScYS5W@qXpYohxvU#tsu<Ln%AT04PC412+3t64?H<i$gOshrG=jlJ%&UJiOKPR>u$2PW>Np+1Z#QjaNzMj11WYdH9ipSS1f?Kv7h(zYA>uQ9AL
D9{#?si8DbQkpSpXGxO1vN0u+U)iA@e%gLjxXZ|<>pRtT_0})AGTp1sClteTtm6T`z#wiQ<v^E&Ow>0<$B0uZm_0k5U_2zqbD3nieQ5J{$ur4(
G{M=a^pk-BV8e7&+qb&4@eeYcTYv6Q{|6nBzHz8kOuvd0O+sl8I<}!ag&iBL&dzG;_}*Jv^O{<*-U8W(S-auZHoPf0b6Pfv=_be&Lr^9kIdk-x
PHxgw8ep_@x8r_EulN!-YG4XY(^CG#7P$jYK4U<RYemnTWXDdN$4J%X37U!j%>x#7?r$mo;Y4$iaMh?xQNQukk3Qyhb}9w>%Wd}9>%4OZ&;8}v
6>D5h<;Z6$dd4nm#M(Fo?YEi+k28UO_KDZPoN19KynB52W2XI|Z>)ZG|9y&Xg(|se6@=10VL}i|4o}TI{oD_~ed*Yrr^4g6BEtJNDG}C4IL3ea
WbeqPZp5+!-`VEk(5X|#8#3DKyYFB;{rL5bf~aT0??{A=e?HV*c#XV{BG=#h^^@PysB(V_J8I<hkMh1tT2}c*X6Rmkn>Jv_Wc!z${ftk&uG-VT
6uvC1Xkc)B_nq|V^RC6g#FDqW9})c_Ltl%2x3Tr0e{MPSV4syS2t6%4(xx9D9%z|%sLEsHREi!s96!gcvJ8c8B&WkK9EtYN9<EVjZH^=&UMbB^
F4bglhpK!v6TYkSyie2~QK@E-U{>Gz!f2KZnokD4HBCBcAWsQcJu{(urX>8Mj+@nuMAbIVZS@EtQgNu&Tr4%@0mWSlH7#&bo)2UCgQ}q$Orw%?
s164j{H#fS*zx&ys)HCCtqKmJw#?3-bYt91JD+<}cScB4?n&z6fxNij?Hwkgi=ZaNe8cd3X^?5&sv_-_!svlyDNqDm7jsD>|9CMMe{7<aJ}xjy
>%$p3yp`vXy^w^*IoKC&*6BS)9={)ZHi|=$F4;$`!NzQ*6-^W#-V!3s61S2TW+Kddy$^-Yd?OMlr6+<FCZ#mPuR8SL?m%a}R*=Q=rv!Dcn032&
<lSlV?PN3j>FBO(G&8m=DSYvLI$Pa5yofL4a?MtST3<A6oSVJTVs~$f(r1X3Verr~6ABUGdBKxWh}le&Atg1eVny;0wV+=$|38E|0J+O9`8p<N
z}2xzisGzrn$|JdeJ>UQ=&W-3WGC^sOsh0wLYjn5CZXR~199uR5$shXAOEaWJTFHFSxXmXp&|-P(4_4uYs5znU<zYC->5x?5MKsM9x^1`lA}Eh
LaTsgZ~3X7u8JJ`6WNQ*+%U=2CH;3`d~fDE$pa{|OLy+{=q$dm;w2Nkws~JU``|<_J7IzAmqd?tPTB^-z0>QxAPng7L4GtH9V#55B830krx;@i
r8X3BA`(1*Zk)GDe~V!{e`CykQ#BVLV}jIOWwS0F<mRO%QoUh>G0AQNY|v%F98z4vO`z<+$~(-GyMV+1sf1E0DasVUdZ|5gYiq=|MmU`vEnCMj
q_CB(LK(}P>1!76Q}5$PvCIkogG4e=DjSWRkoo7^gYB06o)R#t`G2U>j{MGlrI#pZm(GGXsY;wl>RdoB04wP!5h)8H7Wa|ox?`2B7m<BN6d}RG
3-qI@GL<aOXy)Y)d=<Dgt^iUBfT?f~m4VaBZtsobQOF{rP=yGegC&&BkmzoU?PW_;pCJc$L~)E)!IOL`Fw}iWw=D30nw)~7?%Y^!@&rbRkQYQq
J=rl&6Y_%+DUS+{A6_Uf4{qSYxR-wg@imXtvZ^F5rk6N-?Q>Oy6xL1{8UU}!ESogaqmF6z$FkogNq$z28q6{IAIP6wlKyC}H>zmE19ZuGDG<vX
Hb-SG*#-N8J1L?-2bJIB<()In1~{_wKl#p|{Oo%tUOE-6D~Iff)_LUL{^82PU0Xfvv!-8rF(FbO?Nyex`RwE|Va%P9G&ZQ;<;r-x!IN=ut<X6(
p?qoNqzdT+;cjW~09ua;gD5Lm?bWG}ggY?%f_&;fPaU(oc;<U!7tfLkkn5|cqS`@@DtbvpEv>=XMzUm_Stw}L61J2xJ7xOl_0rLx?v-+Dct|>Y
L}|IG@$jS($z&E|Z`{nD?|(@;`JbfEPCBQ~X|+t@v4O&lKmwp0xt<;r?zc}Ky}U|fPqA1}DzgotCz*+W#1R5jmqB>gNbQZOnTjJ9hba^Z4+JFa
#XE{;!YQ&uE*s&rBbia!0iY0xtgV31LU=OyLiwvS^Qjm3|JM&iVnM`sl7^LHkDd_Fjt`vw=^qY%^QoE1f#KOd`y=%v>Y(VKj0;kY(+7?V0>_XR
j!-O#I8bN^vukw9ExZ%W|N9HG&;97-Z~vb^jbsI~(?&TPxXPtohS=MkPQHC42#L#NxF9ELOl6UwF<fx!cg-E^nN8A}-Hv7LnLc#%H)Xb<Cm{<1
+cbFEm7?1`o1}GG#rl1S#vL?J%ZNKkUtgo0eZbUL-h&SQ#hfo)EbjsLuXo%O6ZL=pbZ#@^loY8<g0|>vtA?KF>#YNDT3_&zYI_PP`s1l{azv+z
>dQV`uJ-uAB_#^ES@%&`t<&iKI2G13fr+w%L8jC__S5f*&J_(dw;ngH7Za!KdoS3mn#?Fe$*Qx)-)V(w&`-{ejL11BHoQ_;{ot9(*07V?J_h=p
RVj5%v0;K)c!G*Oc{JxLk4M*)lxr8qJAz4D=Nqn(TTDxRs#pBJs^>jc?J4sV-}WE7*grayrDLnMF-nWgB(D@-WLVEoRIl~rV&V!P%#MuranI|c
eLalzN{lx3`+&mxGz<P&{EM@gQ%dd#Qfg_i!yCy}8Y7=3wdZ&$_@2cza^~vNv)kzl%H61p${182Cxm5hzuzgJ@01TaTs1?Wh`Pgl_D=P>g^C@O
W;V&ad2H*(RyDUz$!(TmIbee=&jD(|(Vn#(dPI(dKngzb*nrqeEfuPy$2w@i*x1q0aRIkjiGRqJf5yh|#OZ4t0aT?r{MCCTWl*bJ>GV~5eE>wE
;Y?*0s*%fk*Q#F>TNyI<AW(2-JJlSTi*<5Taz>Pk#o%b88=z2@r<jLh^qd%~Ct2Q7!%YEec?#ifr%0@@XK*u?UT9I)2kJpY5g_$eUA^BWC3$LJ
qQP$}M5<?VE_$a*Vo4ifsGOsWA!)dA3n<(fHn$Mh9KuA!YO0Vyt!5u!-n^dPVz7P(2^^_Vh|%&xG$Jl)r+Mwr7ztwAP@y%H@^?nU``q9j>G7sr
NYz876evKiQ2LT7+HS|!?Xa&<3J~qs_0>y_aIuXPU2v_tN5<1TH?t2r?Q)v#L8*0u%B}h~jmsMoY%)jPQ_y_VIzl!riAEN>l%R@a?@Y!~Fw+(@
Mg?)MkPLaNgxwlQ?PR*CGtBjVsH8HpNkCIbcaP5khiuwieB4$z`Ao6%WZV3WJIK(1N*6-<hlK>q-oY9u*An<>m3Gs}i%LoI`;#w91cDz*H0hZc
?uD+FDunRgL@4jd_kR<eK0c$T*!;*bZm?^KH9E2tnI`~nQ;Qj3{~dGXqgtSo2_E3}G*x5(xB$CM@0N?@RJFlI>8mTYU2jT;#ZK)AEk?@3fSDrV
bfF%l!I{76yZ7c|=U|>I*~WJFHXw{Kh7HoEb3Qf;xl7LMs7^{R?MBW1bGl{UFgcK5LIY2Xfj?4EIAg`MEVX%K_8Wbgv7r}^k|&$&6NIwRS1CJi
alf7{rd3!qJ@3TmdLVbCh3NYH$TG=&;KYAE<0$Y+)xN6HP|Ap)?fyQ|IlR)}Q4d&vL|F!-nltjg&K^DdHa5)A-Kcy}wKg)wSD;FkI-<6571(LO
c#d7=qqCmS4+c9YM!Ss?ec&l`%c6R^C!q>u{i^;Wc>UR5HwC=Rz`~*Yeu~}(d~H&*A>c%SRnb!w*Xcx8^`yH%(wq>PMl{rhiA)@|Rx?Y#Vc2hz
7xyj+%O9KSzZi!rHIVJ9=^E4mon*=;?|jkux?Xi=+4I1$H+CCuN4gKN6Cnr<loWdG<n||rO9a!lv$1jg#^KhTrY^p4AjySJ{m}rFN+iqeV@Zyp
(*hff0)>@{62<uqr7$9+fl1|YY8oL!sI}C)^C-Mr*m*;WKG=>NFewosl~lE>SWE?rKETOyiQH{+<0E?SD_=QGRAuh^24%a0bWb%P=&{=GrCG_a
;gQW<tKxlwG847k)Ay}~NPE^;aDBEylg@v6CBAw{#451r_?F@|d(|kpAT6xv$v4D1iR*=f2JO&#q5l4`u2Cc|3J&mbqX_2d229hHG{v2idg2R*
H|V#Qgh%<01y=Yt9KXFc7j<+ZxgwKGTubx5mNJ<-w*7rX?h<8ewiEEz6aHE)4r6kIGg3t-F~-F<e6A)Srx;<K*H0bo9|^fFjXiEORh+AcH^Ctj
gF=QSKBI=HA7U-fO-~rAQRRk`aV+)n2{Mn=?#B8u{rZmR%)R>5Uywi=mDlYC2KmE6iKSc<JaCs5=N?|WH}B4q;)iFdHh`YA_t1Idv+G)cNQGtV
nMioI<Vx&0;tQk-yO>Jd#A`h_zj%+s%l7iyh57-$oX2~CRHht>yY^q5m6*;PJ1d)N*Sj5hktdK49#+y@_NSAnU_0f@wp}?kX6m10o5#oA{FjY`
_uk9={E;=aweH!nCTwcX@qVdA$~Y?O>S+oE)p!zaddiu@dcqm}{FALO|Lg55HxIGx)^hIKc-wtg+ADm#VEaUL5Ek7dvmzc>wJM7h&ZM-Xt5}+J
n6Y80$eJrhjwIqGFp5SB^%^g>)M5nEk6F;*lX4oZV+zBgfVAkUrL850mPO{z;HNAbp9HI+Pquy6fh@-eW=oAQO6oK;$|M6KqCFmQHwonI+>t`>
6hwoCXiB!el&o#lMuxiSC)<Q2yA|Eo`ER}l9~YOciyz)ye*b<NYu3}W#%?_u&h#SwRI>|H2NW}A#@I2TUZ*w=i)7S|x#;ThyC2<Kxb^Er`}KD&
{rx*8Yp$OfrKWn-N^>)YmjiZYqlF6^xvV(QE2rh@J-N7W$#JB(*AnNjYIDauD!iS*xiH?)4Q<xre5O6b(-S`zn@Y(73(rW4WeL63mm#jMt~C4U
zXeo<{3e5OHBWAN0wS;xm-g&&Q@^>@1WK7UO+@d2bOnxOa4=qIHv?%J5r)jQWYR+7!S{M&>sM>CHqy3luqB}^FS{1U!wFxHE7Q`<f_kf~aes;k
BhH3oo};8Xx~cn!8LJA>cCn>P7}(^~&9Cw-l&Htd**m=aD6f)^^NMR+ef1s_MqngW%k}c6%=PM7K|Q29y7%sAFNTj6V$DWEs-RI-3y4gR!x!6Q
Sx<@6U}w2-K1T+!be+th&<Aa1%vzWIDo9iIrorniPTHyFh;b@1u*W=0APUF@BH;#IUrj3lc~PaqCj81uG|!_mlaR4et6QQ}X%pH6k1URGmK9G1
AHu9=DCR2f*PI^Kp~%=QwBVSCvLAuF2^ZbkRsbD0&q7q(u2Onlz;2gDA)5wSAM9K6UR%BDU0$gAV~Iq33-@hZN^Sj*NB2HjUas}ROnKG`xvwV6
cNWuoYq5bw>5Xl*dtndfTWDQN8D&h%f|YRHL8SLLuC8BOxw09Cz^<7oLTnVd(HpK}JxDyRXZA~^=bo&_GZeXy$tTln>Akp(u^%_B<kDM#`PClw
$$LL{zq7sf)h)k()J5xPqUWdAoJ<l)P<Q~`cSwn?PHyG)=Z|iEu<-fH2tqT&{q3mZz~Lb!?bPK|QRM1Lmw4i>vEvh^%3#e~^d2I+3*GG$USA8O
(e-pKz^T-0zGTeRC7&`>G~Uf2PllQdrF9sq&oLXmQx9#fw+oEDa=?|VERb?L4{N2`Ts?P&-7XB8X#HRAY^>YvuB1XwYg<Zwn@KqAv0(jZjC)#r
wkto%keer210&3)QB5D#Mr-2ooGZ7o7TgTqzHf8x@2}S%`+sA0l>G~Q@9nL_YoyJov2Qat$`REBTH!WZRZXw75WD%wwafqd)%-dqbvL|YWmWWF
c3*R_px^4#G@}>Jg<|#K9$N@fiBNRY9$IHrtRm~z*LR-a`V}{0cMgfG7G8mRuwH5x2a9Lrd%$IOTl!k75yCR5$U=h3q;0<c!Z!E^hL&&NvsOOa
(9s^&+JQzF8leCij9g%*NhRm{DBuvGt9C402&8wg4v)bs_^>V9#g`xvM=en#B|;e~qdBc|MUv-hXnQpxYtyc?5!XxDVlvZlP?@hxw%D<(9xlDM
ksp7jnFDGYyzjGv*6!}$$>QE4+O;*){twQH+&;xzu72lCls}v80mZR`EMnW5ffgnbpK{X1&$nygS6l~FnIrrptjx|S;n?*P$@YFkGWF73&z@`T
2kzJJ2Den1<<adJ*Y!7&mhzso;C1jj@)UI-IqhW)zQ;{nia*PJ-L#YvkWNOH1wm$_U(p9W2c*V6zr{2%B45%T?L3!J)P1`qn*d8ydF+Nv(Zq5O
4gR<Lng;bs!fQP{l;UrrX?Nb0Ctt1Ph`a5<<th@%ma#20Tq_0}haK=iUr<UvK<<#A&b8KmU$oPBu^y=#K=B7KLJoDD1+v~zVy2gK@88+3Tx<Z$
#lvk$h5EDl80WIR5aa%#e-vAFi9JIFn6a{Wo{~`Qf);l5KI1vFwjI6luii>QSxqpTH=UFG{QmRf@jkmQlI;r#VskI@hvI2nIMZRFU0S1;Jq-Dl
wgMZFQ(Bn4U#4*tm1LKe;?nzNc(0=?3kr9W3W5_EX*N$g(>b@tC?);GkIp|Vinkd<5BchUj*Fii+5gE?Ys-d;gFHl;izPo8)`5Rw<OM_EMlsF@
9Zj^%CuNV_zxee*@wv#ZdWALO=Y*_ub>qtN2T$w~65fyZ4O{|kJb@u=#dl@nI~C8|O>NX3y;qjh*3N|`_QLnb?X6#-?O0p{@;jY_7M)@8emU7&
*qx2M%Xx#YPYT&rb+y0;lN!d1IT$Y3clW>Zd@J+F8ha`dyOjgKFR(Z-cl+cmbsnom>f|lfEuYxG%-CPC08OlbU~~;%q4+wumG$rqa}wIpzC63b
!#lyaKFX;T)fH9q?+L%9Obpn2L&a9NTqBGmDtc5}#5CPjr^2f@g}F3E$OqpOavS^ez5D!`1zS#-13*rH+)Wn5YxzMPYt@~v?mt2i8gi_Q6E|l6
Tz*qV@}`)*|H?+cq7kv&!%TK3sHzJ>L_cFG0%K(c<48O_NKKpAbpogX)5-}j=dWdfavU;Q^0~h0T#!s1m46tXNi2h$`H~<L<%#HF2KDAnoIrBi
(UWo8ZGw}k%m}~C$$~|{oe|}EJt_YU9Y}<_ZgIZT{prhryBzM%z0jm|E2r>XE15M|)E!f|>@jvYU+04clreiW?-1sHg^Lv3tF?2^2dNibaULr@
zZr?ElK9w7u1+!|iFsHOPJpfFqQP{BAeTr?kfRNRq7gIqQbyX$<k#M$aH2I<!(PZTMJ1)h6O$)MPZb=`0<A$9xE7QaYeQ|Ok;X8Aj!XeMQjI_Y
H3+wO=xG1t62mdTc`vUVUkc%YRDsef`eVI&d2P$X>!ruU-K00oB$Ggc)XNpvshzL|OV{qj${DjSqrYDQ_a958On%V7oUK|*%dceUJ_J5?^aqt>
Jbe99uOPr|Ha;KCa#-C$Jq@P9tv(Vh0gai#*k(`9Y=k2{{A_XZ6JNHdHp~cENTnIz_}5N$ugKs;i=rcwgQRAavDx5OE2rg0nj1mX<5BYsKvuTb
XbMm^m&~$v$+3DpU&dGd=QV;9<#?PNI#i<=GA(4+>uZxiRzKHs_p4<fbEC%h@9f7OdQW$W7ui00>qFp)3*mw!fi~n56S0K@N6$@9tLxSZT;JMa
@fl!)QZL$CigvGO4?-YoFyi%kRt|Bw#r1kGTTP4}7m(7B;AS#_^xHT`YLKdIJ{5@2A4OBLvlH7jY}dI4$~ib+m`8wazl@T?wjYNvN-IEdct1BB
O+^!y8i|5fA27m+Q9*q><0s_D+ARPDjxEp-B+KY()VV~=E{k~znkLg+>`)CH@}nSYH|8*okNmF+&BV!#!@ASx1C0jIXx#TXz|3IogTwn2sauq6
N4677IqY3;CEjfINNQ85+D(;<o7(K!vEyjtjqS*?Ziy5riWEtaLk>A7=RSeKecw0G0J_mQyH{K9Pk8ly-}kF}Ekac%MM~EfQd1K#_i+_$B!THr
A;xQoRVq{11+=oH_a9APW4j!^!rM$pdjN*;m01Yd6A?8KQ+EpYNj!?-nMN-d!hw33ACqK2y{=c4h1)I`7nK~zPY-_XILt>=$uJRs^u<^W-WXQ!
a5)BOmNJ=IxUjfOI&(_0+OFfo)A}8lpKPQfd*%AeFZ9{S!>6A0W<8rG*AHBCQbZ~{iP!Kf%`~_TNFc6qGZktlT-;lvY5}4R@Ap0+ao<2DVbUsu
R)gr<7-n8dv}#2U^XuqKHl^G)nyzMc^`cCrqe3Oh{V(rBL4=Gf5S?_DwnY?mqQaWbn>^}=HUv<(99-sqt`!k%YDe8(t?2wwI=|p`po1Ob*#6`6
?Bi5~$BTJ<Z#U8fPHkH*_U=a6cwo`L{k~YqXq5Eh&{`0fR`*?sHb2OOR!N*>H7)~ZJMQ;fT?ypEwdPEBfezAS$;4DLJ|}mSYwbtOU5T-o6D!rJ
gL|zWcY3-9kF8%4=?57qyyjpsE_Z0%lXhyx<VG7uP?^*8;H*~RZV<Mf!X(gV7jOR@9{I3^|1(t9Qxy#trdrkQM8V%tJq>h(6nyN`i*?ub4VgA$
usjszn+m((=wt~^GST2}G34Uz6$<adwTJuZE%5<p7QiX{!dlR)mh|DOvL}{rW+?>{5Kl@a*#^|E=^&KXt^-*Pzf3A?P7Ec5d&OLv7i$)j;)G<#
{B^kua>ZL1z7u>XOYXNfm-Gs88sWLcl#2|D`(NxJOf~;lB$qF%kgZ-e8z_8FMakH&?5D*TS3+U@O2srJWul8~WPvE+RyL5uj3@7@MJ*lGLRyJR
r7cC;ZMa_Od7pTGJlJU9Gn=0ud{ftbak!SM6YLrD2Mx9?<~MLA+u!FdSBA&+LOte<F;FIE#Je4dgeQZ0T7i#sbS;3i<nog`0p>BGsnxJ>Mx+=L
#-Y$gZmi-gg0tgFoor})>{7DO(~l478%G*oyw}K3Jc!{-WVTLQty|v9YjF8#Ddpqfy>QGJ@;TjGC#G>BJRr^Ek0W4|H&*F#zW3M5f~j?<E*_fN
P93j5wzPXY|0jL(CLKJmYUY;Z{<S~4e2Vkd4DkLZ=s&#@<xL0^k2x(Xwlje6RcGW)eLNe!Sv<HIj1@Koc%i0-Mk_>Ytg*f*Cta`_Ns9+$@^EvS
|85d3I#&aNjqKv`J_+~Y%}eq~DOUr$MQMt8J3h7fE}+XKA=D3l-6P6794e1Fe+t!7j8F~)#_cP5^hS1T@i*~OeiG!Tq^?_)mDXI!M*QkQ^xfu}
a(4RSgB#5D`%Cg){;J`a7ltK%YW<UJ#FMGone0&`!ZQyUbOFs96QDDi&m`}DG`k3YxT{^ezO&m?@;T`BM!7h=rhXoT{y4=XQh9k`>nI84uFOa8
CA^1UPzQ|SQ^5uCeNpE3O-%DY94p;<lKcC&o@C>HA5Gu$i*|nX(QSVUDMg-*&bp4eVzN84eQo#qcjR}Ff9F^<3=!qd#!ML&4P5_HmPxb)=7+yD
rXPgyiFoCOb91{T#aCBP;F=d@$l24XVKh&vYO4p8F5ZC;8&e!ws2L!AV(J`wT13k$9g7?-m!`tlbOM4TRU*pl;ipHevM}%<|AEQa+5on%=f^Mn
m_S%KYo_`yO1kU~x5OkmH|+M2vqKw}(N@O~DdTn?^k=pfxm%(Vll`dk`mMvPTy)mP?L;?Ao&X!%$Q4f5PCP^Kk7K<iwUgzFWU>MxKAauuJKA$B
!1JpfUp^diR-|ZbG52Ac@YzMj1{8)uqi^+kCkq8s?I1I#=+t<Wz8@dB>uN+aOmgxY&59*EcW;Bw_c<$$Y0Q4E^Qv$#{w~lQ{DalnQ^n?;k-!<f
csLOcWf1$pduHkgyWEvFRZR1PjqTPm+fU!UDBrm#A3Dd>q`UNB(+#ESCbhjo0Myn&DE#E6VF2J2@0l~YQBBJg3q+NM7`mRGVup%!tEzoi^K>Vn
<L6*rX-rP&dJt;wKWFNvce51*Ww<CwCH6wvQngZUXth)e>ah*a@SEHmr~txyZDaT#>lDXFC)65emR?-MpKLOSi7qjXSTSE=3%IK(r22T7Cr?TL
(NPPJx@eRQD7ca%3B^P~axB8fX`)f>Qi#$BB46K!7&r3yJyzWz8*;+IE?mQj&uO;XD`Fa6TaLp`hL<SyF1@DxgTK-Ak3v9qu}U`cnBvm&BO0w`
;)N46*?~~f^~E3bYlc&bae_=QEzCAL4kw46-?-}BUt0ajYZ(>~nZA~j4jkP{tl#o_HlICn>7`No^RH?a%Wz_F^j6XVb?DI+ZC8PG?y)I1FEhGj
QiVvs9q7M!e8|);@wVRnL>k?oqLFFkS#A2EFzIBg<N%XC)2#Dc;ku?;?c_;L0*VJY?TC?JdC_HA)!Fceto<tFlumqkJR)C#c?y3|+?7e%ct@lx
ed8~F{L01irzei+j6`{d=#&FfM?>;<{e+3b;hgSZ-`8IFA-WcC3ew$H_S_$gUzkZksjEYieJ3uyE}MMz<XBeG-7Cg#Wux2irN_YR>f*iIE5H56
>g;aWo(eY-^>#{UJO%L1HI?6#iG+OwDdqE<aFTmW8UvgaB9Lo_xb=$Vh%BGW)$0LRkW97Q`NER1yD#BDr`rgMsW}#ce=Po{F9v>zJO|6RldeW~
^Cf(jA7B2_Zv%aWk4SYyk5UqBhj)!Lv2*uRCh2eJ&iWjX@v3CSd_Mg&J@`ABr~b9Pk0Yxe)R|vwb85;tQIIwr-9JWr97y>*Mdxh9Nf+qDIuiFv
9)V=oGxyf!!DTK24hbb=kQbD(4r*=Sz0V>$pQRkX`zqN@arK$9@H+*cDsSU)WZ&Kn5WKNn7x(#pga|0^V8NZc`x1ZL1nOkrmRoevQx=Wz1`V8-
dEH6yVX63OcS@oSeV(^yUK9F`o!LV9p+A~mIfWJ~efUEMV7Gj6=VT??Jxn;>i+5K?_-W%-f-K)vg+!Odt_as%;bPYO<F@jaOc4`3x}F<{q?O{i
@h5{z{FjbLUw`>s3M{DsIuH7eH9xX2|MbP}Pwlm!$WPu)MLB|l_b{)1g5?j2&zD3${@Z;~ZLN?^1~{I>Qo>QK4vL6MZY6%`>-s9Z+B#-~ZZZjn
89As>-QK)@3;IG9I*j>RH4Mm?u?ka5YC7>!Jug}i)#iwNsFqE+C;3_Zv7X@?^~Du8apeP8F2`F8Y!!86Q!-hHF^0<y_3$0(^SianblHS<AdIQB
M3tN+Rs<Atj^bA?@zxVSt!DT;b>)7e#c=Wn>#gEv0qzL{X6|Q{RtpZ7%nF7IlBLaHCmN4bD>eaTmNf0+D$y>1m{%ul37TtskW|`6Bc(76<SAxI
6;z&XwQ_j9O!SJ6Q>;X&(Ufi4pjc83v~z3uJT*Lup-tLy*tInq6x>Rv(KypsvbNXjk*YPFZWTJnlWr%HP7rORCm3qis@uF(eeEu!cHss94#F-7
*gLST#dkdU{h05`#3&&)iwjLz$hp$(<%E3Id?fbS)7=j}1sI*`>FeS>XC+xx7OKiVW=579)<fEHCF&vvx_L2@kpZPH2?>Jx-JH0dDr@V}!}n(I
<;jgU+=H2APh$aVO->pp9IHl+@d%~^_!p1jJ!u2tXQ6sT2i5cgd=;iH5PcMEcW>FK4&KIbw#_NP!i-MVDpmNI*0V}5C88_Kp<_&<<ZS7Yr;hKG
stRhD;2jxj9aE;GCBU4rjXA7KciELKkCaO94N%?OcmMoKgvc%;$Em11SZsTol_TywP1BZhlp8jpENg&MlSkXCQ%chXwkiOHqE5I}epFQyW#E3@
GFbxk7B%K$Z9{RUDXyv)Zl+O?0fqwo19*s~Aq<=Nra1U?jbpltOv}dk_phdwH^aiQ71WxS=qF<pAsNes(V^*HyuGpf6Cp+(<=NzMTz!P)7Skg~
)<VY{rGm$(`{cY~@XVoU=ku$mGFhKq2r#SC)V$2~m1&gdJ-A+1l=+@r#R+&<TesbCUbeT#)4jyQJi3fcn)?O_qKhQSnyWMu{yG0ZBm$vzLDrLP
L!jW20l0AFKz#Nn0yc}A7ux%htmVk5tQb#@nkvd4XjU5K0Zzg+&sfGQ`@cHi34)E@R)u~U<)|WE!DFvF6jKypJzXItJ4Uv}2Fiku>&X1Xrb1s5
UD)W?<lQxX5*B(X<x;8@2BIq+zds3e^cEQk&eLBk(Er?}G7S#Yf^k6}hpbaZx!O22y0Nwws&<k!hEpaR?qc~+&?*NGi}@H2KV*fgG59M=BTR<F
Ko_)|*Ou=ru5P~nC?Sy`96;FDA~fX+nDw<28G2*e9Sw2`qM1~PL939YZifw<8hc~x>rijDVkIjm)U--)H4hUtRsWs<u0fQ%46C~7a;MEQ?QTyl
=g<6Dp9*049@$Gh-23f=rL8Y^9a%V+AT#+wHbb4owg(R*XYE4!5uVC`FpGuoTZR3Px8~xOI!FD;`sD6$Yy5;Vc5xh{0luk$*B2mfA`$#@cJ=*h
GQt1<B<1M=IvL8vo5`=mH6_k0WE>CC!O_X8%#?1b)kX;A=EusUph-(Xo&}HSTf)AQen>yjqFGy8l-NgAn(i19VWO%EK|)`qlAk%L;bT38(#9*J
RY1~ejY4`{J)k@_FfchPJog`GP8-e-8=FO`SUZBDW2P#gt+F;=Tl;{;wnW9b!G-N$_Eva5urL~KNPD*DkANQ>+&p|Q6M6gbB~Ubujh>`9BRlDV
Fa>Vr(9YR%L>1-oO??;HH5O}#0Y|nIHRrsd=+k$r`J1!X9*kydW)aM%>UD08k8(47{<OtpQ8xw#iX>OY<zc#>*v%1FU5!GX*N(s(XOwpc{QaG!
gB#Za(M?JstS7v(GMQzRRL97%anBIsR8LS$H9S9g?0qMG|2Oy5LLnV?oij-SuAK)PcRK#BNFG^gaTo}Yz$2w%CgE1p=b8$qgzF-97Q>v~LZIEE
OGqV*tVC!(D7ydCrR0~Pj=IL}wL5BE{7a0(!PD1szt~z>_I&cewVM!V0;a0Ln20Yi@;KmegXGGC%4bibPgl2PBsN0%igTWV#i~<~9opWnA2hd%
Mk&nE_vxw>#2!_3rO9ZK7l{;{L~(vDxUn7It@z|Tow__9=kDKoTG$VZF`W$6Pjb!ulIecq^SVL)VJuP$+-Z6Chw9tF_HHp(Z-vvl;b@@e{zbET
rP}|1pie2Y7~Cx*ta4(26_`65^$2z()H;=`*aC_{zhrE_hrE9F_g<U0Ff)A~AeZY;J_Zem?Q8R-k`ZNdJw>Gn3js=}>n~$M`M8xiQPDlG?LT|&
xIvh+^Y}x!g3ivl3p-p-u2|UZmC|fOT5=S3_jpYhGtayruT7&edlpv6D4ZjuM>@?hgZ1>OZ;AZAdaNo-!@S!zrHRumQoUxh-q=gjqS(0T+4JV-
E`R&{>#sdKJpO0@<zzuf<(kgAFt}GN^5s^%6R+#u81H+w|KFUdu2ZMA4ZVbvs5-e74}exV22+{ki<Dw90&rU9PEqaX<{QKe+McW^hxm<Y9M|&B
pR58GH76%p={1aL!V=0TZ{qR;qiwv8zKQGuW|W2sT?82qRl%>;{>KLof8$;HT{xbBP%J7w`fq=5_S~_TPAMk)2VNOf+D~dOM4F0eBOR`ZdAOa(
l>;eqTq!>(?f>>`XAP|?(4?vs?63a(zyJ8VfBB<7`S<wQA7K4&oYagBJ**e&d^c*&HrksJ$>XG{l@qX{2%YJ4`u3FiXv@Nw9*JN1SNs02ySeF|
jx8jvW|*T5iD{F&s0EDj@%ya{H%9Q4ri$p~5^H<f%f~~$+Le-`JbSYIcjeMznvo7&9RV1KwZ^gSl&N7lbwb~yHC*cyMfKP&qH78odu*U30t-D`
gkjH%eJdHv$n0V4?0UZFkvAf+Wk^cfs7NSMGcoE{BnOc>-kR~a{QvTc_acR-iu`{&QY@_e-DaPqz8RJC^<w6-u~v3Ce?ltcayNzrH>2dKR%>Nv
x&n1Ik2Aa`4Ms{<1~5vOt_aR;A@8a+k?P(BhAVH$3!H<xcf-~4joJo6Vs~yl(88%_`jF654Zk<WBOzH6?~8E^aZmr=QrwwoPJDDgM7M=NvE2zN
2Qo}1I4#)_wrUb%rRfhm*Hm@q1C-*GbH)AJxfz>?YVRZ1*UK%A?ms-Ab4)M$WILUO-Cn(bWH?DIXv-(<aIA%l!iHF)D6n+fijFcqV_D=cKYB&O
Z%wl-;kW|He#t6-9kON<{xGNRYL!-ReB$%^eV|GOj^q*9)GMkDS-__dF5;J3yO~lh3d?N1VA;W+FGbAvr62877jN@8J*d`hr&;|7@r!lY=TyH;
JH=~_B{ur&^6lb+S=2jjv^J26py#0XT?5MKg{=3o=Tn2EU;wwwjZc^TPiLu`&sfh=)lMkr*vg-i21mFLhW!81Z&;roZXWBlWSFy{?->NTl3=)e
n998H>I2|V8WY{<P3Ob8wqBzCLsi)l(L%(&U6(ATd3<}8udJ;#H(8-vBQ(IQ-FLrhdsS*OZqc33I>?>Bupw{c){M>>F!oKD|5Em$&z1G1cJ<kI
RJaQ1IC(7xU*UeKkmA^o|L|c_!_jq=VpuUy6t_)%DZ*nNO6lKtw%o1)g))W@@YrTAe}Ek9c$T*-KdTpVTF}3@%R5PMdM+yEZ#Oc6bJoBn2h98s
Ey&@Mpm=f<f==U6dA<4a5oE3v-mDxRmNKENAqxP}sa$(;SD3&pc(<!;r#SLNhl=FEO6N>4)Fb!^rB(QYJ#kAr7#kHnU~1e(i;dsXC#Jpa9~G3I
g*gtYHiF>I)tazcMGO;H7U4&f_FiNQ-rp4tqN5t!gDq{)jrAzZ>GGD-oidkq`w#?U{w4w~#?nJwQY(NvOgFmSIasTeBFI&r&;?im>9S&SaO@ZW
Fl`wJ){nFa$n~)8+ulmi?%sfd9By-VKCh~jLwXcCbV2$OWf2O)n{?U}4)Ib~18A=!2ld_iiSqHfY)Ut_zuE(0Z6jZdcAK~X0jkEGcvref!d{8f
kySedr`Z0@PT+kPjtmz82-w+P3><DPT>rF7HV*<-%3V-}$fIT0va%C`55#PFfmvJ*^8Agcue9E*x>zRW_U5hC-E`O-t@Uk`B?UrnLeo>i5=^7n
a%3T5Ml*U-G0++YPwUm<Dx;O+Lt{*m7AKwt-EJav5X^&BsXXE+?vr#x$<sac<WeeYs%}UulqtmoWDr+*APO5yEr{v@$5j&&tw^3%=6mvLz0VPa
cUZBYf-%v)@&*KmRCaB{9dvvd^>+YDT_St0J;_SBnsVpDfOpued&FuB))AoaLzr`BWl!7;Lf34#TWr$4KfJVAdT=)?yq6x*w$_yzD#A+<{FodO
)W*I!Ejni6nzSbk1YnL<0UrrAj?5o+;SlHW9%^6rLTp%-jVVN#TtmmLw0(h2Yp+q}w-`*Q_8HNvP4*%x!-i$iZ4t7rqcw4~9Ami`@*{^)jxbbp
7vL2Ro3z%Qndi10*;=~_o$Ql%^lE*#-q!Q`kpxiccrA<9BN4b1tFd>kB*A_EGA!xhS$91rp_gJ`1evFm5hb#`Rm$!jGU0AV$-m6U$ES?B4H3MS
6^JxVwi7w9aRMDg!P_g<g}Yp^ezp@q7}>^ie{3E<X)RZkXOyRpW{@Gaba;qNFVi-as@W*@3o~d_0J>9$e7EHWvXP^d*OOU>AC3)1-8`DFB2It1
JpL+4TZ#SFXwFd*7Vu1skp$(5xS>MP-EPZR$0a=VnLZLl;ku#_p)KQbA*y3|z2{(=kt=+%UF|0aT)v!S*$sV{^kzD1Yfa^aPS)u^$i8(;CCI^5
&^psRrkP9+2b8Ilc_M)u=kKnFsXM;ib~}btN+grc$?JX<!bz+^spTihS`rlwMm?1;S9|DbxtmgdcCQgp2_MjKe<4={Oo`oU^&(KF3t@-jAC@>3
h=%iPI=l9o1m{7f=l|2ilzIkO-5)zc@6Tr_CcTXus3!4Nq<cQuB?@-RwM%?MkaO03`5ZQyM>PE_PqWfa1mw0Ym8!@l+dPDb*d6xLU;)MBzZvC9
x!V<6$SKTjlC&jRP?_lUO14LkhxBuz$_WcM)J0EgxxaM~;rVK!*y#2)JCD1vvH;6&P1*|}p7+(Xr0Q9YOPEd-RfBk_9HfWG?I+G;JJ8|W!RHwF
99!z*qTbWepIid}S5ebW=gZ0VGlsK2|5R?QM+<1Ayms(-pI#`o+p5tm(ZoK9u3lLkNG!m|UR(rG5$o`_|Eh7u1{%?nI$f8Vc^Z1R+?@-v_lnIf
4?I07I~Hf>J7+e2Pq56LsEC!@!)NzG7^fr_8pL%8x3^d;Y*$Lr#rtKyt5@Dgu^PC8j~VEls*(@)I-DJ!U<O>z%<kp7@V&qL*th!O?WakyqSV<3
rbb|D!wsiP{qj<5aTzSvCP$E-T&q$ID3qgdx|X8`MSO)Yw1YVJj=^Lon@${rumZFXM3&gCdYZfGjP;sXeO}^b9zP?xL~?$gj?x@ydCV~LD*^j?
Rr6b4{b~!lG<0-E3T_2E%0WS0{>-hPeKMbJdBn&^@zP#_V)j!15Re89M&qmJf`Dryl}Ov1zY^Py5B3!6`L_-?YFw9l&#~icH-K=|JCS!R)t#6s
#QWXu6>seAh$H;rFE`0S(Ic+%K+Ne_qU{ty5k1m21Q{JA<IadEckwx+VxD^brPISIrCq``pB`5mmG5O^BeH8exb}8L?(g*Vcq8|PN^T#+VVlAA
bZ}kBq@5sk1T#(BM@C;WN?#RYMVn>YmWtaid?Y^MZ~Ms#RgWRQq8erMWIQOO{EYgcGS}GPm~C_Pt)GgyK&JkxJGx&J5QN<9426;E5uHG+;=Plw
c+Fe`pWEurz3{w%D)RnmzXwWX^^|1SBOB0hc0@xCt7RY~jpkAbzimtrtE*Vfbd{sq^0iN6eT_}Fn2>f*Uj7D#jcJM=0v$G$mF!1%ySc;R#FF4r
zkSq%0JUU$za<<RP2x$*s`28{*qM^A6!<C$DY}&^{{wa)CG9=#%z+`vix;O}sur*8@d$x?#_%zjG4{0BN)dL6;Jz}aI12@70Sy7?NB?E@z_z1j
^zB)=oZ_a;Av6!HpZ+qFp3R-Ic!1R!J{mIRbMm-Vwsm<{!G)t@pwP4O{QZ8$bnC<R+xdpdHM(>E9#=*@>`#cH){E4`^VZMI=i;hS<8F<XWX~%_
kG<9BhLCz#W|APFu%@ai6vw)<#o~!*4$U>6<J4kLqUGK|iYPhA)W_aSUgb2a(-6xQd4o@PB#ZT$gzw`%DE4^|oOgnY51vFtJ&uA%Ya412IHCiF
2ZRSwc1xB(qy=eBfB6b?p>eL)0hl^UB)eJx+2%c@6pb>PMLXL?{Ntv7fyl-J1shnaNz_s)jFc0Mt(oLbi}&|EmAQO1DCQ>s7zb#Ad*^X{`Bq{j
;M`k{9PGglH+&zbHMcf9zxcc=F*11Lfi?=XtV&)9BsO}1B!8|lwBscMiO^o5T&WX^3|)PNSFxai9Emk{C5=jR-6`4gUFwSbtE=vXYG;cpE1N6+
%JF?F4`oXtvg~n@BB5N}rXh;M1xf>ItHKCOWDz{kZ8!RVhYh~lpbqp|^r8nE*4m$QgD;f)x;>6Ck>q&idE2fMt1VL?LR-g2PE0pcCt75SOqj`?
Y5a&S&~9^jOc)VMjKXvT19mE|cC|zx2lT-bp1jZS4o2lnva+gpe_16FW-^1aRjbV;HJpW+laz%!2@ct}WO9%As^iK1<vH)e-`Pfu(;}0!-A3cf
X6iPZiLLR68zkB4HFL#;%Cay9EJ{V{s@A3gYDLPC<cdI>ef%-C`r)J_{kQdNb4de^{PncxAgBy}`_zcJRUXh>J31!mDzkgk8nkTqp~6}vOe4Y&
=gi^Hz$Y)#(wFEDHh<PUzVf3tg}&N)PF&SXH*Sl4ss4__S{Tz>+Ew+!Q;@_5i0$E|(+TriThY-uLebCCi33ZocX*?;-yBSJM^qykICp3W-<{bP
c9x!pyX1*T+PE^>s#0(7&)jT2bLE*oeNp2l29ja5>{hGiGE$nV`%V8xrF(MwiSM4WMPEeHL)(9?sr3Sp-lG{H<A1H1Ik~ZRrib1_?*y6f_j$HW
0S{0SlB2@h47#Tl-6$d#m0n)h_lJha$G}>7HgqBe`@hs|;`S%=A*0A?<Kyz{g6Gx^Ge!GJQS!yj=(kqmeUP<j3^BcjjhAf$-w8e%{P2TkMn=sm
4dSEZ(6~r;2x&4-sWJ{5)K$eK=l0gEZS`m0AKa1#Z+<%@(o)Ab(`pYCeZQn_?)57?HiyHDRjbf#eCsjxkoq5P?cCq$ZBX{I79WulM$`TC($CIK
+-?i&U0$-xa%In<0wDz;x=Zz#f&=hyUYYd>Hm>!zesg}%ezf;>%;9o5zm?&A?uZY5OM3Lbo)BmyOzSI+-L*e0dGk-+w9b6%)Vc5FrVLFT7R&Du
8d0&rcx&m5Bb@A&wh7<8jg{RmpFH|vc4YLlXrQlFH*}voerMsjclPcZuU-DnKYHf1zj!^!HDtv@pRNVeaUM#sIZ)E{EP*R7VK-rxV7fB5@7QIV
K3)+G-v8hotV7BD-pe*wV?QX$?DD_{>s~yX-31?SXw@YPCPJu)JfH4M?6kTvfbas;ety%H1bh%CMU=;#u1+o6JIuv-eMCz`DAC~SZ@hW&?1`5r
UN;a_GryO;wGZkLv<p@983EYO*VqN7zl_%%7#V*upf(Kksa`{v#1bqRA3y$GM0w`eAAxPb-K{6Pix20P?<50X+`M(=?+)I+0$lqt$aDg5X19<W
GEC9jmtpIlT13iz398Pg%Q&w+re3aX#8TlzCMnF8CWp05vh_8uIy|hFvIGhI)}Zn5)z=>!9jiC!2BeSxA|z)5CFUcjX<Jl#U<w0G7BpBe%aD}Y
hfLaG5H_2nC6U1*da0~F_Ta#|Wjz}dTGPWS-FX8b`Tm}l4t##V2EvekFnMRy87go{Qbp#u_&8X?)46;h%`sTdduxNM%V3oTpAu5%y*xQlqE+$}
M!7hhQ*dCDq^XYxQpwi++5A|YbA-f{^{;2DrZF9T_N0*FY8YTdH<EkbqZ;Jq4F$DvT*4pfSo-yu@5s*ei;aerB}#Am?u>BE$uI539opk4>Y<g{
e9|&WmM>a>7nQb&E3@^(id@)wAy(0*!f@IVnvK;`1{KA}wyuS^IYQ;xe^iY&>RjDv-3o1rMlA8#*T7xQRBB9w6EAqh6)ZXS`gRV9<R^iW7NOch
aziB{S?H97c9F8f7OWBN@M|`ivLodwq|#&Guy4(aX7BrnVCs-eM*|9un*@i^df(YcqW-lx@6LL4ZkKA7lu*xLn^w|BfY0XiIt$mcL#}K?*}bAo
v%?HN2x}mcQ%%ID6vD21%`9G$oe~!r9`9BI`5W$A$$wZzD)pJE=vts<4;-21uD(ZZNunI*`{edUWZ{;r{EpizySx6aOQIXoyiil2K!!nlc!l7q
_mk~Zq#zJ>)Fcf-GC>w2t9nVXf$pzpy|d$5jB_uYt~44&2bO$jA2f2w!(gva3%9h^Ch?U&@$0K)&HaWxF0Ta-R@b^eswika%ggKRX@KXNXMNe2
eV1bu)A;Cj0$8$J8eG-cCRN_!Hy_+I)Drl`8oOD7-z=V1W=2mH(7~L%aX3EgwH5rzW9@}2^Czm0<0H1f2wlWn=en^dyKzGImDjex%9bb4SZfd?
9xi@=>XTO*chkEMHIcUlYjj^90vf9L@q9y?rv<$}ab-1iYa)KYG^2yo^7wNycp^P8TpFH~L&UEw4z!3I{NPnsMy{(~YKu^Fd+COzwfIKF=P0@>
^b_G^8ZM)FDU*sJ^S--l&2s%<XK>erYwrMRebwf#=JGS&Yly1d8bOw_&7T;QKRx~8Z|w@34wN;UMwCn2#0>;*=m%vQHMc&h7Z|P(z0WcB35u$x
UJ~_LxznTRbR4SXqX7JLWu+j1=wdUI&T!ho9^R625g`MOi20qK2=9UCge*&UxD>CEM|t&PJps1cq_|Nf551C1g@(aYlxnp3O0!ge8c=~5F&t9}
`nbw5jO5}u6y-|0jFINBoVc{-#Q{>>$%B|sM~V<s53e}))H0J9mFNs2v`;-SVe<n(itUgf{@#NGYQcGYQ&M$mkCr5iwv3P`<I5mEOX+%Xs1WI3
Uo)E(s6qLFjRXa7lPrR{L7=NZD%c<`G6`x%7@d^h@+!jBb^F;$7v=E9JgIElL<(wrnWR}LD?km@vUM8~ZnY8gfsI0(^(Q#pz>+YUfOuPoT+$gZ
vS)ZAlL{IUBB;t>5X$&sh$d^`$PtMS79lFbcz-{DNV%|$E(gf4j|!4A14n0O&JCZNMn&UQ`jiMCk}#4TXQ953vwlNJJ<r#UOuFu57B&z3nQ~w)
mcDmLNAUo(#+7{PPTbeN#0Ymmvt_U`>VE183=PHxA<IsM4HQ&Hlc4`BkF}lp5#L7D%gv_X#&Z6h+jH++yNULXi&bMuvexK!tGOO}k+E8MrCefl
Eh-n$?M7|?pmKcrw03Na<qHwl5*hk3g2eqdZ{Kso;%WcP8H0ROR7ub{HVBiWko=tQq@$7LDfB0kO@}Yh;PfXsT(KaGKs;5Jn{#XAZCwTq8NmYq
BUJR8)q^qmf?7nf*#_;F=-V56Id@E*)bl1o#UZ$20|i_e*bL|FVpymhIS@%62`Uu;axz^W;q`MyJSbX;0tm6YBOnKKLB?)r8&4Oy%{!3{Vp698
0n%<2dyON1jP`n6oCR}Sg<Ad0Zid(oWW@3bfs9p6AN%0u&fWAPsY*RsShzp?8I5yYM@&st6<VhObQ{iX5YZLeUmdZIOiRX2*J*1sD_lv#q1#XP
Rsx*1=c=cC<)1g#9^4;dg`m*t*amy@Waqqj4HmTnkq*Rg<#n(gEw0eX9kR2To=PV>hF8h@4rtJ~$PRyNok5GOLb`r8DQPtp92WPzFTiddRLV*`
L^4XXDf3qFW+t2Hs3yvlD0~(uaJh5u@7K6F2Rm%B(v%Pktsf=@bZ>9~gvATL-Qw37N+8JWwF|=DqI+%SdO6X~x1qIYRVa~hjeS7+-FFOy<|Yhe
fdpZ!r%MX|M~f|0w#vc6q3cFb@YDTChcEU;qg)^0Fr8IGgB7j%t(!Gzd$NJb3oGGdb2GeG-F8wF-B2Ajd2`NI`23x~_@nL<=h=MmqDU_oVaX!~
Qo(IT^2$Muyz}9|{vu`EYn^S)-e7@>cCTb3A$_oXDxR`3Pjfc0+^Ijg@o5$W^2yj#OEWR7GHAO}Y(URpd!DOTBf4H~D8<ce97f_GC7J&ye2_*7
67uBWb#932Ww7EQ3kK|cqKudo_-HM1v@YXklZ!CwU%KJ^-@ou(iF$r|Z_Yc?DQ+iqa{2!QP)h>@EdT%j2mk;8Apln?_lN)g|NsC0|NjO66aaHG
E^csn0RRvHfB^si00000Pyqk{00000o9q|r8xYCJP{vTLo|0OeT%>NLpl*|9qOPN$o|a!!Qk0k%pI?-c3KDlq%qdO<iWg@j7Ni3C8fGRsnmP)#
3giQ>;JKw%T2_Wu?}83k-HmOqnx>^?-S>X7mCl46R{Qs_wA#`8&PqR{-^wq2y_J5$QL7R`E^CIb2d%Ole5@pdURW)d@Wo2JYPHp4Z!>ENmkz7l
hwfX=x;Njdh-Z@3S^H9}pgdda7o{xLc3Z=(&iXM}7cP{s*4tiV)pu>Dl~ACwmHoM&R{c*uSr%UWVRiUAn{^NCL#xm8A6p&sdu+8{ai5i0Z<m$V
fxA|T98A`;_qJNi<X>pzvh=9c!hM&lmVDN;nlUHP>Q2!IE3vx;R`cpvt<Rbswo)><U{!s0q16qWmsSC0bF2cgu2`uX-L+a9z1*sT<+)WLf4$Xq
%T%j-d)=)7P)h>@EdT%j2mk;8ApkX3S{(oX|NsC0|NjO66aZo~E^csn0RRvHfB^si00000Q2_t|00000o9q|r8xYCJP{vTLo|0OeT%>NLpl*|9
qOPN$o|a!!Qk0k%pI?-c3KDlq%qdO<iWg@j7Ni3C8fGRsnmP)#3giPW)hn^~xrs{lGhCha9TQZxR}A@KFJo<EKcUFb{&JD3y@ua0n+Nw5>~8RD
>=UTHV$;xfZ?|X^`~D*5a66wHP5aIK`s_IBWcQvEkK4CdOWkhT#R~h^|L5%6_bF>%?s=yDO6E-aQ_Onz+Ss-4&-mWI&ra&T{WG?m`?{Sc+yB^S
YVUkk%Kp^M<91(o`RxVTh3t>$?y%e3_{gqI_=A0j<vZIS%K7#@?=tNad>`(g80u&L=n{{;%pRwGuL8vFPnl`jhrPbLFXrY3yR?VT>^i>ew%>P4
*lzJ;8~dGwq4r0d?CqZD`q{5gFtgh^Z{7Z*Hw*2&nH}w!`6lm+*qLhgZndaA08mQ<1T6pn00;m803iTCzIEgO|NsC0|Ns9602BasG%jv%c>w?r
0D#y4000000QtlK000000F<}amn7MB?w1jn5$V0Rm6cVQ<*T}?yQ{sKp6Tu}n86Gz0fLtR2@t#lJt>Kjt~6_;wInU_LYD>v2!OBz1~b5*2N>JF
ySlu0S(V;<7m*p>WrX_v2|DY%oc(Yf_S*aVzTdyR^4XVP{Q@BSA7%gR$XCDiH-GroBj<x7|K&f=j!Xte{^&3M`fvaGD}Vm`fAQB}{n~%8-}uU(
{>|5(*8k>@zw(z~d-@(dH$NGiKQ$RV`SgxW2LHF<|L>!rIHDq&n1OTd=@&{xQwyQQrnG)f)mjG-EB3(=7CqX`mTqrX;ulVy9vcqBo`I~y1Z<(T
i@}x12|{@KMYuJt?tdl{zcJeMo={KVaYSsFn_G1p!Ptj898jSQS^M@zsucavOnXs$@&len(LugatUcqXxke0HV84>My^k&ceUuiIKHp_<VBS{i
-|WP7lZrAf+Ol^uswfxG4rNs_;8?&XvhDi5TCeN1CE-3#6^>Y(66{^ZR4w61-5P={wJw0t2-~b~H7(Kp1-t9G%n(~g(T`$vq#JY6V|n>tz(?;M
EFSh6eq~Qirni8)!usj^+ta_f!}&){R*%JfGt^^-VB<)(PK9;mnhmBLB|*VL1!AZ?x9V&GWcCK?ND7uzf5L@~*2@Ue%lCB-w|=|v-+oNA$B3<D
PiTom$nWv-#g1oI7@-VkF}}%*X1<%P!)=1PF30DG>$b@gYLBfv6)DyZ<UN@q4}!<>!6~UajI5DK(?!4JHalmzt?25#<k2yf=}Q3?GQbora~gCz
3Ufp@n_`l0FaOS!X`}j-oEek5`(J&2U<l&3_BqG1<L^Epez|+^zxPRC1{~PH*{>1C0fo(l_8pRcu!OBLaHU>%)UraDb*{YeEs^~#gYRX36R#J9
&h~C1o9}ecDQ)MIeby*5g$>&Ju^#&T;JZv=Ss{WzAsuPA^goK51RyYokUFZ&R_r?`IJ8{QVI!#|uxl|^9~6Z;dBn$>(Kd}ag{-Xe78Q*>=h@Yb
Y})Pn2h(&*C>Uj@4DB7bA~3B&Eky56#375^{z}6;c2R(BdDl?=f@5NyVP`Mum?+;#Dze1#k5JBT7YD_rKDv9rP3!X*|FL4s`AKJ|ds^YC3?JpF
!ZAk6j~Ra%%1W}ny4x;dx$>?cZ}6>N6H3<U{kovia=Aew@RATdEvSBFbS}}_f|eGr!v_is5HOTIF|}bb7tImz>iFz4$z?MU@c`<=k_e83LJA?#
Ty|}iE~YkZKYDYsv~$oRn#D?KLXwA%f~sbaMv^<a=%ZZmj#_MV;Q`RBvL*m{)l~>W)y|Yl?rSe*D)pnHGP0Tdfc~g<QrpC8G_2`S;hm-&gVNbn
F8?!kzYVGO0w!fo)s4B^Irm0iG^a0k%#Gb@t$*iGnYx3uXy2H-U@@1nv3U7syYKwlYDu%s*Ubyx>=Jq&2op9?M7SPW8L7_xB>MAAFw+Y&YX!<i
_KXfiEZxJET!CZ~5uI0INv9*X#%eb|)!N7)Em={XV8!Op&nG*T8oh>i)(fv2hCeZQ^Ce@~?<QtQSLhe2hy0-F+qLZini!=MOgdRFwvf?KX;QTz
v+7UT<d2T;pVEzgDkvmMK6Tw6l2b-E7;DHgvM^sW7gpXy=(}xk*0rXsRt%|9cmyU^lOMeIZ*ApvW_P$2m5+=MAQxVuRGLd;SMa_nO{)ejcxB<|
6YlAL*;sBxmXX1p(vRf_yG@SvB%y$=O|WlektD<35%<5n`$*;)hul*#7vC?HiW``mL8Q%{jZM~Z?VNe)%8)^QSDH40)m3?)f9_8rFO61btdP5M
atJ;Z(O^({V!lI81c*?^KYuyo{&H%-TJp@%iYr(`UQHSn$(r^{*YVfC=3!x3e&{wZdnmMXQYa&Mgam2-W3%_=k?Av@cOE=>f8uD_`7xHUEVpzG
Oz?#MqQif2^v;ry>5Fk0Il=(&HTd#na@?W;1%15>Q&sO5=L;TRx#g(840mtnx}<EsW>mC?3ua42nQ2;IgKeJ;I}o6kW-D>WjamEY7xs#i7`o;C
I&S?tH-G8cfvB$`cHz#q`zvp1J4JwA$*Kd&E;Arkgb>YTpjeUH9?Nam5pSP1T(JFA1wGPfKy|DHq!^vk4=Z$ScA})yuX^oVw?Fgy;ZOvZ5#?IG
pWKiBdi}7$IgtCxX0kC$kA}Raw{CT(*EiG;ekF%0ac(r*frz@wc`jnQ=F8I-w`V@!iNwR!%F<Hn*7i;+nmSUI!A)yX%vhgpEvYP|)&7eTGib#8
h)t>(aMG+CGm<*9K)}+1H29WC?E=)MJHIq-DB9^oH{Vo~>5Eu0LZtgx{fs6#M&0Gvy}ewQs1lWC52f$J(7N5*^79A2NU9PkG!5G|^+V<J>xP-4
hwJqkW5$YEoq{Swz4pk~(#q5wg@Z<s(R{zZmf{|A^|&#(Eiwr%T_HNTvQUU&MYJsyk3IsRVlha!t<T{WeXrHlJ?a?!t%sBjX+KFsk1=GCRn<qE
$I$Y@z<$f7dxEqo$Z*!}t6LS2-1O9nG`v-=>f&xW+;1v)H`sj<Xnx&2Any%=B8uoeGvBjZe{1B%(jXC+*_xY=@`j=szs%+t7%{%3O2#9atQiy8
Erjc^oDl?nS6V!Y%;b&)EF&R_A(6B4V#u!3RT?7})K=FL1>)4FBeE}By5UO5u`%K-+5!udddZdg$H=dj#`+y)nXWhSy<&}CXrAk8>E}&KXE!pC
C>C<j3Y*1I{r&fiz|z)J$BvcMvH}ipUY!b`B;-I5Av#F0!L%2v(UhsOP<HGJ#?4H7jU6;uuMdcq%$nA^T=ztFxTfeFmaQ8H*!@<uYk(w}7UX?<
k*LoeExsChVuM!`2b(5A287tr5HqCi8o)zUY4>_Cv;O+d;$UK3MzRE*CHg7sFi=@F_I~<O#YKvBESC?X`#~ut%lBnaKi_TQ3&$q-!;)dS5z9$M
z|~f3L!<oOkow@1tat$#6mB(l7u3B?<Bak;(Boy{k-xf%{0~su7iXV);p|JVy>NE$+@KF;hwUmEee$AyB47VRx0oQA5q|H#vg0qEp6y-qH3sw)
c!QPv6{lCG*U6f!t+%-;_1@#R9wooq6?7E~`0-DZ7hZOM=B!@F5>{SQD^^q6^!dvMU-=_tvD}jbJB>QyDeHIB$@in={j_b|G2o5u!%<$Hi&Ee7
9{LEvLrNznf49$RJw^99NfRdw3I=W4$x78&k~d`%wMW&x{nq7x{)QTq<w+E)wkD2LGk5RS-uV{XT=@7qzu{Z|-mLF`kXw(o){MV+U`^^Bk<jee
)TQ&D@yHpcBY*F*fq(ZnFmdYYsgovYKs^*d!e{J6zN)yh{zRe<H^VE@1^=nO5GG^IB~s5$51hqszcelsdwZmQQYgmVv10H<bY}F>Y816h3`Wz>
cRmngFx%Er3|-H0d(D-WBnys(XV05y-B_EX@+4D;*RBruUi>e{ldlcWy!!kXpZARgZS_vSL_?Z(S5QD!*VGA{^~G1<bnDm;--hbh8S+$tO`m!F
>iBdp<Tb9d-V9~gF-JzvT&71Dl$VPYKp8&=(*>@t3~EhN*5UDfy}JJ`e&?I418<o%u~u4hFj@WfUiv3FGWmXmUj=wUhX%wpZ|Ag#ZHUX8g7%!Z
9dt#D6ov=8aU6+n>s-CXba|6^f@rfGBlQEY&U48rFgbtX{RVD$rc2JOZJ>ohW34rwPM(4+LD8e5MEd%yC8F{n#zs&J;Ugo6)`XSweK1(Pcn$5<
Qgts<G#OhAGMQy{!e+*_e#HH{NF45D+jeo<6V%zw5HB<(rB0}c$4l|}6SY}6>$Y9Ab{a}Ebi-L111#rE*JmA?afe!Q;81ql!$pyMI5BP2xxy+X
sc=m?y@NtP!w;WJ=x=lwR|ED`1jDtt=O#Y;y7}4(*ZhFf<d%+e&DlT3PyZ2m?p2(9r19$9e|oXFm?__=o2~=(60m5t)>-?M^Mw=hpSgg`6Gc`<
8Rcij<<Pi%?&RE@O@bi~q@ljq@Qk}N=xkd>&^e30psee<dr@_xdnOL5d$?Q}zebVF%}APB$dZXoZ!qEvO-i~s?efx@Z{$ihp=sX`KOV3(GU)BQ
(DJ`V7M7LXr4@_Aukp!+u=5}|L5fF!{s=R4deY2I^<;n(WNZc+61WLt=#%QX*K8+4p0l4~=&si10xWHrkA@HGomirm1%O|5h{ul)0J`D}!EM)A
b_8e){NwjI==P3g<Dr}gR8(dH?f04{K<Q&%)jb{yy81?gd%)qZ#H;J=<h{(}$9X4zw7UJlKPa@l{`<yBkyVCAKM@%{F+YE~Ei?1BF@11AUN~+R
s-_{nZ3ssGYVM*NK0GjOe?OsE>zMY!vL&F$#J{y-Uy0TJ18ptQyN5{0KjOzXkL%mH?VjZxuf*HP$>H8VRxYbgMluec$MIRXN(3Y69BF&7-u~rB
u@6nABVZVsG<QbN5OYJVH1oQ7=ZlXtU)vEczNRenHKe*X7+}C+e<vPI7Ny;Cmf~}_O`}$w^!MA^O^+etw6!HT?{WJ224u>RzG5#H`O3%gVl{iO
zeQ!TYPTVlmjAL^H$QWF(Kfr>R;(#(2aq;#Fa`pobAN<6J#nV}a`5xlTPH_hI8>D@Hdps^+JFuG(xm@y*2NE$(i<c9xBn<4j+_R*?k{}EaZi?$
|L@KcrW2cY32qU%_y^6ed`ZoI?rU11p02l3n+e44o_PMn&;O^h3Yl6lYUd1NzcYO01=ZBaPk#QgLUV+NcPVe}N%4^OzdDDCLnk&I%8@Y*lgMvA
dPF~}C@(!TcjZsBRSPC)GWVMwW}^>>9RP#BCM_4+U2>-cb;*`z6c}x++r-32%&l7wzW=X3b~ku>nI{i*sGK3gK2T|$_l)Ldd<pOq|6UIi&y2)k
X|~<}A$&dtI~u7T#>0Zyq=Dy?y&Jfk{51kT`t>hAShzO@E9KMf{<Tj#<)LlK^%mlOWqfpey!apWa6^YAdUQTtSkGNMKBPBt%{9{7*eq*@TZ;kB
k~Z`Xs<lA0f!4L}C4K;#I*&EJ<@;b$)b%9qkVO&j*X0DC&zYOWdZ~$rz32{(lRBd7mafl`!;#zT1rHA&Xu^4=1JLCsL&af}=$wQi5v@`2n9Gj@
oNif&9Nemy0yGk^HDP(erEE>Ow5_(qBN;WyYA>Eatx=SJ9Oe71QFjmzfO36<?APQhGJvKPwF0YvIuU1lvb6;V+cVD@wh{@8m><3(pBTl=*q)4Z
c@Zw3>kK%^L32V@>v_g#yHn|CXY6*_=m4y?@J5wf0jeg0_R}{noR}2!P^W*^0?q*8pw%~Ql?}TUNyJy9hfRP6EDciMJ8ymL4a0<o%Gp56thpLc
?*FhLH6<;s^EfODEjbco&kWX;C<NAJJpnjvqzog$U}VZSuFzl9!EUIQuj(x>pF-a3(Y8q2?Jb#17+34FD5v6bVQ+sxZ7i3l*_QI6!yh`;KYy-S
L~4zEJ$bLl#TdmD4>;#_1+!A8l6ACF#i0rq)DAhR#YM<(%dqh!9PBB1>M0tVoRkY_8F-lQs#>0lMqt9)x9~CwbC-yE_0oEAGFDU)gLGQWcMz4)
K94IxODWM0kCpBvqHUJ92rbhP<M%<@en`Hj*Wp7B?EJ;P9TxgzH@#aerc#V*dMnGl@g_~3p~wi{mhon-N3T$+4Jy#C)wJxUszQs3`clR(uo#Q!
l>AHMS|Qb;<Rz4bxxiRci}r2hoejh!QfW=-N$F{h10#X?Ouk!_L`4r#?Q#R-SYK;QA8xm8fnz_fkz6vqu7~APv4}L97>@Y3d3#j`q-+|kl7j;f
tm@19a!W`IOnOeAts(_jKx;}=GOE~S?dGSy=s5eldwPmw6PU{0(H^95KgOKe<9qFH4{LH&9j7rWK%RH9IXS7P7Bg-;se7ueY=?$1)T)GKqG)j&
gZAO6mvjz4A3H|Q`Ze=BQ6F`BM4f!7!;yIoqChcnE$6i=Cjq=_U}UY%426=%0GviGI%_=f5n?!c2zmEot<G_;hEyd+LV0Z^Vv!(7Ayd(1tZCHe
hfd*<0Yb$I@(7GiqD7q`hc&9_NLnu-rSK$OADA-dMqYXS??8fOBu;%Q*uz}4?TjdE@pQRzawcZuf;TTZCr?^0xeE|XPt`kCMb@I$sYQ#dS62v>
d`Qi5i~I44*p0_@b(rt-5H7{FMh8;Sb$L)Gr`1ZOwiBXrhf2Oc>KSEEgv6tnIbC)mQR{MTx!5F)5Ee~w#eeQ(w<T&N&=r&#yVh^vMsOs}xf!TI
d6crDQ(Dk-82r@d^*3G>FZ$Y<Ul%<`cWhJ!kOO>gQX*|m4`B3(I%XZ^s;N4Ew2~x>p;;5>cDm#_nC0tISEqsO{-=_hOmE%46(3q&;27$kBhbN^
Z_Fzjadvu$0+to=wgxndTKDB=m7y79m^S&syi8VxN8wj6H1uk(WfchPW>s0Kgw+tFW_=2!O5<v}R3Y3<t;rQMfUK7?Xru0V`3h@!R+2O<uTu3@
)MmU-r%9a!xpWa47$S2-`O5DgT09`I{=a+O^*{YVOI5X58Z&diu&*0@E$I6bW1k~l{Q764*FJ9{ZLDXyYW8_dR5|C$R@f@nWPk6^YFEx^ddsVW
U(T^EIiA|n80)Z=VOx{`Gh+P$u2;8X;Dfih?5&SiFj&4Q@TFv<4nEa^rds0stXd^EAqKs0T1JjL6(Rr-3LR^(Xh!8H)T9{(KvU&Rgw^PK-I%+F
4v(84W7qfTPj_FsDlp2nyd;B(m>M))J}aD@s;_OU0$O-(3Rau!7pL1Y>M_=!-~1OK{otHUICcqf$t`3OAuV^-#}5P<I_zV~$sW;`Oi7QjB~z=6
RSE|6+PI|EL=Mffx#CdtMf<ix8>}}xf27bla|~BxnCoSLc<({Jf=Q$jz`Ek7XN+vQO8e;-i2H6Rt?+v>ZICCm1X5N5JvrU377^y+O`ljUItR$#
e7{yn^QcOZi#p3~wxVCN3z=pPq3e3u2NPypQElyOsSd6+J0kXE+o5UDAm)(T=9dA3VHxNEGmBQ}P{~sH>h{4e8}B9$m`tJB*1s>c?wu*UkC)#g
8>Rins^q&n3_t{@DkArf2b~X9LkEaXsZT4-k{;5g4_OInD&5*$Q&Wa>ZBnFUc3E=(Nlt#sORL&6b+31G*aN@>Imm9rvd4`bCLbkKtmJH?M0&N=
NmhWvaK#Od?GU2|!waqhNjs=Dvrb(PfV~Cn<lA-kQCXGicB;y%MR6nteW$MKp5nR*_XSxF1$nLmR<a_WP)Xa0Bx>#I3;uf4(g(1L3#@8~hP0W6
y%sZPR?RiLVmFlg5Ph0O9SnpIe3#uZM95>K{p}*Pu#;TgN$^uHdg3#<QA*>rY^|oO+>IVma_el>sA`~QMU-wG_b$qfPG49jyD@RBAJX-QLIEWH
&?tot3N3@#Z3)`QKKu@K@Y|z(IClFHH2NXoRnOd95!)$ZuSjhnI-{6*Gvz#3!Rj(})u@XX0S?v<w;PJL<2&yVjWm|qe@rF!@1twKg?$FH?^#Cj
l@Q#GkwJXCm)9*G_uoU(GaHIw4O=-p?kIa}lp0IfS~61HWvr0ljj;+xKWvpZ1OPO~YO;poI4I!qzAj(gVIvF71)cgrNval`siTyDnQ(YR;og4+
J5Th~?o_WU#|xBXO7!`<Cb-tn^^=+R%xduf*em2deD^(bOQlsvyBqgF9;7OjOH(&HE5+mcSS+UZ=)Cf{+Rg`3`_P?*wOG4O=)8E5*oc(`HPO{s
R_~<`xf5f9lb`UvDL!X0LS#!R*N$NBnhS*wPBx78;ZLAtJENVErf1Kbc9tHj2KS`lu)mmo&=u9ZCTJSg$I8V{V&|}e@TEk5KcSh@`rMKJa$2Qm
ed7x+S)JQ%Rhd_G8LWt_b1ex`bfa=%6|X&UQSlPr>;a+ASVfGe;g%QhQg2$N(H9NbYB?p)QBAG>wdhxl_RVrr_o(jjc!qW6M?Z*&$O8@XzP9}M
{Pm=7;r~=(JFeiM!x>+AQZYYwJ@L^ht;DX`R3s%UsrdcQlxd1@nVkgHW{wwnwf(+xnjcgvT3amEIV98<{xVd?6e-i?*GC1cT#sgtpsimC@m%WX
zv#BoxN60yr8`23&@uUTwRtzL>KiX<{wU-y?;e&~YjJJ$Jw23U;pY!IX#ke#kQ8g>wG*x|QY>>UQ#Dt<`QHw@ZO`y<ck^CnyACyJRpHS5pTIs}
XzM)he!LELOo6MW)}89BW~0zq-tW=ss&A-qXn(K_i|U!{p4Hv-=f`dC?g;{hjWMbrDBijCJr|mTOgzyBl~aS?_}v$$nal`;nu+Da|GhQce}OZ&
dR+0k!(7BSs77Ad(pjq>E7+Z5(OL72jfGV!*FV7lU;5v#4NRZ)IBz&Bm)E&KGdJ<Q-2Pp>T*@D2bYNXIa7>uis_2KC6>MzWrLw5d3CRl%6!aj$
8;zIMem@KiSop|^)~uPoWIr>q{vdr+%a!W4yYW@{sZOV|u4nsgU7#uJ>TdrNy?=|T7A7rSj#EfSy>ugGSA!OnX6fBq@7(+C2e)>VEX#KNirx?e
;%M7VfiTAJx+$MY7Yfu>ftG!_2xLn;D-C_kyVtFg8JCheCT@R_P_|phQQ3f^R1adsR@L2>4U>I*SZupZp)bN0uqU@aDt6<oR>rx)V@(g(`O?Sh
oz^k*cDrC<9zGS#uBu#$(U|fJl@8<4q6!Nz;2G6l0#BUv=!ZSVbPul6l+9vzJv9F*#0KeWgC&>R*`&dda0_^q3tkcqvdku`Az5Q-I5DR$qYzWf
*1@D%MoYc2Si&WR(Qy5_t`T9?SL{t$EXE@xurOo3I3SlL5IYGuP*fuvsuJiHjPu2^e0O)h4wOqml@|a#WHN!{KYjP#o-982@a`k1WRhLHDfkWT
(jmQ&+fLW3Z(l-skjZwXT{Hl8Sf&RiPiRZLH4w5pJ=8&6D9SZNX2^MBq-RwtX0EPzrm{1UKY-XXxqZCosg(8$xsRLe#e?Sd!){$94z!s*tE#d}
ZvEqrR(`s6m|W<S$HddL2?Dbgk3yC*y6o3%#z7Y0>$;cD>WJ*Iv*4>#p#8ieTjO0fUNK~IlH{?e-(&aMp%f6DJ7u|aTHzXSVwO2k(U>t?*{i0C
?iHn8on66G1B<QU0bfLN+f{zO#!;mOG?S#!dPkEb%m>N0@cUcH-@mc=f9>CS!X$HBKl!be?VdY1I}&iP9bs`RyO(UZ#wit9gbbQsQwy%`dCzf!
r5;4J``AH8c28~<N_|bYu+4AqJz>*()o3!XBOx{G9tJRLTgkCXTQz2oQ8|U+?UaHCP;(hm;+>$8EFZ=CN6{=AKf0WIDF5CTxobCUu5EApAk|)u
A?=6pZ53Ac_GVNM-4l;GrqiRN!v^z+UhCJyYn<Mc9aUJT28LXsOePl<_E0beB(PS!Nz>eZqyKa<&mH$Vyb_FK6-X_gABPl6vGQV3OQ4OKfbZ2$
8~8c><b)9sYI@}EUC#+lA|Qlo6r#)HCZ!`AKU7Nqtk6%)$^f0g%qzuSwb7oO8#DkEFsTeohl0-z0+T?tMjz~^)60#TiI&`B7}ryCDI7Rb%mgO<
;o4e>YSmQd&N|_MRz4q~gLOQ;i#>bg<YYZTI|i_VMys%>5Q4q#c$Rh5M$J}P*y#B2hOW2CF;DHYDnfUxMe50055}_^Gu>!r9>rMzCse7m;}+di
fG`MXlzLy-Y(Uq0a1Yv0h2vQtAUDJ`x&@1Qms2{QnLG-0s<gB_3N7`^Pso)*cj*AxADW+x1*Q(mVm4Q+Iknq9KM^z;^@BoC*--^}Wi~zNd@6`!
7~arplR=Mh78WLWy+yd`k0{SV`A7(@W`ybyvc4gS>NYr(>NA|_96~FWiZa#878b9&i73*w6KzFSWBJ4tN&nI%bMIBswqB43tB#{HoytJ4B+fQ%
wRB*!)h}=zo5Wih?BE50m9cubH)%&&BLROPqS%r-7#Q=P$W46NZTysz{Du*#chOuHYc&P>DJ=j`$EU5jABS^YW0Lj)dziM;^FId6>kxdK?Ch1`
d`hudqsbR++N#6-r|QIrX+y<tK(yB;HwBdw6Fzh}*RjbxuV0w?j1!SX)Jnga&Q-g$I_UO<9~@_~&kgk^nyf^y4x=M)ZtUeBv~bcL8YBn0cgOzx
JX1ca$wV|FHIPX|-mYY#4ayXb$Di=QzP>LxgO@xD>I=84;{M%(Dt<Gk8LK>X(<dwFYUX(FnEV|>b<m8zSR-<^kAP%S(*hJ+`a#<B;whc#6>`80
f~ThEpU(|ipKjdlY3aN2_)mMs+83rlnGF83x#Y`%l#EOa2*IX1(sn0R7cPKLu0WY-up;SHzd;J*QAIY)WV?G&OmfE8ne7-wpjE^3(8L8$ZKtKN
RM=f{nsouY)N0TqfYmE|wSkJ#*f16n!&GaU%ml^lKHff+PkVM!tx9RilV%MYOP!yH*2kj#L#zwx)T%z9XFwPkexOzDQ684*e^Bo1G`1-ir}aw}
N0FBfb)#-r2{ujxzj<~3{|U(c32g1@*&U$vv*^J+yZ`V||HFHHX=P(=ZNI+y=EGjQlB4A!Zq+b$_q1LNqRjNcqPFj9-79oAO2BW{z<lJF_l?V$
(P+Gd-)c4DCA?s<<<)vjriDgA1k*PeTawY+%<2`YFPix4YSmwPBpz3pOLcQg?TRC+Ux8jEac)(z{bX-<mCc}}Zz-Y4>n)FCbQbSLUCrNg+V2$j
|2UE~fiZ1YE9Xo(o{6<GYj9T?hWl4x!}9_*C)<~okr7Hc|GMk+^Hw9Zien#)$M;LJR6V_K-`u?U-Q8(o6HF42X)CvMgsvZ{3+gVc<2AZ7pGi`=
Tr3CfW-Ei`RhC+>S2r>FgPigoVhCk&!UU(WSvn2xqis4`$^Khk{jDYZo44F?Ccl|1(ebKK|Gb1=lRT}mru^t&3s}g|mZ6O|>mOphhQYK4DevZh
rdqXmnMcmZpgsEI!X|6Z%QP1i!D(^wq$BG}k$ml>KeGg|A2r3F4wg^_Q{e5DUdOS1TXD2^{R3kQ-R>3AjZ)o+Wi%MZ@=thd8P5G;#Mys99j-6M
-OYA>oNC3k++b8$&8f|Gi?=;IgN;5VCB^-L<XR-zItx7!67SE~*TZBPt8`UDm#l$;UZ*m5Og<NdG4$H(C%<v*_zSTj*}8o!sJ7(u0XMR**RA8K
1Z;O0Dpr?Kf9?e7a+L%0%CU+tdbx`6IEi(7c)QDrSW7u*8g;wucCAFAifDGgEn;=|V()p@@xQF-H!=)QZ0D~=c$!3V{dVv4VL=nG>eiG!NvM~t
v=olKeA17f9Kq*#<JlA4(=VJC^Lw3~p+4GVZSE!nn`Q>^MpvmI>MzYY(Va>^n;@A-md0}HP*CqjW958?%L1;7eC-|9v@%Ssu63J57E32&S{Ezm
&Rw_HRCL$GJnf{1Uz4jv^g7LmWl>Bf?L~$4s#=7GA>rzYbCzDihcr?7B15;=itqMqpiZU0?M+}B?hEqF(_oX%#g!J-i9eH>dnX4XAv?&6)on>_
t{tItKS~I2RWgG~Ug0_dTn7M=s57Ly9!vCDp2Vw_9HL5WsPAuUtHdDdZVgI@_08zs`no>Y-cZw}PCLqIvZY>U2Vf9*-z;wFu{!Qr9!o?Gi-+fB
P78~S4l1CFS*IwV&9X;4RaaQD1An0Zf@h}p{B!=ZUkJX<)!w9TzoGwPoLz2o(5hwMio3KjNIzwdQ%aVo?^aDBFGO_}F+i)e@I_za$_<MilEp(|
UfymUV$}-ml$vyDF+<~+I1H$Xs36C=oUB0$9WImRRg8wLLN*6Kd&1=%4@|yhRPdAscR)r9pU0Yg+%v}Z5H|goV9NdrSBB5}ro_Nx4UIoOPT&9K
J(|E3Ca{QaL7bXjB^$+}P1gq)3n(2caJ|3ZI_1%xo;;(y{QKRLm+3URy%AsjF;gEemkmckv4h6J&fUDFEkgJZp|B#R{y5-rxCe(uPs~k@MuKNT
Hgl`K`p#STAMI}{&i4gU&HD!+nPsQN*F@CzIo$1%JI3)dr$+!Y@a(Kc(W5$h)s~9bXN)W9)Wc{jx3c)r+rL`>#V;_0Qzo;Gh0PkeOm3BO<pP{l
qYwg^M|n0FUn$U!?gm2v<;Yn}a8v_$Kzdm62fzB2?(1Io#j#hlI+XyL(7LMJq&iEbsc3Cz)M<9jn2bb6B_H(~$F1@fU15gs;hu@?+VX9FtL)-H
8Ozu6`KD3@=;#_$B9s8#OP6cQ(I-nw5C8q)ac)U%tjJt7hebPqOGZV(QD{YVu#H-Z7)5vOT;HoN`$MC)x<Y5qr^Feki8O?cXMzsP9JEP4I)Jl+
-fiShkB2^Oc}?_;PC(&v!}c3j=FSZMKBsqRU9|2s^~UzW>Myy(LbV|rQwmNk-MDhe>+wGM=M^V6r?G98JKd&t$OZx7lkTvV^!4L@y92HA(IctP
Up_rL54JQ8*zk%na|N%h-Pyf(<KpLDdv*MiK|5(3YMeTPhF=T}PaerVEw#1WK#sC+#3xJ>UXyz~eC87jIJb|ZJ^7gG2%T@W;G^Dm-u?dLWbF2b
|Gsx8rAigvzWs2N%{@OoKc%5t+EW_|B3=}(G*lK3T@ftW0V0?>KHS3OY;^7CNC!DOidLuXLBt>na%giW&g`^05NL1_Up%Lgg@MSm(XpUaRL)!b
fIroWQcf#_r@GqpbrQ5!uIg=&`~+So#_ElGg&O*u2X`w`C%ygTUv5usznyFECzd}Ta?3BBAB6foHf0&VarWl0P8)G5T#@~?m&~`-12QNSis&^8
3vV<(@Hkgniw<;u?=JT3LtQ0aD*t(91E$n18p{v6Mt`sKRLP3{UQ=a^1~P<vw|jF`2#FYLDo!WliiagvKE`;)IM||8%G{}r5k7e0Y{F{w&F7~q
r{MufEv{hR_TK1=w%OCB@Qn4$Cp@pdIHkC#Xm`<W52{ekBC%uQ;WOYd0ME*J!taSHPIFDHi8|trlimxn<Ilij#3#GtqlXP67gG2#N5-+iNvdI?
GRxLD;~$>0$qwe+Aa0Ye&HnzAs39^2>H*M}`d#Vz?vF6dq1<B12|EiydfPa1T_T}MPhlWslPaZ&q&0PG;`_S_g$)<6G*6ca+YxX4i0CiOQ){En
=$Y!K4*0pj`)@a;s>x6Qq)p3*2L}(^6VSd)R}i5`Lhm2W6321RM^pA+=$O=@cD3|)&#-_BBdcC!-7m4?1_f<(SBrQmYPrr;Edi>e-QVuN_4$d^
PyIh%vix!<{+6O$$o2NC<Sm&AQSG+uF<y*rG2lCmy}N9m(_T4P&@CrTTlr>lcTh=Ed%wQSweTNd@9j{X+b<m=rx!bj{)kC;9XYILjt0^C4Fx}^
fv=^T!-akI5biX@7-wZG*US8#e*1Y~OjFZ<m72JJ9F1##_V{u!cK$CPZVsV$_CR*BeiV$hga3S4^-+L+FPD3`&%d83Z`Mh{;_jV&CMEm3e51S}
?H)>LU~HiI2lM-)Rq6F6#dGrGt_DWfZ@i*8HM)d#I@1sD3YZWliV^5;`4%hLva`KbySf98|F&Lz?{e|sC*1EdUSjns11-y{rEF&#O+Q;QztMHy
AxeSHVSl$nal~Li`}Ho}-|yUB!d9vs{NA2!Zyo<_QdzWFR`Z8@g*D)z$+2->ZybCqW#3w?|M2cdU333IJty0{W4r(#Ll=s-&nCd3M`nKM1<lU`
hd-z(V?qh(oYrK&UJ|^#^O?o^?xD3=G#GQWk#yxtKC)`3j+jdM_-p%bO{Ty9qGaHO!aA@}tRk~yF$C3x_?>6Z+{4><@Z`s1%y%-gk5~I7l?Oxs
mZ`I?0%P>cWj#d_9SJ+y>b5Km6~ItMLbnU3fFk)^W_3BAz(bXZtNo&ywP*mz9xx4W#bc~UZ1W8hm`3`1pv2W-izRer+^rpu7;T@i(W+jCHJFv_
y?08ExL#FRxVtUuBHfnm(Su{lkVBX_Kdf{q5j2ga>_cNsC1K>4$I)tMzh-6f`2vOwyP6s<*@)US45<&ixwO#%<svU8)}FIjPg$LTPeGB(gJVXA
@uF)8WTGvSsrThXUETw@uj<0jD9~4x$han0MH&TB)_CFgh}Z+Sa&K+CAyZPZ?$eRSTYWKsgFrzolb;7geWBj0sbNVQ09h5mWy!X7d*PS>$0*-r
CBZibg*L<q^s#XmEU2mBmidfH;~;>8*1T`vJOE1n@w1;BZ01}$W9)GiQvhegg^gC53erIzNkVO`H^%LK_M9eQrkY*!(b~R+NsI*W4`RE#X^wTw
j@JA(lRgP)lnJa#Ir~6xar59Q9T+E`k@WgbzFdkf%-5_w6+12yfN&zwYIez1say1$m5j5qvD;Fz8c8{`biXwK%SJqC_es3fmg7x`1C1ty@}x!I
xWC-oFY~IdEu?N{%cgGP3nz6RCDSR9#Rmv08^~4Bj!-m%;F>8F(iqX$4rqYxK6pssh|Dv9E|=>~LPX`e(K{T+5)`wydb9^@6In(?#a?z{?@_OP
J8v%QwW+D}o$NuhM^~S0;6gcB&9r(>)GPWd)mrmf&EacDA}0TZ(-_Y_8yz~Mj54&A>cy8Xsq5ETD^|PQ(p81)?iWOJPvTOGZ8BQ@^rtR(<`t-K
6cMyNBgFK#2Hl+9<#*`J5qfqi@_E$%((l2`*Bbk$FAkfe`+W%90BnPDi%l<64=gwGiT(B6T%|DBY!xMv0Ehq1iK@j(qw<+?2JANiXIw&Vca7qT
ur>P3NttQA^V&(?*i<)47fuYgUb-5-@>*nQ%CnbKfL<9$-S${2)vEJ~3q5#)Yf+a>?==?ys)XcsH&!zHwTwdp4Nk`kbPc5`a(lC?P-0rK-7A<x
*IL&?uuV3Sfl)yYOpQqD4!~)+<%56n?&8tS0}yd)ZS!2u)x_($+HUXg5PqEM5kZ%C2C~X023$r`0T*R%aF;Pb+pw0g$3*!mTomAf76glrwzBW8
Dc)R?)^zm(bWFBy%SfH1@VG6fdQ&T<O)x~E&KWI~zD%CBMc*T*lzAU6wx~TV)DLMYCi!pVrRt%B-(A|Wu$DVV)2ydo>q_Sgg<pU7Cj_ikL7O(W
-!nJ?o%?-Y+!L64ZdNqRExdO|iAGdc37~;VHc?*-s<gWPr$U<Pq5g&;w_S;$iiNvAgFDgCPd`8JwZlfWG~saqYNt(Zd9r;3$s2^dDAe&5SY_v^
?9RiVK3M!H_rZH_E#JlE>7Jsro>J?i?*2Gr_Nebv1}}ceT5V8?9jkh{_u(ql?{RUlE)$yNQl*WkdpaFu!{-!b&04eYv#Kg;DJSm~lf_m1-tAlI
JtpNHTuE=;TKaY3qkFZUg=)fteL_4=5lN<|$0`<zfT1BLgp{L#z%+1xCO=3;8okdKdqN1tL9lEw)^(80VyrmZeP0u3^oOUqR9#l@B*|mVwEJRs
YS=G=v{r~0vn8rBVo0$~16@UBZ<JicruZ{gTZhnIN)UmV({**~Ma9IofARiCPrh7YxG6nbR$7OLZ+*0oF{%!oZU>VxpSqmETWw_=n{V*-!o`t^
^A<m3@UVT~eumkr<2i1n74GjQ9syRKYl=+Ma4Yxm!4$C$XV0NpF>amunqjwi)M&-~MNBiBz%*TpVe+@{Jglfa2OMXhhftUAxNlwh)%IbNO;xsj
`0wwnVsyD-)$Nhh%<}5vEkb7jwJ>jw+*`eOkbV>7YO&8+vFE}_k*KB(`E=<h(*+ceWhC(2HFv$Z_>oTJVK6&$rWsO*yaFcYPS0MRpYwy+aP^~=
n=g9S%499uzz|XPUL`~8%nFxY*J!CrReV>bu+e*2A_x5HoqyelXP0$ICw)+LQ9j9a`s%d%rtN8HOB{BRyjw@<nYZ?*fBNA;u3mpXsfz~~YP%gP
9sGKu$07HY-<Lu6#^!>@ADOg=bM5Z$bW-jlrM`6bMb_{-kdfzyPxP~hB8&&>mW;fD4fhVrk0WR|T|Y3<jL!Yf&CPE%n(v>Q{W`qljITUpfR;;v
PG1g*DSC0c_0}&-P22<Tju`U(LV{GoPZD|%tU+Vf)M+(SJzqam#NEUYddu0!<PP^htM6LC7k0YbzQQREumzhh>hs~@RNr@CDho`KQR!iN1X>T7
^d7CklE$37OrmtV{^fzYE8{;rzOk8q7s0ob)E%26Zfr7grhN1dJ)h^sX!q5h79ZAiar3bCHOXk5^IAf@kmCkSX8-vBpT-A`yp9R#*fsIo0IDIr
S|9qdTsb8k`}7xkjSGG875L4&LogOXHo=Er#eR0Acyb~C&?t09PHwp$lX^Zf<(=;k9UJOkaftQSWx#>OerIE4T|0u`c;)3->sV>2?g*+VLV60K
buO~5{;ljx;nbg4HcN}SyC2><cyw7=F^w(T#(U-idQIP1#hvb2|5-^bQ~A(L$52!lgI5*bIf~?l9R0uD|ED{|0^5I5<8+{L#02>S2T@||^CsuT
lk61#D`UBRbIe)mDc4i@YWBN3j)sHG-}so^DO-z>vaVWP=XZ~=TKQ-{`(Sm^U0px;PP=+L;zCETo+|_@BVu2TjAD9QPdS3%hf}8FDRgg4huZKw
CaCB1ECOn4<>tU3>^W_AnMHu7x$0W0x2ei^Y^s{9Z~4QK--O0?wR@;`wj-sAR@iy^6!Q#Nf#UK|GaYQmIyE*kYASu2+mmuWX6e*O1?*MUaBPn<
pg2?E*^Z&xSGmDPO9occ^`eaf6O(Y7qa#;r*U|Dc7tL^qL?D}yWiPP=^Q2V65sxipM&HqQ7l!$DdntyNl74ZJF0n^sZ^j`D@G@=Z_;1e(uXPss
TZDzIP{m}U+8j~vpJ&l<NAZHqdy>gq;PwY*xhZbD&UOWD_=BuWXPL?CrLL$E<*?}}MO7VYL9u`#HAz8%bvdI(lqNKvxn|k3Gh$8LdS=Gs7VKc$
bpehA!Q1`ahx8|B{GoEEePAuevHBt2j&Y@tA_%ugP*Mq2zH`u(uOATvRoj3?`KSuBC4|Exn}Mf;TD84%7L=O^xE5Wgq|lUnz&A0l+anxPZdIUd
*I_2GDz5;q%qyM+5m^gt9~LT4irsecxz|s>Jf&vAdqyp+U?m0GzUH<OgduzI0js2V+WL%Hec9E!C{y9JJW`t=ka3H9TqIeumQ|GwVj#4ISaO)k
s0ZMDapS()UTLXSErohp3s&`5gDa}~MhT+SM^Zi0vGJ&|-INCET~Z5>k&%1}#n6^d9gCN?Qq=-AYdERUG!bVLa}w?emh8R#t#^!;dZFjZbVJUF
equtY=vKTVE~mqAm^~P9Sf@s`LlLE}pz!P5m6PFvB6B-8kP;kPkgH5^9h>p?I<nG$@9pf~?H%jw;AoJSQ&^*zu5Xtlx|NOP<*8+xS$}RQH^wbc
GxqvLRmQ&NjLZeXw(b;-C?8wBz^r?lB+@5`s^J05tgE=^&Rm`y@j;;O^ql?lgyeF|TppflI4na`Qx1C23Obdj|7_8wZ+lO+jE;w9ll)vyaj~f$
6q@9Fwi~~-29LWa^axfT(t6AAivb18d~3HJYl)e*(JLGC%%8sM^qw7n$fl4e6^_V}Qy%-J86j+hgL?A3s$@%Ix^cT^PBA+E)M7P$OK66>?u`+(
ZZaO7Fb5~coI0RY{PyP6Gr3Dsu-W8M=|#!nEH2&GtvpgzlZeD)qAQ>sRw+G-1?LDQ6(natt=wgyIW>QpIKpBNxpJ4jN1>>t%PRP4Ti&lalvHQj
!OaYZg^F3-w6)5LxW4eAsg{fNjeJ%<UE4OXS_8Oe+(ERa2iy4{z0t|HIfsUz-6h9)?O6{zr|v-NY46O)AQe{Uu*!y7IIgw}R!P}dv}`<7qsqPY
Kv%b)c5qLL$OUl-<(tknRjqteqev-An>vX9!Y5yvyLkOSpPe5Z^=}C(s~7**VkMsIZ1&_woc{k<d;3?w&b|Edk2}qjoz19-2S??53dasS2eYD#
4N~|guXr!1J=ct5^9CS130>K#w!ZZ!x|3dvjaKeRxjiG1N}ze9LgV>jyF*vdD42=1fwryvUZz|`x{Iro@9(m!j~;&bs~;>Z+@kE(QPo7-HpNyc
6wu^ba9BQ732-4!2`K1HS-$?TRfSe?2Zsz1nq~k+pDi6*Nz{!Nhbtv7$gzz+RRw@!L8zCS%C`L6y!re<#2LaHHTpOi-#E&Uic(FfB_&JS^5ze-
KVGli@@u)SQaMgjh5n}@#g%w#WF413tg6-;mUF{X!>(b=WGJiet#qm%r<(!LsvDWI&6*l;V<A8n)#)MCAO0c!=_#i<jk%BMbFf+IZPz*#Gvh3F
Y*V$oq*f0;kT!lx;yG7o)N{eaO|n7RPaY>W7hAbP&N?=3lqmUS$C{$Jd=$N(-!t@F@*1sBL8%`SKlu61e|^7spf+tM<+m{PM*8^P+U|o}4`+0Q
PG!_MS-i?^-OjZ)VtTcH$!Vk_XG<Vo{_i=^Fg7$SqfMNDsL~t#&Dsxc3ymRLQ*yU$7VgWxcfow^)aRa^_P~JF%5-Oaw_|)diyjc`T1)$lhYJNI
YgO~VxObdSk{zVCnTyw=ow(AxQz1Vn5Bb$Ig~mph(Dr3US6h9-?JTrSOi|uN)DacU2$URwuwym3jU)Mof4{Z6Rj$79$rp|~?Glm6(JM4#BD0Pm
4d+yjs4Qm7pzF%KW5hdGs@T;aTu#Ndxtb2Qh0B<Nq9M$r0#qf6F7;X%i?ApWR2Fp3iE^uZj8wX4p-i=8fF5VzT7^@{ubE^gx~y@OZJn9&ff2pK
s<&tu#LyFz>aNk2vG)bEUaF$j7Ha8B5}+^Zl=jJS=ERx2+HLduEWDTOt3(t4SX%!adhYb)Pez<ZJx})C99BxQEz`hxyO(Q7v#CUz6>|_DZx0$Z
1{t62Z13p{yG^o6l@&~_(-j1MRwK6x22FrVwrWk_5bL!7DJ1Fomu^rB+W>DPf$L|k4i8<>n#RMTuP&G!12%YuNik3bef^cQmeb>m$v>dim7Cb%
X3hbN21xF|<O%}~m;Vw%jx=*-lcG<ml&Y}4pdyb;LXmA~bTS!QwMaS=H((7+S?e-}I?+oKfu2gsi;R}l(ZR8y)39IH_H?QKtWLtzycnQ{kj|ey
b6racnB+#=M!VkS@}4`c_cKOGF4(mw?He`B>lpXUU|?vF@4^Pqs&VPG)-Z|~m4P!1>+cq1&w}6!69$(=mHWL^Io4|NMpZ-y${Qrkv?-gz)j)xQ
P9Kmvbw*Ghnf}VlhCq75*ZP;>UO{7%4v5u%+AXASZ<fEUX?|FRm>2vDi4Hx;9nxb4-RCB4Vc&RBX?-QoiT~Pg0JZ1IE#(T@2zJw26hfw_jdn-l
&M`2kB)3>{UnF;xOiQ8YK8+_ir}JNk!*?Ei(|S(It2YzBe(y#g_JvQIgZ^MsR=Bl&{OGug(Bnr{DwDPp`oF2Xb8iUS!YJ6Aw24V;+&>zg0>h@A
`z!j!PipG)SihL821dODmTc}Yp8-g9QWeiD(2bI%L=s)V)1mnOz!Q|(g$NziNtdIk&3L*!<bKY$_>d}fquBpP!Fw=Ea@|*+X(}tTD$9Fsp7*xj
Yu_*pbi;ds1VND^WhggVX=7$*N2>`0CN^dxcD0IK&1hB(QS>4S5FTit8|~fm-j?^?SNg1U+xiAK;(yOMzjNc>JFxS`C+!>cX6N3I_YWX8lDz*O
UR^1b|BSE+11Mm(7&t>nZ^2Usk9)kqzEPXqGS^sD!>{2rVq=@Atw2)y#&-7b<Mo+phF1ULx<1R4YVg3%B8QCme6wsyl_HIVP-$c=-k4i6V4u)X
wpf1oAD_5U%Voi4Ra#xm^X~E6OvcfSp%voK=PsH?-ZJWPWQ&_^r-w|r#cuu76OTXEXTLBwcz*P$?ZeFHyRFn}mf2dh9Rgb<2id)cM_50#H=-Pk
!Y8QJW!DKy0CNsO`n_MMV@sU+9h*TH&VISA#2#DO1I+Cc*gz8dLM?pa7(I7pTU$)zzbb!HEN8zGd3LqD(*8f!m;Xm*_YPSUnDuM$`rcUd-uBUc
<Pq5LgChmLD`qnc$Ob;RfnPuJF>Z%x^3<z~I$YbpCnS~m*YRv5n~deTg9IC~t21Z9bn|O}ltzcn!?>a1QZaNtHi>f3j5B0lqp3PoY+hR~Z8j!8
CVF@^_TUS-nXXk2ew29lvumxWrXsLM^$j)wmJY}+vwOeMTqW~5YkRj<zwhQlCeKNeZ+_*&)dwp{`Ra$v{xNu?a{O^SCYO7b2NP)SgZojPl4H4D
!WJTd`N6KZ>2blNwCtHd^A1+sNFCn2Uhdu77mknac4}O!n%yns86myO+~F(tzHaXBd|rtsYWLFnS8GSf)K##ZMt*nY{y$yGK{7*&i@wE-Qa$Kg
>y~fqrAm}E`s3VC59ycX*)j8M<3JM|jjvi4OsrY2!rkH1_A)Er2r~D)VK;9eINtjFt(1v;Zzl>y)2S|R$wzM+PxepZC;pHavbD;Gxjj5z%7`pD
7@9GSPczj|4zWV{(+Ir--)xHOwPUPLHwC}+```d<C^Eyw`csoBmMp0NncsG-^_H^nyl7R1G>mG%YJB`Bzx?%2zWOh}dG|*fFe4VYI^E`e_Tb9W
8unj=$t#EO<N#)Ud%@O~uu3Jj4NmISATb4+GE%W>*O<&Y2w^cD?LfR9*lOo>!;YY^dT73~E^U2SYO^rANoOOHVT1LE-<*+wh#X6{8ldLWFCYAW
SN=Y6W4|iPP|$5)TBja`2G%(-e@WGpy&v6I31GK)wTwiq#wONGt13;oKdfsQ{D)2`kF3v9&F6=H_Hn{2sBU24s5EEjOU*o<o4nwB<#BX$7VI>S
7l@0NCshQbQYx{%iAQejfu;k>i4o<g>3N~zJA<*IQiT84Pigh7J^j6#NgQ@-AQnr@NVmqN6gpyE{j5;gNISZ{iwnm=gm*0fzRSKu`F9~KZX3l;
+aL>YpwnX`NBJ9HC+uNzKzF0fM8)%RMH)T2ch`zkaW^Jt0&Yzo(GvdrdHnTv-kd%A#Ofe0{Vf5W_qvRbZ5EmDSB0|dbj9f(^IZASwGsNiKW6@w
!H{lT#F3M>`R~_|XQ1VOE;nh5*l|pUeYyom<q149tA+_0tSVB``1Usfqks5{`T3I<FUymEqUj7%)kG2<dLm#K_<Bk|-DYj{nbTc)BVXR$ZAdHL
#g5m)m2=8@in{1>OfUAvo+$kKV|G2(T>jT3a;K;Vh7oYQ_2mOf3}mlDhLoxA^&q@p7p9@HM9lTuOf(uK3f9_gPcrH5|1w72%%Ot<0_+XH1pzj*
YXS;%73_|5+xpo3yEBa_%RKMAHay+FuAB0N50XQ_+uvEpe*N`Nw=>Gn$SVeNZoWKsik2Ef_@~-*A~YU8F@>o)W^bo`<97c2Ye(&(b>ove_=bA?
KRjC3i9)^s=O`na58|ZJBedfd-7({BBnIF65a-cg-(u(u+tj5w43^d#H+=ZMs>QPVC3TGc`lpW=Xyoug_aA=Si8TjyKU|L8O+xoRl&)O!_v3D7
2M)2>B0n?inpKi~XL7_kbvc}FuM4^O7Q1(QqXT`eHsozqi&w_Agl@Ke+N@DuiJ9Z){@`1Gz?t^J-msAc<<&35wPjo8qk66oxpmzMYE{n~A(R`9
{9WJRUcnmIB4x|K_<8Tdg(o@%eNsZ>{`(&1z3uix^*P@H#~#tF<-8xCERdH5F7JyHxM;<6H}sp9Ve;~~0d)eQh;dusRo8tgr*UIr#;ry!R5oiJ
{)L-A`x8+ZNPhWh_S#Poy<nK#{_Gmq8N#Z>)oi3*d~j2`_w#8DH8?u-o$vc938VgCGyL9Nzc6%G9P>Gz;k+Wq<E8pUOXc#pHR$&*j5h7|_OY$5
EAM?jeEZd%E9V?_gA<n__bGb&T>I-QrNWN$;q5WzU}90Huct?=#qeQGrCyx0m@jYvQ@K1I|6G$>Db<gpA$!faySr7%9BwW@{J%zOw@R!3hj#hD
-H+TsC?@30)C^T-Dyu(Jd~u|=*xyiV%7x?R012x%Cj8fboX$KT@~e*K6@y@LZjImlBBxOI^S`^Z<WUrdLpwRmhFUXcrI~gs4C}^0{-ukns`OT0
hJ%)N?)~!J)AOe+F{)en;bm;mV0r%V;DH%Yf>3rbnXW!Kh+n(Qv}XNw?IciY-`Z7^R^w~(He3mZmI<!8^b7HN9<OL2%~dDiGdM}J)%n`z$B}pc
pWEfFC#raWFa+l<<@0i^O@4fGjt1AG^_~{#KXc;r{AsvCO3#7r!Tvv%J1SSSGrv*A!vZ*R+FF1;KmH2+CENGUza&z1^r^>Z2Ks?PO-lO+>S0m&
pnh<xTUiGl^OJMU9raee@3Pmr%G4R~nX^+rIHNOuL((WepBOCZ+Y#X9{?l)4y<}MTyzIC*seN+FVt@JdbF=brpyl%dc8uokOE0|q+*21VoxLji
#y8FVj(bd7|K>S*TKAdSF~ZU|odG458pB_VeB)oh)Mt0u(+5w$*VL7T;j<I#R}bDp-7Vc1Xbuc}{LktC>{9(Z3WbtYq|VtH)7+&6;~*_|G-qD+
Ykx0VHY^_oUYS2{p9M#Z-wm8Ur(bk-CRR4@><Q(gn<t(g9KYO6WC-_*a`=>R8EZ}T)i|gHLp$le`#a*^p}Qdq=(wTOo!c&|?SLUJ8ySsp#?kU=
a=Ak1C+6CgRc)CxcFWA*2+?mw2gc~Z0ih-CKJhKrllHu&HLof=H}BDV75aGQ#~;6(zQME{VB4!p=A<F-G*R*YYA<{Dlk89SV1~VHUwEt*Kw~B~
HF4m!w*bO5Vxs*W%H26S{_3m5a%45ty}dg2`H{99drCPe<ZN}<R(9~5**=7Z<7%1L3>JhZ^zrt6t)ogH!GZ(lOl*cvr{?Dyc3`i;UoTzj7!#=9
)HT<dPV3HNz%km5j$7Jy3kNR0QE7MTaEW0Qyr!MRv`!M8R&lnMrQ}gW3^YT?f|ASgIlw5Hts`V`PBl2ND0ZlC1Bq`fN-I0d*?jcS0IVJDK&S&!
+xo{x_-eM5tk^99)MA$ele)nntDM^mk1gUefBMqMI~Uk^BGiQ)YDit&6p0qBDOm9;z*LPp+5(YdxV9_{sWjc>da#D<G~xAfJ4#NVCd-7z?EfJi
|FA<efRXX4x}_f?@{9cfBz=%Hbr$E2dZ!LHw>~~R`jFt1RypsqGNxktIYv6MU<~@l3vDQ~RJFpGs;)PU;6|%LMiTX-wzWZ@mC189dzBT;T=IMi
+Wds*l-ZgFzY<N-S`slJ9v$_c->MLe8Y_?_W$5+P3^{YWW|nUz0<dbRPyW_hT>uog)wSBaLZw7i_RB>r9h`RxPrD97-Znr|-ja6Cbm?W^@4aUI
rnPDa8M~y9pn0K<SoIwvOO=;fvLs$`)-D979xpb*jjt(o<A-Ah<iO(D>6t&9m7aR65ej(+|H=#vo*c3}rGui-h!c|Dj(7}(9%l<_lnZ<w=UEEj
&b+N^I1vG?0crl+?|*mT#TOXi+hq@6uw~Hae3}~XPN#GnH1f=>rf(tkut4KO8+8cE(+}F@3SnLsjL8=EkR96Z`Qr0R&z0Nd8FLT(0E&FTChO5?
wGz<|ICngwU+NzF3LdQ?o|a8j>VoW=fj(-Qt7WyOE(-yXHTE>V8l<Yj!k8)6QPrMwa3QZK21Gj~uc)DlQoov365<%jqInW5E&jod|Mh<jJl;HR
WU4hwvJUeUM{6;I1!*Ma4CFHoua?V6`yHlPT^3%*aN}R>o5@f!@d8_zR|FcO1w&H?fFpwmA#}x_2`Yj;!V6NA8tfWiG{Bs((|o^R8OiEeVy~w3
CF?>d+2|g_v7xw1mmUqU7g3FgiZp$U8jm&FOIm!ZQC<Z?cZl%~Sd-`!$Tnnd;XBUZ9nkSb&#9C_ZNI2?;{s*^9cJ)FcUasc*%Dx+3z1~%Sm8ww
kTloOLUwfDeuN2V8x)8`Ewp*Uns{Q;#0$+<#-zf*qxJ;eJpn4mC20#$f2ndT)BfA>$tz6I=~H(^>}5q2gHGH*r}vJmcl5uv!q5M#^9+=`)!sa`
?Z>=bq>b5qGpNtd>Qq}?V71#({q)`V#KdSzA4u|#1=({(gQYR6IkNZVRMHJMdo+NYsAFjs8J>i$^WHBA!xfW~I4B8x%Cl-C$r#lxkJqbReQMX8
*Y=kL0*RWNy>Q!><JdCbkF&&_G2xiL3ppZ1?t!ma>o+k+82}U|l9baq4XFhQdFehmW3(wEi)DIYqg&Nf39&?1j?+t@<||4wfGS`MX!N9{nqyr9
CP*sk+r~Z<%!TymfJ1=WJkFXJyVluKJvG=iwm2g?Fu;YFrsdt8t1Pi$^-9~tJ%p411*{bd7^hMN@tVQxHBA(2vel@m@}6M-LV|Ur+P#!8wNhJ4
-B=e^Gux$(+=4of=0iU$Gu9m5R5fy{L)yx#{62m-FlusMo|<@JP&;Vrj2Ca0x<s_y=rkg>=Q&^&x2h!_+pwycF->hr#bi&pZDR6A)?uvB-6Xo4
S*NOGn8Aa6ouE<!(MqXk^!LLi5Nq0YoQ<?<h%bwR)e-bze2Fkwxhe;CaLRR96Kf3F^=NF6tTpuz3U{dW3Y0s%<`xr653Ywyl&PvUq26Lkz!)z<
Csj7NZnbUH`}=$o=f3kw$nOxM+lsS=wd#p>*Ny8PqNwh+RS~tT$EpMhfyjKSxZkXaBRai7j7AP@bX`-VQm~uq*<F~5+We;}h%vNutzyULr3Lb^
Lgpz|0)bWKU4^IYVrj=*tUUeX>oCmM5xbcaT@?me$>#J<3S+%iJ*f1Q*Iw;^{X3>-zNNT*EARasto7b`@Wt`XtWEAx!oj1gu@Z;@7|2ld23RzP
#`{_Y2P^k9n8#LGU+>U6&303*&bDBJ=;B5$SsO7Yt#UMEyz!6%8b^(VLF)n40eUW;?hS@31tK#DHZDQzfJX|bGFIyvFbR#mw1A#7bn@M<Kv8y+
86nP`K-d%KR@S%+Z1D`%+$`NEEZK~+zerLf>awHvYz8y&Z!b}mCODS?pk_wsS2(x!u%F5g+A=4eb{a#ly>xZH{k5-SL+d>^UZc8z+}i5xpyevs
E5${qWI?hF8=vO(9&v@m?w0Tw3K=47u~%NJU4Cg~{maDn4DngDGfRLtC=QO8+x0Gq@-y?m-F$xM`px#{aXi(s)sN0vjnp;xMdTxeKeT8-M6!7;
!C@1k8|vUfS%EDbMd(4+kgopC)4cg4?`HFV$|TN*P>hyviOB*%hfp>GvenU?NS3Xodg0^yEn#CyPB*Gq3>@jUM?n&YRJG~Fy}3AERRvZ`@=8P<
dTzXLTH77LbSJ3VfSME$@A2mA7m3+RhML-dWC<miHJZ>0Zv!T}IHPV>yD*)tk*&Av`DY2iI8xARmA(>3gU5+?Cf0^5eN)P-GXZX1Gxx&dp_iVm
*InvTjf);>jp|Yrd&kpq0$m|C?Y{xJS4m&5Giu$s*hL!QGrI-D*T<5*uP2X75mom2aQT%fWnvDtgAz&;icnMREt!<~ijW)vgj8y%g_w!7QKP4f
PA_cy=4AQFV0_1Zp))%BsMiC+ILSp#iB(r`M8DSi;)AuXy5FlG!CHk4+MJs(NFUSTA=i;vzg>KI=Hd(d#A&dL;!l0IoH|d@Lum{}s*M4xjZWD_
ZN3BKmLIMiKWX@)k?6RcFJ2A`MkJkUQpGi087M^#IiX55RAc?;8@*hauTo<(DTVTIw~Rj=(+n7;++jf-J?|m8di|-_`%b?a=w|3A|NPr}{Ovgq
^E~}{wHIosbn9(zA}Pg}Q|_ljRyQ1r9)2``@nJ`Y@=8i?-HsET?Iqne9Kur-i*9S|598#Yvhv1`3GLr_$fl2$M-8)23gwZGx5wr+O%vr+Pd{PQ
pFat=tL?)jy3x}R`l{DT<Qv=BD*h4%80v?yRp9(-PZ4OS3p4-zf5yk3_4<%E$F^N!W@qW95An0IW@(u`Iq!id{hi@nmi6C0a76z3bLr+4yxV|K
AbMa`w-PPm4W$ZCY#o|Vc+Kj16tU7n;@nVH%+iA@OZ+~;Q6qTCaQ@OIQdtla`uOF!gxbkuvLWrNR3tJ5Iy7r4dQz?AR@T^GPcxNd+&%x!Pd?bH
{x0Uaw|&b!X9OUMa94z8r9+xupH`c+Y)m!YhY<G4!!!`z+iQ{g7~g0_kG!`^bLay=lhX<fymoVL+-_()=_O4YHiIUW{*l?K&^?JObeQc5m_-m4
gA)M1(?7oCH@D7sDmZrNq)V>YbyM@fu=h@wxH6?ZG?1)DvEc`h9OGO1vfixHn>?moJB-s$_Y?l}8$zEL4IzG!SJlj>hKQlNaebQbT?`Pm0UI`M
s{;L5dibF<UzLC!<Jgd;o?SsLHH4~Kd|l%tU^Cbt5f|ec6{uq8PnO-IwW05Ajq-Pv(Nwl0fD(ZCNS=aEP#L`0<QY{_#n)kVo5noOAwy}XUw;mj
p8y@t&RSvMVaMLcdzv|aP_`=P{Gtu;kT#i{?%#}}cjcjX2TZ?~$W5dtwe}tq+=;j|VH(f4rR#m+yVKZam8>_|VrE(Qs9t!798Npo<oH2~2bojk
4x%Nx!$AcR45hZwgo{>}+sOw}yG1mDtf18phhQwH$SltEAcGze1#_u4*oUK(RNOcD?1y2zF+K0Y8$X=wy>^k?VM2*cuc_nxdb`!7mb9QsUrU!<
3C5XeSGT&QLt5cvjcQb8df9z8w3|dzWhF!7I&(K<W45!g>lv}N*vv4lPNK&tijY?|sT$?NHvFoxzLn#G#S_K+Je3`^b2^pA3L2Ef8xA<#fM`YM
R{~~yc0By#6Hnl8zi9m48^(VbQms3WlViF{E46=czdO-%<38)4#<}P(k6IxISYhMNd2c)1#{?S=Cuv7~FxuYAo4LA<7nFGBLG<?Ll{J~;7Hxrv
N&mF}<ihZxd1m4wsc5Kb>UjM+Y-p;;`*QwHi`Z|Cp-l01H`;1$=lWY;7lUUzx<DKl<mKwd-AXy7sx~FI5(5r-?;;;039iQ~9hl-($8|$Jk)pG=
w}17uNuje1$;o@D=0jt)%-3$0V(aB4@q<J>-QC^q{`MG)qtynpo-UNOQJT)^*uxE&WRnk$O2pD8#af~%W&2<saFvG)*i6{b%nK~RXSW-kjrS9`
@3IfSeB{{xtF3JubU($bxAWDnbI%h^nFpLuSFY}oW%{_>-H}gs+>`X=8Jb44WCm-bbu<`;EIo6B%0gWJc=PCi+)kIGzoE#z{IRLF1FEiR)sNut
aJk)~a*4g@=GN-nRcX;pKWh-j2WwcXoQZEo-haiV^Xc?jlUOA`q70v9nf?FtSFfIVed-6#Ua<Sx3LbsYg_enYXZLD5d%JWsmOIL)RvUeTe{gI*
nZi9vyU}|XJGl8XZJm3BfovC3);42D-JQ>_W!M~2yRTv&c<^MYJhi`(C2Lux);R8VsO=sXt?T0wrHs=Cq#c8iLM*kvn_f+TxhBEzmiD^l&L;(w
sg~}(^C#c=cdxzpAAk7FN59!ke+=Hcc3&!z@ou7;u{J<sx0$CnfZEwOzIJcvy<cKox}nMv`Z}Ftmsye2E0xYsrje@U+i<&a!l-d%TGXApyAKP8
H?U5%v3gw3+`WmxvbqzAAq_T5mTQFTFgnJ|Km`;vA+zWCntP^q4Dv93T*~1&`sCO^u+Kd-c-q9G7LavV`d%Fu-qEzi*FP%@)_}{!5NV|bU~s3A
-qB%?`+=v=J^$AL?b2&dKRR|%(;tFS<mqn%-P+1Qnk_-Fx@*+)a<|t@1iG7T0_5x!K1tQ92Iq*<UvC&p)^ONx9>Q^}*4H>JvzslAhIsv(K2(JV
!y?)d)rq>-q%lp7n9vEI`Y9|j_#m-%Cg5MdIZ$_hfDjK>BFj7V^)<ZGtXU;RA=EY$%r{jg%??ng*Bex;5S0ZzQ0if{S_c}rhI&xNHuQsLNN=og
D13sqIompmK9t<ubEsBGx#QtAppJ3b6jeZMsf0~;Z=xm!xbP_^VPwJi!MSNYV5jb??W~Ryni*<kS1eDWk}<~&!6+q)$sE0%ONmfd2==;c1nW9g
kh_0ya(o(Q1)Uk-#{HN+rpMg!xn9(JGl^@|<~ljqT_2lJ&tkx4DgO}!A@p$V^J{8He%#N)vNVWPyP=LSr7DwycHc>$qv}IvwVG){bILmR;+qsT
xwf+4xr~GQYNiz`5q6_Tc%&=c2}UTzx{)#^m<rxlJ}Zm{YuB0@19-ZZ%7T<~k6Zq&d_%QDKQ{7o@bFrC+UFzkyiWVf$r`D;fA2H)oO$SE|0%b%
&q23bQG+oaZ2wD({CiV=$Ki_&j6JYv(z#1%ulH~`WUvO$2T$~=SklZ(Z>g2u9aCET8~8u}esrv98P1-1=1c&o=!z(-AC`K)e~!W{VCQ(`aWC+&
wQ}{VNdAv(MXbXV??q3&?!G*UKGV2&Oy^L>-UjGr!~E%q2>YwV*poG9e|IJaEI!s6hjaeQ?`)4c|3N06SI+;jFA#B*n>poA9smA9^!#>x<mGQY
L&i(d^6CEG$r<d$@7KS*&tKrapetVv^*{Xsb(L&ngF}n|`tIJ%En${(hbXlJ*Z2ANM~E9Cf$er>jiA!8X8U;2ouyjc{TEJR=T#kTZOi-I#i0Sd
k7<X;4<_-HH}c!c-oa7c5iV>EU$TS)2c`G^;oOmyC;cFZgtdtiw&ULZ7ytEtY%SG$I#o6vusXTB6JLKgx$uasFx=GltwH!CxP6CT>KdS;qub~8
1c&Is`JmZaJ3re$@HhrLjAy<Z_=}g=*=8QFGv-^lY;}iu;+5XtK6^v8b;4O539pHrWBCN~*&6)YpKl)Y9ke`;O}-j*`Qb2LbMPCZpH!(0Y4fXL
54KewC_pgrlZWJIdzCn3G!1ZFa{KPDm*14)sl-9lUkN%U1D-LZrW$1Yz6T!1L2k8I!$}e4cA3L{g%pjnC%e5Yv=JFH1aIG(8bm`zu~BZI;RT8>
R?;iUI9x9S(dc>&`?vd1W+5-pB-41wsx~cs*6DH#>N>?_dPm9G?oP=yX|+34IlN~@dt6MDZzx!j#|)OMXbKeK=kQxOM-sC&dn20s^5<Sb_g8;5
Xu!~77VAVPAjoIZ1FCgfqyp|o?pBuDB1z)DDXwjrBeuP4b<zUu{Th;ci>lJ3)ojw7#spj`x?k41hjfo>FJS7`Z5(fbTCR2xwMd%Uk=&y7Vm4}Q
Q^)mMiptMiavdJx^*B~38AYAD5Jx!r0M->Ea*thqs5@~fTO4JG4O+kqArR_83BDsEmt)I&Ot1gRb8iv6TiryY5(LzA!(Elqo<&dz)wQ#E!!Xu=
>ZOS`WCg^nDet6w{oPv4E=p!btBwD+C4*-O03lm1SvXK@+BMD`$ZB0=!Jg{uzR>7exn3sqb>GmL;pZ-AySO0gSdEbU_;y`J!fsRH{#Ri_IQ^Xk
L|Z<{Mzebx9lDWjA;3B?+5xYn5~agRuY`x6)~qsee4|4&n(C19;2+}`{A{JPy?^Zkuh$>Kaf{S5g`l7yHh=y(v<6~Tqs8T0d*4=Wdli#6n}$=Q
LZ>)?AGo@eQriSU>maBi%e1!3RRF3SXO23h-REYjM|Y1ErNOs6kcb*!pI78jzRUrZavH5d={nxgKy{Z?){S^1Cqq{@m96!iFLtl2SEC6zuCd`_
w7DzTY7&$#0R$Zo^Oo{Xx5zYW8oADr4jJn)WkZvJBq)dEdWb5F2@~AAweDSGy>2T*N5=|DQW^P!8`Zl>&2D<6nkDnqVz!oJx;3;`M4;Z*gGMgF
^?Sord9w~{ahAEU)6NvU2U0LXFE@~I&Q((78i}r_*aUR4pTRgwyRB21?ba5i$%36~tM#eStm_ExAZ2y?Ii@G5jWTG~6R{eZ?%IEKyiafVJ=PN3
Icy>zGMcIN2#hd{s~v)R_f{^Rg(D3~<l0LucA-hHJbaKUF&mi>^$26JrqNP~E4*N$OAhyWeL{fs10Zft^LY)LINC+)k+R-e+PfX?@+|^%;nkIL
caQd6nV0LtUKisQ^+ydBf(0O#7IMV?hCy9620p)Ek2clI1-T}JC0ZBb^g^_nIw&6>9Q?y?BDdG{8D>CWsG}XSSR(i)LWxKT&}Gy69FaDixVLVE
HK*_uRF165`#E}dnJp-#qRNBl1CgB-%w|S)OQpOx;wW^3awQAPCY5X?G|e&@-T8r4tulH@6(==g?eeiYXdb4cajC^%aID@msoIc2sbtlMdx;%V
RfcWx-KLe{noP66l^D+i)GX^_<soa;&Y{HD-eAq&WQHH!ygnK*8Z+q4-$V{?fAsa%QX;q0r*2Og``9G<$^{zhPJXqYjhDgR^vhZ^Y}II(d2K$H
edT4#Ih!R?>0p&WK4GR?y>1R`G)AiA^-TUl?PdwBwBsEVGBwE68y=+g-B3_54A2~SD|Wl*<*Zn%&{aheAO7M-l^8uydmtiKBM_l_;PJ4!_`mfZ
ZQZo70LDg)fMv=So_C!dOG<x?4L@IW3<>UuHa*hq5UrIoP&VrY{)D=49_nx<Xa0~{tEOYSnePosFLhJIZu{WMffp3NP7=AyKj8{M+S3Q`FYAY#
Y%SCWX2t^aQ~rQVjqD?XotoF!sg0UV->{&~j9zO$omBTq1#7@~E}l2G+ebc&xEy&b;CS`y#UGA-=T!cyo<Jctt|tlP#d8Cf3#2P|=Ww7Pkkv-=
%PiH?Ob48{z)KO+K#8x0keV+M4Lhrq<C_;nhihShN<|Rpq}g5G{_yKqw{C??eCbM`q5bBpIo-<U_mXS(ZVn@$np#x$9EZ2_awN^tIdMNWH0M*U
t)y?PKH`3#_0-zN;gk0nK)3k6|M;%MsSDIBUbLdq4OI@C&G)ZY_R6Y~N_t1&dt|Y1oO|+*8^GAT$jwhade<dE7AqIuTp>%U230NBsf`j}e^^N`
ZIe6kg;{U(Yj&2_AZ@OhIm!a<u11P(Cpb&E(823HBW{P|ZZ+Mi%Su4ip(?dlrn<DYw*K(y!+qIqpPZ9w&7$6kDRz@n6)Pqbjil=wnEb0v6;tKg
)Yz#Lv(I)X%veP1@HnhSsfbE%B;Kv=raBK)jnxOM&3shsDxKT6V|tBl>bvs>NhG<rC`9B((aVwDR3j6q9}~%xcBHjeg+)nMfj?X+)pG5CL)xx<
ma!-_Qc<?Tb9!%E@P1=x@VuAvQx@;sIG!g&zEWuyB1n~y>t|wpdIeMMN_|#;yz<E10M1ZrZd3|ii{-s{Wq?U{>+KeTcleZv`?p^-Jr@PBQC+W~
h#L*58KAYxG!j|##?}`VufcJCvQQI~beb$Mka%eDXcItL?8a@FzgN;O8g=Kxr$s@nOaIdD#C9KUj5{l$T~%fH+qI=aTi+dO)!1IGsmMXk_~{_-
5%az7`{hj+-xyNF+mWno>YRV!1myBK^_T+qlMnX&7^YH%mcPu1ls@#>YYSFeqjpS_N3%Idut;EsFs$!xXSbS>qgei-XVey7>XtXkR14PX0`*dy
bLjScl~QsOL{utNTR*OAHLy&#_L_xEhL2h?bxGJ>rdpehxo34K+{~5|HBy!s^Jg_Z79cfxRjmpQJI26LMK8n0ks8kdr$%RrJ9}25Cs%q1Njv&I
9*fncYO}d=t<=DEC=RG`sBxUOY-hI**w&5B;~3cX1pSQ3g4#1oF~u=JMTT@%2_@=`N_6$fb3?-uKIqbn%8E$E@>-2J!b%3yh8jgG2&OB68bh~@
)ODbQplKpNX&-aT|8_vavAnufk3|9)ODn9F_K32=sSuscaLPg%JRql44+)ZK(cK5nL9MWg_2F>>68h7vYCW|$iNi>hM3ebRkIUBUD3-xSheEV;
xX*0R<0@jv2D|5dzSBDO=s-{8m0k~SRhttX`jUgZJi%o9U(2;#J&wLJsb>|e$cTAKCMoiOCRJNC`$mTAB^e)986RK+hHy&>iewv37AGNHNE@Dd
a_qDPYBDxu;H5!v$T3sy({VwY&P}E*SoaWnt{}{2^cOW6(8L-v&UslfrecShOhG*&<65swWU!`W?`oZT=ZN{aGq|kb0w^Q!$0aI~(Rvxa4uti+
a*JYsWI3}&E507hW9g1v4}%1y)7nBlYhQ2B#6pO0oXCTcPt)%qvg^so!3$O<na(x_$-|e=_K$iQimqF6Gtg|T?6kvU7Cpy~xXh?oZ|@6B0w+QF
J_j{6@94=58|(@DhkvMD(+1K&lG3Zrb4MYH4(jzxt;bRZ(TX|&Kv%5SIv9?sK+xCnkG~GhOeZH0jf6w^&~#wZl&|mJVz5F#d?08Jl0s;)b%k==
=IC4H-+#*RH>Z?897R#rlM9-;@D5OfPAuw19j}C=edgL1Px22+XDwq+rS4q-6NEWOWI0!P?RGLA&8C(P<qk?UuKe!)XBk3U6*Td!qqhPZFD)o9
II2squ*vV%RP>&tSM~$2@v^vDXeFb&%vt4O23#uXAU9@=Knq??MKqS5Hf%mM)Iny3n%myv;jp@S1UFldLfhH>p4<^C@F;nB-)#`hZH)iy_Cfkq
%TkKdjl*XCX40zF<ae&NXr>ELFQZ?9+{eyCZFhhBAE~XleeL2z`!BuWsfnlY#dH0mu2AASQcyjFSYm!4_-6menc5;%9Bnn8?2-GaZGJyu-TJtG
?Oo{88*p(OxG?S6X5<vK5J1mPY|iRG$wpFj;Q%Cdc$d+B+149qrNj0f7hRp4d?{9R1CXXu01lq@im`t2@P(O>^2(6%noh?gIE*s28f&jk;Qz~F
?LWVT{@&ZBzkJ0z^Qf)09un8S*y(9g@BNCu*L<{PC9L2ub?rlElaAnt)n2!{`}RrjuTRz=Ke0EWCUf*bm{x=DvF5Mh7yI4f%5waX#jC6I*~#Rz
+VJ#+TP&2inSC%~kM5^9Y+rVUUN{~w+_2zv$?KVwSG+mVD`s~JJNahPe%>6ghDU%@O}jL!{lIC^hT4baVi^$5iMiaWzVfN-{>tW2uFzDeA9o4(
TQT(QgLIHTWBKy)qksO*CuM{Cw*FjFGu9s}h5KsTwR?ecYD81tTTR=n)Wr*PQn=yjV_oNT`j?GaTsYR9ve-R>*^Bh4$`<IOUGgJ({@!P)eX?S6
JSCe|Aq~j#0-80|H`bEx-(7lt@6===<X_{L52VL~99PxJ)jrl>9%&?Cox7G$NtClwG8WoX*s&j4Bh9IyQLn>8p7r%jK0P=PA_7B@#V)gvCMVB?
JbqaKM;3^nc1Vl$4ZS&|H}uKXQ9Ig$25HZ8ggXE3%X2>+OMSHMh4zhTOma<s<FvGY-~0b=iglx72XaAL%glwh-=sWd0OGg~rgVD_yL#R_Y{P}P
K4i2#QBW}(j)57Y_6=0(qrBB2Cv4H>0_(-Z$~COGe0J6;jx*#+<+;e-Q*Of~mbXqzrGY$!9mhZaklg<)ac}^UEL77?MR8?zK|`Ieb_^?AP(gIZ
o!!8CvitRK*}J6GVC~u6!oZMIqo3+i`)x{Kg4g@T0E5k8Pif>`Ia-$ftM%$f?ljwJBIcfRqFi4Op7O;~o@7IP|EK>Ny?uL`xCG8mGX5atBC!E<
$XDyCA-7tFNz%sbA;qK0{pEX0#oZOxR_8HUtN&6?QoSUUt&KnFpLF%xDAXA+vr%o|{t^A&Jt^LT*|_#G$ZOD8E)QQ0xfBF)EIw7)Om$OeJk?nU
YmZ{PFzI;&z+)%_W=cPJ@$LWVjaTL_Jl}RM_-3Jk&eO%1>SovL9`|K=*Zx%g3OPx8s+_j03V=rU!$&l=Z$3&D9T`#=>wPI+`(^BRpMCu4@mfB<
s;(~`1jo>GPYf^4*iIDrRwGL6*J6<8?%wuZ|0vuXS7)le-pXjLho<)Q;s(>ab%Y=oJ~EsNGgUt+<y3voH7FW4X>y$KNF#|Hr2(n(f!a!qB)vRF
flc*3aYS2>I`!=RNGX4?nLj8tt}#E_-@kfrMETqkw?E5Oiy$IriiusKUY`b(tm>&?zu~1fUVL)?yTNCM^QPEdNmS8zQ0u=CG8(1_^HxLEuN&N~
k#M6%G+ePSof~pOfC@JiZP&56y3^p#B2$x=K8KRJ$>xu`kz(mEd1=z^9vFx@yDfyZURyRZFy_?=Jj>-64?!D=d!w8hIX!&(^hM9fr>B6Xdz;0(
pS}7YPY3_#F9Uz^)agHX=CA+u@u~9*TamTZ=w9Y99W=uZsF?yag+7%TI=CuNX@VnCryGN7^HYm{`;6=Ccy!@EnEL@XZ8E<&Ar_x6U9w0O%b=Yg
Ftv8!-#I27x}ZUq$Zfp4CSAW`WB={zH!*o!T%Yaku!i{FfMj61RLQUHB&pTxdhJ*-xlE_D*5@3Vw#X6tt<97NuD7y}y4vKk$uB>RO7<wB-n(}f
OEhgIKuhi>qngd7QBK0yVJCIx%MvO@(Do+WP&NQOHcZ^euw5fkBiitvLE67TnYZD<iFRHS?+SE}88+%C2grdl{V!XvK}`uA?OZ&)J1A_O<UgDJ
?mLcvAt7shqi1eZ5^Iz|fG<_6FHUG)LeIQrntCqm8hnC^o+I9CO}KQ+Yng4G4m3Xg=ffzC#K5qy6shAD1O|(RvfNZ!L1Yj0b_eE=;b%nk^Y-zO
0UJec=Ub&Xc^M39F()t_o-q|TQ%I$<yH3tc1P6x~`)lv~{7NO2YK<_^(pUK@92^+{BWoWM%v3rzwV}($VHKFu^CY0f^)o|=+Th+zp!)z0i55~@
?W^H>9O?Me(<+@h0@<qMG^eSy#+wy?=A>O)UESg#bFrkhS}HE9!ZQ2awjJphlp}GsO=nt7{j<=>TUp2Jxb;bF!BgHFh*)R3k4=5nr;my(->5*&
B6FIE9N)XWWBoB3X2(Y#Akr;^+R?R-yN8F}&reGtis%N;dM5uAQgtnkXHSJ%#glZ|n>z!e>uxzl8%%eS|Jcda1gW!n<sUlhy^_$hIi#VH`uHGy
rOp$hgW`Z?+A-bb>?+&i;HCf6GW@O4G;TZozr9FA){ZgBu7OX_+jK(NH)tCj_WfZo-N-+v|0an-+f*q9YyqJogK>qdf6ce=S@`<_^xlAwddXfG
%+!k1)o?sHTW?L6udAiq0q_eSRdK>`qS<OLMf5PefOX8qtc??&nGuJcj<S`!9dEH0vkpNXto1|YdN`dyH^o6ghKz8*jkiOej!(aP-2BB=12t)a
8pfSMuQxGIFv?CfS=8jWGdoSCTNLPohN*-c-r)aAbI%{=bdLa^ZGt_je$+9o(uZ+?%ne2hix2BK4{uW1Emq_VUV^a8Ethmc-ORCGD>u5(mSj*}
$E;Fcs4y-zu^vl8T|%cYrimNo`UABlb^3`1*1-Gn=B?)KIAz)>n=(@SiU!Utc+2xH9-;VHw^XdCp=lBMmWVzlj0hcPfwYjFmZ6ND1t~|*q41A{
bN~v&JyXlgqF}v^=w(i6qg&wdXGZS*#9b8)BldL3q)kdtmhB#K8-VAr9{!CKKHn-X=~MgW8h>PPUuj(XN^DU^a6@fP$vvzp;AF_|7}&)PNrGt5
t9y`o18o+Hsb->`-%Bi|U17Tjp?V9)-Idb&#pUA=vUFHl-aFdtREX-7+%l^}z(dluYt`H)JvZOTe4yW0*FNl)=;m<^m4RQ{dcW?qf9HU~&IAcO
$M*h6k#Yd4h#u8OsB}}mo40A&?yX8rrgN>fHH9!b0djEm`Id+u6{#J}d}s~IeVC3Pl593ZGhwwuW{!7fbV8#m#PaG}j3zkKTsmS2FpZG4j-b{6
;d9Tsre`1JrRvn>o>}SwIdSAtx2RIij=^=P(SX)=IP2^w0@GAFm98@I2vIjT8NMAa#A;nho>4ajO82eD8|5U}fSBCXz443I;W3ZaE=9;hwYd*<
gbrWPRfrDP$JiVj$%4`Q2VLl}ovW+jhme{JqoB}WkwiDPE&>^hBSvLC-?gQ=7}riYXjTQ$CM92kWvOS;94HV&BudfUEunp<(QY@W-FES~#<8l;
@|_MrTd-no<L5s|%MqX440O}3P7bsB_UpN3p>CQPIWuA&)fx}Bm`2-KO(e9|e!~zdwP}LZYb4rsFS6V%x4@jCnvT`Q@=kx^o=)7(3tXbv%^6BN
5Q}A(uGd>PN(Hi1VH_^AtalIOISjy+SVZZ+$Qt2plW)t7X1!!pI)-+|JQspyt)*_#iuVCp9a4xICVas3P;36l>1R(bULLhiDqE@BhZ`v}Q)s{>
D;Z;4gK@QCB`5Y7U6oS3rW4iD;NqM1fDId;clF9_@n}>%Uh~;*B^l!|;%k*PEtOJRv$_2$%)#pnrR8pkIc(8fmZHk)ObwE-{o&8wZSGn^f-!r1
ROl|@y=Xg|%v9@~-fo+=sBCW3$Jm9#G#3hwB5|}5;RuyI9`*B;=LbNrnyY0^GT7&?&1(}1xqXvwegmktKK=QBhg>cA2o>X{K;T3Np5^O}vB`et
Xvknj792s@+Yj~kgRrY!f4VJ99%Y#9eTmBG5zwl(0u2@V?&{7#lUQ!F5;TD8wLFdhN)f0;8l_Cx090d<%-y(O@)!o6?sIC3l9p85%e=LQNVsqh
MA%?$d*ZY*=;c+~UD$<W0Yn5_7T5TQ)oC5~QT7*m-bu(CY+|OWQPqrhz*s?cHH#rw&$+s4Q<FAVy9*WB?pEW2VR<y%HEBOQoH!=tJ=IvX#1Q3@
sAkX7kv>-=Vv-6%c0<v{S?Eb+C`5-(3GE$(S+Z9OcB@utstA=JSv{apNLNZ3OTS))_GnB{*M~<IRHlKKMmz;OS3KMg;0~&d+7;Gv_@(;?M&;5p
>GpfwhGNIAF2NS2g(GE*$rR^NlOA`I&<K^AqYBzexs^*qdHVc?iN0?$P2fvFh#6ul)+i$2ZcJlSsr?e!L#*bS$#z+)oSGt>zLY~7Z|vUXI(uwS
QRga}Y7>FX6fM;=)p0I~6yC3u$}}_BdZa%{Z4Ia-e-Q2qjw^wMr|p9?7S`>cbdS0@szz3F@n-wxj4``X=TZdFfwe;#Wl|zXSr8N(Y`Prt+pajY
s~T<RcxSI5Vp^I!D6F=~q76A_Ttf(}NA&0~V_zv&1ViObJaw!s9>#7SA0!f+hpl?&VXp?dH5C-P-pev}1L8T$EafZ!Xg%Bds#MSz6arCKQ#CcC
bEnjt;adRI2N2lXvjZX2?%>L=_{RkmAZapmlc-V!H6X}Etex*RW04IF3HxctHC@<)dJS`kA3e^mTDlt4vkxCTgjPc*Z5_1ZZ4{1=b)hcZq!Du<
2(>Z%%oD=s<L!C~hh28U6SJxcmTD5la_s`OeMwz^p`&JDbP=;mylfG)9O?FCzhoZNRk?#tuIeJLE;h%st?$ZffE8e7Ha0gi{P962Pv`w&!|?>A
K8w~LSwsPZI~B#pPlyeBAS&9*6|`D{#9^g3@O{bgm~lTRnR#$TUEaN+0-06iu#GF&z@wqL*LT(uy-LefxmVjgkVa*DkW})ZjaRGpGlkjF)_%{J
NJmz%f~bMoB=3}m%r1fYaO2(sF?)O%DP>yaWD-bc(|lLdJ1VkT)8o_nmt@WB`Pz<7%mEmg+N8{GgL7wT_h?52=&CTko5_L*2G10K+_+goo2WO(
Sf@+i90M3OcZhDs*<=QMeP!8cLeD?T8v0OemFC;OvVKyitNTw(7RhCkQ6xcdt(_G$cG1!glY){;Nn6Ql-d&L|YPEFB>KV1VW+$vx2g*WPittm#
<JD-sQ>8jxpdRJ*wd}pdb`GQ#B{j7X&927;S;SDFXb;;ueuvRUfg^pM;G6Rf>D&uG&e`mxtNCWVeGn1&R5jm;wg?h35vY}hwlnz(lp_muA86r?
y+&KBJGj!>x(({(<5E18EEn>}eUz>NDI(!L4{?t?Cyn`p8J)?{XY03HO04A~Pr8kTN}$NVEkF~-Tc$7sGY&{Cxy-6!Lz9LwJ*1Ezdy2cLg-v?N
pEZtn!m4SJk;F{5BW=@N(GYG9^fQzF96hHYYH^{dCb70wN&}q7s2s+F`(=~Rir0lgPX?{iQ<qHrf9+D>)K(=MkqxdvyEv&18=OI{$m4))fOKr1
!HUm*SEn69diV&2b2E3!HXAkS(^(L$nx*w-$(q|k%12VQ<8e90L;hg@fSssz8}VYYQ+~n}vpm;PN_MfZT!xAYsS<eoKnC^-JW#LheX!R^6|l@c
54E%o?P2^lwsq9VN7axG)7st$;vmh_e1R^d3F=V>^!jJ(K~phwxKk@7-cf~pRw&K+OKbp%^X61Z5}j($=p8UPM%@Mk5r(Gl-gyb0wl(8ax0bEt
j&hwqp0L&{hP+)=<HtN$bO%(8VyzbI)EG3D<K)y%w=LioCj}M|dtqqQ92%7LXP)h!Z(}|ithtu16n<NZ#n_#OZTH@dG+w-&Zro?6w-)`gede<R
6W&ug`%lgp``?gHy-~`rT2WI#S_h+#ZHx<k>vT^!>eN!fg0Pgy{<i$VYGqwXB#HZy*f<>NE={C=K7IG^iFk?3UtN!v$A-D5ro1B_5xup)mVB74
uke)w%;Kc3QLi1D_O3?VOiFN#$%KnG4fdlKKWAL>t$g)`+7+o={(ewxL*e$Egx7={+7d3&IIl+Fyd;hjU~!(Lt*Wy6la{Jsa=6-=-FR!~+IFF}
0xxm--@%2BluC^M?C;PMAK|ZQJCn&(u2JkWKSuXI<yF6Fc-+E`c}~3+zR4FCtrPdM8l7dq>A^hVK@oxbvX?FcGuQbnOE3I6X}>mnV!LNQX3f#&
d@+5mLpmKkEwJY4s4rOeiUeFwR~#yHaKEY^ne~mc@Zn14UM~k#<Ao+utsZ~N<^JZ7>$J{=HD+uhE&@Z*hZ(RCQ#QYPc2xEKH=hkpJac|=aKdxq
m2Wz?9=?0H{YfEy`#sF<5jzN1u(sM8tGQxwcm95@&|07Tp6~peqw0o3=cu=gZ?IqsaXvlHH|bmTqrWfaBfd}tvsUk%e<^63{EPlG!8<8ZYPIV&
#!1(cmNF%Zz_I$Lzqs<F&HW05#y)As4ks!%zx?9UwcO^W)h16GHDF*shC=09I&A$0nE<6q#lASQyRzMFM21_CYCSrXc&L~)o%QVhPr-XPNphbD
nrW-Dy!YO=_ubPy)8h?1KoA5#P!cJLvMWj_zju2PcL>DpMXdI2H*Qy_lL%5LdLsfPVFs812IG6$_q4Ar?|oHPRaRwH`n=W`$lo9N=KDNPMn;Z~
OblN73U-;MNA>q3yWL_38dIWE=gi8TGr_yY!1~!Uac!_$so-WEJ?6HVl-br#J~xhhc4n$qlDNzAV8J|R_M^+jF>%arHywGxjGQo|EB9e_UW#c+
x)T;Uy+(#_cC<(9_2TK^71ylwN7jRk6129%b}F$mF75I2yt3J{v{DVxh8)qi-mAzYfNr;(KiG3<n-E$sJi0Sw%FK;b=X|yyn~zaL1`Fu9<ZM5K
oi6Exu@kj>?Cb@bYk5&KItCo{Il0EQnEULXzPRzlJ8$=YN<aW%(LzDjv}<En+-g0IboXdM^jZ|o5p8<*Iq1A2o6qTqh`FKB{x6=^TSL0?km0Mt
_2<U%o}mEOBIIv55QDr$B$m7!Ds8+zB2?R4tedwm6~DFb>gP^2+|On4*`j&~SW{j8xLRm$t{;8=$ro(0+8;N;0IG;5q*wfXy}rzhjV+-DmoMf@
s-NVTji=2f!kdhg$q=5_sudO)ub8s3TI!QmpC$amh*FyA%8!wBzOH@gJz#3>P;@QN%Ev-GMw@`Ccd3Q<J}<@ZfBNl>D*du|WSaB&o!q=RB&dJS
TX89@6Bwv86l8@#A;ZVFv++WM!rbrkZ~Q#@qSI4V%v6i{2g4z?Ln}BfmfnDZ(i&^TU&$49{hXH9t1i9imwTQ$H%C_4BTB4m=JzON{#UndebBwN
yZ6rzEB|oo_=maDf5f+2j`M4I&*NgNSv?W#$h%6hC8^?scmQJFk=do!y8Jg^*>+w!IoKo%pWbKIEMN?&!+m+cjL0C$!*zj3=+wPd<o`NYoajsR
isM9ftw8r<k^1A?=KHY$v2V1wxk@lrzzq7yKOF9!A5%?Sers&(PcZcvDb$^Q(pwJwD1xltx!>jYik18AR9YGzjm6g?OF?MNd4=XOQGS4zh~Pws
2#z%*3tdl2_GQ<U^bB`aN#)jen9}|rbzUZGgxN;n+_!UYu6%4}sql!io|n{7jp;i_)rYItEt>iyC6*$kXihVEZbU1*aLstKo6+Qs3B0>9tNBg+
5c(yrh7;bj3Z0pm%KY=6d4J<e-i+RsSK8jxb(u-ql*^g-j;eoy7A#G6hG+R7r{JU1L7Q|-oO93+WPAMvy}#P(CRm^FS54OP+P%qFpQ|Jb4sQ;R
A20$&6j-I5`h*#*oRpuI`45k*l{x{*`{~Wik3aq*zjm`>w+}O6t)cKm&wTfNngGntjH?E}l)rV=(>F_V$(D(K_$_!^qok!vp}UgaJMY%NvyYvl
9Cqp0pS`SWxkrR<`T1#GIXHcOa(Y(1kZzSR3D=(=cE-mx4-Z0t7Y7bW^{7xeVClU(@Wu|%&L?&Wb232+vVGIDiCQPNIMnO3b#|+9!QQW~3}Rc=
6}o<NZBEY_8B1VvQL664orUKd-JK}@gPWxeCrN~-nNib-re#sZj`LZMEUA=LH*=VZ(Ah>}T)FC_H*MNV86BFxG&A?|g-Nw!+9msv8yP>$eNh0O
JU9A1p&HGv+QzH`U6U5sd}h$-q7_E9bD;Qj%?UMdwc@0e#V@%yY6odP(O<v-gQlg**10TgU~p>xSX^hV<feWl*VW}r=Cn?dav2Ffo3jCry;_Iv
P(`fs;=Ev393`6iSFVn{{fyrW>ZTo;2}fL#BTR!8<)o8;0|-9cm8brP_-IwHlLTB8C9}Cb_YQV{xbtB|_CU|3v_2y?F@*$8>1P136h$)iKo1ud
Fr_r4GUf8W?ZOrv1zB_Z%Ci%TiwhhJDqT{CQ^d%KgFX6mt5b_-r}&ggaU>L*+Q+muf~fcOv?V4GKw^*C$)=7s6LeebIjnNJ=->W+Cp@v!4j-tE
ugt3L7D@52RLqo{#rPI&7ht01G-Kmlc{1V1R{3`3>o4oS?uK7uVXM8h^t1uT4?7cIYS>32y(7u|Lctu2<jTF?wQ3xRRJ!rbdrvxb*UL9vdEw&h
CI6hU46I4UnjR!$tt;z&LEaQcYh^mRo!e-u){u*MQ$img8o0_2YBp8L+0TSq9d^H{D}v>pskvV@?`#RO)d5BJQjE%|EG-Nxd|h7CgN>0Uu|sut
7@-e7*r}T8xTp|6cqAhD_?eKkR;o0*6q-t(=0kAr@t41Ddib-9)I2I1MJHa=&EKN_;QT*p^2*lXb~zQbXj411Us}d}Mt7T5!5#OuoX?sW7=<p3
sqO8-d<`QzMrC6E@Z-v|h#P^XVSl|Lwc5^FyWV<X{qOf2a3ixujb6P(;ayB`;l>(3c>MkYC49a5>vndeY(PDL%pT2Y$1op<4)=*JPSAb48tHUp
-3dKdV=lH{QMs-t_(*5i)Xt~-Y;0pK>>GabxbwC^?tJc;(psd|Y0msWV^WaSo!vvJy17?WZp9Ct^bS{ZE9+ruGN3KTUmccEm^xbPf12^B%wBbO
^nd;nSksIuj==fXmtM7M6fW0U%qDXlCyY9V9vm;FBZ-&(_zfX&K}O4m{Q{lx?*H;2D6c;Kc?S7Q?0BG>Fw>2_y3l&yH|o{-z!|Xy0NVa-Lf%{l
c>uH=*KMA{$|i~LM^gttLAritweWxbpe9tLZ3U$?UG+`+VW!ygrTb5OSEa^;`%vkgPP7E$JaCv~K|G&5V))w)_A0VhUcK8|9JslifBUKkQ|Wnl
wv(#^WUsqnjh$#mOvKqg&!R|K9jkLOMw!~5(Y-!=57SjBo)^%_^Hf=(ER9#0&T+o1DH)`n+`Ri)>k2HpaKafB2-d2}G_HSp)o~Kjj%JZgKeFFE
y&YrX9UH5%wgRY=1AOD3z5AFg#_RFHfoKvuWl0De4*O<qOkbD}YtJeigbkjt6=zg~W+I)GQlNd06XGg4!CJ5y!OuFLUbTI<y|s6;`_Y5uz18DQ
4KEF#DhWVkTD1t{VHq*mBUWQFNn7hsU7B+`CcV{fKKtF17$(bNdK8fPb=4y`(y=ScRJX6!)f`xj0*|pN4x9}i_BOiuA&F$1?ZO1)=K#!S^j>`J
(&Y8$p=m}l;s#X=PJ}s4Sbcp#ncrJ99$mi(NS@{^$KO4(`2Q&d*#m&B+w@koTss#K3pqfp)|FX903H~W-J!8F9uLx`xH=7WIdjOobZ(aV>IH+C
9l0tey?nk=>2%J8)uA+w@|Ur0_?-P4MHL66J}tC((q^AikUaM&KI+Wb!m8_wiVJUEivn!<-m18EpWn;qF=dAe%Af&9O2E^wBx;}Xx^3_5=D2xE
k@t5W<2QE!LBi&n<_c1$WCw>NkLWuBYZ^mZK@pM1oo4nDQ~NB_JRp^i4`5uTtJ<~2_^=5&lZ5}el02Rmbeq3;c<U$qqrQY6Jy$lVGFHu;;=qjx
A*0v7Fg3kM9cCJbCyCXk^%@`eY*+ivyPy<dv+9{m$A|)u0)oup@ONcMoD4BB4sKTXMBLV9F1```&1)|%z5G(&LN%_c)oyicb@wPmJt$V$*oW?^
euwWOrJDyEr;a(u@8pw`&VF*c8fI!^3sDG`dCyzzi<8iw_B1ZedzB&4N}{z@>J)xZ{bD6?8_%p2vI<2_Ypj}s+%R_}{4%-+W26fpqUc)jbpMqy
B%5y0Kl!Kk{`<TC_}+UPoGF|aOehSN2NybBgjd^x0R{Y`d!XSJ7EBsYHxaFtN(=&nV_8;v<yu1<JjiJ}2AvX7%Jy`%&&8v}y1!6LxxRisO&4(5
Ff>8VN$tz2RIalY+1<UpBOOK}N^bvP<JaHcZTGr&>bH9us00t$U8)C&XYb6y1_)Fm@%+xy$E)`*%&9JWE}nUI)?O?Op#xLTV05UjJ@ewI&0)Gw
kxT8`c50b({fEVoznKO4%IS#x+HQ5Eli2s}f@%IyBQPX*#{^h<I%G9a1~-!M^NViKJoNS(kAL+2ryp*UYYCZ37h>ne&ra&8CtX2?M|Sj98(Q%1
;LVSJeJ`4h?5*8y7Z0;7Cb!i{fAV1GNox0>PTW=v_PoJ5X!rEVKKme7&X*Ct?=>IC3pGlI)9s^ZPG;hf3!&ri3|}BLCN*Gw(hDFp9bg>+&N~+u
77R->VQA)xM$`=}pHKhG#@#2ss^7d7-+#ZR;r8Vp=22~Gi|J7Cezvlis^@bDJ3spTi~H%dLU9k1wWoMxtC%da9-~4zV&NoekOr!<0jV|_VZC$2
SxsTRs3G0yHRH)jsZ=iI8K()80<@G?vZ9QUks=8p9g`NwC=@PKEmPoSxfbQy9Nj$Clp9LbA|JjSvKM`P4A9X%eRyx}LWz3atn4tQ7TEFLnBe~H
A8`Pq2haZA3)e5sE>FCo9O#YEAV;a#WFOM%<cm|a^f6Mz5J08vP<n|B;XwB3pqT`CGN!B+ffBA66s$^u6(x+Z9}Z4BtSDNl)?x>EL&pNJY)a(;
utCpJ$k9cdL<!EMpI8i9S?e%MB-HvoEKQ<fGl-y*9VUK1U*v0v>=D4R8U-M?07_IP!z2`pl$B6j0}?O;+O=^7%4+~b(`wsfGDxQZ*a2b%IE4|S
I0Ud;PwI{Jcr{LGNuk|S!&wQ+dG#!!I+-z}1-7q5C$#gT<MkV%c^Rv!IGSQ{$<nkevPKAX_ZX!yNr6N|h0*8$mb3sUb}tLN9PqTkfPoUF)WqBL
mY^)G12tB;Xwt@P3=$rMyaOuEN+KGksmCxj22`2+XVm4B5qK~$RFpCXjXBLwVtANT_)to5sv$NDhQOeaYI#N&(2QMq`_1cDye6{5RT7~a7JkuI
EwO;M0a-C6tzkQ`T0|=<q+^ttExnF~Q_alqPM2E7Oqo=mOXrnnR8>J@<mg63T;alXi9CVIR+~b{rP76Us(QIX=)%%d7?qQoN}Vmt3`S8P;GP?r
pXyIK;ns|OL~8S1b|FlT5n4?}uhGfH51D3t$mEfPm4q6eNIyb9cqqRAKky#A;9)u4ChSr{gJ>*wh?fj3tHVf8E$GZj#2|HsW+wH^FPMj>85SuV
lbP(k&fW8x%Yw5}z8%9q$mKrJLprnjbSbG6TAA9en-)=(8=I4;eON#b^h@fenVfP<qf%-Ea=EA<NaWGfVQe$k(;(yOkauG8WaQ*dJ=qvnjO$s<
&~&v9y-zdH&+rF%3rbaT_dYs2ekbVm%{LvEFyTX3v5<w!yB?@q61yqLra_oSMvxW<cJtWF#^Gt1wy6o7TkshbdIKgRl~d>KSj+>XTne_ZT0FOx
F4u~^i)PrrXy7K7HKf!ExM9-8`PZ90BkgGO3d%?xW-2KQPqnP27FiPu4zgEfio)15XJ=yQ!H>2++TGo{fBViOeE^#9H7#(*sur-(+PDllmJ}nc
xB(iP2OO;RkR<J9MDS!KE}%6hla|&WM=7<=)z<-16FR(HWtQRo7&D|;8rDr<%Z?eFDioe{S=>QWVRAhtdAW3flvipSNp7nOl?IJ65X0M2hn}eU
4p%<&cvuBQ>xfLZsG~?NV|EQBLQQf?&T?KLy8V-Wsl3BL(x&p$9KD)dKWgFITRSx+n!<~0<AlOOd{;rZ6(>b`#c5rU2>>|NM!jYyTg3DX6{~W(
7KL<BO%2uaBHInCNPTD_5xqck9FzqVAi8Hjdf5^zmLycGfcIH|<mAzEy()8|)&OlcG?;uZDByZ=P-fB2Q?=TsH7XhoMTzC}d|7C=DjbB;JlDeM
hFPj`q8$l9`)z$xrZOw}4g!-#<v=An=uJ{anOydI7;n@;rK0Il6Poi%)eTqp49Oo1StQ(Gcd^+T*Gi@>;!1}~s7-h2qa52$mwKiBU4R#*7WC>l
MFeETN>iEH<ZwZM0|U?4<PgPkoRk+hjL}o5E~K~AB|=Zv6{~squA!NFkV~Sxna{@oB~k~;K`g41<*Ixi_euagE8^{Tsn1rb4wcLTsnvk02up<2
o}_Zfwb<T>q}WFarEH>?rq=H^20&|&Ypus3gIbPN)p-@J>d6FR%&6ZkaLtw>qB6_fJu3(856o=5rUx^+ewpU#YS7n5Evr1EwW=SHRh2>1+vV*A
f1!(LN7<g-*icx_0r|C|Ihk6j1wkGkyi-~&C@p2inx&#XGkU-@vSnH$MLWEWplay~mW?zz28&b!vpQG}DU>=5%5-o=#Ik$e(J!(3YHcJO4TfUe
%SR=+pZ7K|hE}$?T(cexPu|mbjHrS}IYiN*Y^s5aH!Ja45u94)r5D&fi5su9s-_|tGG!zq8`Pz415+aqWDOQ`ijCFr6gKu?@1$Elo^n{>VNn{1
aFvc(3gn{Acy3TjLNKt$0MV^>a%@~jvQeOrdH#)Mhd)tU``l0~TDlnn$=q<rCM_%d+{x>&Aa+kx=%`=1T(LVzYjs~`D7OnpE6PA>jZW^uBFBN>
z67}#e)DvqQMDT4Nr{g`P?dS$IDY-iy;<SW(e|3b2)CF@wRlJZ+k5Z)i=&`*cf>P*bYWT*)bf6FPEJ;dRKD9%c?D}r?xH|B)QS%+C~$edpI^KD
7jI7Z#+nrIXMZWV`rPU9WTT`n_N>-++&R?J8YJ7%_1E;d7nSN@5K(9tzD?KTCp+(*3?dnlDUj!e>v+f2eOhm*=}0%A9hPd$utL?r5Axr8*xWd9
p(xRc>8-)xX`fZZKttKUM4tQWS<AHk@HioF5w>E|sN9t8+4?>6qg;t`DhP~WdR?7m`mjb;YEOR<EkRn(jBl79o<ZGappiW*yQ9`_^e8`Rbar?Z
QEm?+PuDjShl$?DIoEz<(9gyVLqz{TP{A#m7FWwaEJJHK64|2NT&J*BhdTn&!9~9muWiBluBP;q*o*|kg^|_~56Z?h{>8D-EX|A21VLO>%IEO!
{itD5qSW@FI*=WqQsWu#^TT%YtXDIxxHx)hwKba)GzSj2!{ap|%DVYMST(R>SrO_}sMW-y^3}4~2y{QMMaw(KfHYM$8bL_XXl&NH1A0_oz;63q
q`uu#>AyPn?6tj=_cPlw@v6$|v55;~x)CVVDUxib=U2hN#`+=H^9JyAyKM4}=oJNg^%m_qb>#ro-i-peZqc`gvaadwm#wx}FE1<oQUz8hLVJWJ
FLSWjvUvtw_}!q@_<y_;Upst$ju!O<s%p_D^F6TBdL2aUy#|#}L}0RIP$M~HnZ7pKB`O0ZsYO~=Xav8w6rG!RO2_eeZK6+8Py#rv^D;xHlqu8N
6TLNY*^6CJWHvr;uMgV%S*(vfeX^PIG{CQTM<*}OedW2Q!favVgI@X*_~@||j($N3Y}~Kuc8#>)YE)`*VYR~-1koJUKKs{=Oa4z~B@>+7N2;ZC
s#i;sg4~X@83U{`DO5Ij!F@5I4yS7?HwPPc3fa$8Wi2gJ!4Z{WQ`fLOORwZ!s5G39|GVknVT;tF4SOy}bD5UUji|4LY|iV;fr-n@6D>FzDJ4%H
#zGjnzQ?p4W!jb22W29M5gDSMtf)>Mp=7tj7^~16!1irE_peSHjYi}cS;@$)vFg)Kqdcq|@CD$2Iq0J{7)K8YWM?pMbvsf5d~|nZkmus?a1oqY
5^*pkWGXVvxZP>-DJL~NnZ0UIhsTu+ihFsv!fn~zlT{lkH4ah>BZBXxIylrwope^pg?Bfake&!b1i7vNy1i~Mm&I)^UNYo^gQ{7I@S&jJYFq11
as9ET%Tm5sAy*$qcW}XSTqrly{bN&g+L_N&O}Z=M5>hZWVC%F~t@Zo#<|$urczg<;mpv_=9DZCVt?dauIffZ$DN_by);mbGRy1BZ0c{!o<?X9h
e_7kO@KUJGbXr2H!PUwRCR)bgTj|unabo3Ukcdw}W7lUi@;N(KO%q+JOGv^xLq``vsuKdpcvRV14%MrsRoaj(G$91EX4DYU>0f&*D60)8j_kZn
fpBT2uhM5kJBrVnG!RVoNCP{m3r=W;CWir)R~$ZeX)c^^8`zecE2!WOpC){%r+BSX521C2KRQg5nlw^RQ8h}LNbEmZ**M50^4eJV{Hcn2ecKJG
JT{~@RjZw&6I#MUWY3##f#no_bW+M2y(8QNSxXTeHge^8&IB6ALKGX;TWNmWLexUbI_+7#&T!uT>ZIe@w_mcn7OJEv2MN0`orxvurTrs&&RZs%
lnmx*7;4Kq`F3li3%4}VZXHp|)g~>o+Y|?og42`Khk)b>R7=Bn)@pN*@dJ(YxKjaARtodY9Nfy86p%5N?8wkkVtv@z7<<+^Y3z@`$PQoEE3$$K
cwRN3i+{EnOMTWBWoa2gxiNfL#c_b7*9S*|B>O<xi19u7)=o>4p0ZjYok=gvGzR#<p)?}K(L%HgCd!(A%{wEQokK#{CyX11l^ZrFE`eN<ZWV+P
dzEUnnD}W*K|<$rB|trewOp#upezXqh`b>x28y0TTO{gVS(aTt^BaTKhQy<F2Twg3G}(I2VM%L$PXqR5eIA*qv-|!h82Up}fi?S8xmg@!qGQWj
x-o-Mqp-9QGYVreQD^fAW|u^YN-H%rf>c0!{+aXO#b@^GIV)1n1p?CJgK7<?iQzhrv#`lBtTN7^H!fAPI|;VbQ=1biNwU;r#P+}`Wv9o0#fzi1
31zd2@VR*YFwTj(y+OEqVuoE9BIwuxlxf95+n~E()@iA66EXTA3c^x(g_SF-ayt(&Jqezmfvh0PrFxA!P;goG@)C4^>o|i2TA%5RZU$H$ud4&R
##s)(t*B|kOFp_yt$mW?%ZSNgs%QzJ+*4C|zl#}n^CPpGh1X;$iy>W8rXyX0-PNEbTYEJ{pfF{nBiEj_Do8cl(yLBEB8r$_*deu2g}yPE)|<{f
`;C`FuU>n08E6Y|Ak29d@XQxG`PGxvSmrc!1ayEkWZG=$;33mH`DIo2$q(9hyTx)}YH9~nN|r>1ASVRU)R2ocPJ)K+*O*)yE$=fMhj%r;qbUBV
#~?V|wFYFeN>f@H4&6sgpX)J-A{dNLbur~nHn5c~^kgFu``P}{{?<SW=zGJMA&aN$YBh~DXnN2r=m(=!Tz#7M!=00sv^?`s+d5#Khtx{)xNB)1
4_oR@s!jHzlRXD?Y*2Qomgvueb=(_4g-Ls7I51@QC(1Zk;tOKp$IAXgito@oKNf|jsGkM*8H0-TOGwQromtgDhD8?dLSnNBZJz+4x12ciyKiHy
Umsd-e$m{?)JTA0Q~_VeyKMj=Z%Mr%pC5;=TjpMcU}A@>td^`X;e(Q6#Q~9&Ov;Gax|%OZeudS(BZ>XXV9=INx@~};OxD&5pWiF>SEJ7w?bV9`
oBQ?kR5{kF#>5&6Ak||!Uag$U%qQ<MAAS2|CtqEOw&FYV<IhiS|0=Svu`8Xjxn#OG0rr?aF>QS`y!OTMVQ7wVSeIrisQNIa$tK_>Dd9Lb92hfv
VPrM5rkQPuP{62axyH~X@AOr-V{v8}GKVR3M^;61waVj~uoe|}_U_3OwLn9;S*&*rKn4=2etxgD-KUA4A0_VYZT{y^z>~5?mmW+rlTVLY5W=Wv
zADzF#jcj;%B?T8@zZE#K7M#&)DMa*{G)ph$^A$9Xt_$T3b;m=x<aYx1zMnnU;X&RX_os#`m>@ttW^yS5pcO|5Sm<rJwE1=)HC^p85sop${R&J
HULbO8qEQ~bm-i0uVyo_VWl2ZGmUnM0#J<>%ReF5R?c%)GvsZ3ervDMY;+Y!Zlf+_kY+|AQvfKBnERD}(VGIbsjeqPsUW)Jb{l$tedvtGz5GWa
IpI=|DdqC*T@+VqWcb0YJ;sa7#Ieajt0h$ot6<ZsnZbfsdq$hPb@Yciov8+nJ^97Q5>_h#a^Lx=Bxf6KVJCBRNT%_ArjTMhe&?`e&TE4aTf4><
n+QWX&r7>9g&y&Dhh<qczbWNujgt|shg3F62N(`jKm7QuW)o`T4Z$EAnuX;?9Z6`2@?Ze<S05Y-P$lSdlUj+|eVU?m;)#OlSlkqB)l#mQ8mral
_CN(q>Pp-Z#h9FRRr8TVQ4?w{A=#)kSX!&<@#3j(x#p*E$!K>a4UeiAsiN9uZ5XGl^kb`0n5j#9v7N0SrnL~K(|(VN>7mH^0NZAa#=uZpYg{d#
Nb6D&ZjV~c&kjr9xY$N*Ve|M9K4{+l(K{-idDem#|IwuAYS1lHg_8wb9#|zWZyuNUvb-KkA5l(4!)BJ)hey0;C$*?bqBKfQuvFL3B4H`fk#-MD
nr;G$CH9$*>&25!F<FQM7}v{0@kYr?O6~fx70!NTS`i4!G){Bh`|2>UIL!?-LcLdA?;hNjOOaNcpoFBHsnCNO(>)@$G<^tAp8E4qSv0d%tSalQ
(Y*$j#--&ZQKN~zs4-ap1_?sw)lj^xg0T_9G8=>gj(OadQQFitNr<AEiU!=i6#d9(l;}(VXQ)dRoiPI_m&+A|gqIjAJ#B?-kF=vQp9Qu%`B@L?
9?np*Y*##{I+DCeV^g4VkZ;g`(yDy@Hu;x6w5V3}47x1l)-&A6hKM4N87cu?k{<yD)0s|CXOvXYHkSu;{Yi-)ke@dW$+c2bi8N_=SqH06xsxcp
2KAMKQX9bhG;x8~eQPx_p-^}%+$2S-`aPZeSR<yWOJ62D0jtS$9_}C*W?@<~PV=^v_PStGAzLt1vzk_20fFhAmY`tljqLG$ls}+Fu-GZ~6ur8L
fDA05VV=<tVI}I+OM}-$g(5uCg~O<(oUM8V-I<B|Vtb>L&P>1H#Yo8l8@?dp+B?UUT3s9LI~?eOymaQ0RO_-DrM`Jkx@2lg-5SdPG^!*_cJTU{
pSWrfSSmqER|a2PlX<Q}bYCVHNLViMv8mm5=cqgNn$+GF6{%GG_DQspFS)EoxrbV1RIk8}Yg;CxRx$7Kj$Zj-`1xNaTHMt1&sR$S?MJsag2T7Z
%ty7M(OHycYG2^JnLukB^rsWqkexBSq;3Y7;Q%}|GNXLnRXJsHN1JL|)Mi<Jh@iRTT4W@ipZxF^n1%t(j8D^-%wh~ifnp2jofI<<)__O*Q!cst
0yn57)DBFSd04bXJa4L{8Z|qX4)7;dw&3d(=xqP&S!#@1_mLZCFL}mB0~frGg~fB2`J7Jgt~0hlr#Uz6o`yo!luvz8T%2LxPTTgsziqz$4Gw<6
t#|3<&dIMOY}vp2)7O9Dap8d56%FaCtZDw={pltwk^cD6&bkpfk=kZ7p|ML-m%0I^wpQnBqPq%X=O;8p)(KV>qvPYli$~Eut3;=T;cEg>GeZgg
kaNnCmerD*A4RvTo4@_LA^TOK(4Ue0F!{AfrGKQKH~4ZONlW${-~AqY`=4yvgz|{$`4RG=uD^7H<K{f@5U0X+E3QuWaM>ioN|m*`tKdOE`w)A1
YUIq<7T>sTA0JzIcEBukAd1veIe8*dIau9&f64q0l2~pp<)S0{;byZnyN8zgy1NIv|Ml-a@AE6g;1$V&sxmLhaDnt_Z+NH~8#ttCGAHV!NNO*Y
EtQ@mQkjhvxEM=|k6kN7BO($q@#NaoOQWwm!^*EIdZupPXKGfPo9|Wdy}d^F(va0=4Fm%rSZ}SltbAE3&lmArk6b&Ugg#wSs376tb}YFbFe&y$
)08I=%EeOd%IK4)m=7Fe6%OJlc;VX6RUS5(7u7y}u9VJkz2f>OAJ=yutQ>s&?VnN*c39FPL{~2Ezqh}A>p%YF`V!Uec5IEtZ_R|AsP=i)@$K*Y
<p27?k3Y*Euo>CTo;?pwp$Dw06mu@9t{a|fnr(a(3<Oj~9LZ9oQafr-Tozk_mpS5PsTFGpc5QLlWxn@$iA2bQ501K~f~6f!iQP&(mGCI!_Nn=U
_-b|kdv`Z~b@%A~&cWTXkov`LvinN*^YNO&{cHBgt&Ijz+qlP#g=F&=kb)Ud=|<dpF(G`z($TBJI=9_6dtID*#%6FdzabpBbY5c@z9a}nhcojw
gNW9}s{O>Tn3}mPuhXL8m}gfPd-(4fkx{8hlXyhpeXT(|ETBQ?v(7JXW%Yk`sdf^3ueKG-5N9_@Z(C9{jwrARmr}EY>5uWjUb0SZ7mmCrY@t~3
i%GBdx<zJos1Baoefr7Dw}1E#_e_+hBTanPRgx69-?O@w8@h`(oCVbs^1Mm#`DjMj)&h+CPWO)nlQCd-+!PtvieO;-WwVnz&bY@EL6`Qj)4!6D
<=$%xFR!hCc<a5Vt9_P`KN2hV+db}!HpcG9ttIBG`?34qz4P;T|KV5HXM7Uj_k;7Ho?bW6HP{w{%^KOu7im-`LvY5U0DSsWknkpm)7ShWZYWoJ
#Zop`FskJ^C6}_&9*MO96=QAMCR)}esUNjzFhbI(syG{9Z}s#{oh_WgNeyy3JJ50TJ8H3sw=t@x=+{i{-e}KK6@$C^N>i-_T^hAUt!7Uzpw!Ck
rLv@k8$g>RFwu5WRl89U7)f>OIonusV$pZW<WP$hbIoaB37l`bCU6gzVI>2<6H+u;kgHP$sgY*HLKmhKRgxQi>)GFb``^9bu+O1FYmv8@*3}`K
dFev<;*x^4Peyb><Dj^@6*zaKwlaDN*RwiRHXSf?Lu)&4uTg!-C!?Kcz($~I!DhH36i~U7L##@~M9-m<Mx#qttxh>zGg_ybOr@y0Q+o<QQ4YAq
APbryX=QG=l_fD=Pdi2oP6cEGp)obYl#!_k`I0XV&>(@=OJ5vkBJ4n;>8NcC&4TvR-jixsW!@i@T88CXow=gs)0Pf810fPvZFK70TDj|#zOvx#
KrgL~Bj>op09G^QR;pOfr_fZ-R1u&(Da>f)9k$KcY;k3$oDl1G8b|qND}1G+0V!|4uj3e`?F4H)DZp0NX~8uR+D=CvZPsr_YVIym?4*)7zBhZr
8gh5|w#Q@C+vQHL!*W_dnvevRW0gHA4H)!T?p`ug8hC>x^l<f>?xEP(O>RX*)sS!=jeYR?_w|7j22nXAx08?WN1i;y=J!=g(rMq=tTxck;`#i!
g@ajWbtCpf<rXF9uCLA4+QXX4Wazm`C4Xk7GW)Ig<dVbV`twng(?G?F`B?n=PIcxUehU4uAkCbS>eya>2vz2GnD_4q-;1~B?UJuJBZ=Mnm%nTu
c8XB>P9Up-gM&ZQ%P%$V`9=X{4(<+BWtXAw7yFQ+Ix{U@wik^~aN-&1ZwxW6A;Yj%--03E>|gxO-%j7CD9_Dy{1?5Jfa%5`Ui_PH&A#%=7-X9B
L9+09RHOTEf2ID<$M5{i;XV_7c}TW6I`Rgo+I>IqlQ^4b09D8}>4q1Bi_aYYe!6KWsQaq0Ry#9#c6r1s9b!wxvokN8K|+CbaB<o8{CRDCLKfJ)
w4@wDOT>eR?>?dYro-ux+WARhk_OMpI@eJ*bX?RbNNjeKz5jQqpT75tj~+isQMN9tdMuYFqWXyioz!omrvn!+UR!cxl{WsLQ>o*_(|qul5n%F_
;ER`sjfOv7B43%bSiWK!eqH?%O#%9JkbIC$Z%O~}^NF(mMSsR>@L?m`gDPx&^~^(^{bm>X@Pl9ch-8%4mO9QrFzhz_O0YRKhwY8%D^k<xhO2e5
m5+`FzkWae<5ff|c>a~V^skH|cTP6(Tev!hzu?h-^%>=b8DLl*L<r=?0xN#Lk~soUq!}_W&$%@qXq}l;1*|GeTLhqw(vi}GU6Z8=qlI;hr6r$5
#H2}S#II?vx8{vQKG@v2(9K=%t8O%lB}cMbn*B1d^!1(0tc8TN48mY|j%wfS_cHyJ<76RN0<=l7@$)vW|K%_DzyJN4@0>j|gH`$Mr;q>r#q@8C
S=8=c6l8v0Jxa?+C@APo$TZ-9YK%YgWPH?<DeH*Lpm(zKwHa(sH^c-eQoa&DFeyIP%7YgIawTv2<@Vv1`lOgorl=m%PMOsz7gb9)P)Qz={0jJ_
OOeIBK`mb^Mozx-C<R{p^eMBRDP_py-0nyE-h0v*cl@*B`mc{4j~!ikr9Y(bO}H)4$c%GnSV=blwk<`8!0*q87F@GxiKKW6$!!xEyHq)-$IbUy
f@RWoiGyzIzLQt|(PqY4%qD|(ktsS9|1^cS9g>a2U_a|n^g)=^=(?H@ANg?!@$y$_-$bHMW;;-qd9_<MC`Q81_|CrJU-A;#u#<wj24OF9-3Pri
4Z3vBXP*&Xnll*H-gWxq>2~z~HdS*}8s>z!+fcev{bqw>ULB-Zq<`PkjGtANE}3($1eG}9p4sYLQ<KVS=1gI=e<CRh1)s}Nds3g*x2C72+|OMh
S-QP(bbz6G@e~osRixhkUXJ_cPJd&>C@Hm41=lS_t!CanNhM;SR$&Y%Ag3Q}HzLM+q{ML*Z&!6q8JIclweUoj>!f?NVn+Z(xgf}Dh`q!OR3owy
SE$sr1BxhSc%CYY7}O+$HOiKNlgUnyJ5hE!g&+KoDkn>Y9?);ob*PD$$^}90H**!VcPJT}G6<t$t$sVBPW8}yF<qroJA)G<mTE9^%Sqc@tz={}
O^!UOvpr{jWf>6upS$bn`2Li$S1<7GUe|HIzZ!i&shdY-1G-md8gNU0OyT8B8<17NJi`wl#TiW9qtviiA@*9mW`zo-8$>H!0Zc0Uw69-m$z?1;
0T%IayBL?rH=F)W-0V`Q#l0$1aVqWg+$m}MOw)XH;>nhZ8DLQ87<Q{Iz9+ie2d!-3lnU#KFnPdu&6`$P8_uzq69S=DFU8<RqhG_9c1rnp9behk
C!@JOZQR-{cj#KH?P6FMtS2fu5ad3s_Q67F%-3#llmv68GW~w*aL1*Ar`)xp&2n>)sdf8!3edFZora7;*rMU-9VT+LRpC3E31z=aTO=k2FUe;b
Ai>zQ%2N4wsm3gmG=-*OIuvHwRXi@nz}jx3`SCF(b7&^bC_}rOj9#UqNDMaW2YwK27Vu)Rn%h1cBy_n4Z=ZW`dTa}9B$K<h9vwR|4ct!_8Ziaj
<pieN){bE=Eu>ARa&WIjb4p1%X>HU_BMNA>#r@-s)pn{C1$_&XaV)u|mSj~v(Q8Tz11=5%b*s7Jo!g3Ik|<e2!j-WlIZT*MRh_5p98)XD)wqJP
Qf79@A(5Dn>blwmX<x$PBEO+V2-_4`?KS+$u1%iy$@gggL1}2cb5MmeevQe8VJ1pMAWN+QCGVyOv4#n37|wRgvxlHrs$15t$c|toZnBTN=2a^7
ft?XGG6GH^7P-R8b9|-c2+~bnrsCsP6Qd7|YRgJW0|HKHdi?5(FMo6S+JalJ8=h)wA?C`L7kzL4jq0l}D+f8ZiW~BKsSl+WrO7{>N0oMScG6pM
TAY{E-rv%UG3j<+ZEUJtQ???EIF0^G*3-zcK$MzS3@JPqIX$oQE{5!|&St8OpUn}SURP(6^m_uRRF_I%UaIc5?^lwwvWw5oFPn7!AhTDq8@fJF
;|>9iap}omue7sIeDR>Xmyx<+4bdtN)ZmaAka|&SvZWnO>z{e*4-7fwQ$5z6VqmS^Df1fVeEykB;Y*W?-<XxF3D3pOj)88Q$w9G0&^VQ(O~<6F
;Yfw04dW1y8gC;UjNSO8<`60^F1qix7J4?iXD3edHqH$Vg(^)APj(@N8M8=xsd(gYbtC`uu*gl;DD9_@T@Cpd5SSuVBTM5!&y~Q`<q$1F^ng*V
P!szF`6FB^cr{Zr*lK0seaz*gdpTk6IGvAl>!_3-C@27FC-A<M(#nUZ`jd}77QsrfMRysjJ!py?eTq9LuN?vQ!p?lV^wae7@Z2*m)>2WvTM*8O
igw0@N_Dg5OjVgnw{O7s-WP|(XeuiJYll1dX_R{t7JJ(&%G<3HqPEfF;=Y1WF(zItYAi*kw0C2=|L<Q?<a0$rBtlY^i*2=VwhdNTO*e9Y8@g1g
T$6RMIY*7BB67UoGd5)sOCAHVMpv2#gOp-sSyoB>Y#NDtc^HC0MGx#*QKXb9wVc9;doy%7D)JSstky$xK7MF~3OiI7D`FQlD?V5yVO2d)OGz9-
3nBGtSq;Om)mn*d;Pq!9e8wyWn)&%s@i~?!2r?t0pl|-D37e#)VFxZd^p8lh@5M>1QSEeSxspaX8H975j8t{RhAeCI3yCI=cJkeyK5QtFL*3h^
Uf_(Vt%5;msXkbb;9#eCagsBQY4n&1#0ewQ<)vsVU)8~w#;j=ZsSevP_n3uw=~Y{KRNLB-m9p#WO;?P6*+2vRsVnNU&l<d@(Es}Cd~58R_JLgj
7JGhyV;FtCzpREqaje;~A|JC#BBe7taZd3PlPjaqeZJifsKC&2q^1m0)`JD*$yZ+K^E3*mIHpftn#SC)w9ukqpNO~9`7#hvJr|Oq?2LcL{o6l9
Z3)+0y?;{pX>RXV1z_&wpZvdxVozEfsQc#0p?M?Z^F5BBw?3~NTi@FGv6-W>8;&o9k?>{JMc<!H3S)nCozj&w&h_`6@G`!y5z_hM1`A8uxk);a
DG6sYw=jIedh#!kBX@3dZu7glW?QH%7n&d3{@G^qlkI<nBza?V$t9S(k{8}G-n(i#8tpB7W+%k;4?U`E$6AmrU?2TtAiHaqJ=*oG_7jChwk{nI
8daH^*35YcYtV-1%ZN?xE>HPavPGcLQJgVcnfjj=zLp}(RO_?5nR^G70rgV{{a>cP`LHKh|K8`|^Zj$7jiF{XluvwAx%BkMW0g!@Iw$98SD6vU
&Q32&jo(_XfoAz5Nb=}-b3QPBK6L%}(M6@`kZ6u)JpE{B;#KXXzaV<}onARPFt5O3kt)ZF&mGzO<qp?D*=A;9%p*@nMubr>HFWLvlXd%9u-2%T
8qw_W%jfK43xmA#54tAL>WS{*>Md3uhgLt-fH7WkZSApnKT;U>Pt^3WXm<ajU)_KA!`oX8wbZv1?pobTh>l8!Yw7-iGv6ZFZ~yGtbs((<)Lkd_
s_^HU#+36xf8COI{LZi6J!myFLmu~#&VfF!a7<jdqXyGg0>I9zXOBWX-i`J1t?11-nqy+MgLgh@ccgM&h~KVAxy)`fy757wdkpI>cU9dja!;43
J}X;GGthI0d{UQ1A#j(Mmc>?%vYGoQ`CdICWU#68=0Xmy?zPxzmBLf^A4gqts%Zx>=Pt;NX7fM`$=hC+7tYws+_>GkLyN*4b}SU==`DGiRWEVN
%6Km->f1oWRcjP$-FKS5dawU4|G59-N1sPBkUjPO9T#7jv9Lbbe)|Ba?zTIXfgkeq`*lgvXb}`OJemSM8D4#u>M<hF{34}4LqWPSl*L;cJWyRD
?IR9UB_%`tljd+=@KNn)B}pgRB1zD^zz{Jic|uyXqo(#nhzkn>9W4@M<90=NZx`H)poBpF@;jf$8Y^9OSJ>N3bU{g77Hz^@K6rN2KJG`1dc-lo
@AYQ6QVF8Oph0Tw<BG~a1I}uQMp7|ImKc1H_vx#4!0kK1Eo!@{gz0Y3*rx1-<D2(?P){bH)G?oLS`|-+ZMhKE*Albb(|yw&w?!w>u>e@?yYr=}
Jn<xdfNHu*wW0?fwh2Wi0X4~r!$2bLw8qeP`@z{j&8!~?xFBQ>qS>nARLza@Nr1uVd3lGq+EarPsQak2uPBCtSWwC6XUvoI#O>%wjy6DuCUKb1
c|`?5s4~EWp42MNvDJviGGKJ>OjnlNexT}Bh(xki*ieyYZ+_?A`oXwi0p2g~HK~D@0Tjt&j$}u*jR2mK^$KWjCc71Bu4$SXNk83|h+xg_Wij~n
9ccIG1bQptQtg+kR@l>&INeHpxQXi5qKPsgADcAz7erC)nT4ublW`;-4Req1=%cS({A~0aCv$-(`d@B`h97F@_&JAs%AuLCO2L!p8L;H2ko%oM
%(ZyP!_lLs63LVS_(W7=RYck3n*&pD3sT<|n8DFt9K6XFqpt4bC7Rk>NiY>+8Qpptd_u!{BZ0T{H+L&b6HL{)Srw}vTu?r|Zh!13$1f@lynJLr
f60aF6Tq+#G)&B!R897IEcUm7-K(B#P-fKIGQ9zC($t?<4Bqr~pHIurHE!x3?a4<`pSkYQ0<58eXY+rTvJWI?@bn>ZXh9clr?#Agid9NlIyMba
9$?ka+d3)W1zYl)<A<~A^nhs0FEkd!Ouo&Y<7-2upN|y#>!haBrPYIzfMOlW-fG7e6FqORZcr5}Heru%%kL)fkM5PCgfigA_{m@&NRLl7RVJc<
Dwn6D&nXE_HpxbGmFmI$Os8WbIHZXM+UG~y7=X)69i8^k?_JCMW*}mhkdACE7pdC5{QArvztnj}Jj>L+ie&Yw*xyc<e3%@MC^SOp`>V0i1b;DH
yJA7-CW?jo=aHu)m5RnurHs?9`gP}nn)7i1Snn7-1}5vQ|9v(0Rp-jLESp%FaLKd^f+GY%=kp@fV5<_3>a|E-HX;uAit5Qv_sj@(kd+)pKxdw7
oYV|$yu+5&C)*#H2mP?UFWmPy>G$^cv}w30z(&7qAgPWmHlA(Z=jW0y7{4<#IPuO#UH_W_@XZ%~6p5XCBo48CQDOEObaPmr;ARZ`tLDsikDh$W
D#`gvcb|TAD4md;pA?k_h%gV*1f#jUuS4$V)ZX^vp~T;hJbHTRYVgZS9Z%EHW>yE~hYDqBqGSXmaw)Zy+?UW5$!a^#ZIwLHw&bw972&a4?!i_A
nD^=4BE8GlRQwxn!@*f!JhI|c6fQ5ccufAv4D{TjBg5(!k@DHs_#}`w6#nUtwtu-#wrvJv#wXK79$vC<)DBBBLDd0WR=|tMxHCRgsJ3F`!B#__
RmiPy`H#O^x&D@Nq~Cnw<?5f>{;^)jKu)3sR$)a_Vj~b>uxw&U9I38UnDpl^-L^jSacyUW-tx~@b+i7P7l&?&CrrL!y!B~j8*ljEsBgS!w2kt%
iC)E}j4D)4KXv}9`o;4Z#Xtf-MKVtivjS);Xe?L(39SNZdz}OL@WH&bbUnCd9yFHZk1TliDJXm}b>@-H=Uob&TX;4!Yf_$ZJ@>ok_HOrb@2>vW
Qlj?asInGcQVx#~*K0c-^}b%3u@24WzggX!jrQwvUr8s8zc?81mTUbP<F@ha)mMuDVXE~lU&qCZBf6y8riYobl*Q<Zm>nnvKx4kAM^Km97}A-b
d9yVjQ(iI1IxVD9=snshDLVQsnrQ@$4A0n)%UVFX>|PrFoh$ZHR>fP-qpzRwm@M+C1!{PLmB5-}C9QhrNo8DTO`#S_K7~leY6x(`5N;sd${3aL
z23ups&P=;e?YcdJly==`$r}PvK-RPcv^;@?8#nqJ624q4tqJK`_vlN&lXZEC*@k>z7YLkY-@uv=d(S34-f0Ra4d^|CO~Dm+A(9s>Jxqhksa41
J+3VPV)}GN;V98=QKC7r$?Z%Taj;6_^?17&&G$;#?dTqTa$kM(q1A{!`cL<M*i8Hv5fEaf1XgNYMc$ZUhsO8Mc$QpCSLT+d?1)Ixbp?IMcr=pn
kU>7A&|BJu7U1^kGs;q`pU8J3m;=0%3MP*lOA_6Frm@4?6`h+8xeiUO9^+(cFN2pgGiUckxm?&Kot69nn|nC0JXQ9^0jH_73tD+}iz_}+L9^#=
7cV%}V~E3s{r?r+>607hec*94x*O<j0FC<wW`F?(gJVw4!8yp`h~gzulBFbaBFA<vyK3Xwyh>$XWUE%?+84W3TeWXeo786GBaR%~QEW?OB!v_u
&WIe&!8tG|2KRk6t_B)tpwW%)o%{#Si>H3i_w(lWs5ybI63g@LH{LLsZcN!mJnw$nch9NaXymq2XJ@(H!o4gEw1p}x1L$Hh+^BYonWNLqznNkP
-GkX#8RS@+^UwHqrRgnpeARfJAMAApXLYT#N4ARyGVOOwkI&A{$gmW=*RDPNI#vQp<x0Fs7CG7IufE)Q@$-E<7>REjJgx=nr1)sJNJQfX?J#3#
&Z$JY+ys758yd1prTbG?I(OM@Yl}LI)d4ysJ%#B*%`iUv!~c=6l>S-VWcNzRK~@Fe*V~maaV)Ag+L@TlouYH<*m<Pn78L*cd?G7+kKG;MgZ^O|
-+KOx@5UcIPw1)|Np8~(i*bdevDGD~r@DDzI|E(6@z+d$AS1RLGz`)}xZ-$Y%AiCq)*r2Rlnassu*IDwgP-OZ=h4GCi*XrLNiF6#BZjw+gGQQ(
o@Om<=`qsLXn1#_hE2e_yy6{L;usrp#xkf;-0!B88}uPa&X$mO$4`~FjaI!u#pD=7$8~bh+PfZwF(t%4KYkvOv|gTdH_6{TvGh;rZu#eb`|L3N
5Wo9YxNx!c)uC~{=-4^(1u#hZ#|X<o^`@9q!lKO7%&5`#zKBefI01X^LJtkgs@{V8cIn3*dD3%L;fnnO`R=gn#?3dX)QS$nru~6-E0x<P`bMrK
G8csJ9(QMKe9;1wO4*kg^Yo+VS^mwPQmNicra@y(UC7D1PHRfs`&GG8u47e!YV|{Dg`(0Q_L`JUI2Sux?&F+zOo7XBtD4ws?SJ@qu>D9j2G-51
)!eTrs8%ED)uV?O4-=M@^2aZGslsXdFskWyRu*lV2_w@g@kdfk6`gMzhFiohREKi27MFBhuJ2@j^xrpWT7Ybu>rpxh_oSr+qi||8L>Ac{XFhqF
{C|&%ds&kNXe1-;e3sHpYR1fExOAb}IAzKm1W#XG))@^7jTAym(h@0{Cq@Zg@zqgTYL!Wprhc_OZt6!`RiP1F!YX30NVIDUsx4@;tW2CCi)qOq
FX$M}q(?hxskK2DgiqO_PMJ-sm-b)teicx7pql9ogp)9hG+hP+j1wKy6d??)m9&;lv09FwR_d=0*$`dg^oV@(o4rNYWTRg&jp|UV!sqwqsHg)v
6QabGxsX@#nToCX4LcLPU2px=tZ?Z-s?frRZlH1ktsZ8U+_trV$aEy~yQQPX98oWf4VS^Gh3Z{lPRKgi8=|vke%RnaTM078ZG85#AAVM>Ww0tO
g(Sm#YF1PlhX5l~3pabYLKg;0x*<8uiK)c?)rIPuBHN5t?mV!KJ4~pUnh9);!-o@W{1B9|uvALz_$J!+PBM8E9TF&;Q4@}J<wb@4r28V(dHm#f
5U)u2K`u@(xT2XpL0DOvlc*u>)HRKc@3ktySoflOsV1Pyn47L~kqZ%-<;@{&R#q%NSQuRm^w?w<D4aDz5pkE0y|t=vDqkkQb`Oh)R;ic|X8FMB
ZvE*`_R?%H?s1D@#%yufhYaF)8ce9rU7V|HkeWQB9c|{Z<SB8S>c?}&gIVk6kSvu$j7&W(G*HR5Pf@v|s)~E8j5pMF^4k2X;1Q#0L2M#2R$<IH
+OR`mvICR3mPbt&7UpTIx+ojaAWwdgG4q(g?ZM9RWaOZv^$K8fq{B`6(Nt>B0(E2qo|Cp@+3n@uS+ZVJ=f(W+pDP-5RHW;7lt?)NfINq2i-=g2
&NMgHtp^D7NJu*U))_xvYp5c}p^HQg7tq1eEunEv^LWz)$F}xr1(k8sLOW<;e{bnOkDIT+`K_P=i&+PKxDtJP3b=JAjIhz~eS3BapRkksod;H3
PmndD5}-(i!nq)9pY^hra!5pgZ>*3-=w(pW)0t06I2`ZWub7+aR=>G*&9@HvtI=2Cj1pq1_3e{$l(0}gI+-n&pc+2~iAQ{<RaYH13F5qzI7o0!
iB4k}HG7#xGg{7RR}{Sx(956RS$f@Q?Pdo05B}Qst$-A#Vu(`WkQ$ig?%XJH8D81-FK$C(wJ7P-q~&H3>U1I>eRcNJ1D!yjx-JkxE)rcHYN#pB
5lm0enAHYn%5>(WNF~DJN`HDNKo;6f#Ol_={_%j|FmsnIn>43Tl%hCuDn=ZK(yYlF&=>GzBF)1ttXnJ5C#m7p;qXhL|J4QX90M%ZL{ruluI5NK
k~H?kC7O%EDhH~Nw8gSiBuB2VS3+S@0KPa^)zYSuXjx2WiF#+?Nb1p{9-zd|1w*o@thGeV3|E1uF0C)be@SbpVin8P!r3R4<AYS0WMqA}PpNOV
j_v7ohUoWNukKd_$;EfP=*i>Ei>Ik4KM%#Gnym}c*CPls;6$Pp$zlAxi#+hoMSHo4h0I6gB9oC!cl2gfup>vTMstwz8Y@d{<9>>o^zsrjbG8uY
BbBXRya;a}o_%&cT1;8{U1hfSTx0`fquLT^if3qZs?I)&{Qe&qlJ=yZQmj9urmCSRCYiAir{*?tTp^?TX&`>yNLNHf%p)tJl~Tc<szXgaZ3s+n
_q=?v2Wn=^fvG7eO&5LQW*aTFXW{aQ(`1-`by(0<x^X_2=6Y_Eh>4l@5wfvkXb$g|%I5{Hc^az$Ge6)rZd`X|Vqg8Tdl-H7tXpoY#=+YC+f8yX
;cX!`M>+i$-8lT;aOPaWME;#<<U)%7J736`!#-E=#~LlE&<&Yu+qCq8EPO>*u=G`(1+jJ!Ej5S>HO{2dFF#dV*%n~mK7RS|B>aot23e%-?jcbt
_Tj5c?3Z7xpRezI`lDx?7ytS!WMFZ)1NFM%18Bk&9BGxnPhnKrLwIpoKJB=C_-KGCJnmc^RpR+`^4Z^Uc=>Pb!kK^#NBfkRRz{68v_OxVKi_DE
s?UC^5<k&?0P~`e3nP=jKq6IvAzFN-zo1gB*5x(nD+jN1MG89?Q%Jv-DSq+sAh>yvu0ED{Jo$4%vRO#8F~Xfy!cBNkh0j{`<1AQbIh1BKr!sYc
B12g6z-oU!e7Di2VgLYY&FmQ#WszD*hU-$g!Ao)w!TzgXs{XxQR$=gp3$n{X$rq`X){Ap8EeAQpWAYP*1?<MZB&F|io!3iJrCKwv_(#}5Q!JLM
z-S~PNUeT>eaARLNceWR)bnJ;<&JI1a{c>n8Ozs)YG@Z52Z>f*>^U#EJDLyrY^@sA4G%;`T9q%C@9B+3pjSU>%0)s4tUIotvO%Ygq8${_zcu4f
SFR=#1}cPVQ=pmOqNmpfF6ZRDNAlgKX7&L1FY{c_FUkIyAUTociz6F3{q8A;h<nW8&R&nLN-b44I8ql31ju&|_kHq$Cj|^ojL!v{YlKMLd(9Tm
nH8NT+OaG+BUKgGFH}tr6!c%T*hOB2I0|{7Bo*7x8f9qhU0kA1ztEGtIj`i}%z16JEz@VDZ!vQ|&HM3M0BQ(@<LnaDZ-N}Fa-OuR2}QVkynaaf
iikFH`q=5WnWO`o9@dTeU1A8N`a~+WMdfj)n}Sgy%GE@XJQ*%BouQUWq%V7}vmdTIYq;i6o-SiYx<95RQjqG2!<yX=RFCA8>Sx)0Haq->E|Q~1
Rh9Ra#z?$JsDjep(>SI)xMj@Dtt#Yt1zJ?CNaUb_92M_$J10_64pHJ0xLzby=MJ-GL}TI#$UfAqjD!=C`V;x@u3k6qS#<W%R_VOdm1upDjT&xe
aEJ@SR-~4=Il_7G>aM;%Vz(|j9ahW!s@yOib^9A1{v=WS$u{lMs`23kM=M~WxUj_8?YWd2>@F&9ANNhs&#QzE;_U)pu=UwWzSjrsZgH=}oTm)w
gbr28)~;xmmLGfX|MP&=q6xL7s$>HYS{L;QW(ux03WmL|S(&aSk}7+m=?$dLK7-X14a%T_r7E&Tk`j}pdgFr+4DWq^o@mUy%bACDN{$wZZOwq+
*?D1Yn?`;xXB6UlM^ChYFQk`s=?wK$5=3;NxxWYnykQtrH*hs?EFy5;6zF(FZCR<4Z3+-7agyHmUoU_2ozhUm^G<!oZp`l&n<a)MT=bwMk&^vI
PyJi?oVwln_oqxXWw9V_3BMiAcXqoji}3Ah*Khv$;(-gxR69&`-5mK?;Mt=f$Rx#p!^Gs!cBn~6`(^D^Qp2lF-TMpVEiT$*hPpYSjbZS)+*B$L
qhy@xif**hIH+p$=o+LpbT7V6(}`82yRCBQ2hJOzn2V_EQ^Ef<72X)5P-LG%!)Lox0r=*~tASChtd20JE*I<@HaRp4wzsuO98T@TPBOm<pwqdR
>WzQgS{Z|z+NHX|V!-6uCazI~32Zo9xSYQFTG@_->Q`M{w!xcVwRqafs$^sc!0LO&@NY%^(z(;Sq5@jmsdA{CSDLb!8kqdIHb99OtdtR7cBAYY
qer($Z9oE#>pw1sTx5RfUJZL|N>wMiL+Fmf-oh=JEF7!IY|?Dq+o;geM61QWghM;AvrKZzpK=;3xUxerAk`5y84P3!03W`pNFpnSe&;u^ANksA
**7#TBJOwJTdDq)4-=I~VQj{et)$CuTp=AZMyEEtcFPQ3zvV*@u;s<ZxEFwtY8$;si*Ma?=sx(PiuI=CiWMBX8k5OE+js@BZdS!6_2z5KgS9n9
!BXl??|rHK6twY2yt>jrR$kNg^!V5R^mpYRt8B4Ww^U-}6pPB#YaW1AbXtRUQ)^n4WN%#Qm}aMDa_MWsJG@p9rF-~f#irCt_}P`{s0XW*g8%W~
Xy(<7lJwkLOsgmJA@=4Nj(o#3I{p^_J#Y1_aImojZhhj(#8m<CB6F3ijSctVp)xi}w)>Yoi>uB^rMDp(&Aw0_$M{A8X9TNBinhkAI7<ys{S*r>
C?XPc)K>$n@<hE5ORbjk?Z40U^v-6rV}*((@8s-|#P+nOkWwSFkx=CbL>(jKKuxsAW_^&|RvF-!&+ayVV+dXi)x$3$r|ZdZc2M@lw;<|Zw<zKE
A*OK>R}4){4Js`RbI=Howj(0rggN#a5?|DCp{;h?Ai=NTT=vY_A_nnJ?b!}%u6C6Ty1c^9yBk`1`A?Voi2TV;9+b<m<$2|h+ON(To#-oZc?y3e
9x5EX+8*KPq1$D%zNSQX7bZ*hzYD1cZXTLQqdKT-y#;_!5_tBd^jtFWNl|kYKasgdfPUMKncE!|Qo+LoVLdk}vY4|O)3pl0=gH{>b>tHwDehWU
P`j2|fHXiTgS06bkr5R;KIC}e^DaKv*Nlf9>a$T(WK|h|J8&vlnYIi&$b!QB`ikq;+fYGm2&mTleyh3bdHbCOuQo67x%IphZ{3(BtWSRZ{{9cY
zxPn4a4dnwu1x9T+xC;MgRBN^+0B>IGTPK@(pCN5y?hVlpi<r56+~~2N&S=jpdG)pjQ+_)b(9YB%M*^Nd7sLSq8libu@GOPqTW#^C(z-kiQ=5(
*hx2%heLYp@OVl&D`$DhzcK9g$6s80^fQd^^r3OLn9<8Rhnjn=)Wyo=!&mRlulc;27p3$|HqB7+hyhkL`xd|xV6+bD#C6`Q&<tO<-nAHSgFUN;
govZo*NF|}{Z0ROiX60RaIYcQ$zWeKVK4QK+ZWCM6NUfRnN?!M6=Oc1*R9q>Ras=A3YuV}Y9Qs<s)%U*_A4;Bl`Qqa5O?Q)=0-nBwd|(yyqu(3
=hr-@@fnvzrPnodSkB}w^7YMQ840>8U6EvvO%{M`@4Rl4f<PH$J8iY;tfyk>qg<iZO&dmiWIDAd5Er5KWC@qSm~URkv{S5bZo`wtdfZBF$|Vu;
>u2*r2s~sChI4kRj;^TJEVa9HBKu?jCi|;wZPs7h%4|b}qnJ~ME3=$qq@(Ke*m<Jk$hM^r=O`JC$pN0}l7&Ljl6mF1DV009a4#nNk1Z=o)ujZ;
8Uta?s(|r*@t`ZcD1`W=6)V8DNITloFlCa8xlje#R!S&L(q!C@K}&}MMBz`>$yp1cDtD$t)vNZJCKd7a!(Jp)Pjxx&XWIIHwjg(Es`Fk(m%q46
oB*xk4m6g95g1n7<dB-Ct)|IDpNrE<f(2%Xf~{K<S&2IY;Ns5Jqgn7!uk#+$2$Z72PBGjX#K#M9Co0KRw?{N>Nw*?wUus4gEcb=7MlFOj-3^w1
Ss*1(_o(wISG=jPS_Z8VPH;d4hdgH(f1si!t_r-l1W2T4w^60@HT6iGLLe)M3f(Fo=vxhGrFqSrSIYa$<uUtP&6A+wzRdr@t@6<Hgj;cM5zX0r
Vy&6MOmvi?+XtmYNH>NWq2~MY<fx^eZY;M7T7;X#nHbR6Q*-Hay}8AK*$$6gpS1;?eF}Y`h`5GB5~!)5NJA%V?8SJ6xyot^&3=yRWYZT6QU3!i
v*LA5T)V4O;KNhZwQuz@pPc;7FHW;@nF`ai!F;H1e60F9m<xZn^{9J%1Z-szHP$Lc>oU93?78KeTQ=XbOpjO$IyHZF=*Ci_P!ERbqJW=Z%%gDc
6+CNy&ug--c(3{Do1M~6j@i<0i%w&A1YSQa;hj))?@Qu&3OcS;PUv!soLH3G?9MUASk1J6T*lYbv~gYYD&5o_)>^+q!vSh~MAnT*F!dKI8o~yC
cIl0PSM79N@lJg6_U*;7`Dq(D$rnpy9T`gPRkGdsoq5UpTcc}#_<3Ercbr@QGK^ir5+2HY%OH|hf)~%9*<S)xQML*KQs9*dLFI;6?=bw)^Iv}S
=~?gu8DH$*x&1x)cY)%0w|pX;7H+#NnBct2PQyN#^hJx0rKU#y;63+U|NRFF{k-MgpUhreTYBx&0F^k)oeEQOkC@j;44?h#AG57}rP5I0ZC>Af
-RQf3w4@mV)J>V~P1R({!upCruOWHTm8NL%K=oO+dhu}|L3c#N-#`BHlr2P?PrigAwTJ)uXy?hNzy9fuYnEcbYBs-d$2k_W)LR;9iI-#%{48~2
%|YwBnT{3X^+|=^G-jW<h9H%2{N+bw89n{_P2Hsaow+%y{s&9;dy8*>XZY@lXZ-H$x5nNx;n#ei-uUZ^s<cOv`#@wbwz)6+;lCU<8)>AGND$}k
VD0H=N5romihP1<5Y(HP{|``00|YGq000O8001EX+8p;F|NsC0|NsC01^^TQb2Kh)aCrd$5C8xI00000006@Q00000005oH!AnyC0Dy6a1R^Sw
U>DI5#7lUzgedntJ8A1MwpuuF7vtsj(jhtC+Q`WY%$$^1k&HxFCX-Cr(i~Yb2?7}z3q?(6kwK6(Rt%HTMalk!zT5Y^Z?>Aw*))0HyiURHa5t+0
TA@}sE{Iw|X;-hP^5qNds@?I=4RV{?vFGj<+2z>#Bl;6!m8kV=|G&aEcLSTo0B6Hf_;*9}R7-3L)5HWnso*w`4bzm!JM7L6@+sSmMLETdjamZ7
ZlUY6(G(jdv^GQestLnGE6&4ljFxNU4h5*so#tpwfwZU@WA3Yojgv1($ReAO-};#!VRZQx&NSU)erpsmL6V+v3SDVh)d*Q(mY1n#6x+^I6CJ@@
+{@6AkD`1N6`m1F%U)C9sUp-8<kz+aYxFM3@BPHGGX8;K2EX)Dw=j;>Q9_sUit5&8o<EAvR~f=L_Jrk1Gxc@rxH3krYZmc3mvAmDW061dEs^6=
!p>|*lAVc3B9;Je8q)fe=mDuH<6=NL$YgnjzWt-bZ|;*C|A=^XK1B0RN++K3wx@y*U18Q5rwCk4A(a_PzMEtH&U^a1<D`QzK3kW#_~15w0Z>Z=
1T6pn00;m803iS;0rXt||NsC0|Ns9602BaXG%jv%c>w?r00062000000NDWm000000GsR=>KhQr$WX>mt)7xvoLr=CrJ!z;W}>d6pq`drR8o|f
7oT60k_r-cOUx-w1&SAEBo?Fs`5KmHI+{8PwF=||F01ob?D*2;?e#Xyx2sd>v)|uiZ5MEF&%V`3;`Tk~`R$qx1nu*jqPTCV!7}@E59I9)5@PIT
D2do7-tV-N<(Oh${8QV$VUNF^*Qxt<#>$QM=CfMtKS~SOb3LD8zt;GJUHQYqcB$Q0>`GJY?K3{b?kim`YJY0;GTTK0Z1#c{KkTZO6xuyn_HJM7
x!rcJAM@I;nY_&QP>Z|W)m69l-rT>y{>Z;Ydp-4e_8t9l!7k`?kv(TSgT4LI4Er6o=kAl(=V7}#db?e~7Oj14A}jaW+6CIT`8~5+bNROIxpp=C
?0*yN(h?Tgh%h(X?)Y=Uu3b^x{tfFMyG1%P?d+wt+1+^GxPOA+B3s1}LHjvQyX}@8*>87Z_g7odM9F=7+&|bI{&CUHNbJhqv`X218C8GxOkr=_
ulbW{f9`x&JLl&Q?VTo-?>AuYwVglfpxv>HE%sW6`s@^RrtWc8VzTRg9b=!iInJ(XS&7{j8+H3d$!GW3_=oH(ZEf1e^m*rAow6CWiw?ZE0{~D<
0|YGq000O8001EXg}}8f|NsC0|NsC01^^TQcQr0<aCrd$5CDKA000000049&00000005noXImQvqNRmULlsG&f{>6vR24vo-aEM97ROFp5~nAV
Nivz8`|R%AT|Xo@ne=KqP8>Jfjcu?21E%*TKox-~La3qMg(QTubN|AgZ|D8=emUpYrsD?>zY+oX55PZD-+KG+Z+@CuL{I(C_p?*k^wf7g{`7x*
dhVmwKK}HrxBr{ho%`_bZ~vSB{k?Oay#4Q<#xG#gvkQ6YZ2JG9|NjMk49sGjFlBOu;SBh@|H-b-rhkx_ypokcOgyZ6i%BWPO(%eMFkb!E(0)!6
d*|crQfKOUL{`~8Tw!ur);X~r5|v;g9#1<EObanyK_GTc9Sf_9vYlq&AT;RI9eWkEvhSt-l6hV`7m{CE*H|As%XpQRK%ZJ;rm_IDlv|f$vu3(*
@vzox9Ic@=X*i58sx@ckkp3)Mh#y8qh8WitP1iB;B~SC8Kjvi3T|ZQ*?9FbJwh&8iDrXhC^AtbnpQB{HjjW8TJ9YpQ33?@uYAwrH2yG|+4Ue?%
#2qJ9jlf;l<bCWaxaKWIrrG~DToRM-Pe84jJv*yN|7NV(lgbrmODP}NCIXG`Bats-z=Y8HuFfF`u_-`erC_IbSC<O296eZCey5s~9Z_Vt`pDra
jhtuB-K$OaJ>#cJl*LJhN??r(q^;T<6(Sn-!1_CA5a_cL2kv+F#Mgq_3tKuXEBhbjQXY(Oq6fF)wj_^x`X@b&n#x0$WJN%(=Gom{#;T)2&=i08
kNmWlvD?EZTAuX{Q&ei#!TS@>N4s~YtK#TKfr<L+mK8+|-nmJgi@zDD1qmuZ15b8Z3$OaDE%))WKkU4q4k=^?)~w+`!StUGUVTwL(GQ-Zo_Mq&
cF%dQ9Ze1ErY0Uz?iS-m8@$;b&qdwUD-(|(BbE2BJjogaT<N^sdO1XGmZo1aZtq}RN8@Rif7{F@2tta4B#l#Yz`2az@Z=R&DqcR;<1v)x?IJ5H
+Uu!w27p%+&sxP*1ol(1vJPbiBhS$aGvg7jL;~+Bk#J5lGRj^Ckfuc9&|JW=eXql7%4Um5H5G~P6o#tf;}J1#3gi^Z$4s{X_jpiybqb$%KBwAK
j8+x9ksbmoIXg9u2I9u#V<|C<({V_8yazS0f+bkyX%50P8&0HgIRa>GGH5q88K`6~R)u2H)jaXMYaNkTC;)mbypp*<9(G1gAvgvog>L<X1ALVI
%0Uc_Q9WLtTEahc=16)8kM;7%2aKfRcR~>0`J%dmSa3GXF6u;~P)DiI0F%~n3`{SqPNSYUn|k2TgT%Cqg24W?v{Ni@l|LpP`TpO|vQyFuBI6Q<
UTWf>c&#j9{59?q?rh{@EruIi!{;uaK2{13<Qt{sQH?rDeaCZ5migg6v))gqrK6}t-Q|Yb{1@dVnERAD+7e(5g_5b{@?`4KM=nQy<_W2LU+qF)
7Tr7@T^q0t+2%7NY6-eC%i~RK=$d6Z;9O9tf9UE@h*><BiBnw7%b|A_GDb}o1_ZhutBCcpS8#`IzS(y}{v!R$<B`3;VAsV*dt%OzaE}^W=&93m
<K(5aKeRVjN2Z%^sd|}@%-@b9W@Nj!7Rcxay?5d-KNOTDX2teK&bCB!7#DzbH<K3XTH@*gS3|(9-F&N|bbDl{cMmIIUnTS+Ojqt{Z~yLFG<X}O
*B2%Vmgf6{_8ZDs!cXjmG7c}p<)WozWotc8V)H{kQ%B?P9q@hgn8LIFK6PnzmJ~sSKgx$>V}1|x6dPi@E|S-J3U7@+FpPK;m5jPw-@m-xYr+e+
8ei3v6DroG1*Ee9nW3PC5`!f^c-oN}<1rRf4p$cp?Z14h_3OUY=()YYr`eqi$kqsfqkW(|Y^+GATv~6uo77Aj*sgf#4}D(d!_E3)M@K<|dF%dd
6EL_K&?F90(_ShyKFR#$(#fE(U(0pe-|%VuU;8FTe<`ANur!f752NaBh!*^J5Dhp9zBTq;kzH!qkeOF>^KppF*af*#aeqsjIzFYAn61jfj?gR+
KZlu*)-LyBZqFzcpvV9E`WKxGrQ6m|B_(gnN8siq*{0{i34tFUn!B1+!zKRJ0$o~fvRtP2qc+5dSwChErs1=wa$O1@lCo<aB4iFnE5K@+R6pCF
92(UE$zIxCyf!zoKB`|iM<FfLqS{vrP{%7L?T~|VU?nTG7{iV2qvTbmNAk&UoUHH^mpRL7bK_ajTxJcIK?ap&#aDfh!J+VZNpw6jHA-iZ6{MvV
=I1w*m^X-Nu{Cd{KpXS;4NU@0%-Q$i^D`SV6XJ-d1iZic=v#Tf*y8+3zky#x<D94Fj~?1LlfGxM)5{5^)dzy&lzp^hCT`7&Nv_-3PFb;3us2tj
6o|UKkdjzR8DjWwxwCvKd4V&|*p8laa&;?<Yt)9!(U?t5HL+F0<f})?ydhTw*E(+Nol=dzcYSz&h%hsL^6{>JJ-Q3izf@(Jyu3<uFSoU?zv!8k
4|}pb{kP((tE-%snulK!y1L5Fj<mJW?Z0YTrdHs&g5HN$S`Pzl_BX&IDL-b6=td|bALdsDZUokkyubeo#uo+<sO9kR_)x|6McR5yYBpRs8tD4|
OYqzPlX)ZQ5E$=Y&e439wB}N_k^Q=#cGQHn`IWCwHT$7=sb%WcyuILzbs|TWajYtedvhTJ>)l;9Kf=U0ZhcG6eETYF(4YTKu=d!rpSGp&=KSSD
|6hxOnpYRz@LbCRy_5YpVLOE?PjVW&nO_EG)^n8=#xvay|K8pGb6c8bt3CZ;rT>k0%?0)91BmZ&?_B(OPxIv~Pji1GPd)jx`QLZ22wX1zJWQ=h
J^Z(pZ<c(h%$J+TgufRw-F}-^r}^5L`rQ48{iD8;@1a}U|9X7xhcn;2*`wmCuB{(C7m0*^b2aKM?PeFRYvBt}<i>qegXDS2q8b`g3IpG3{l1T1
|I=sWg!}6JWzY{XzhdFGxOus15)hE?YAl*nk1Cw}D{QH6h5f69`dWt99CjgK5D_6)K(R^WHu>6k<hNeh6T;JW*?&27?j4vzO4|cHg<{59L8t`@
sHpAYi$~2;d5mKvW4sAajL}=1(vVm*x)zXtY`ICuJ~6g%H75ZuLPHD}$XQ^kHhN}|u{7y&cr7tw^li^74erLyq(&+W;#b!(y3`cWYFdR}Ra$A>
fM!C*Dk|wri@x7+@4<MRC&vC9zUW%N*{{F%=QL8~Lu;gH-S>(Y?cvQw{idW{*gD$NJm6@DlIgmcbcg5Z<W^`R0#r`zR+DlTpCDhzw>wqSJ&LDY
x~*yX=4`)|3*C4jlnV$W(y5uz!3h1Bq+iz74i(=MPYnJ%7Ad^ty}r?MT`mzjM)5Q8l$q|1A6h)~QiY*qJ)*<Df)b(I39a$5A)9-_xE3BF4-rPD
?#=>6$EH-5MDv{pq+7Nj6fh%>$61@=kM^I>z~YnkC1GghTJBgw6gQ(G&Sn1Jhngyxs!z@tuIi3N#1>={w_gp(3W0e1K~5F1Jm=`kdSB?k>x{Fk
y<(>4^cw+4&0lH&|6n8I_gC!9{qy6$bB@<1yXvcDS+iLtc4O+P=%fNoacoKjk3QCmi=)vknS!4Be6gEiOOfTokgJI7$H@I9rxweSOCF&_nd3ml
;z{qwfPngD?G)RtNJ|@A&Ms7`<LVS<KC9o<r*ftv+J-%0$yM603F!^aj+!1O!lwcYLTT@Ilm+nF;)_Qk@t36F6WE@mNTABenBnmZjP<!C{G9l^
wHp9-=hDbxPqP*290KZ>N#Ko}(73floVQC&iT!+T^2wh9b(uj@=BF-{tS=F~YP&e%iA)o*zM3256|CTkhbX~WQ#Edzu#r5faD<=r!MEonBOnOL
l&XOvY9PYUawcMf4|CelE44VYqvUvKu)bl%03`u>nMG&@m<c>lXvb3X7ubk|Tz+vDKHI{`bR_bV=@sl0(;<9j1l)Rn?-*N(Pb<LYGIkNpDH1RS
#6bq?Q&LZ!nhwP@FoCRn&U$|(9Kf@gYV$G^ofJw=tjW5sn&Ui=h01toV_Xe>JC&2c&!IV|BAKZLSgLgzMM{fuWGXwEdlMtxy^Ynhgq-9IrV)=W
<TzvF^W<sb@@44eX1-U``;1<Yqlh*v!3(<01r+}fi=f}ZM+lsv^`$n}dj{Kyyz%xIU4iJ_Gdp9t7xiDr%-3p`*O2e{ad6`AebB?NPzUq(U(o!h
;;+Bi_;GaxeJuMz?dylHiGM<=f4MeShO(UImP_r-pG_rkaK(o|{0y1q*`E!NPu0EmdHxdhzb+{mkH2D9uM5`EH<JIL-hcAvj}aG%mq{O%c)tAj
&3D;3;}7LxG<*K{_TMfXEp&cTk4)Rc);C|c{NUm-(aSei{!5Y!NgbPdxN7~R;IZaA{Nc!tz8X6s8vV!pcViMRZyCX|*}6Z>I9=rO9@(R{N6>|9
3reNUi@9l7*@z%s-KL&LN|yr?LDc3pEL%+l?D@@8stfSnB(F`&ZeIpHN2vX($iNmfB=7fHHJVNRv@CRR?&|21>*CqmSuI*xF`pA{3Y(1*xnkNY
m0{#aQj}~LgmNR%>ZMA+>Pbb>W}MJtnRghseAAmEifRWKB}zjJJ$spXVP0tN-}5N-Z@@AWbXG2DSd*0m7_TK4!ySnl8ur*GjySk4#liXqfk_md
-+41CNYBR1FqoORAf0m@>Q6`r<4BN#x88iwpiFt3$4dgmFr-SKamN5a4KXx&9ujRfFs;h}TW0blzVD@+mImW=!6G+0a`#}=<%9Jt^xwDrM(|1^
A6nkY+F{X7l78PNN2IW~C^w&#WshFb+2&jF_-|JmPxW~-@{%7EF0y}djPCWtMoq8l9#~tJathnMPk)LdU7xkouM8QOZNJC*pKeIn+XCU)9fM_U
^}KI;O=;h;?jzbXQQ1qDHCG@xU|f+1d~@%w@1FUeFJX5zyLPAw>Um9L2<}Q9!Odm)jQJA+)Mh)aTVv{Ao1R@=q}8?^20`R{lotQSlEdZ&u11AC
3r4FW3udz+=KX41&}{R#j2d4^7AbNA9G+#FeNRU&qK5UGmZfNm0vxaQMTB=390sIYwU!QC$7<sZsAw?;0JP}LW|P(x=>vFnOm572c!S`HCcapV
3PfJmxnVGxCEBoh$hon`6e;`XcLH$6mFR)z<JM~fy1(tsSR;k&GWcq$!yFs~EZddN&V)b3R(W9L`qSV1(sgZEDzf1$mrx<$W4Li(B>?Q}T^n!S
>ZzQS6Xx>Q8zVJXO@vgX69|G+?m!-GLv4tQmlo~mo}=>y$gToC))ldEmpC=MaF=2aNQlk^6N}bqu}1SY%Lp%2TzPehaEDjE-CN9`dYVR6PNvkC
;E7IaOUM&Me1{l~HoHLryYT{M!x&-GOijq02~od5`|mrwH_b7hxK-YbX%`%>wR`*k6-2Y~Lh?PJ%@r-!nE$cs8A$82V}vFn1^oo<TI&Sh)e>LI
$Rp`Q^S~l6q^z4wa%YD8;TICUL3DZBv<h8oVCwop>H|<*+PsX1eo|v5i><bK!84z1b-f2*#E+%wBMl{ZW0VJ-=FdjXnUKOps&uxvV%Kq$x4BwM
0m!m4NU6IdZ^0ovj`aG}DJm$3SO0SQ8AL_C;oTC*k=L?0o>vlb4|2ipR+{_4bi$zmS{yXbCFc8C{MS)QW#?(N`!x+=?kknG%(O%3_(W>hyZ3Ge
xr~$mh9_!vUN5Px_-7Wcm(|c+CNI+!q~MA;^|is%wP{U7tnd~vzY(zkTI{RmcaA69F*Edd9yu;)lAT?frOho&Zl}+r&U(UNl6c8^fA4sG7xLLA
?%<q)Q_!}MTejWFjvW_hhc-dXQ7b2M`*PiLxH}T#S@X8+8kZyIM}(b#&1ie8W_Usu9#~607d5{H+I2-FsNjqc$YAmiZbw|eH;<Q!(4r2<_iHO6
8A+|MM=$>puNKYjk>};)@~@xt%YGg6)yh3=d$O|t9kwi(9Ae3BS3qEJrn;jQVtKg@mlPD#CC?}MvKL@-|I{*LTO62=4iTnvEGc@lZ(>y)hjrIM
`o<_5*({+jbDwc50dF0QBg5vC3zGa^CND3qx}9GwVsfeR=MUCYz$j(W!ORpF^P`M|WF*EPfeD|sB?d_${-I;3wv({j7}SA4__c#%bWuhU4-Cbl
i=xh^SDum*{m3IMJf!wySu(B=U0WAS#2(D}%c)XZdG+<fow@SL26l3=(zcQXPcNXAm@Y9YiPbZRrG8AYc%HL|*A>PUR7YfXhj&jDcjPuSE-~bg
IjdfDVEIXxY=`znOHueC<nZ7EA=0R1);u3VMPFAB&PsjA3zH5VbQ07mCb>KUxOFr!VgxrM7e0|l?XYhmMB@{vQDgc6@|M;ibDDu>KXC~)>>49?
A;t}#Pm#=^uI@+85b#dO^I~w9CV8Hu(BCk{iI*v)=g)gaZ<%NEd?LzP{X&CV2XpBnR~)KY*A8sH0*CKk(<PhpBGkr`@Z+RNzFNI4?3X(fbAk<v
F4`66i<K1m#0D!QH^@;<>q8a}LLe*8&<D$kwjfcp3V%r*HJY@4E4LT|b{GD9)`zVk<YC?K2gn)AHOC9-=R(fZBY6k&h>rc`+t(cl7y`Z!<Kss@
NOzK$Nwp1ypP<e*+$6itze+yCbRI{bvKfv@^vSq{VwxxBz&ZawdGSB8-hZvO{pEv_YF*`01-hUl3w^-V#A!N^L0k|K3e#dbi9HM1Rf^7{=!)K&
lERWBg_mlM6;ur|iKoZY$MOgLC>Q+66RloVo;9E8ZZ9mG>8I5`bC$DbCb|F7t{rc~pV-Ui6(wV`CIaa6A}kCSQ_n2U4yQ9BcG79Fu2KWc3*bd>
1?)x@u#~}}MQ3lWW=4l?h-^kyX#}QmE^pVFnvlchlzNjAjR-gZSIl3FLqkcCqC5P}_?+{N<i2>iI8Q`)2H?lVZ~@%7Gtq>6VBAkKPU9i&9kOUW
exI<nl!ER}$*d>Trb)8OauYx_YUx8zPfl;3Se1WgkUhnzjS^~>I~ohTQ`Dx#>+Hn&XQ76B4<2bZaj_qig%V=VkN&Nco<)zT0CULL9Cu1;e(e#q
ZttJGcbRb98;4iKB5F*2br#I<?uxX=mW80WD+@jeAE_EGasBl)_jE;KVXWmqmIGUOgpyN|0oW-y8&uU-<TkyPnmM0cCQkPtQKYQhDqI##!bOny
gv411I;%Jw$aaXbs6jI+BGQF~W2hXiHWxuD5Rs#Dd#Sb(14tF*3HsM(h#ZmwyC^HiIt-|z#@U3(6?1aEc5Pt70ir)NK$g@uY0oq;ya{B7tj31s
9j?uZsl7dL%){`bDHHCg6#UQ7f&uRIz{zGD%uQdhZ${5Ku9}`~XADO#whS~U=%SY5*A^*3`8|?;<B=IH97>4on^?T^lXwjk=_pW^sA^U2*aZm4
03C2GEx|xoC}ADsV4KqMAPt-~(q!dqZ0hu5Lx}lVi^*yCJM$F?UsRGPyhuQ96j|j~EWD0Bzk<t<X=7L;7H09<Dzi9|ZQLPUUMbTUZ{+pOBC)7x
h`u{ZA+ftQUOaK=gM^#rr!VF?f6T`>k#r%I)^5#~MzG|2s^uB`9r?uG3vbkbuJ`A`YX)_|<=N;$1a`iQv}x}914B#JqT!#c51X~te0d+sQu2JC
ec5ja8#H>wW`rK+$R`8EPHN>M(-Yi|i|&4Pl^yBZ3v_e?lv=~Uzx5}Rmv&a-qgE|KI>pC^jw&g79(TZ2z%~jCioL5TILP49N`54UxqID)4hSzs
b)o`FzeKt{<+A!<z@V&0B#dT%zcTj46!N!ideW#a<Q-mATPEO35J1b)Fzdne*Rh=oLbd+dCD~())VNAhi%=VL&(JF6%}Du(Ad=L4vt^-QXsA`J
fPxLOQmGRH2yZDPLIU?ngpdQUw(g<Jb;Y0!buH&EbUsdHMws0OpC>E=8x<(c?j*;VkA02<73bM#8u2y(c!ChM9-rWW(V;$DVS#qKiNJ_NtML<&
M8%qFqJ2C*s-Mj!%q$2|2&p1Q$}u^zluS0TV;TCq`KNEctr)MN-5a|h&_15Df}!1Q7nyaN1jLsTt$8l-$u+=d-rXpgSUp|Hk#qu9RAaNP#)#yL
4`<dd&j9ZVqXo7WbDXDSZh~2ioBWlL!PI)<Y5<d%XCtmDH`A<{iV}~D7Z8PGPrtghC3{R?`d&B?j)*7Ha#f4lXlZw+rCceVtD{EwlIIo_a_U(6
U3NG8c54|vubKv7=C78}p_%z5IceOY%A?@@MeO*pvY226x-hdGR-d*uvXx#@b|?u4VM6sq$Y5bDiAt)X9!XqHryr_g?Jq^|PoS3O646nI$_rC?
sraNc%z9%+VaoYD=5Rx?FiT13PGxfn_%RG{C9Sl+AWn6USXK~iN$hN|OWk-_fQHQ{vA9g?QE^3eWxl)+pCwOK(WWr05V>d6w}{EFZ$-*wb*WMz
iN7(%BCK^Ii+ehkJG|gTwGbn>UP~BVMx&y(07L<8Lj|03nZ)CW5crX9T44pO?0PB_L|RbPoDn}8j@xo?Z42F_D>pNyEu>+zrmJhlhY2d2ThrQj
#EoT_O$4@Ulo0x`Xm+}Jez8nDlsAtbX~e8Vh~<D~$y4B}d{dvmQJ8?C7$21y*vw58qy<WL&_0u9o$21PO*ocK(<Cw7Ooor{DbgTr2;Dd13pS9a
%|xDkvp!QJrozyJah&8td;&BF6ZA2dvXXo}hf-GNFGQzvov&6ibDHoV1TQ)^mc2udFi#ki99(5?G%VfQ!v#CSEMh*T6wIybMgUoyq<pf41t!uN
AiW`lPD0^A;MjoXd3JF+<9tG{m|Qc3o1)2Ch%{anpS)L<fF<&9v#ubQn6R8^GR1OMHq$|SatxG0q}8v(k+l6TW^_z9d^y(wjz!?-#esEPW%5Xx
#2CY!*iFWbFXb1mD%05Gwn3G;@?OU#Uc8J5Iqxfm&a3TcLfvea@6I({kwkMW9O`;TkGNtGK#{bN;o1XPUqWW($l$^MWp)!shZCN!nTtOfA}lt!
x>Z*yq=R#BgkT%^<jp%D^}^t4h%^F1M8`h_%xK1u%Y&oWCe|R@4oflX#a!Fg%-n*p8)O;o=-sq~J#(%pgVLo$k9NVZ*0^PjQ$H=8Ph7bk=tjl#
*dEtRPtI@j+_uLs$S)ir#^a51-H=~y*>)ea-zx=NU4GEi{?SegN`ilF4CSSF9Nc%MhS1dZ^O3Kf{`%S1HNo*XGX4@I>FWD7JGHI;2i9jlq%^gk
ZJk+Z`P6+V_S8xK)t0EdufO^$?G;AR%cpAw^?a{u=V;gwY%UUf=J@u7QTONX8MXIbx0ZDFEj?MBGIaO%O-+5%fA+l;pyFp^`#n9;;W*NKreX~)
gds5Gub($uO>%$M_5SX=6IsHN8;42yp)cO}IrifVXz_^u@Xh?)8>VkQ#M07V*~gXL*<1fjnzfGYj2C&l8GE4c))+`FwXg3gTjA@u-d`eaFRUX5
h5GX_oqEe<wF1X7*~;8!7AyM+wqM&uP3=<6boSjwkF3pRjXtGggl#U!>_Du>JdKS1y!ZL=Z<7Yzw69UZz4?|wfV3(A-I_lq!9FAi%G&J&nQ(I)
tXxz_e@vH@3AZ%r&Y76`g@8lthiN$$`d}PoDt4QKckhSGr=hW@F#|hHI?S8I^A0eJFx~0QnnYdjPgj}#+UUL9_qwxBfNQ)LEuW!&y7+sjEkU1p
E9!^)QSQfJ*U-f?qr4Aai&*}(uu$D+7u_5EVI;n_?o{$Ck*`CO&K<pOdhLg**Gig#==GF6N%DLB?faW}(Lv}U?oe-ZN!w2IAEPx?Q_a&muLCaj
I)=TjE_QFI-ud9wNB2KXEXe5+o!0DJVR=Pz@#6h6EgAbf`G!36%vDk>@tYFa^)D8>-uvpkU;n)EPBZiE+ML9hLh0*gZYwiS?o$^T!Hiu6V>If5
`2OPDn4YmX_nmBFU^Cr4IhwBERP{+-{HjB`AClpuZ3Y&fxw~(oFta_dy1ET|VQ5~zWm7E~CMDMu(OYE5GwJen)U}p1fJOp@U7pzFO3b4BKW-~?
!}#)^Mj8uh--vZEI@aTccEvs6B3b-B1B}X3tgp9IqZ!<}*yr03D|*k2`cB7q#$ysbB&T<X9cTw(G_#Lya+3*pJE0E3uEH3Hm?b`DQ$+19<W4>d
qJ1x22hFK%KbT8PanLg<)x_jF|2|Y+Q7P7<J0Dej2nMaBTJ^I<0U8sux0bvtWE1$wm6*(wlcd^{sxn5yr<}92_*CBR%kd~u^66?wO1_?%)D*J6
e5NY*9b}=Llr7w^DsbVT;A}9h%tpzst4U1kStXI^SV7v-I457YQf`dtfHUcIJbN-O30|$pr7<5P1c#ht7=mCMfa^$kjIDUHfs`s}jXSc~m6$s*
pTijP%t%9h+>6+Ux3vS?GwDW3hbjQNuWECrs&^l2g!FFPi_M!qY5MM|g~|&u*R6Z4*qbfxjox221aZRV&54*v{RJ0Sw`EcZP}+Z4MZL=5$GuzM
uC)phT3XQxl~!Pbw0TBVzx4tihvkB?IQy?+TaT)5+8@yi-qcRq86US?xG7UUmu$`%uBdNr&aL)6@hN(gc&RPe6PR(#!0raXea;xo)P2&l@a~rr
E1w(g3Z_5XG5`mkTZa1EpDsp_WkH&5>vGDF#%&DvfXL<Ot;HBwV71Gqh9R%mgzYwLw<_kmQzZ1;WOjlk7v?}JQ5$=ct~S_H6;Fa5zHWT#^%^9Y
nQ@2T(E)_5iqSBkhzYshwIzF?UgoX%3XCLc;a<=nafCcO>OGqhZ%QKWPPr^GRtj8aEW^*Rj94=m7&WSd>1Vf=%{sUQzd|%)!CJr?FH%EAuSsKI
B|L!^l?4ctm8`9zGQ8_4Bp$#eDt_t5xBH9i3_%igxw(vK#Q$<;^A9^;DeCKO7-+o{wm4O7@3+dXvL-aD+joXD#rZd^7%A&t);Fi4f9U@KQxK{e
8HJ?2OU^x+B7FI5RQ2I)P+~W4Gsu6q*71JmiS~W*Z_>m3iwVIG{%D$OI&$i|=WSMhOK;y#F?!~Ah{QhvuZO+2h0!k=MviE&9;+<T)}FbN`$p++
*Y4d_atL$tli!d2HTCy`BkY`v?De1j0-l*#6#eFwFTY7#xB%G%gzv3-yrw(hNubN`uv#K|cHtseNN<@_Z`+|)4Epg6%Ah{>ZLh+j7H{nt1TLc0
Ftg`^j&DB4wz$$)0^R*14}HLmJ*;8UjR%bF+DD|2h*fJkr)NRc(JWX_0+?|tbWt{N8=zKtH+4d}YZvD)hI?i$#I((5R!~fio3A!g6voJa>{+x*
3>*Z9A)6dGUJIko+dKu>jcl@HF~WKbF7=gBoWgScwwTNZZe>uou|SW3$Fg&||7gv}LP;n@v9B(QL-b^o6`ejxM_{XHCthN#y;<V9xs2xF(MYT>
Yk4L)BAc2;=M~m@UTT!mAg{g?|57=+j7v_+3A^i$(1Q%VUY}m97(00?<G^`V(Ns$8RPtP|IV&S41HdXZ9f_ysM2D@CJvg5vOkGo@lJq*Rx59u2
#by@P3#*D!v*bHW{s?Q7uY}UAS)0R(5fg(Wi&)a`V_Mdj<!Ti-&#*>6YO=d!>krLb>lTHwvsT=WYnty0Mm>js8?MYAdinUqw0h<1+m}e(FTAKj
lvhWn(;K$A>-&zM!*<PREBhG4(Luon4>ZM9b=E(RTwZ%{=~oWvxCT@5i~D%yRyLGgt0l%ZT6&LEKPbA_2OJ)2>HltFGWS8>@MCf7x<zM_?KR)K
=3ec1GHM)9=1q7GG^(Nc@AP}V-N=>Fa0bg?NcSQ(MFg#?seq9&m$C#htIi~BJg#scZnROl6WHGzesn$U{{c`-0|YGq000O8001EXW6Cro|NsC0
|NsC01^^TQb2Tn*aCrd$5CA{{00000000dE00000005ip7wQ`j$;eQ~P_3SlTAW;@Zl$1ZlV+l>qoAIaUsO_*m=~X4l#&V(cT3DEP6dh=XCxM+
0{I#y7CM?b3bhL41FrhZjMnj?hpf_esalDg5VNkGa?Oh2n4y*PbuFvizaCk=-@<5}TOnb^&Bbly_>aY!Uvab5WHCnT`a2)3=4|D%{=>p)b?Vz6
tNC~4T5;s4T34SGw)Uuzv@YJnX6-cXn^oQH)mHu-@2rm2oVNO<f7xo=Em7-`ToLPg$Jwk;Xx+2&^Gmh5wN%P_tuUwcp=S!#)^?MvmaXKp@+|mi
RdtNhYS-mltJ8f9)<=J@wOUu8ZJo*|YQ?!-&srj0$U1SWp%nm7O9KQg000080000X00-tU?*IS)|NsC0{{{dQ0Ae*RZg6=401yB`0RR910000G
0RR910001+>=)`A5Xs0;#!#)El3JWxq;934Zj)xBuA`uymS0p-l$aNvUzCyx5_e0?DNY577iT0EqyqUGCKfuHItsN4<O43b?^<>h#~0aV92c}r
_{w1S;nQ>5FqVM5k6b70y&Jl7ui%$JyVt=7_Wa%IY0EHW&)#SDfqRR*XWE+mUA)(UP1tVYGxNPU3C+9fLay1~xxaX?<GYT%|CVmq+vX-~$LY6W
ulkv%wmexZd#jSU>=rlV*qYDav}2XLwzr_~<X-*DO#5buoVEGHA!hga-toPf+B0nraoFr#TEJ}kmp5RqVsoF(o`&@{d@ZkSweG&y8~^Xu-nyB~
_as@d?R|Ewz}8tO&lUhsO9KQg000080000X0BPxDGXMYo|NsC0{|NvT0CZ(@bYU)TaCrd$5CB9000000000vK00000005ip7wQ`j$;eQ~P_3Sl
TAW;@Zl$1ZlV+l>qoAIaUsO_*m=~X4l#&V(cT3DEP6dh=XCxM+0{I#ymO7d`3bhL41FoZvm3zzF>h`t#>#;4|(Yu$|Zuj0h#e#e56m#}e?n$)O
t@Pc?W!1QMAMX`g#YL*N)2-+3=3AY+w~Eu*c5&sry>DIGY}qsNZH+qX_Bqtwv}N}2wf!#PY1=q`(%v5Xc-zb`V*6U>CE4yR+P(MY^%HwTtrqXy
Fi+oBaGQ_qEDIl7Mu)#P`@baY{mj>9yG{SX-nZY(Y=8CL+?%YUXFHR9sjbS6x3)cxPV9{lowt|Q*u(bQjukf6xgoaV8q4-dwjZ$lDJilK08mQ<
1T6pn00;m803iTk9kWya|NsC0|Ns9A02BaoZ)a?2VJ>cPc>w?r0E7Sl0000007d`+000000GsR=>KhQr$WX>mt)7xvoLr=CrJ!z;W}>d6pq`dr
R8o|f7oT60k_r-cOUx-w1&SAEBo?Fs`5Kx!3bhIp0WQsRjQapkO928c11$gm00;m803iTFXOZId0ssIA0{{R900000000000001h0RR910CzAh
Zg6=}O928c11$gm00;m803iUz&C33%0002s0000600000000000001h0WAXn0CO-dZg6=}O928c11$gm00;m803iUj<?`jM0002s0000600000
000000001h0S*KJ0AesMZg6=}O928c11$gm00;m803iUXSIQZ%82|u)8vp<X00000000000001h0rCU@0CzDiZg6=}O928c11$gm00;m803iSj
*1UPk000000RR9700000000000001h0oon_0CO=eZg6=}O928c11$gm00;m803iT#xw{O@000000RR9700000000000001h0o@+}0AevNZg6=}
O928c11$gm00;m803iVG80Q3?G5`R8HUIzy00000000000001h0pK720CzGjZg6=}O928c11$gm00;m803iV5+7eL>0RR9%0RR970000000000
0001h0ku;A0CO@fZg6=}O928c11$gm00;m803iUQG62dC0RR9%0RR9700000000000001h0s2$`0AeyOZg6=}O928c11$gm00;m803iUrO65`y
WB>qwYybcT00000000000001h0YO#(0CzJkZg6=}O928c11$gm00;m803iTZDffp^0RRAi0RR9700000000000001h0f@Q)0CO`gZg6=}O928c
11$gm00;m803iT1S6UoV0RRAi0RR9700000000000001h0T8?Z0Ae#PZg6=}O928c11$gm00;m803iTCzIEgI!~g(**Z=?q00000000000001h
0hzr30CzMlZg6=}O928c11$gm00;m803iU{9QPo@0RR910ssI800000000000001h0m^~_0CO}hZg6=}O928c11$gm00;m803iS;0rXti0RR91
0ssI800000000000001h0mXy?0Ae&QZg6=}O928c11$gm00;m803iT{z_l%OBLDz^Bme*g00000000000001h0oH~A0CzPmZg6=}O928c11$gm
00;m803iTl$}}Yn0RR9%0RR9700000000000001h0fMRl0CP1iZg6=}O928c11$gm00;m803iSe<}mIM0RR9%0RR9700000000000001h0mrKW
0Ae*RZg6=}O928c11$gm00;m803iTr>0~k!0RR9*0RR9A00000000000001h0S~PK0CZ(@bYU)TaCuNm0Rk-pEdT%j2mk;8Apl|>vr|R@004vl
000UA0000000000004jiU9JHDb8lyCX<;sIaCuNm1qJ{B000yK6aW_l007^v0RR91
"""

# Rete di ricerca (formato ONNX), creata da sviluppo/addestra_ricerca.py.
PESI_RICERCA = """
c-q9f2UHZ>w)aa;lB0kG5e!603UsYi4JJed6fmHIs0b(m0t$*-kQ_uMm`I`o5dkHrK-XN=fB`Wl3@8FBh!`*@kmtSUeBU|8y|;V6@!q(1)EGt0
u34+*{IB`zo~yc%5LXlr*&H4my2@We%)-=sis@v#{uEIuA}A#oDJ2^m6clM^H!V15lef9W)Sqk{MQyWypnxp_!T<bYI@#>MPX%ub57`**Jy}EL
56|m~{MX)4QA%=kK%h@}KyXkPSCA`MC@5|yEhXv~8oV)N^bbqOP(@05oo{H6Z=iRWzfXuSSC}jOUrq{AA|XDj|NEN%bDg}DcvyI7z-r$xt`Jw~
$176HrT!wg-vw`Bw!k-V<DUorkMnvW|FxIu5S03h>;F?M%b#uY-`(HxFT}I_+v3Up|1X~9Ux;V@7vfp}g?QG#6wmS}+v<1spYj*tP5J*;dH;0!
KjI1eWBW<Ge>nYtcvJpDJe$7|&*tC7>-)WUHop{a%1`!GMSZiCfx)X*`3L-9;{P7~4qnY)c>NtAC;yR<qFm8`7gFdS+aC)VEcLen{gZTl##!?h
UjLN#rJ&T`8tW%PZU57@`m=~E|CYd(|8tf4X98RPErG57mcai3{))dW-M@7!MHw^u)vNz?XOaIh^@M-yq}m0g{`2Hdb7S$7ZTWA>ng8qP7cl(Z
>wg@EUj+Im>HIkizxVnh7=AI<Pl8(iWKa2%h%En>!2e4y{36glNyqwc3H%>0xcywIe`{n#x&OY%{9m^c`^O9asQ<fyQa?NVG$A%W*|z_dk;T7`
enG(Rz5Zx|{#nWYuLuzN$M)9~^ov0MB%MDe;P+mCM8Ge``cFZv&402j{v;yHza{Yh5&^#m^iR^U{#ye72LT?xuhqXb_CFc0_?ZEVpBS+CvnjIr
$+rHtoGkx!^a}=l@AW_aDe#Lx|0JD1XW;i<f5gBq#`;OnpO%W&Hh&V4<=+zce~E!#1o|iGSpO}7|BwNTKVsk)WB-!@%byvr{D}d}KbfK_KilU2
mXp=Lj()+w@4fzLivGFo{C~xO*gv+vo}ym_`X}l9IRn4<`XdH@G1gCl{<LVFV)Z8xS^h17|Cbo}MWBC@j`iOX_zxMd{38Z_G4?+hu=<$+tA8+%
_kS4pmxI)(H331srV+jYe*WQ7lK*Y24Dbn46x^sGW%gg@|Cr2*QtN#Jg1r4geM0;VbHpS>BqmD;N(jmeI{bT#PBCJ}Cp19oTN-M2bb{n9U9jk0
F1q<97LAdV##xzn(Sj?d&<(SV=#!W%%J<(4gX8k3TOS;eOVcjOXfdA`E2TsBU)qn}UO9ktcTLANmVwZB_A+{1xd>(5o&lZl@em%VkLAoy!?7)I
II~Yof&3F4pgALjkzbh8xc$^lYVS7&mfn;jPI=SO?ChnK2z?QP6$E+52KS+nftS!EHV<Cd3S;*qeRy)%5emKxf?KNyI5gFvk#X-RN^uuwzVUrt
=)y)$`Iz@i=*4chnEaOUh>N273m)<=2}r`@$JUHh`WzIurizhKx25JE%0=O^vXJ&Th4CUD)KL^hSzeK6R!)qfA_83~U!y!`+Jr@o^TM^5O$A0s
<Gmntx^9H|@@P5~%D!vZ!k1)b7(L)^lyQX>GfbJIGu1g0gHxcFoIr<~1kiMnPBo3>HbxoWVLFcGavU`Zc;{jTIYT=48<%F4ai*Lyrd&dgP)fLh
=?qHeT#6G$+@<rV7x4xl6dDMZWT!Hr)sd9ci|bTD8;9zN*u$Lev9(KesX)2u-x>Zu3vbHjC-BzlF4J?nka9Hs&dfZ;MVEHYU`mB1F)z9kP|s;o
URuekMxR&iusbA+nNed4JL{Fu{&n8W_M#5zx89E&s;h>nt9!!P>n=#GRaHYd<IO1H^pliO{z+zT*c2wRIhms}>kF@L={;(JiUnF18A_#ItYnTh
e&xN^ux7Nk*6|i&%+OA`4dE3ZID30%L%`}}&d#-U)T4I?e&}flL3U4>wB97j@!kRIQ9MST3lA~+oC(Yne^r#7mO>q)&Tz=~p+@tB<CL&&IJ4`s
H&}JqQ1)L>Qk0M)#SQRB?)~A6Q&j_%q4ADN>$c)#y{lxdyx}tTD?V`)ACKng8*HN>X(4(!emR=9b{h3?*?Fcex|lMge`9u=ZKuv2d(ON}X{6Q-
$WZ6MZ(#0?dc!&1JcBYED<SfOihsfCB%c_#k{{A+fFu-6(8LBVZTL_`LjDIm!V<ziJb!v>?Zg*pjC_isy$49G<T(D+<MsH=&3f`_P>9{)zLch3
>C)?lB1xlkHeFPm$3EfgW{d3*>mSc!<$u#;85K{o^TtuK$4C|L%5dZ7tkmR}6w1+V4R6VQl{9wKz##o8PLTR=<}`h8zdcvZ<0$LoqRJjPbd>&Z
b^}{fcb(ng=z)){j;EE)Ca~Mv-l0fq59FVyLbu=BO3zP`q^HX*X7~0Nv7*r_^c*&f-D9o5zb~~6WIA(^UB@tFCmQ1Kk=D39&5v3bb`aNm+m1!g
tU^bdJm|>aRCdbU2lRdSCyfu|S+*@&o|V0Qg1%`?$js5kd{d{laEj|sLPjO9hW1xzuf<F7x%fz=en5lUdb))qFViQFuo10uUYDDx)`fRH@!_6%
;!B@;qs7k{zD(qYjrd(J6Z!JtkLk#ZTj)3A`dJa7jr6G5v23(0%lf|NQGye~*sSO0+4hvtw0LA4eWEUm&JPHpyY??*)%0GneUv;sUZH_quB^vz
YOEwRi+$+UOo|Rpv7paNJRu56AKA|x&#>MTW&UrfCt2^#RIJTh!YN`V?5BaZ^jY`Eq$o(1PM)1jJH9=~%ADQIHk_9NqePaRiBlwQ^JuK|>?~Qc
)0!>vE5=iVCXu4S6!Mg+Csk9sko$HHePH!m)^npjTXt6(OBQXX$E{h)W~526e)qm0_eFE@k;`dl<dPnqe&{f+(Q2ej!aQ->DF>Wjas&()O344N
uxy;T7m5nW>ZDA<eJe)-o{HdX?o6DqvIoZ-XyK5iYA6?Z4xRgsf?d1{F&2x#2L(#;z7-FNXF)r@YuS!}QMZ<pf7ET)MG5R{x|dDdK;ihwnnd&P
B=*ZyCvqZk8QVK^HL2fxftXJ?MB7A8#pKF5!k>^zAGl!0PP8f~srv)L?(A1m?WRi3Cx#HAr~61j`4obAK&(WIN${3Ekc>;ob<Z@)FVGP?IDbcr
Ta)Ozu9Nsiof}&|djcIgVoD#;(qhxj#;}|5bn?Jt59Ph<3>IWp(^o^s!k}jbK9{(SR=F{Xttv}mFDFT`-;VX+E5SkZgXd$ojS=<iG~~!WVK~J5
c_HgIe;<on_tWD(r+}PC5-W5m2aop`rbT?JNrK>V*2#c_+vC>INA8*sJ-vr0HqHjmu(YJ@>UZP))K)xe{dau0X&kw=>=0^8@}i!%*po|7my;VY
nK=K&WoDD7AT3cm55KxS1|MjDghn){v3FX{!M*(rF>@Y|{j76wQI{#Z=8ZBf7FP_&hEJO9HRvfis*tlygq<Z(L(+v**l#7i>?!*WoFHqBKAuaU
t&^i@Ing%sc$+AFW#|Z5e@=yVp(~)FOqG2iiHOU4b+&p*5vtGk!OA`vB;|`A8Tr^nY1r&%GYXB_;bALuU2q)hpJPZq-I_wbeX)*RV|<zAZ>yo#
L>hBv^~$nagx}z;-KN|JGqUNPxgu<DY$i5-m`zLUj%50`tMSEkUqFCo9esOS7yedh&l>BUV?TzT!dF9VaLuJycAuFw_u)NVS~j-^pU~Yw!j<Cj
AJwg;xf3@_ZXT_tkV^Jf?Vvx!m*TGb<Cu-T2C!hlM7qG|08xH#3(|@0NaL^}F8Ml{ZhTcr&s98+EE^?gnS$}GVgBeJ-HQA_`<0)*t8t1My^_uV
xfy93KG%kMKuyHuI!5SwYA9ngDURt$Rv|j&T#yW1Po5MlXXcF`pepaCLDKoX=$LB*3NU-hNb(QBS6>k}Z|Y^7HQNGqyW8MOei%7mQwfqAeaPf5
iumLsF`VLrp!3*l7`QkH`QidtAoVC!C@~j_^_w8BK^Ewtcsze`7{qp-#APQo<F+G8*mu<nI5;E<*00~g%Zhj8?V~M7d$1K<&RC44)*nU(1nQ||
KVc-i)d*|rY=V*cRJ`t*6mihM3SZ|H;$u&`Ii5$=iTH07&~IIazkA-tbz?k9to$>IJLd&8b+iN?>N90BgamPbi5LD<K8#exTtHjebubkff|hY!
Q(+RzK<vUZa4pOxYoh^ml{Yg1y%AV?W-P2~TFh9@41|o!GdQPH4?|6h2U>h!ChY&N&(l$800UhyaCm$REx3LZZNyn9zL|?Fm%U^vt@bkE4(3dJ
tU9uvc?oHa@5hx}wvf3hw_v*CA&$bqRHAyh2^KaPli-_~@JTY9+_Cclg@xG!Z*{|-)J|BG;m3IlUA!~z49Uu;Ik-YJ1gUk+z-5b*;Ps60SVDdx
p8ui?ee)a3c5A1@<g7Mwy5J6B`>$Z(4pAhaJsmrFxKNKLm%!==La<z?nkT{fVz-(Ql<14di)EKN*6xbT*RUAo!h`Wd_ii-2mU+kQZ8aj#1X_{s
)tl7PuIb>f8V3`ZDQJz>YUT!qwY$1M8NTUPp&b_(WNB1D*1vKins3dKld%;!YqbG!R+*BQ-~90OI198yU!KfrNCtgtOEA+?W%j-uk25#%alETM
Np7Bo*Do1CuvLJBe_uuT9$U!jr6*C1>wa`&q?O8UMp*sOdFH`L46c264Lusj0As0el9y3M%w%ptkg^xvsbhy9UUDP{(?>v1RhMMBPr-%XkCFwl
d5mkK8*-R*4V~K|Z>L*q#p^hv%}ZPOq+T+3O@oV|ALsm7L8fGrV8h)aN#1@jVP3lYQC{0CuLhU1&GpB3i~e~3y2&9*>9!NXc})5^W2$^#7Zt#N
OmX}4;AC?*Z;zu6l3xIJuL}1te$k2)y|S6vI9`=9`e?@KQ!Aq+Zyx2O7g$rfrW&Gko<=-V6|+WR=NXh-dKp-M*hT60#ei*xI5jp|7;c-!QLAe8
Av`LPLC#7@c=kyM>iUQTcI0vzUT2VZMvBm}#|v*$O+-(ZJHq|<n@G8xAnBvb(WnMF((7^tri_y!lV*%1--G5*bJQBBlcwo*Ql7n#du=1G$+y9|
E9~Ijwtj}AGsuj)@)A9Lpo?ZnPhteh<CrPU^H8RIAGk?9Kp|1%NT<*Y;v#1akArHF<LF}M^*&=p|K4)W$kb6Nb#5Hk#FlaLW*7sgr|~2&ZeRq)
P$-By4IR?kg`T_DFbC2y7*(lB%u~fj4TU$VAbM3SQ?cd&GC5a9t?r+NVrQG9g%28-@7y%_QdI-FRUY84wTZc*R|%iYU!Z}=FqAWBgWiWuAUWsN
@b?|k)U>i<2wWwPmVQ`5%+tm~WO622^k_GV4Om9{>&K9`7I`A9CXKg->k+5B*`(!SA#%y?qxQN;5N%N*NXlPCNTC9(RP5md(9z_K$7^UzG$!6P
Pw<k%gUrmK3{2Kfz}$Tc$za+6lw`V;oE<*`C2Bj+vepPY|Ju(Slh4^q-_#lqZs}u8AM{a`1@C$4nvG2Pz7x!o$EBRpU&f-ibBXXmyd1s@v@+iP
n7Sd;&*+xha%yH;P^}}~u=HXfh`p0VGM^S8KmTm%$o>rGvQ-Ih6g*<?8;l0}IicQKHBijJFtvSj4l^VyL)WG}!UipS(T-!&kn^Jov~iz1ne6!<
$@<SF*S1ulAbA=)giL`W$-|WL5ierJKZ!lm?lS2T1Rd>{fNqiE#<KlR*wJ(qZfkhOjH4~EO!)vdG@+Q)W9LCf_*^oyM1(l6U4ZwPZiP(O20SV)
0~Zt|0M;8~9_YRV&ju?zS1TEY^LL=%ly_0j67DmGj3r45KZUlf6eDS)jw8SE=h2B>=G6L*JTyA}44leTBpMUf!BKr@6uQs`;v>YcijNH0X_&=Z
vwRi`jcY)oCM848c|j7edk(sK?IN`NsC76035~@&Me&;xXOUA#5*DoXB$i87pb$MV(pvlqEW$F8Zq!oz@!UJR#57%^ExiSz2kPL!Z(J<1hzH5p
Un#Q}hivcftfTgq$RW+J$CQwvB*dEl_{;|Q)R+vlADubRte-Q+BKb(+Xf-eGRs|wkPav(=+GMPN0E~Sk1=Xw&oHug8A!Ca1jg_V(>*95)ZR}%+
i5-B(m1WSgQUwN!uTY(lwy>$Z14c)u@}935L*5KXF_^6ZDw2a$KJKPy?KHA<(j_FojU%nkucIN~d1%8iS^T)mku=Ls#v>2!gI7m2E(sUG9$~{!
IVu%L560N#tMMRd?qXyme-F4XHIaFRKlHsGY&;)61<t2khh<+(L2M)mg{L%76TZcx__|Zf-X0b5ae0s3s&8wd<YN-!x0}P5u1$b3M$3`*No`W0
QNbuKSb)|C-bd-ZZ<s;<-Aw7e7V0ZI9o8nrQN#K>(0uPI&SI@9)KullbV_!DBDD*7|KRwucLWwm2*D|bQqUe{X-rIw(98A-z;x_mOvXn3=u__4
ty?z=)n6|`>T(IVFRh=Noso_7hrbe?^#UaCQ7m(Ewhktv7ctd}ad_8=HYsRjs4xD-xcaFDyu2QWk`~is^#%p<#-$#oxh^5=uS|pQ{;AY6{al>f
{SGCoC&5iAO}xM%58l>N#3X(;6v<1GF5msIDY6g6+&YFo8?+!3wXg7Ir8Im#!DAlrXHsS5%dnqp6Y6!fBhzQ{k+Ekn^0d$<Csyu<+p0}4QzxEu
9T&ncQtDxsgf?D<)QN>;0kg+{Cea%HPCYlJ@BvedBheaMEA@a<Za&Kx$2+4_r+-82^>mc|x*k^MwV^9FWYGSNDYzxp8qc)U#JkNM$Vay$kd>TA
b+5RL4(l}{qtB;MV_6pV(vnBlBo#>Qx@K7HVGNv2wxmV8iji)A&b$^a!F3g17^P{aQJjW2Oqg!Q3v$b*9@odf@Q?~z-P_HX(k#KdbukCt-QNN)
omVnh>w7qx)mL+*JTQ5AyoU;mv|tnqP4KhA(@0v<1p8a26T#=p$v}rc7QVF*A1qwK_=e4Z&i7l1$Rlfrc%8^;_u7Z<x|%SrgyV3KohdwA^&EYV
d4NQkvq85n4pzHtW<ninsi4?dNN4Lg_>_ARl3rz^>NBojz@NhypEu{_1dT@%@`b^Ue-DkTeaUF76u=hy#E{t*L$aETgX|a`;;4NLTpdEmi=f3Q
Rl^&aZYiVVT}#mkg$A@absVyJ@B)06j3%X21{&?(f^H}pkS(jyC>yB}X8E~KOhgc&me1Qrg-=(by7-ToO@0m>lYQqQB?`fXsCeeslrqX;?qh0$
)-qHuW*Rdjb{*aN5$oW!ZU!x}!K}|#<e$?D_d+J4&Z1Pfn|#sMJlvT%ko}$0BD5YCd=e*B986B!SHZ@bKYCiXc<dJDfuSJ}y{t|kvSr_q^1dEq
B%wwG?GJ*59&qR=7c6SQf<bBAkA6B21a%Tnku?WNCUS_&Ct+y1V~Zmc1F_KMFp`?Bi#_GH!<D88($~3$%zo+!_Vc-<Ao?hrBz7=*@;W@3I!a|<
(}c7(N31cs5!KYvylL)noajaQuw?CIa`0p>WUkzg-YeR1JdO(E42NotpXW!k=Y0+mUF|?5Z?j-{M^Iw&?^Xs@PJF>D2G(RzyBC?XXeq1L(Lf{^
1NL0kXsr9Cm+C3*U>wzs!^eT^a6+k%DBnDf>@O$~;+Y5wbF}docXzClV1zAJ*Px@zR8dt-Ehe|+ai*^e+1l7b-L)=aJvx)w=0k^xhMW*Q9h-|k
3(8=D9xk??u$Pp2#=^Dtjzq0%h`b-ujJ`g~AYDH?kUAG%)*%VtS?+i&Q2me$d6<CdPC+cvR*cuXZ6-0&#ZdGu3N**eCWa3U{`)ztsD$Y6@|)ts
HxQZ<jE4jw>9)@T{AWvbSi@Vnyr8uo@qy!#tdi*^T1VZH|Ab#ac=8r>MbA1mc$)*)R&E-}IJt#Yt1DwIvjey#llXkM@fmdJ^=$S{L<0Nl$v#%H
$(CC_V+?KcS_e+qUBnklFW}Q%`%p7ag_ex=K|)IRNV{@4%MI{i`CStTB$|`-C*}Bx-dx(JYaKfxUqN{1o`H6`BDNOZ!IppdN{3{qv5U3GuxoTb
qb5CbdSZtHcgdb;c1eyQtNk*Ju9<g)r0!nEysOwik~FrEq5}aew{VDb`pshJzxQV&;%+kLkEFSo9pky@mu9oQj}q8h-C3;rh$4T*!mn&v!6^3W
97Foj=ump5={>SvvWDFp^8xAWE8>0nA92irTd2~joGf*`0q^qMDX^SD>R;X>D<34_H7h0Q-CjN<0i8rI8t!nuK6GG*{8Gp=_YHW1ct53DSxx5j
+p%w#Xp&>vWyI|KQTY5)7Z)loBqsfK<lWcxAnYbc-i7v%d6hPFr>q*iw@{W|;a*8bT{dNtUf;u;!}in3a@XnjYj0S^b49GarZr#N(EtXsXYhsm
>e<-p4<zBGKbiNTlzmu{!#YTfqPJ}ipq+Lm;Wb^m$c(Ib_WiAEIKOBCJ1#qkj_aGsdQZQA(?ss!CnZM+_cWg*Jl5qd3ofHsegX^UKEU+%hsm~(
46dxk6ZZawMD##oCoK`^$d)d$W<&SW?5>0e+FJc9dE>f_KAT;@p7_m_%}#Nk*BQRTdkdaYPR)EWyjc>am~cperZ#SxRz%dVtt0R3b6Jb|OIW8J
0<_Y|WX!2L#BRJ(%NBKwVs<~7g_YwaiQR`x_W9Kr{9N4~be_2-I){~6t@V=Zi)T%E+niDw{9>`dM_u&rM`zb2kdK$lxPj7xJ|YyHgUb%b(zB0S
v5%e)kWtUla74%)oK>bumyp{(YU?KXdf1UL$>CJLq9Y!O1w33PML!*`fOYn9B>hY$c{XkWUf`{VZ*vx~kMFF5D;sQBPZ?3Rw}nf$n{TC^mMPK8
zgw|>r33iGhFRF#Nr@hlUx?S4y77&Uu-t_gW!Tu#9(<{&nkC2e`IFt&5dBZhY(Z-|`Jzxr<17iRmc9+UPuWW@t<lH1RjUZ+@ie-rb`XzuQev|*
5RAMv#k`$aw3f#_e0uZ*_UW@?<e_nuUFCtu<9u!Y!jK2-j9LEpbxRXFQLdC;ncK()Eg8dZO#*h{v@IL1(N34H&*T;h4AMq7i#Tq!$-EaL64++L
UHn$E3zw*g5d)tNq;9Xx-uaY>@r&!I=9(<sy(pRPO+7-7TToBW?#bXyI-P>bB2w7Cr#<X|;%T;cX$#RR93)1vr%1AyJR7#|Iaxog0)02yLEd5+
Jay&}6H)RO`Q2T|xnJ@Q3ppEMAA_0rkn>*j<ZLGdXYkMw+Z`lFo#3$U7&@_NG73~0Li~r9*n_&SQGrMqttp&?9V@;dv*_QjkGd--#Oo<ul2k!`
J1uS>lBUjQ$J96B`DsmTdTvwZGavi=chmScyiJ-NFYIlqn6J`gab=GEwDJ1(?_bVpo_O(*gW-L_=0Sp*E{*qSGI?#z_i<2f@)>;IB%YhmbbCP8
p<$d^Q~B`bCc)H{rh2OdtUphNYj&Z8yQ%p$(e;?ck1Q;u>$ZNRqfBPdUt(J6_M{a4r$zPr(4(!~vfO?4o7#u@vns^6M+TnoFK8t-eTqo2Z~g5I
KeKN-o4fA~Ya2F!Z5nJN5u$Fi%5r^v|2;XB?iva{NtX0Qwh>~IN7LoAJn%IBSweX~qjO|ph`*E@+maOv_Jgu~$$V4(vD-ZEsN_ZLs|+`q8L49D
3>_pk?F;#PrynK#-mX~v%t89#$p+eNrWW6RK?t5auNvm7UnH&t2CTSkKB{x_gqUMjDd)6UwoCc~t9nh8o|>_Z-C<otuGq$~TGRab{+^C>q+&h}
bSq}JK0VE@lU3qVXLJd5cPtxttBXu1+Qm+=n$5PAEn&ZBjAQ2)B+{x&-LXiiBWaj!%r>5pVGk&r17Svi4SSKnKC1S@fs#*2`7K-Qx5tMhZq32T
s-A515-C#IG7**3_|wJ*!?}{2lVn{*GD)5HolG?0;v745+V*W8ZWS0u);lkuJDy)9it~?AbyvOVPp4Js=&c@X`I!R#X}@Fij$t8gQm!T)nYfJ~
JXzeH_vkX;Y5aB~AgM+djZ)@zuPo*tY*ggT8O>l7?UVGX4?H?e@jCusR6=WS9wJ{VuhQE@hOk=#ALlnbBMrW}6nE_za5y0b+uP>T#Z|}HW`(ot
5;=Re@>mhQ{Yy4|{JkCPZXV4#iJzg9hI#bu;O*q&EGNEWct5R5CUPsL3_;X2Ykt!FgRK3iEc(*+7W(}LGwk(AiJmv;h3^NC!I2Z1p~_sAy{XoO
j|d(jXWQ41zHc+JOTcEjS@Ak3sW+pJ`*o<Wn@bP-=h2~UsjT?0B|Cp>3AVaCjQ8t|CXe3c&=HsR(!&CuaJu(hc-PQGj@W9j)MR(|u!#qW-PwRH
Urs|mRtRkWjfs48<~_}?FJUYqQdu{Lem45R02_BfhF+t$omi}oAqLtna9+qM>_0vV>~AkbFO~9%^YsEay;~oJ%oU*)oJfQ@9uL`>Pb8a%B6XWZ
-|N_a^AmSiGVyNHllDRTlw`uc-fHWx_GGaAC9~$H;`uY0w@P~3fASWXHt}Jb{Y;nYrg3e~4yvUa98?pTrW2L>ntHnm><7BXki+jw?GJ8$Ykz!|
7T@JZNBO=w2^&`ov06Lt(zQ~?^!r<9@MlvSZtoQz{uQqR*7@94_FnR2dSgumH)?tVe_dEUzbgJV+g7`UUDhq$6ffG&?pWK$Z7<nEvvzj)gI_#r
dwdWJ`ucOX_eZi@TpD4nOFpFCF2^4QT=4^iH#mN_C_Vw{_;J)zd|W7;&W#zs>7_;Fx|A&IdNzsObZ{Q7ypc(FeZE1a4V$ogzOHA_R&=t_LI-IL
iz&En{1|puiaLAAbv&y!|2STndjsZoo+llv6me*qG8QOp!E^na@gdJoNGQCT_V4M$GoKl-=jR77HEyHmP`4ENbE6i`6M0HGxE)4uj42UGX4sK$
tz=Q+YBqas43;{wAL<ibS>2i>)@ajM*1BpDk=ZN8FTP#K5j`4)wBlWv=S_+1Cc`XtPoNmTVC4bs_SSJ^rq)UF(j|e!jsL=0N<HK1Y?S5>=!bD7
a`U;X<&N`34&LA=tUJy`*nY%wPV?E4_%#0cYxexcUP1zWYO!@^Hsol`Vmb#(@t4m{WNx}P=kmZJwx2fUrzIRG;k!DRM5A(Q^v>0^T3rHteX%@S
$LQlZhn(@AscH1{CDz<ElfKgu%d~NH(?fis{X7}m8Oth~k7XMj-s5)3Gq|AaCJLASf(JJb;+on>JLhXWJW60Je7Na^4-LFU%@t~_?(<P}biNmv
-7m|Yig|;t4BsJkS7zfmBUY$p#w|A0E0#?fe+P-(PRBQ1VtU5%C0J<mOmxND2uo@-(*YY7v9$xI$hD^F^y2qT>_W$dbkk0Z;*M#vg4(fM3DQlc
K0@4#S1I(XiLvzX)EYW1|0P>|Sejp6)y+PHSnil@dfX5vYj$Jp9M)zqi59glr+pBIyEHunUAf<a4?eWSi_68>x-1)V!WuA=UPo44@W;2uPUf2(
e2G8lBoVK}rub@9D?8EpA)WVpJ=eVRFq_oePtC4(rnT%P@p*+Y{L43#S-0tW$VEYzjS4Qo*KW!qXV>NM$?*``74Vhly{rfA%3h-COCau880Eh$
oOV;&PivSv&})w0#YeyT(!zm(bgYLg>oDJiEsQY)=Nqmtbm|HD=v2X`ZaYQPl=Wyk3kL5jA3`@d*;sy;E7o5xg+HeI^5-jA@mJox!hbt##Hu>B
@Sk%h@~v7_`5_;=ak*&=U%4cnKmEiGzB7*C&k?NWt835V8zxCKUAte&J=Gj&U+A!e&OgWDcXHOUhPeW?(bz(6EcZBWOVy^eC}FPN$Yy#|rZqRC
Hj?%`)WXi%V#w}DSK@ErBywA8gSq2kPxDV){=~lfCQM9)thr|19oRcwgg;Sn1wHTPdivTyCGL9r>D(jJK5#?hg1N0(m*`jD7<!dv9y>uThVMQ~
o_lG6H<YvnlEPjGQqd%gBZaGftj}!F>L`kpJ}{3Ytg^>(X`+Pn<|BQ-WP0*DO}@Kx8(XAX{G&%SCIv>zS?PldxL-f&<3%0;&<$b4@w+|K`RD_A
FD1mBVYE>Aj8?q-@Cs~jLZ9qh-VKY*l<>S<8Qf4*hfQ|Z;8h$~Vmav&c5Ke3LYkVut1yR-%AZZ&Q@e<p)((-Ct4D*m=2JSiP#d*={LCqv9RvF6
VK5Qb;@?iG(@ShzvFlqz%2O{AzYZD(Ctg75U&COsA`e+VjKeQpFC+2iUJ@s{0C?<E29?{+z?1TJIyGC5FSC9Ry+~c0j1JI5{snL7th4j^rzTm_
8)j=^U0+o^BEUx--iulN+m_g_G=v^T$*i!D7yEkKQu>|cL)zrXZ&+=4GTf9)AiWL3{26*>^pvx6*bpUgKKAHjRV0-8YJ#Qgp7hB?ZFK{1TbKXn
KQFPT2U6KCSqb{#qEh<hG-cL$$z=BP93498gArS<bRK`cuR*7q1mVos1oo!mF%oI=mKZ-<Ogo6~!!K@4VUHLZ(88+}=(g4_Ht$9R`=K<3o~pBm
4!%NY=O>HVgVMR6?{$@4(6@lC?h>P4Jo$`wP4YyO2J;x@dnRndY$4WtyA^Ir86b&M1y~zSDp7KEBlhOfth3-PQk|iS1%xy3QpZFbx4MNrp~qv*
emlT^QFlZOB}~{?frO2@y@Qq-AINKW<FI4n$FO2IZ&E&Gg0xwFB>tqI#BLnlNg^U9lWp0Vw9?l%^sC$hY;aZ&Hd1IMca%yHb(Rocc`^ER-evAy
<wZm(SC-bbdBzrOh^MRd+qmlumH1*oM*QrVT(-?6oCG(!(LJm8qN4diY|U7j4fe{$_J({cb%{fh){|K8>T58*F^0W(L6&Y8AfQqr%H24;leRyg
!HRaBplxHEiSVdu{H!5_{z$dp#6x$9)f0C*ZfXLp>$Mlt69qWqN1L*m$;ssWvKq=twT<Y`D29_`#c|&2Uc9sDBEeSWXxB6@JN@QZ7AmelUW69g
)VYe4IrI$%H{ZoqqBgQq&iCL?<JI{cZP|3dkPTO)e<6RD;05mRDHlF^REjT*y2?rl*z@Q2mD8Zw!v>j!v3CZ};f#0J=^f!m@ZD9*>9;FVSYdx#
w&m_rZq7RyI_%YER<Or_6<U<Se{iOoo+w$&e#%=&cU{(`bH;nnSz^=pnmgiIg#dH<y^{qk7$?PDSggpV6hCFv6;H9#?cV_`*^ODwB>Kn70C&2N
pxa5Zv^@?XbqS3)HliBWOtVLFOXtJr40C)_s-5)O++Y`0Pp74(U%>~K?}Bq~D*V@^l%KWd75$>pkz872L+U5Yq+`QvxSs9{`CSL3=uaZ=NN#Ns
?>wgy83?rC)fbLpgT51_OraXhR<q@Q*wl&NJjlgc+V`Tmfe7x4nY!E{^J+HNe<MD+FrDq;eJ6Fw(QLq-V(idR3MVa=k#eQ!Y}w^u5*A`hkCs;=
;%qK@c;f&GU8ls(H5)~?ZH^}ozHKBkx2K>>p>0HNvNf61HiKM9lEK9<cVO<g9VpL95|ic2$>yRltU}KyVz$4T>^(OTZ`?9W3O2lFn%!Km`L{;m
v!xgD)+16X!{FPuU*HfgO<G;enoQ7k!#lGov84STEYLWPR&i3N%@$3hr+YskF(I9}|ELnVTlyZ)*j7wWn6e$u{(70Xtt^DKvEx_{sh}FFrP!OZ
C(&YzBs*2@2npR#Pg*aZVwGu0)_;>Uy|g->?%#Nv9C&pUU&<0^{T>{nyIr5+;J{=!ZM%o9jxpt*3Gt<uc6ZX=EpzGUS|xht27UJH2_3#8<wQi+
E~Yn!OL9xRKhfVF)Ub<181lzY?xs5N1@Cu`!OI^U!g<@~;|}jkx^BfI{MqsWgepnV35gHj;m6T*^zj%hpXPy2n@(V}!<Li&zDu~pv<>$h*+XmY
Z6}YfJRrhP%J7;wH(2~OhVFms3r=Tt(aOs8XoGVC9$e#vFIbf0_iBfUM8GC?>(pfYHZuwzThNP*xAKVHBx%}$_uxl|QHV{cUGzrZkEl6}r8QkU
$UzlVw*2{4>~|#>2inHcY7*^O*Zwf=BL3r(=wc=^%y*QS{C|IA`O|;!ImI|GH5DV{mn<M#BhQh*)4TB=nHF3qCQ7hh0mO+b6Dc)KCUmMknP0d9
A3kgVZB8!WN?~%NEC4uhUf7Clpw2fvfiI(XkaiOt+-4dAPsIXYee5l!X-PCPm>`c+og?vOZD)e^ykS-@bj7=7)3Dz5Fi{wv1uEMnLeaGQ$U-QW
8Vb*b7YAqJs!@BPrnZ_am3#@Z207$KttPQ>GQn+?(};YL5Gks*MY(4u62po{{IW-g$PX#Q$6JSy-yTV7qR|m%Ouh`RDVhwSv%Scq4Xemo;*Fda
<^ilRBwy~=ahh|6nAU|`IeOh<NMX+=u-&`R_TVfD*bz_!T07I3+e$^Ss_-6CJmNx*i0<c2tQ!q2(n-*>b|zJFN)dIN7?MY2wG8MtQWMH=LBBFZ
DP7m#eSS5>9Nu+{dW?0+)5GUDJ6`R^^D>{q*`~**oASmIuVWp|VUwxI%KagDgi7KETlI*?o-}6cmjuY1+mDLw-Db9N;*qwXD?ZpEP2S5oqYX<h
L%nDZb4k_`iJO)qix=u35TFh-r9N^B=olE>d4~$|6o+8{I;b&K1CgaGP~~I;<hU~#6&oEzyq)@3_3c9RI^iC#blz;jbKMVGo6e)U7ClJNpTlwc
Bm*1!7EsF6QBV@qhnC;oFrl9XA#;Hf3SZO+PgS>5>)0rmdP5I}&Y2K{npPB$kcM1Zj6gKU4&;2N;Vs_M<e)o)f?ERdomuN~><ShO=X&7-LndhB
k|7vndXp)e?}dsIzwiW3o`wxaTcOZSpA2n(OX-Uk;+|<$Nd1Kz8LYQQD#~V{c&Z0ITq1$OR@NbrXbl)H=t0Z9J;}!h-@(@Q6uQ181`Dp1C;6pM
nH%E;NVUB?>bERH1F>yroW~Gyx;Tz^-+Kq9m#AXy#(cP8;7M*%^{{O51Ol33M0@&IX3vBn7{0XtK;&NI;QdH+ea$0SsdW&osyjm|hP^~QTSpT8
T@ghM1QPxmQxZ4M8Z8Lh2MSj#(3vF#%=>r=JlWZd2phd++{W}$noG{Y)4=1*^QGnRu_72A?S6|Mbgw5zT~(pCeGOCd`a31lluv!vl0w|99Z;@R
4ISd8U_WpQ>;;@*rN%0_?NyEP4Jy!@LrUZTR|>@_q%)Esi^*8-V!H!%QaI^p2Rtvo#nT(##!P!~jk1iCCA+<?nX2PUkf6j&IFo-FZ7)nj8OLft
H7k_zuyRC=!-8nELj#1)`msVS2>nqnv9M7=6f9vYsJTf}TK0UHAmjs^0y)gKR%uk(>WjvzuLLjQcMJ$<gY%3@P<t#I4eESjdhOpp#>FbQ>$IPd
jP@bhy6(WaOg)ryBbOq1Stx$h5h|gkoyi#1N7sLw2a`I|Y%hDBMSjx~Ao|2ZhBH7TweLX?A`(G0WwoO@abmD6GLll~$bgi=Xk2pp31|OT10*Y_
fj%k+Ba09Bn23mWW>5A9>TqZa+Ir|KFVB7f%qZRsz0$85?;Ct&3T`QbWRo7c@cAU#x+@w5tc-&qog1hiBL)m+6;R#H{z%1jJ(vm};Dx*0L((!s
lu^bPG;mWD-L4RUfN4?iX_+ld-jWPk+BPD;d!-O|!<ssBB^*rvgnD%q$oo5Wl!np-bZ){4)IVk)hhxwKi=9{7J)GzVcS;B~t3?8Mno=Y_4A9#x
<I#p2ebhp09c26FCisgqfYJIDkfJb`+>LW06@k6bl@*UR-{p`gN6m<N`!w>UQWb>GltPJj2g9qLPn05iffFqPwle!rwM7ZMyKxOhrb@zPgA%mf
#~%3S+?gFmA5w~nqj}XzBcNk)nt75m1NtN0L&bAJq-Nj&H=1M6<P+tv=9Cd9s9GO-Z|p>|Ta@t7SVIo2@5`(gJO^#hj=~icE3|JmZan`g0of+a
1^PfEejb=kRod)9$3FC;)Bf>jdFTk5C?bp&RW+f0$9FufY~GJKyoOAo<FIGIR(LV=jgoD2!ikoyc;2zIO!b@urt@(v$j)m)m75P!$N5un+Trb>
-fW6ro$-Z-F*DISbvcxr@PkFY1ZvT;7G7$YBq5tKvEgGL>M%cwDhDQ!E!nMT+p0JwLC2igrtk@g$IIb8kt5L5y@xdMB}szD6dasApE6i*gORG8
3`&Y`kWya`tk`cwR()vYZMkYi7UXK8hD$3*n%zV=HghWS6_7+zl19N)neoWV+?=ZImm{~TL@E1g2VqQlEjmzd0T(h;scQ0u+3sbJ4i0srkFx@Z
o8}1hywr@^dZ`f7$4S89&I734z?8gNm<--^M|iy5f@DUS2!6Ugms%=!52WRf13zaA3Gf+Uil0A4VR`2$$3@?n?*S$##8(KVnx6p?{XuA0r-gkZ
6TskJ8XSM=$9(rIK$p_jkrm6@klt}kB2`q6!p}WM1vZX&Md)j=xEqHOz3fQx17*}Dkb#s_;vspU3hpe*fgOGF*tM<|Qr~QV%k$@AtF%URfD*tw
#V?eD-7qsb^Dwl3^`#Eze}K7OgRowbk3I^F!6u7h!ED1B=8n>MGD~YT&Xj0maPJ*xuMMZJ&Zy=jwM-;62ZsT=i_rlEA0#_g1*No%P;qUCDKDw>
kY-qha{9bU`u+g4_tq(L!MzncWethn$yKQK-C9ta<wq3mI*}qvRqVN87g+C6CGV^As3^5K;#s;7t9~ja;lV|C!I#}6-1!Qc6EzwAwn!H1=>)+=
v+KwwBbBUmmce5qh4Iq>3NP96mNTkmAL$UXWz^vi>QnIGl%D=ZjV$hh<VP`N`^HqTDbk1Qa`ITkUjV<Cz5|kbC*qhl(Zqq$BR=X$j8<4ZV<tZe
N56|jJ@xX;<+eMV7tRyW`OOa*-6!{9zm6zaPmPDO2TPe+w;=G$HiOT_)~K&8gE5<^4jrfvHZTVey#7L^rM_YwR5n9dQVnukWP-M)B9t(99V6$N
+SpT*!)uL6hsdM|Sn?Z1iIp$38x^4nvubiE)3f4m<+TvJGL{7Qr<si+J}R(NR0&x%2f%^P7a+DEpP8+ez>K{r#c0PWKy>OG>N>TT0%uh?_d0{2
4urt$+i@I+M~4{Gg}zkX+k%G0bEA0KZV{Yde`jj!xy77nj~FUy$dI@5S+d;*rFhPh<$XNG^*b32sR5?NC7+T~h~_Co>hTJ?F}2XGhU4(+4psQv
l_TsTNL6WOQ1eCVdD%NPDNZ`Y@#PjUrhbIVYfWRkG_Ug>1R&<lqA2Dg^zhCbOk-p-qbZB+t&Q)*XHqJMG4-Nz9Wx?-is$PtMY#>6apv}(=WL7K
%&5FDZ*-q!%6n9BmU8Lt<u%siV*g7e=+19|YRoA-YReuZ7j+QVpLv3~Z9ljG6|^RL3f^@s9tJjqLwCVR@E53MVi#}c1WellUj;tHiNIMnyulDH
6Kg>iBA+2So#$xw;ybYWtRR*M7N?$vF{sbA65SkbM`zDga$Y?UC+m9bA+a}!$rqXo7fuf{m9kriviCNiYb?+ak2&~(#T4v1Q;=+lSVE%4X)_h`
#PK{gV-mAS8r^#}3Z?WG5WnjaP}>e$NbOt6J25;5>C*Nn^?3|)W!hfOma5qx?=uEIG=8B{T#b?9hs;Lf&Go#g_JzFLGhQ*z#1be6`!`hX*~8$|
&TB9^nr$~H;U;pqc!<~7J|3y31i}0<yBObH9CX)xHk#`@K&?~1%4D47^C}(B!j7907%F-v@9Kk0<e7MjGZJ6U3z{<tywyq|dY%GfTWE;JTIm3n
Ck3>@Q);=O7c|LXsIrcrYVW%PclK^DY+r&F4;w?;k;P~hG9U$)L@2v}50GvakCI+=Bj=q`;AeK2aW{EJg=0%(%1Cg6Y9BG*9cE&$Q6iAD6{r9k
Us85uC#rL@L0?J%Z{D&KZ902~%F%d>G$+cD!X+Qj5glXX(6tg4K6fP&CK0f;DuV1RIg74ZoX3x7ed>e#5~L|n!+aFY#NX#hl8}$ujQnJ0Tr>Lv
<R*_Mi<CQ2p@kjXUem<ft5+x2N{sQjF%xl$xHs1Mun6YJCPT8bF`l!Pq29lr0q6R5q30(ocye+2XwIibXqe9D>^2{!RBp#ny&G9T-(R4ch1-yM
h9K(ORERDINJ8&16ZHI`Jbn|A3C3HeLE2d%EHKv$o-GJw<R*<Gix&4Vq3&Cef3rAbui4E@ZC%M6dU}@%aMUJtw|s38rt#bQ0%~DL9va#$O1i(k
gjv-TSj?8fn`+d_Ix{osd|(M@!1NBfzgh^Ny1gC2g6C-85)C9ZdM%kJmC7h{4uRq>Cu-0IVgD&Iq~X3f@=DzUha@+UsH)}2ODq=U-OGl;kzr=#
D?@NCq=EW+6GW;Kz~uBvG<d8JeUiPvbT8Nm6DB=FaS^S|&3n^{WT*&nS@n$y%}s<D1s=3+(;-!=J&cWG5BSZ|Bza<!$h+JC=GM(BPWS$E)NlE6
lva%*tlmYV)jJJQjbjcvedjxBw~2xg0|!u$Zsi!OJ3-y~380x*g>IKrq6GFhOgM88+4l-^Rw_M3av{akT(=%7il>6VG*<Ac9`A=BId3NY(PXsx
X*3*H-OlM1BOocK3|A5+p}xQjYOSdmv(0w~qZo7m9W|eW#4a2~?kD#k4f`m#Shc`zJO3@S=L-)tmdBtFLkaX!X%6+Fb1(CLO)=FIT*e4n`hn(-
@#u@le#Dt`2E0#4qlOdHfqm75_FSLDX!6g)jr-4-smBnryt)=irDs#`)h3dQLxHHixDKs}s^r9}g%L^9NoenlI%r>PfZMA!!j|nh<lWjs)Tk^;
OfDqAm09ITM8Fg$slB$Fr~4G_1g0QtITySJz3?v8H001R4yyFZ&>I^Q>@u(yIcDa-{Ba{7%<BZ(!m*6rrbbw>n1#5iF!&}DPwKQY@acJ3pq0Oi
>dP&IF0ooL9*M_+x!PFqNEDf{*_4P(D}vUj9@w;|0@N4mg-VMX(9kzRUDVo+Z2YvqbDIY;DC*#deRY9+xs8oO_WjHoi&q@ESuYv7CLW?v&QP6A
b5WXN4&2(Y7OmWOkr|e(gcZprkmHNPpqWvOGTsbAkasBTT_sMWA`*CGEfvt1XNzF@MK2)Dgo^$Y1$3z`C~Y@GuQnZo+X-?|-=78nA8)|9tFFkU
Nfn&Kq`<#$89a0EgDn;-;U<%WE>?b}PCzDS>sU{uRVjwf)oy^XzAa3Wk}9eVN<=BIu0g880><ImbV~KmXcCmChaXf-0-<q3=zf$X^P*x5nJ8P0
nB(73RQoH~arhBhy}KErrhaA2q#eLun=UVk+KN`3wWkDq#(_(*JlQt30IB65R4I5325V;!=er8bw2vCRo5#+9%HxCZ`Q;vnb{|J-f|}qqZwSIg
7Neez=EQVS3i9*efq<qkEN87z*TlzY>Gd^KocsWKvsxGSsVY<Ln@eHg69E(#Ka=b&^hdot6UY;9%!K$~L$<f3*-5ozg7_h6l4?^9<e&^;E{KqV
ma9x#&IsqFMHeh6u|Z1ZNAZ;pCa_FG3pI+RG-Pa7Kw6QBU??SzwvQ(eCYKG%E51+-uT}7^ho;E<Srp2Nlt!P@a^aDu9jP{Y1KL^H&^;|31jmTs
skL($#@QZgs_ubV+8SseU=co^e-Wft3qVADIfeGxk(93#xf-HI6g-82(pZlil5>&5kM(xf`>iNXP#;YE_BT!%e*&F8wv(dT-l1)ZGkK*Qos?#m
3bRhz4{cn&mU>qxiM;oD!2QBtbRc&!GcI@s3_A}~-%6@cqtR&;x$O*<7b0!vyQ%`c{glP{GH)R%K9T9)aL4xW-J59l=~?iQH=C5^HKD~B-#LeU
MB&zvKp>vUXjfkw6V|3nWJ<1~)iq;~x4S#Kt*ybhZJUF(WyL{U-H$$0F$ol+)Zs&!A6OUUz>#NzFcv?DHE2IVuew1%>ztjqg*43nDor}nbD_Q4
g&6K|2i|WkjIZDoN{U*B=6jx??oTfRIsQg)IVp|2Gj+(j5NFhUO^OsQzYRKzI;r%#-bmFUoujg=0V*BipmgvP$68m4ILU8^E|D`Fr5`=9PK6UJ
)Ko{F&4=Jj*j1(j|AsOL$3n}KD{v~-2EDf1!!uYb1uswRMJvbTQYxz-P%-<(;a<NHI(#euIwMvi(eufuHBcAJoEbyJ9ao@tJ%u<fNS8$IRKZm?
975&pN8dfXaohb+<fPOOKbEoR*8C@EzMM6#l*&UQ;;ZqaaRs0%8jV!0pXHrjwGp4G8IOx^Hd2gF6B09xZ~Vd+h3jM@F{{`GZv{T#Ngp)vsnXHp
P>?uu(>IZ?#A|4pQpp5C3~~3<p;8|1!2`40U{B#{Vx@PNnOSoQqPLr%aE(Ubnl&|y*h+!SxKQe#Vieqr5GT?a59}^F-=rQfHP~WQKcqwsq1UhP
!ur(nApS9oI4P_n!3Kws=kXOtsV)#k*U00>q*%OJ;WIQPUWDgD{t!QB7Jjch8f!ao@m`B=RA;&iX`IM{*CW+%%4sr18s0O#+jfA@luID4u0{^-
GQ`<$uTtE{hmnw(v|Y@qMCSdZ2F?}VnY?-mWB+6eRG!zv;O)b}F<uXCb6Q}7uK>xJ(EwTbHsr`U84~WROB%~kdDFgSGQ%CYR8sh9B)e3H*ZJ6j
${OiqoL7BgM8$F&tJ{n~sx6NZ(a&bWk9>ihY&f%^YAaJ32+(D^hqt)a6n!5Mflnn})a*yOOj%SABXi#XLW^aYHo@ss{gctmBEvJxN5iAMO;47>
OW#w}ti@{R*pK;$?wtt=JzM@CzRiTKr|)ay&4cDaNhwKWC?u)AXYCV}6cRFvLXsqkB%xWFN2NidilTv1eb3sbP${I8q0Cce5+Z(hynz4pyn}tM
wby-r?tSgWJ@`A=SaIz-V>%>)%%5n8aGA`#IKLBRYz;9as{%(ID1mjS9y2qtJ~E9L<S;cv6IWW+asDFG<n8rFvgvySSj;~wkn6vS{;lij3fB&p
E2l*Y9bL#7zg6VYDs5u0=nf}X(ghv|mSMNeb@KbGC)s>QoK&4&fpeaO!Gnn{WYN7tu)A$Lj5gPzD!=aHqvI=}g^CFHrcN~4*9#hkQTWt&3DiiB
rA796pgY=wUM|?kC2`4ESX%*_8qGMj_AIgZtte#QN>hI576fJQz%|RiajRabQ$wLIM#(AA%iBLOZF^hL+Es&|69Jm1982XAYH+hbI=;=3pp(7A
K=;B{CaZWnWxD+FpsWP=9=HjlDvaUv3`j@p4yI=~kvX?n13Z%BQU9uXL)_UHuy)f_9C`MKfv0}hdE*t3g@0hub4B#qd6ZcjF2rm06c?(sV_wY%
kn^sD*}k{A8?%F%Me`2h!JI4L|Gb~knlg%ZnW`Xe2!f5lFPTpklbE@#(VR~8Xh?I)24j_dV0`r~a3?hJ*Ay8}D2Qf06s=|sE_Q+FrLzU*Y7&Bj
<r6Wzshc}<ay0yv)57h76GEji-He;G6WT8EW=#BxxahPoTvoteCb#t(HwsrXbqB05F=?G3C9VTSZHz(GvWU5`iV+kX=)#%aJzV)Y2hMW#IV^9r
gfN`~tAHGDoK|~4=zCcmgV%jw5{HWrR+KW|eu?3FYQjBQ^RHLaXF&7*rJT6U=lZ8A#Q>8-G2neKmp*+j-Z8h~J|qtV7h?mS+oplKO_`N$=Or8)
nJ7?B{UmJg`o$e6HNv(6duExqFNzFOrmbPI<$}Zn$kN&hT=^o*>Dj|wy>S{hYTx7*nJ9v{I6>d8x41g=E+_v|6XXgqu*(c^M|dxe8mZ;xdl}=j
<FQr>HEWp|Hx))je~3FmN4OIQ5}~T04eyJKP|ue!II`asMeoeP%9MK$)fbBw=l!c!rZXf)9ftMBQuOoKqs+!F+RXb=XAnz*xFn@e()m%0$ZWX{
`M)<ZCtiiX-#sym{N+0CSKAjs^x2uPd$KV!7j}ZWND^*pn@q57DV&zHN2j(I*wn2C!axPm<?krS4=NF=Z0Tn9wj5_J?92s|q6PS@_A7pFoC+f+
4at8Q)0nvjl<1fO9q5m{$L)=r1g=S)kW#D!OqBxmYq~QsWwPYSejj|$@Gskx1#;AH7EX^;q6e3o!!ga7oD5Ee<7iIxa?{DOwB<ObSDXk3CljtB
4AM=aV4UxBVc@+j^!Ta<NN*MjM^8(`zN#~D%*u*(U6NyF&Q2f}wgSdZm_sA>P9pt-;*1>e0w@s&$<Yy@IAa*A<&9xz;c~(S#?wQaw8>GiW{~+l
g?iMKVL|31H2-1*!YU3GttE+)%3d_w6$V?z9YW2O0pQj<M1oY5seH~-a@Vv9-pi!ZEq@o%bFm)<yEim)@&}d4t&L91ZmmA1O6w|~*_6Xg8C`^b
^XD-cD=ixRPs`!Si$y}Gk0zk?%@%7*^|@UilbFO+SGnpn(T#I54x*>>Q8bcS1h*Hg=DOZ~=0et%;grV?9C*m1O4UQ$6uJU^e^qmDI(@my{L9Rw
9j7=S8D(zkn(vJ7?uqDlbrarZOwl&+C^y{c%dGjE$?07;K|ZEmxNeUk^^EdoUdV3%9q$0HW8Mkw$n^tENLP{IWtTH!UsTIYm~wzIR5^v(SO22j
XJ4lFpI3bD%!iT#y<EmK4NkAS8de(XKtYdrqt3l9Mt|!YCa6WoHS^`*w#^F8Zcl*MXX?;+o+ww#=wW@OE|HA2gvMR*II>uZ&f8jndn!HQAFBwj
kFmoJQzuw^$s0W`-NMDTX<U_#1;p6&q5ql;&S#xB%<Of+r1OSwxM?zhIhDfja8rCgDiqQ#I^c&ZJ8)Cd4Q|#<C*1#PA1IbC1i|cZ_>*YRD3<O4
<6PZfhvEX^ZTC%r&9X@_Hfj}q3iPJuD;4O6rp4gHe-i$f(%*RW;J^7Qt_7dSK1dBx#wlY9nPm<PT=Y-iPMSMeO}(K3=C1({d`v(QaSxhfZ;PIJ
?ijswAsEbvhPRhLW0s?~aLmCEa7o({e7C-1zAi09MtU5brj`UHiXV|=Z-SdGD%=&{VZno2{xo#MdQe#9N>BT1GV#p~xV7^tH%}~@8FyI&7spM-
U8fDeIB+$w%z7=nedj#4^HvOKn#OVi^J|c?D8q5LtKbcP6kk8p#f8m3V5jV9?n#gZKK?il$9JS5uhar0LW9N~`N|nCG{L^Jv*@b+4lM3T<@z#J
XhVW1G0(ZpWZo^sjfZw&KwXJo^X^>K6?EY}i3*bQ@&rt}+k^+i&*AE~3k6T-xiOXwSDAjh?~Ib!BH^WfO#J%xT*&0_z^;mD_}cN0c}@FqoL8){
^2!9<^@<2j*eZdF>MCZ*tkr_)N}8O;$&+01`V>@(k471(N6>Y44qCd8Wo8Zd;g(h25bfuWvPA+^SsTi9yO^SJ5(D?5PT_vj9JD-s8nrfz=lWLx
Q*9=Ir53qxShx-5Om$*z$m>(F`fx#!ktcS3>f;KFN0Y6Ky>Oag0g5eeh4(A32$+&>*kJntC+#tARJMGHA4{#^$hly6GV}rxXQbfF69HV?Ej6rD
v4?NYJPxn^0{ddS{^gjhBv3yeOb04p(ZUR7$4y-tqxl}E){Z5kx1OLgXD7kcN*8MLECzR5_(8%4c^aGd39?q-z)G=rnlSe+);2q$$DCe_Er_QQ
JBAoz)iZ+NM+&sRO`KM5jU`fJrHIawa-6$9irR|H)3sf#g012XP&`Kjr}`Pg)#740qvjxVWL!Y~OM|pKwZSrEcmO4~yWq~zS=4ID2I4cW6zv+F
=;_a;LLGYvV)Y~i`<FU%T02x}&tNLZYX9OUezhaBvKNqH8BNskcEde!YFHr}jV5JZasP`j%yft&Z~U~mU%s-mKI$V>?6}NqT-Qf@ui0~6TSRb7
hb}DgT|y7N3@1I3I?OO^ruO&zg;njIbcj!Aoc*>3HaEqAQO<SdeE(J0CBK;1tgWS}!ePSaM6&GGMP^yXIlRy}ny&v^hj(2xQO>}f292ylwGabg
iCh+3ZV@40$Mxc^t?4LMc>^xre~ZDaE((^+fbp7rT<ElN?!VPB;1m=>3oBKDk%|_E1a)DR5(`4jC*0U=eyEYJO5CRRL3{CDAc~s>BDGNs@9*SV
MPLq&eyTx#B=s|%3q0wAkFy~~$``bhcF>^L=G5xLW$tO(IVf<K5u96{i1#f8q)$2$55Ac|pM3g)s|OxJ<f()B*YYoH)Dfflk%6RBD+M~fUdIhB
AzbOo3TDc5Df}e)oN;zngXQ(lg`e=Z;D^rz!L)o`__{X^rQfSz`^PYxtH?60vmY=~lh$%(BT-D?j_YtmZ9Uku?O_heiGkqlKKOR7fUz-LEvWkM
Bjc@*jG6~;GAZ*d;Z8&>lfCeyuz8;=b7f)_tO@wYOdd{yPd4wkihx1pa?fkQS)#%``I8NGX@$6JFp^o=cR=tl-hpvPWBd`<&OID4z`K5Pkh?!0
3hQ5TU*4=o>CL;j-Ex-n!%7((du_6y)2|n1?EVRBt3v6|UPUVP{5ALbs68Fpn}yPmi7@kaz98D=ra&t5F+N&b-mtVSjuYAMkMSQ4Qr8^>8y^R9
>8E2Mbn-U5xrXOnXyl<9+{fi<_2{^}8eD(KF$y-eP_H132d}Bq&CTjmS}_@)?knSFyg3R>2lGKBXfJvxtI-HgArlie9??h>{e%TbHg`a+(h!c`
yZ~$GW`WZ9P%P(dxG65-jEB4e-H}YdHZ>GZ4-}K~!^?5qe_{Bs{yV1YPbDg2yI|I<96^X}DtWy3BlkzI1W#&7Q1NncQsd)I^sLPA-XS5F7X1+x
ot;Jm(H6+{_>*%RLx@XGCgaeW0U5hQsr|#nv?cN@7kGz|$&v4IFF8skf8Hl7et}dN{0ck@R7pT?GYT~~G1_|XAo!;!$vf{)Z~xO??U&y8bLV|#
Y{p5{b&w+aO6Jk}OShTl<4-i)DQSjC(+k2w_sbjo-adsN*QQWs!<D#A(2wRvfxJ&!4oMlCm~ne9!Mo2dneF?mNxPdoctt$}ksdwbS2LGNmv5%s
?v-#vCLbiieZb;aDA}GPMpawiaN329uxiPA*q)Y+UcXB?6D>R9Lfq(Q*9<KB@EW#@p1{gC&D^NSVt9V>HOe{_a5n;48QZ*8CbKvZ9~j7xh}&_E
cH6e&+9?st(xqVn$KF`jyHuMHuSghmSd4D-4HN1=kphPYSHSjXFn9K52gLS9;Oh`8n*2BhE9M4qIg$_Ytcx4xY4#j`q|C$n>nvz>bOOD<OP7@H
x1xJPv+$nE2TZ=Q9h@_^;(Ch%7-uF<_AVWTD{DS6vdc56tn78%<Rd~lY?9!LwgME@gyB{-SJ--CD%CXbqYI0tQP<LZENCZWi<TPhmAr<_+Rx&p
wjHo+?@SVu@Ru2P=rCEUe~p=bKkI-0d@`Hq*d#hIv6pCQ1F>cd>AeG+_y=cvh$PM@0oPX16K@u<@6UwuJHI)T_*D@k+GY;vm9r(&Z%;(G{3(2#
sRYDmW>6!sIFKUGh}-fg>e7D>M=35L16P-`ttI2hlhAa!{J01^|4=Z0uJ1g(;~q!ouf_bjyl^sTwFd%w%3+s%D=i32q^V1UWO$Yqxj&<U3>-U1
?SJkh!PC>&Q+y^B2{dbnTH#JVc!aR-Ei-u|a|!-dr5pKwb{5S{9h(d#?*CJ`Pz|=`(mFPG)dWy(AI+b#FD8#C#<CUrkFcj)XVTKOas2Wi0k!c`
B=>Es*}qT6Qgk-q!^&LnX-6k6uomb0PtT-nS=#*8jdr}ua0A_XY(4e;u#uj9vzh-b5rC4H+Cbg+39au5qp$BVRC)6fcGXZjmLFNibK3XOGIxN8
+DlnKzWRh8WVK=5?A2^p@LZDUs>kknmCJuKe+7?5UBc`AgGA)hEsT@sV|pJepmSst3Dx{e27^cabLH8@?Tjp2^mziw&c8?HU)hl8Fk4o-DvG@~
kjbvR=0QTGvgySO9=vVdO8V-`6gojT7U9%<ve;0cFZmO~&w00uw^}}*EVKDb=DfFL#XYC9IX}j+Ehh(H-f068aOVaznOhT^xXC2NcQVM_&LEe!
{!^3}yNFImF}a@J3lsP9=qWf)BrM<K=dV0_>fa<;WmF3l=eg43(^KdUsZ81(w}R@7%oe1W#4_8%q-d#w1HJjAfZK4|ld=WU^!2*;)Tc6#pSoOw
-@g7lv3xDgZt9;zHW>WI%?rcm(d1y#xG{<yk($W&2@CkGXHWC&Q*kz6b3Cixxu3RHn)Bt2gikihLDpdf+jOy(WbY5A?~m-GUo&Ttw2aN%-F>pu
!Rr<J{y0E7AD55{t#|CX(n<W3GWn)D+dO{J$xqa-#em-&{|2<RBMI-mmv2tg;+^+QY|?eNqSmro*qBd9yO%GeyGEJv^SxH{_0NA|DbJJgO=WzD
g&co2E|tA@Vgp+mGm3r62lA>FNBI5DF0A2%E$s0%rfe~c;rEw?^D`~WNPz1b8bp53duNaF%*X=X;<_zAD@LETl~u!kKC^g#pE3NjX-{eXs#jDp
^d&uAa)OLbA@r?FC|$%^Lvgng=%liOxVUHZss1l&a;KCkev<+IMm`swAH|Qn5hM1cR-|`Gi`E!4q4E+LK56PO8Iza7&-6~B+l{k<7apTBaoxmv
x+rUNJsED@s3koU4cO220ybfN6?E=oiAcH<_DFpqs@x&={U{k)b$1EYbQF?j_x<5#Oa}RI_%qq?K8l=Py@^Cc7C^hOh%9Z3h2q?DlCk##v3O8`
PpWL0?O#>+TYo}fqMspzw;8baf)iM=tTML#tQjkNScz2{>%%@BkmFAUOrxoXtk_bEY_>Qg3+Fscq%Y@Z)3?gWc(>>^`Ru+9N3PD|PuX6i8-^74
j|12EN4tx8o;k;djW6J3Mo00kbB+>=&`fxpCM4ahh>n@Fz@~o<yj6*&zib9cZuDw?%U^R?KPiERA8DaCx4tLy_h<4iZtFlu*<G65ZO$65)nGOA
PV$qyXLHLI$KtV8A$ge`O}C~^=Z!qhl3i*EBt+YT#*f`bdk$VBrEZNRTPqs({!rwdvUy}2<H&_KLXxkW&t3BWL5|&9Pgb4mB&XD0!IZI$P^q_>
^*Py3#*V14ayG}P^4w!ozNimkg+t7~w>;f1cZ{0-%4XZg-epBT=d%WNeN_AGJH9K<i=FJ$%3izI!ERKPv)=Pvhn*`lwANL<$;t^$tOdB*+R3|*
{k3pATQVtx{Wv_tii)nJf_swI%XpUcn{=GLH`vUor#@h{_%wFBNe#bdaY|Fq(#1^!3w!^a$DMUJV_?k=Eo!pZ{i@0JMhP1c;B1|6E5Ul2U8l88
>S%WD&vN#;RH${uVn=p|o)_OfX*Z4Z9^aJR(Z*~0E^WG%Imjz5oy$i?$u)^cjOG<&@6jKN_V9-^bon)&r|HFI24I*k%2&(T@RJp-_*nmRoSb+A
_AT2$cfYge9yfQAoA=9vql-eR?ezD=cGGh5avVn=Yljl&ICC;}W+$o88%1>b%jp$&piAZF({Hk~Y49FNR${X{AAcyGAHTVUnl4&HZF~Iq8{WT3
q*GSo>aJG0@xXJmR_&mvw-ng)*FJn%r5mrhAb{U4+)WLS>NP!`Zf1R_%7!)HJB#<6O8CH~p8T}xyX>Y7KS;fM4DMZ@4;HRtX)%8Y@8;$c@v%X)
vimmPG>aq=CEKW&k1D&^dlfxXd5Lypl@ZgS4m$CIJ(0G03RWS_WW!`<cFeFJRrPSDfnCk0H`bL^Q~+9<I6!rG<Zv&CQ_$T04Y`?hfwZ_QlZ46d
aNmbO=o99VS$pc~xsGp0x<}EnRpC^1M3TQ#nZfh>J1Dt1k2*x|Cxe$v`2&67{Ov5jJ-M%tOHL+ky^_4bRXcv7qcT3vZw22Y_h@{#3Ez?K%zxgV
Oap9^Y3iLk{(4$8ue+v{`BFQFI-W1$x+YHHy~m6q>o&<!yR0F0!IV$rXV!OGoF+n3(&|`$BYo@FZ>-6hzIJH*Q$r2HUw}rgHt9_p%^wxUlSlC^
nV%dE<2@>g{HXDC`pH`2ud{{apIs(r4o6b+9kN6{={%$TL4nn%P-jonX3^?>mtePaGpWc;BN;+xBAzM54%kj&Tg^_8d0NV3id;J!JeWsBRSEaR
r3A55o_vv0C-WbEBc3Iyq=>sfpS{l|fz>z2x$qQ1zElwTORc2L^b}e4PJ-<!i)PQeim=zOgbRWi%gNFX8+PW3StPRg09dIQlA;O*WuB|x#^qYL
*j0}#x9J206=Y{RFTe%T_D$<o-si8Ce&)TBGI^@dWW6Y-%(``^WmCRNGJoE?fuAw|Xj6K6y0wnHVpA<i<UM_Tn(hX9!M3+=c#)EB@=fYEpX=4d
cdNbSJLVqX_f0fqx40(|t1-u@=9yl~uhpi8rE;{>XA~)o%;qbzpOIGUiR{zDHab1AgVYTj;gjx5u##B^SraWSI<!58bgRrIKlexQV&CubPo&g%
zq}yw&}b9UZH$EZc%IyktRQc~tZAu+0{`}x8J#{Wi3rQ)l80ARdG9cBUY|*(-6`SZid_W}QIMhwI(Jb2rJC%~i>2(7=D(!Lr=L8g3@u+=&KjF!
u^-Nip{>&w(B~KX$j#q}DPysLRxC}V7k`NHj|X>v*!goXU-At1{AReYZ?QPPag84T>&0cTW_{Ufm4$q(y9r+ryNI77)k61;mA1BwvE?5J>F`^}
Z@>we*XgI!U&5)<qP*s*PSiIGr!x;7q@CiosI=xg`t-;aehdxe8(&qj{uigSOQ-3wHeDC_KekD%i5;=_KQGBQryima+IRRz#K^k(q-;}Oxe2d7
L6U!VzlZWuw1{-}1=h|om?Sz~C4=R?WVYKh{!{aG$~mrNeXOT}QQumj!IPs<zgU%88ok67R$=IB{|u5tuE1Ma4|3c-1J=CCgUFnVpkV))*w*I4
(x_Wl`yra9unsT~K8hsPittC}Z_>uTQd&M~2^_rBf$E9v^iO0Az3m=FO*+2`=|MA6n6Za^aJvrQ8zL}%pFGt!|4v6n%hTaz6;k7nh&%hoqUlB{
K6tAtzyH$*igP3o+ePUz>C04fUlzTWV@$u@3FFk&eltOx)^yE}4)hwOOrF7Xa#kV?b_*u5W*sK%gtX)Qmz8n+^cE{dY^)Zsw1_3*WCacJmTw~F
_4rAxpI_v<ihZ=hm37#Els}@V$Jgv=<Wp0DYOe@lYYykqytGmLf`<J(sJZe|d1?HIcltc*{)d^^X2`tUE=m(OaU{q6Aalgb7u0DHP5C^QToJb*
o7<7>X%u7c4@<HnR*SZ2v{K!R7a{gk6WKgZo@Bjs<ZHDKuuJRZ_ygrx%%Gi+$mww~m?_FXZ%m`NPHK`f(=_;#gC^AOkra)3DM{{MxI=f2Uw~fY
p0HitpAxlM=cr5V6>5|2Nv>$C^M9Jw^GXGI5EAf*k$-FrflX5M#Mf6i<{_mxd>%DR6X>R<m9T(ciD5_Plg?MCd6R(z{+ZMke*4+4{4yd&IyyHr
otV?jd)2k_IO!3;mHEw=R4TK|DT|vfKT2uZr<~ZN`_QFnz4I9wI~ZWSE^fPZ^qbYzs_PV4U7v3>Xy6pvGvg0yXz-X_$hNUh!u)yv=vhthe29O#
SYU0U$XG8A`^%ervTQnkORcFYyNVxvm}%|e8%ul2B>6hOtxf#t0$#A*!dmoC4SQ~Y@L?Ye`FA&VaZ<}xHu*hPYid|?nxDLMH-E9rv}xt#^Sq+D
IW<!1WZcgWlBKoY#6WZ|<<2_sj>gaF{Stp@kP>I789XPu%eD9`hVFd9LM2+RJdVBNwTOLwM2+7uq|YCSQs(CeOG3BP2J${h4+4f8X=3~+KDRTT
GnFZ#7t?cL=jTM2_iz&#NE$<=rX+*0|2)!QoJPeXdzc)@bh`erDX!5&Vv!q4*Dlc}?j}Vr>9-TT8{kJ6y=_$5SCWhz@FU(?&P0V=;oi5X(j}L9
u>I4?*sS5W9v5Buu5Sg-{4)k7{zpmL<Xj?BxSfuyzk{PRe-XRj@$6pjo$Sk7C#cGWcv|InfrQl+;M(tsto+YWFlmPoubW{?zkNE3RfkWKzuQk?
`=OaIry_#ZoYACHJHHZ1<^3ekM4vahC(hQN$OB{TeA0g<h`?c0J_Kj*;rlB2bN=sWagQ9CQD(ztEX(ABqQ$M}r`@MV%Uoap>RG&1PGx6tWP{ZQ
`u)sNI=p!ToxL@eK7F<sy)sXbO6g=g`r|b%e-(hnUT5g>AMNNCUqQt;>haC9McAI;cbKpxiG=;M<?ZGz<X=u6f`?XS?5ab>#7okLmurf{hu_4k
&59n;PC0iP5~st8|0w07ZMK7~hy-6JTqB%(;yN?BO+%<@6;3QwC(#dHvq0$oksg<x%D3+iql7ns#2f0QaHo*II#|KmPAKME9)<G3e?>4{?IFpE
719%Fm-&+iSpK`nY})ef3<+&4CN*JGv1V`#KRUJ>xC1-+1xHqrYS+`O)tWw1FlRMg0IfXDoWMKSxU$Jl3~=!dC;nu>WB!YgInRM6Ut(#_KYV$E
KPsBd+lyqd)~a2srkV<0AA6ryo{~idObuC=-1)3uW-h&CF@<*$JYd$iY$vxmdoZHyCtca6hUZtelgGm2B=(5_BTfHsS6ej6?>nNb;BhO_ye!Vv
MBOBl#KIvzasy0{I0X&&+hEXnADKC@hjhOv<dP1F&{E+;a(zoG*+Wi~^V28L?4S~QvgR~hA#|ecZc>zVIZ#)3asEi<ZmN)cjP(AEgSQKx(NHNv
zQ-YhCKMBrw`D&uKU_kWH(T*vcE&+c$TAw7@{xOzs7;@RjinNMl!?4iAT5k_qhoi@=ex?A=v8Hg=vN=(k}K=*+rsPg;r+>c_{wDd+RR$Yo3xSJ
uWp0q0yVOKqBwu%_IdiVx`OEcyhcRIzq3VKx3fNWS#(lODtAEMfN1x9XCqu1*iWYO=<)azUj4{!P<!@=!#Vxb_<J^0(&#2b{$BLJ*qy}PQO>$j
`UPLWr11W{E_=-|ndX%Au&L@vywApH-u0~q`&Y?>emk#Z?XZ<&(=wOvM^mdILIp_s(v|GQrnl%(&_KO9r{TgMA*B09I&FE_0EZpNK$`CsGT`1w
Lu3Z%!R68XgRd*d)gzQ_KfRi-iTC96uUB*38>jFu%u8TKYyy8~WHG(zd6Z9cYvqKDDs9?7m5h^C<+C;JlZk~fMEd3&^5s2;iyforywpB)elm%y
t-nUDy6UhFqvd!ByLhUnqyXD%UZKR-`E2$jQ7YOrhE3kHfJ{E!hwJ2%alyp3yuRdXXi`OtyitjKiU&AdOTj8ved;qR2*q1I2qey#!MunZaQJf=
%68v`jvdpnS=yPuA0)^BmtR4@ac*?ONH_VF=STN_p3P5<|3)`X*iZM!iLraq42kQ_N&J8x;m5sMLLXfUA{&}=sQe6hzA*6>b!eSHpH}xVeq*b_
xl{zp-gZ$L?=gJnL0NRO8p8&c|0brpt8qqHA<d1;p|kY`tk#9IWN71fwoXig*sYz-?_afmtl)y!aDI^7Qy(NrsiS!+o=$(aY7<GFDByQ3hX4I?
H`}pEv?;Ap@MGp9Zszf3a4rm|=N3$5<E9L-_G><pzlP=PrlofL;bZmWftn*Lx44cfxAsvYw}5q?^q2L^Kf=}-71I}e&sg}JM6O(T&u_J|;|DF(
A<Ddft($DXr-=O|!4;}>n^q?KTeOueyeMY<WA9g5*Zqim%#>k8YkNqSk_G$qp#q6sznC_cs<1i>4cT2Tx7d!u@7N!+|Kne7Q?)Kkr#M|(iC+`_
n=LVzg*PFMo%k-D{y#g5W^)`v76uB(kqD<;=DOl`@;OQoJY0s*e9>hX-R4bnW6naDtQpz{*pOVwKE`<OYr)C3Z0`6GQReQrxj4=KDL(a^KxH=$
qnG&tD2iK6Q_`<vwwygZo_Yi4{D=Xgcx77a{1*=HsfKYrNmPIJMvQF}rLzVS!FktQBDQ`H74i-wev%<Ed79VgTPYM?JW_4dA)P}eeK8>h-oIf-
<u+=*FrP^dRK};72j~}e8=0K}@F22{)A-L0cL(K=HGf?2V8LO|QR6TfGj$Ebi>6p5$3|nl&lC9dQ;|$Qv>IB)PlE2ux6qZN27`;I!Kse~&UwDz
<YIKVH*2?{-YRiiZ?_qze6!)qZ;FyF_RFYT$}eWfG7i!me`3Vn9Z)Ph36EY&6EE@cFfH^o_r>V}Cx1Va>wB7jEk9Er{CzmtJzS3w0|jK0^;{x(
z>!&^uS!n5R|k<wNpyMlAIR=56OMQ^le9mQ|B`o>aIegHPUgT6THlLcLSxNH-9RnOchDdk<$uHMsIQz>uOqyEeiOs($3SdHGnVPd&|~B8GixnE
!Oo}xpTCYH^K?VdUnq*c9dY=5{4cDy?u2&!`EYjaN4(puM{h;$Bc@r7%ro!b$m~i2Tg=Dk_C5G&#2m9M?&6?YEp|$~&=kuOf$SV5NLVnM*jWlW
haMx?s#J=@^V&K6pUUKL#Xov)72qv}9GLFMaa&98q2gsd@>kJ<PQG%A@o*SNT;gr8x<(Oua!0^s?-fuT>4qW4=bRF6h1z5?y10(RQFAizoBRx-
xcw|FuMZL4I-yJCqE0gF2c9F1Fu|&!)l_^i4E;iy1Wb7v-PV*2u|uNt;@7WuKI|cWxz!3?m!>ej#|Ux$r3Yr~XD~YI8$oHkEfs&i7S;=1VWqhN
RZ*3Nmb2&a=8bgD>E;BYmwtu0_eP7%xDZT#JoH0pvnkZ?#~*4tX)`s-2qO)%H{c?TJnlzM0Hb!N9=9D{0*{kTsK8h4-)x7Fm^16~a#t=F6PgF6
hmA>o=W+VAaSd~OO(}IA-a{2EcB9ZK6Pya)ag_(eNMf%pH3}RMj<u+RGs_#8T2WnkP3JME&=d{X78MwDJB|K%x(b3n#?$3<j7aD7Mmoq|ph~Oi
sm4J&`s<lBQQ2G!t8-LosmNtw`NoA<WT=z&zG<XXJRgnz8%vVy7Ncvp9G50M#>{&^A~+=O1yxVaK~YkomE_m?&}@fjcufkf)*EALcp08PnE|mX
W;7)G7bDU0Tp(#2hgEh~v}c<HE*)=znf0QyO<ENqjT*4#a4O7PGnVN6T@0F2@1gjbNmTbxGV|z2A~-eaVbt-hw6|9p*hf>a*Jvx`SC1#EfmdMA
It3NypJ8l^;^3Z%JPmpM4ySIMPCh(E=-M97ZH|hBOTpU(y3^N@j%+dTExg0LiaChkg5Qn46P*M{mq(HNSx>RA)smcDH4Gv4kq{=PKo?H&<=Sf0
sQ0vJ=sC1WnEm}Oj&V$emnY|d%$W)Zx@Aut-+f~~?oH?HZk$KUDYI#+Pz1s@X;K&AJg#v;GI$51LG|m~Flajy*6aM{VheVWa~tZhQ?eLOa1DaK
ml`zO@))XYno1wsOX0qn4r1!DHgL~VB`*W|fz&^Rgd}ZDIGcej-JcsZ`xEH)zb6Fyi#~E@3P16v{vNon@)w>8(uRG0-LTZ92$i=*gUR(~rcCQT
icMXDXl;r=6{pfT{wQo>G_l81fog0_W7N8Sai+2l80Y>Xh?-j=IB-1?;w`>%cO!i1k+u(lZGYUT@|8=>>y}PNes>p+8J$lznJLkB@3pk9W&snN
&Jyp*wZa9m!L(CNl1{BVXSs7FOBI%>(vlyo@KRKpymRiyV|!mh*W)|5e%X3DO<k5|NJKEv*G(<;izH~FcpPd^aieA%Uw}%IE<GHWOuM|IAxOst
#+C!OqVhPSU5;=pbcj({tBz|wG;&IJi|G99IN{C5B3K|HPUGi3=AMYgfikm*YNjjT+cTPsPttN~I)5geQ=o&=Gi{l_1IL9Uc9vAG?iB6Yv6<>M
sE}%J1)9h_w|e&6hpI?F!ciB#p^s(~{0I%B%BL*J%S#?mI;M!`o~wp65~gUAP(T*e#&V(_6b>kfktK4OxF}hUX0vz5kv2W5p!tS*-xEL-1J1&)
shyld+XA6WcO^G3CIt8E?7;SQ-*HD>DNN9fVjkLP(I(b`W+*eX-*_zzJT-u#%l>jV&DTQS`*PHcDS(G+NjSw(6&j8vbBwzWv(e-VCx5_%D6v=Z
nXWpu5J^G4Rt>DTZNm9#M}aldMl-7cCZgJs5&hN0sd>$!?`+%Q)q^kyesjNZKyoedZ40NHCOE*<hXSMt;iN|2p7D-8Msk~#XnN!g-1Sh3h`H+H
&$n5a8W|4bp8f?<vj?#3)hJ9&+bYPj{(>vp$I%abE=Jx7$LF0h=*6F(@%}%u>Ac+|kQ!3r+%~Jz`vuuByyp=2y)O_u*yH$q>tuSsw2}*lDq@%P
5UHm-YIKcYe*ZDle^te-ul#`W@AR2jN0ySON3LR=Oct{*Vidi<yiO31_5c&EWMP+)DY0A4a~4TDoMXX3Oq=i;cONZ;53Z)9CRH0v&NX0d;7o4t
@Kx@5${R3kQ6hGyYQZ^S5?!>r07O?rBVO17(=}(2`9<3FxPr2UqSq$u@Hh#Apob{Ce>HtrAw$C6T?Vg(rMS)NEvJ640Oy?ZvNV^C#y1a>q43-x
ST_3@GiGEjaX5bsGNdmtyOsmJ)-VDo;iBZ=r(EnhRF56Q6oU_oP?b}@u#V(F_vum4VRj3DTc3dDcp;R|(Zjtj^vPID7EZj16C4p~#*c9t@Iy_R
iD3+&>!1<Qw&>^LHI}2hvIB<IEQBn%KrAQUxd~HTN%yfkc<tk8c=lTxm=$->VdYm&<MDW`SKi2&-nj?Uwof2u?7xD$)I??t)WKcBPC7R`5MI5^
fz|KkfyCoy+_%X0aOLO(oUx^jOuF_7<W_9KW#Y5Z!lR8D-~NevZa<2fGva_t8VBIXrp3^6Q53%lwnN=nJ+7%&fgZhb34S;)A;w*y+-Y@jSlcPY
7U>Fjpr=M2E;GXE)xGfF?rEf`P>FiI$-%EBO1S@v9lfnD3GO{==z3C*hTf}$Yd%h7PAd6#XS?Ces<%wwrZ76N^D_3<wZIl;851sD32u+OI3X)S
)R&AP9f`tC>tdnDG#ch8?S@{HF0NDj64<=m({Og4Gg|+Ypi9TeVoB{JSkm(j^V&xdv*$mc>Z%Xs4_0%RoKn%~_g-9Mk%7$JO>oO8+REndL?Blx
@R80~e0ezq>8x0EJSYijg{jQ0pdK7<8Rq^P*fGWU5^}8Way1^SQFdAk7AiJ@+}|89=odlRBRy7y-Yr<4ZpX~m-Gga|)41fOZ=8eQD=vJ`KE`EP
BurQkE9jSuK^sqTXgQ-zC&L*Sk+J3WK28wKa@OHYwS!Q*_yo>P)S`PYDxk_jSvd1IPk2c^38lAR#dFtQb0zH++}$aQah_QMMz`c)Sn3&};q)W4
U3VoXdR+>Cn2m53w%vuiwgx=6_*Y|Y;bYKq62T9$0(dIc!o0ydIOUcHhK_1O^{7U{=N;xki419ccW)n;{(T~h@mWm`TT)4pP#ugeU1O>bPo}+|
>CoErmfNYZiCZn%!s&!3z@(|&+)&*-G|?K5jwN@w`co3P&_It&GH>Gs+_EtLf&-mw6Uv0Gv|!#uU$m+iG=ZX!_gqGz3)Q(Cg{Uq=xaA`Z{C-Np
1H)iR<`VoX+7C2k4}JXmJ%lEXfa&AU_}{M`M8#WzL>ukHFIfeQ@qR5@8ay9sHhp5${;JSp)?QFxnNB~<x{b~w$#jFoN|IZ3iH3g7qBdL3;;P08
wD^?)Su#_Pq*W~;KmNM|wZW6Pziy6n_un8)dOrypELEv{pDG=c&p=xp0h!}48~l@Rf??cGxO|7Dt+N#Qm=B*Z?xi*to4OvGz5DQj(3d{yi^P)c
%J7X3V3szH!V~d#@%=?RyeE;1c>^Y(G$Z^U&w2sMyaBP10J5b|iAt(`Wn|5VP+8gnwyI^~v7lsbeAfnya}yz3G^K<m?oX$e2j1f9Ff;h@Eds4Z
O`^5KDomNNBAsV(8`{RilaRgI=+vl4mNh(MhKto;&p}a|_{)y&++2gpI$1h@Nd;xaayj2=4=^-Tof<Ah&bi$K>$*aqVYV(AczT?%3ezUBx}&M!
o;6%eXhu_=?{MpLgW!Sk7&@QoleTRaxb~p^v|?Z;sf?E--<WdPaQqZJ2>F*6P94YAK|eC**D5+CAb@5Zlf{Q;A3;d527daMDwz9VwP4VD2Dz+o
oAG~OO7$fhsO!R+#67GFZaksz&uc&@a2>7Pp+IFii^+9|1jzo+4MNY3C2c=;5W|^ONF?)UnV~wFFUi5K_35CXx`mD{>=qh$Ea#G)%&B{V6zskt
VC3FCN8Q+b7`$;BJuZe)w~oc|`9mPL?xHCgzMl)-8PXvBYBKI*R>6*UXHZ^wKhrK222=jHVZ@A6T#2e89Jw(H<t-y&=Aw;^hDJPMqZ)V7p%mx(
ieOie3{Gs%gX?`N^rpTBwGuhSnT~hGAX6R|Ox_BDHBmS_coGxzI1K-Ktic*RG3c@U$2jdPt(3d#(dCgc?&$4hUgw^LAK3!xBlhi|c0K^HW#6Eq
G8Ay?N6^UAqK6}n(1{C=aw!!Lam8zUVtDr|`O5b*f&Y!6gB9n9o=y(A*SUf|sh>p$@^)bUsdSwGWHZ_K{5<^}Z9r1gKH{{fJD|`TNRn1d(c>ZE
_-^4s-1zqaE{}f0CEn76)L%F8RAesHU0*<IUZ~R>#e3+iOdUE!^fKoVQiV5OtR%ZTQn*(VtLWp;Gf;HfHKua*dOF&m3B$F%;hQj5M!jP$Cp+~n
+Uzlam~ZlAp7?R*$J8WP5*3G@&(pb4#z&YTmvYSY-Ha9n-x#&-o%BNAI{~~qk2%>vSg*N`*?CbD@7~BoDL)GsS?deEuMfk~UFB9zu2<pJjg$D)
Dg<tbN5Z=98b+{#hb6O{@lo>%c-(XywYy>k$A{fu^TGnSy5$$+{#~42v2tPhMm1ohb`$Ou*kZTrG<YP|2p*ot@SaKn6i!Qr@op!%D0UTWnAeXD
0f%7Q#g()y-w$*B%RtrcA@^&l1bw>E1uLD-a&I0PGm~VU;MeLR^pcVQgO*}$n5r`I*DvFdkyp6$y&t}4J0(b*u0n?vN>h=!uYu$!(31zB;J8&B
j(@m>J_=Yw)Bk*i8aol1%)CVhaVJW!3Lo!&i9;#6@Ukfv<;v4B^Z6@*S>kNEHd+_XpWF-XB{wnu<9e8osg3^MEU~ab1X~}e3&n&IRA1hntBqO?
Ao&bVmnxA7Bh^@O-&kPac^pb&s$t+m4A?a+LsBlpQS}d*OrKS7L}EQRF?ot0q<0L27x&`Axe|0<eGtiWNreX4|2VIh<J_HA6Y|4Mfm=5J6&LIs
jx}5FVcnESkox_v7yqqcZcb$&{Kr}*c)=AW<jihZB$CG^WxU|r9ovApRmj+PM>7xJcQEsgE&!!SO)g~rHz@i;p<=uprpasJyj^~{sb@NQ@^mSw
(lW-oit)_RyH}YMi9^8dDdf6(#i?L<Hq;v&2jd;m)EFW-v1{K^NwW@zW=$tHvr_~%CN12AE0ZDg+z~1lok+*^7DBdOCKfk%<L$kJm~5{>Hh&vI
gFh&&mi}z@vNj&wf?Yvz@Gq*I6{AA;9?YL$jgw|)VrPpe?l6kLU@;52?!Y~)Sv!e_hHm0!yB-3spKVOf26tG5zHs^OTISuc7C3mf6z7~0L8%o_
V3R==nE#i77HbZ|9%Uoq^FkI~CW?ZS%wuM%OgW4Xmmqglit*5bP&l^nJve5%(rX$#KCfGYN;226T3?;yEX{|N-J?-%zAee6qsdlheIj`@70NrS
KuWy_M<3cm?mti^yI#r?kDYcTAykZ}UM&Uj+2b(%xCV+U-+<2rZ()snH5d)-V4n4S1Fw$<xn~+<v1{uXTxFYpP1_0ZdOz@#mk{m*5R&cY4XHNn
I8Vg`td^c9p<;2&>5+x>!Ph4cQzZ@uFJ*wo+++CY=R;0l@f{W#N5aDyGIY!SBoZc_fYoL*n0K)$03Cbjveb8iOwl)Rtwx*HEYhLQ0gd36EJ373
&!9i2>CoY-KAc|?h!&ayOu)b#l2bRI#@+h{zwU>U<>M!CcdtCczpg-jAE<^RfjSA!jt4F$5iYxmf=N@RATCddXp77tdjd{zMtNHq<6}wG;@Kn4
!_N|e^V@_L`hU>Jt`OP_cx->DObzcB;Ay|*_;T`N_$Ge`ca=-fn$rsOSgHb5g&3ytpaOH*c!Y~@S0YdD4B}n$Dd?TBi#s+w1h*)4VpZ=EY<|<t
1$ylgKADvzu={cg!U8@Btlp&IifhJnS&}cabik1o<bKEEv~h5uvw+!Gra@PjB%$f5*Mb|3uQ}bdFL80iSLWI^T~e{;9h2HOiSA125<I*g4^?L`
2&ODO1>5v_eD%?nyIDOKT)x(!L76`OVMbF%`viJCJI$Cbs%F++_U7K-HD<nE+sItn+Kgs_t6_$sHq&9K2rt62nHw`M-~lrY=1pV2)w6TYgar;p
w0T`FRQyh3a#N!5ew`>?Wheq!%VS}s!wjZXR}&}STOnwyY2Yfl)^nB(Es$FxO8n${89Q|6&eVs&xo_GySvQAqsvScDE)+xOmuf-H;2#`d?J(US
94{p2a<1Q&k{jOt;n%-&QKRq`WS9&<+S&EA|4KcV<ta+7rhb4~>Q&^=ZyB_%FcSWGQNzTj9m6)$I$|>Yr_iE)5$rq@0}q!6WBUtt0{4HS^bdc5
Ors3-Uua1}yuRSzqo;z_$Je1CNrZ-FMWVLYS!^;c#<t#H4VN}sLSmjXnZ8WgYRs!`OseG*W>6~}8oX8L_S#F##nZw6ICDQ}e)tCGFZf#S-xq_6
!dD55-`>UCN(LSpjs?w|X0Xm_3k}s$1s}IE*#AM9t`=HTle$Ynd-X=#cOwgLEi)#D386y6jU^x+s78lULm*<42h6`9O9NZKLEx1M<b3rRZb;Rb
?(4sfY7_t9@Zw{_md5GKi}PZ1eAWWN$K1!96qmyoBoPujdo+nyZ-zc2Ku_d701K6J=(x~`hN6Bn(j$QWEL)Bl1}q(}zKmNkzF8iyI||!Q7vgMX
duZ>R0iGTqxX0fTGWK@BVf@0)_$U7_q|T#imJyL4f0!hNe|2B}0{kawleL-BWbmCIOfLL|6R$`J9(ArEOJ4~w;AabSW&ogUd<yss8^DYu6rK$A
<9~CT@XZ%%)cs^n*x~~q^U541I2#K*=dML<x%nKsK!~1}5zrtQg>^n3ajJbJoImY~BXg#q(fD7DCl8#5f~m^X$|(_qE^6G1^#W9m(_{X6k0ZlP
+T>Vq2p;e(fQ5x}r08Fz#Y>vuX3?L2Ue%A{ddB4993Aqhy$9Q8=u*C14zA|Jfv1HRxgar#R!dxkyoy!i&8%(^y}(krAssyLYDVv`UjaXVls3*w
ai;ba6)-W(io9_4LNlLPgp<kVJSWytP%?u0?YE(6<Qcrk3!#~d;_%n>%goQC#f(hqFjsO$U+A873T!W~h0xK`q;QN2xuJiS2`XDkeib|7<%1e@
*NNv~HZui1KM9C!yD21^7Qi2Cdx(h7pw7GnP4T`2o=XQCCp=RlFAr=Jn1o+Mc0ve^upYweKKwtXIEAja$IvsWnY1e(=)(uz_<7o5LEPf;Afh^+
_Cy%atM-?XxCNt_j0fGYEes!*Ex{O3D`NTV2$+r&r+;e33**kTF&h-L=;-ScsEkQ7s;?`6aK~|UglN*LUst%*pXAA8<IgB4*bYl}Z=wAcBB*e#
0&_7|lb#Y6fT+?g5~}VDZM*s*Pa~L4=y4G$Jv5@ubT5$+(V|;ro)F)ub+BZ`S#D2R2uaGZq**Uah*C=yahWa-<v9!C!WvUD$OCCu6G8SZ97~43
W)id8PK@)=Ose{M6!lX)EPOuMk6xUriBcL?Y(w`d`ldRGo<6AwpF0=R*>i==$@FrXEqWAk{;R<3)6?jKAFW*X*+$fokK*d4=7ZA2ChWBvhN0_U
1a@bXiQ~UMR4|iBw1ok2lXs)#f0W=($u4O7cEd_-<pt>QP=I~$=LHqFWEiKhjv)48wLnAt3MVh!jxEbRGkT>Jjlo`{xdv+kT#~58IE*<9b&iTS
^Oz;GJ~WJ37-I&j^B!<@v!ftbQ;tau=;iwSx&>d?E@${~Pw)%e314qSHtO`naBe3bGCC)e(d^tVc>7xvw3k1^n7VklYw(D(4d~{S_Mc{+JIzLo
+g)6PK^6!^6=7)OPV7$}%k?PKb1vD|%)Fga#H~q=%o{L;W%edC@R>QJd;zWxI+!ig3P;51Fwd<T7T*iybd^WpY;QMu%_jl>`}3JuD#60JX~y85
7DtA!E1<faG3H!UqT`iM;qa!_)ON#9?xWHRZY0zY3oCyM+aFYLRTm5dHfevEkGH1K1*sfnEHK6yk#?}tryXYuB{LtkMly0{&6s<02h6G&#)Ar5
@Rnr`p70BTDWUaTgwtNQ2@i0*V>Q#%8i}&w#ED#k5S0AGXxXi2uw$7!c{1-Xw?|O~-p~7Wv1Fqtiu6e0fhu{*E+0c?-B`-8S>340%%h<W1&xL+
POxmXEV=YB1caVqoNTZWQ(coU>>X<7K8;l*Px|KLhGcn^_&vldx@*Gybo`4_o{seMk5f4P<`M4W9CO+@V+?WDjD&L%Qz)L76$;Hfg)5I1f}ZsQ
oYyQ3FR~rUW|MLh_1=MEa<Vkd?*r~o<smmWj(az7pNX)Dz`L{G;}p&9Ox4ajbUmUErnhH;T9Oi3JSRqQ@#I+039H9XoVcLH@Hmcjy#}JY4+;Bc
Xu!1XlR3#uSvqZ!4*FgeV=gIcbAEa9%>FHNiNBr)D&1?sQLBuh@o5as`0$o#UmuQZ89iu^)uy+j0^pQ!H7A;TnVGw%nE4U10=bp}xD{}Y3l5w?
E9SLw{tAVtHEfOw?|-0QNF<}riIKcsBQh>njxo4#2Aw^dvDvZ=lwMGw^2Et>asGBPT;z#)hZuNyuoOhC3$WsQHstN~$If>jxhnz!a?k#cuQPwk
@r&BN=F(g=&?G~J5NW!vweKh-Q6gjrWlV{Zd8kOE2BkroP^m<z4BgjSS2ATL!Z#^INN6x+d_BKE@ADt*y^g)l^K<TFtz+A;(?!j^#Mzt*LTA&Y
{9&v)em+y`@WhqxdPGXWO$b5jn68^H7By|B?`po_u{DOf9$?6MniR9j?x$#>ateY9yfALb7IsGF3|%yF0?VKn+-~+7m*v)B?YlJgI8>KytbfAW
kNgbEi8r_p2}zWBWC{HWizTC&gKW*O5im_w50@-eqaJG!zCOWY|1;(g;2?vUbG2dSN>9#t%w~#<$f)rQ)5re?J`?FYmPOr-b0uwOrepMAIjYq2
!aqm4;90-Ps6xX?f14R@wElzlKHuWlx_^u|Mw2?vmg2cr{<u&5DE~sI0}UU%#}y_TWE*1u>joy!#%WrjvP@;Hb3@$j(U0N_b!fxtF1TxYkhAEu
$E<*(FnEj>Svcr&FH+(pZr@I$Qk^<z9BRigZ`;wfqz#8!4a94yV`0<Q5;RZ$!%r>!!oPGmCrL{lLTM`!$j8Tk{3_P7(4DQgr|=ZwhXk<rTLD_7
!y)bJ4raDMpKgckBhT&y5Nzc~I;U1MQORb?babHugOyllO*q4nN|t@9ohvduiS^5u(P5skCFc&2PvuYuO0B^3--Yaf!YX*+12li8DO(ojLmyWi
XR_-HS(n^J2$&WOU7as*TUII#8fZaxT*_fy5(DS<%iy3=08{rw;=LKVP<6_N#ldC%O3zm?UT=s4o*&>0`ZQR{>f@mKYcXW4djYY3HK<TG5U*_y
#&A_t(k~p!LRUmUz?LukjGXaoLPH(wit*z{d;77x8U<Es9EDmLreO1G5wz%@fg0nvtaST9R50EQ{ev<jbMX|qjgOK<e0~6$FGj$0$y83OT8XI@
KjuGLn~~+#d00NIM>KIsBP2y<p!d*|;NUliIlHD}ke5D3e1A&WZ~;rSGQeuR1YA!!;@-{sC8DAt5UB>hkKAbL(J6wEdspC7?nc~HGM%oLw!j3X
EBNQFGh>&YLA0g@S-YKr6>4obt#LRNjmYMx`Wg<@)nqO)DJ)d>0%RKsT>jrI(Q{D^go^Itc#8&nd?^|W?Yux{ur&Km(ujZiZi9kzD=gQVNjJ=n
Bh6K!_&fWsdG-_3nRbtpS*-`t^6Id>cq{0s`;yAF%c#;+McrB3VSDjVSea$OD;1kV&d{X}%Z;Kad0&5e(Rz^kp|TdoTBq{%>ECe90#BGWWIWw^
kS-Z~-UMcbmvN&rV@Y4%7ADV9qaUx!F=Oj3+_wU`()cs@J;DB8_I?WGVV^PAUy}|tT*8g}lW=L<eYCoD8mwpcV?mZvQTb*YE{~s1tNA^kT`7w_
eQhvvTmg((w}6z4KJoTiVc6_f2d&wcYN8FxaZ%13He!<s8+LFoZaZqt@tZuD$~A9n3A1NaWjUN-++HZVHI>O3oZxovQDb74R&Lve27c89Ic904
$nx!@9SRnku-pCOabdt;2=;g3FZ%VzdiP=I@L@LFFZlw6Y9**S{}253Ritl!?QmR(0;l4X0O{vPK-#8v_;h0~Yz?tQU$c+6T0R_x#3{obqjq%5
eT2CtbD-z%I_4Qy4$tDtVBp~t7{4qSE6#iqWtGQ)L83C#(>TC~y_v~gygA8~f9a9AWdWFMFvhdL-0A5B;@XeQ!h<IyIA#FHlI_G$vhO5i1Z;p;
tMXY(e|Z=;M+c)HEFv|_VK{T659adwF!s_+NY}fKciA>vIl58QFg22!?sFeg+Qz~1<=vPwP2jEu3}Ko#%S0+lA7N5;pTuBbA+*{ZCwtx%lO{LN
%J=R3)NL{}^-v&lY%AtE_SQnjVl{I0*~)Y?<k@2X{`^?0Cd~2e1pkr}JhadbMZKS(>}NM`m$e5^<#gfd0|RMczj;h&u|92?m4}8)=JCPywx~PL
o4Y5n1MxK%N;%XHJNC;m*-~XX=(mzPZz`gC$uHFP`hmqyOZkKl6RiF@oRL~T7JT9}%$_Wbm!Er4L%TFN3|YjD7~hJkw#GoR(@~7Y2mHNULpqS7
Ny@Vg;gVSb{Ac_Z2D%&Z&Xs5R(|^>_+S3}I#LLj=8z%ps&L<n!TB#8O-qJwRM8QWPkJ8r|u_<}p;!y_c7|WT#zHdA&?q8HCz8r5$llB&~ZPmX2
9K=b8$Z`^rh9q&uzE7F`^gZH+E?IH(Q(GYu53varGU9tPMnaKsh`7x>o^nqbh)X)f!iLbvf_Y6XlYXEeJ`(zn?&zC|%N%M1Yu`L!;MH7lmdaLP
x7AOa{cRW1URJ@M$nN5#qxTAKpCsZuRYaSeKEe|F18m8QE#l2_hlR3mo@FfQ!T)P!(ayDYctoGF_<a}Be+{>geY{6<{Xfu?AdZahh2r#?hiTl)
U9{<11mvZ*p}#{ib$7Vo&`+JzC7Z(gY?h~I2dik;``v>3_6quFZ;!wABdIRY1GV*Dvku$O?85AHw$=0!r0&1YHY6`(jW&}Q7O6pdpQ2FUFq%EG
%w)wM63NElD6NZ7q4Yzqh&R*{o_GDB6>}@dIY^z^T#;f&f9B(pL>F;qc`RC}8k6IsDKucDC%F&aOKoQaI_e_Bu7=GfgVV%+C|JOb=1Y-z$R(=F
3S$0s%{VSMA9jo|V~s;HsY=z9PqZx+^cSrcnl067Se!9f))`UT^Jw9viw2YZHlA+2Qbe2HaV&UB9UU>%70!gjfc!LVP>A-U?;s;6fA8Tp6vxuD
4<gdlydv83#X=l6rvtXvXVaPGmnAn^4ls+g3&j2^MJ%zzmR`3Q;n;0GWE47)7EJZR&Z#{#L|8=M%qP%vw<27xU`QKYF5o-z)1XdPo{gR%0`G=$
Xipvtm8yrBt6LB3x?;!M8s31t*<)FKTNI2ly9Z&T6vY}&huHAwtLV8S86S?Yf&JeYSysxy&)-M66D#zY?C<+b^Oh9!urX|VvJY$7BF#&GsDgLn
Ed{-f>11#I8wZ=Z(0KO|^n6MTyeat#ucsa+pH(mDM$SD_Kd<4K6g!yKCHRtJlZVi>VU$q$M@Rhi=m;S@C5qPiKBcj_Ruoo$pEZ<4)3VuJ)HLrU
jfe=Rl^(~a?uZKAN~s{v-UHP1rWYeu#!=q3M>uqun(&{)cT6Ai9~GAsGwICHlq73Fs}gQtj!?`NY9C{p+FYn-!)>w~Q$d%X)RVC22W@mrAa~#I
bll60>HlixJ*yR%@$Q#=?=L$}-(xS8Jqw^?o*QZBSW8N79!3^2h4f6)O}C^P$#j^NFw{7OZWY;a--|7UD=WtdJ=$$>RlN`%pJuSN>N1)>8OnZ3
<}%OpbNs6{+7KA3PTgJ4*}KnH%(yR`|5Nk}I^BN3rl9An)UB2(Y!8SQY>%Pxo+#RI;u1S|EKvN}<Q>aZYbRxe7QTCa5XJ0{X9mOOFbQ9SfiI6x
AJ-*`w#z5K^;VcYI9Z5)-pE4Dr;3+ekP*je$OzI#Q_0!cfkvx^vDx=NvGSd}g`An$I6PTOyfFPA0jxYr-3dh$$qot2<g{r=pSjR+NK5cNT|yVv
U#7J3N}{h5gqmN+>9v&$or)PxyJnu`qFZH|C7QBl!@}u6o)Y`-@DaLuWfOHSUdf8rm7=5h5vJ<=n++b~DPDI|OVF4RPYZ53vwcPdRCmjU87bUk
flAWUUcU_ztO7_c@(dMSKhKP`oakqSKI>8RV=BR0nTbUXCfztGiL8=ket)*GVJv}7-E#ttDxHLN&JQI!0*|q{yg~47y$<_uIGF7S41?8|9<mZw
HSrPECU)ER3{2XbhgLnBa62K5aj6rjs`3)7)0ii296pOy=nNLmA9RZ~b;z)+8!2?>RJ1U<A&%Qyw2wts9$>bDim+q1f;bRWYW<qd3MxTrLj4g#
wnS!**!%ZH$KDP%ap9!~sB}#S@8egv5alpxzqgn2Yc`Ru=(ONg(%-TBT9o4w^#Qfj23Of?+neI5(h#x6?rPzEj+LXuF&Du<LF^d#dQ2_XV^kYn
v#fSlPnfXmzwhEz{VxfZB8S)h9Q{hTyj|bX*<DjyF{ng5w{)~)#1T!$3A^MRCoU|8s%SwJWHOAck@aL#Pb;z(#}xj2W`FTm4QH`WrnB(#<!b8Z
)Wglm=w(^SX2J~D(L!L%ZVFZV1Ev0XbiG|k7|>EgOc=qo?Fc9Lu4;aW)p~ZW@s#9-Y$=N<)uR5Y3bZAwnY>R3l<`JGNVrmh?WZef(=U-webs~}
b;%2(wVJ7UsVD8#R(Dis@)xU}auSLgw1tqL24ueOfcW|5nN07Iv)~pHL;3EDNq+5Y;c4$y;YemADOMJ9E3Qw6%RkpM|Dgs@7-|a1o%i|WGwb<_
YH^(9ALKKRe8F{X#P5~!1*ew@T;J&`mQz;2x!+61y;_CXPkJ8iQC-anjxKSS`p1C1DI5uk<7R`NRs-~peUC31`wQc~NC^-6!f4*-Vo80i4{Zr)
fX}nW(GfilL1o@6d~(xL$gD0Pb%!mii7OPJuyYjt7#^Tq3HfxZ;}HFD7(-ii_Hk{}=P2w&Ic?rIoVYP2LWxEU&3czcInlY?deKojW>G5|w<n!F
taIfQo%5L5j!Cqy?!G8@R~(yJvX@;@^cH7}zVX%f--wIFDfH>YdtR|Oj)wPrW6f(#nSo>_i<h&*ruf+y-hKuCUaW+N4>qvoCRgfOw4062n8XgH
9ffD&r7Y0u2s3J217-t~3Fh@W=uWCdU!`bPbLlD^Ppe=%-4ogN>Y=oA+*KxDJe%oi7qS%vKQXPYzj&2epm>K(GIQ^z$F3}qqdnWo*wvx!Y|_`I
<TrFVEwjB1pDgE5;OKtzdE*S;x%w+p*S^j^=YN8?XTA8P4|o`9ti{5|4#)ZTo1j8xCHq()rt)Yje)3y6@xkNT;BKwO{N%<^-6ky@^GzLADD8tM
dsnk<yDbF&V{?Vg6TF0li63d!mNCM~c4fizwV!yCy_Ps}-7&lue@K{Bv{AS<T43?U<>Hk)qQ!4Y+k_kI^o5d}{e`?|Qf&2_AYlfZB;35CD>Pc?
2o38V2>nk^6b9TLCtP?E4@V`1l)LX5t=adCNe<Sb=tVOpe|0fC>+UJOs+Ym?vNW00{ATvy%`+AfY%6YV-tj+O25gh%S3Ge!jrrQAQP}ULOj=<*
jhp=gb28#-r?M0?a<zsA=T7wOy2l<k6hokDEi1culZk_~ner$pW;|&qi`;eTAJa{D@acQXJR){5!x(w?EO1b*R)@S0`u7f#(>8%2KQA+<Fn2*;
a*@2(<*~UVqnWtXm))49Bi5O&EKZE~XHTt@nCtyvY>e|J_<lZLV$mXInQz~~SDRfp?1v1k8GjeX4Ke4JZjIt?7S3SsuMTYoKEbOrSGGNB2F&Yx
ic1W5+W2iT9Z?D-<F(Py{bCE-{U-s7m-O&o_M5QtbLNBH#xB|&Jx1u&hyc$+?ULh*HQ6<zJ}7q76Uxdx#LDj;GWWX*;=*I@;?3d1g;v*M=C*4L
`}9ynFz<hqX|AyqZ(f-q#GjEB)|D-XuRihg$mlGessEhmPnQ+qyxrL4W?OJr-VEo<4q)Gvy)fro46d5k1?fA|*$%%LkluL%(!2LDPWb|N*u4?Y
{MyP^ddpCPvMw8caw1IHoywj?=(3GZgGf2i8@$Xnv4u*vFzBWnFDp`mn8jyd>X%V${On-1_-zj=&lEAocZ{u-D`UE2MvCv-<*+kHD{-G*8=JIg
g7|uuzIb!xa~AOaEdKrP3w$zB5l7{T#GmF=W6r{K=nhb!Ev9OsA&HF`w|6Af#JmKNR~(()ISX3KI-x6Fg?Z>Cuw%9bOw~q(mdG`-K#S|t{JM?3
{ov2m-rGP%rrM77Z?nljzl+tq^<zJ?BgL8#vTS2Wz7TlN3(fb%QT>HGj2~2s&I)JQrUql7J!LfCce0-Mxj2oY(#|r|*Wa-4i5nYZlf^pc`mp-^
TJ*O`h5ldm)?8MT78eY^f-bA#>Ec6EDF3(~OrGkq+(k*aBB4x@^+y7C6lB?zeTy+Er4TEn&*OKYKb!IK3O8D79BpjcNv&Ik(~AT>y0TM_)_plh
<*&|DxvCTOoqI&j282;l<Q3Xr9858)jjV0eKXwXGrQHASQ+3uAs{Q3bc~f;^$JaC9(v}JV<xlb3)~PT+_yd){(u9*Ej|*-;=1`f!W^u5|8D_ok
A1_C;+Uqk{v4Zkc7VyMC93LMgoVp$*jMa2@oVRPH<MI<n#3li!g=w8#Le)c8$EfeQ;^aUQFE^7CH~9|d7S#P=sf$jDolKL&rk6E^MZ;&XMg9Te
ez&sNoL`F}c~cv`vUw<8)hnVWF*3Dj{nN!24Jk|;&WPu(v#(v-{Dm`InJtbia1k#!@mR>rJS#5L=n*Fu^s6;)SSZ%hlBUJYA>yrvY6Y5<A#{m`
Q_O<-xLoI{XyAqlsGk0ov+lOzt{w2Eb4roavP*;Nl=M04Egtx(o5#oJtATs1j_D_c)2g~G3Ys29OIwqfO{^4If1F7t{`%ujmwYtNzKf@Jz2O%8
Y2xocTLWr`Y}sPa0;L(U@WEs=%vmvzX<SZ%|8_jYj!;=T*r-LX-*D`<!yTAY>V^@js=#)RM&pfI=>9Z}t;m~AscbK8m=Z|Wr%AKOvC%jqRRhzf
PK2jkMG*5>Q5g5#0v3NS$L*{3(f#mqT*vBQ8f9rK^v=|!&Lkb$rxk}Q4I}AG-Y&M-<0l>Qyg}0^w~^g(fl7M)=~2T`wm;KY*cG2fGySyTQROw7
|9p_}-F68bn{bM%9xF3A5Q$;RO)M-tifx;)!G1(IFz<Okp<w?OW*41{F%#FZxs8T2dXJL0_kALZbA84vjFz+CydPWr>NT5gYAZ}AD5k4B<fz1J
85{0$4Szh{&-O-jz_2_4LM$Wbx4|_^@Y%@@jT{PD@`3;E$0{};e>{B{%(3JCHiE^Ja0+fv79USx|NMB6pxm)s(5~Cc688SbE3JP>pIoAaEkiQJ
5ywQ-+P;T18J?9?sFacIqM_ny6<u-X$ts*s{S8V^Z)XF;HlfTRHMqBGlsG^5pALo`W$(RffG;iQ&2N`VVjHiq*^1@Zf5T_$f6a}Zf)1>el(NDw
GodI&nnIFRu=bl}y!}5ts5vu>E#5tjE>{|}$7;iH&v^&-L^pz+e{z<V_i6vj0-h{(bEep0{%<C-siMEXodo#)l2t97A-=wF7+e^*ns)BG!QM_h
MaAoqh-w~-ONI{>et*8gX4*PZOXg-$mE2~%e=c&meis?PR~>ivbAuxy;G144lC^yc9(;C(o0d3@rRi$&wQEa3Z+Rf@k9LFD&xawTZ~-hXeThE?
2h-~`1u)>=!P6QuHve!5|Jc=^jBdB$^6*Q1@y)@!`I0J{|2Bo5Z)DsD`7xw$Zy2rBiA9Z0Zz`B*iWXb`p!(%%9$pzzT~`u%H#gGsp@Zqwhz6$n
ZZEso--dZMnKN#IJ@bp1DAt{PkoE<gqbAd2n*VeFeP3_OmhIcXbzFQyrF+%HSN26y$o<RoI7Xmo`*(E1%2Ir$NlGZ(bCxbGOc2DXa|F}lSDB{O
2jq3ag^r;SVo@mw-6`&n`BEh0HqI4}Z*UYJ_c|r6Uu;GPw%wz-9(jV%kg>uu?=-RR#%k*G&SAUzGH{IfJ+7`ImGxT3<7(Rj)Fo-68``Sksu$`k
b7V7n@?i({Zi^JG4<k+g5Kdb}IUuXpA8(%8N`A{cn3`83d8^7{zET_xTzHKwdz1t<Q4Z9YuY%fY3n>eHNi_K|c}#O6+k?01%$H%5-7%Ws&$b%t
)J#%1<xfddM>35ot60N?3|2JUn^Ko)(39kNG|rU)xgY&l!1{;0YW5*o7Y1Zp8$_v#-O0*i30*xo1XgKB;@g&qWbE-5m)<>rXJ!8aS0zg;3-qzF
JdBig&ZjLlVa&wjCAH}sVg?}<^wUa(RF4~B)9nQ?{p}+voV<*34C}EkY7p`6gQ(z|2g<(wi%FZjaoDvwtaw(ze@n}QXEE`V-ExQPzsQId&V2?k
um9jS)o*-T;bwB#SBcH(2Kd1|mhz*NL4A!mb*?%M<{={bBbrJ6Z<K}i2EOFg6b+qMlHu6N*W9UEFEV=if%o^_D^#ws6+m;Sc*>P$?AGCIN;b(7
YCqWt+w|(dqR~PeSE4Om8g+pVPEZtB(-@lJAtkK+yn>hX$cjtzrZB6OzN~qYy0B6bK{pN^!t-Gl7#F>XHaI+@hE6l#e}B2NcdeDe^Eu+)=hMYs
E?g8Jn?FvhK6#xGyVOVQYqd&jXFJI8?lNuRb+MD!*+PasZ8j11r3EunrDIs)q##~<q)`08CPmm0^j<vFI#u|U_C`2gqb8UIT8Q7pj1<oAKg-Sb
SSe1s>xRwF>GU+wvo@?o5GGog2oIWD#0F;dv?<{fyB@e#ob=%gy~({KPFTELNOG-bU;J!^8;&D|WoskF2Xz9(`?YSd_n9{0plBt>5|<9~lk+9w
;#&^l|6^uxqLpiy%MF(dP@Y)_*Y?yQjPT*NwWyHv<7kv*J%XVjb76DeAo5%Ei>04Y6!pv1z~-qUc4W0CH#MaeZ}c69J>NWF$`&R1=F^`ACQ8%%
0UoHVH-k#w6ymyP9C++Se7;Rg7f1u+ST9_DD&dAk_b0QDW7$ksAAGiVF!Q;#i;_ccaeBv&fS=_Rw2?jyCaLpjPtQBHIMW}CwB^}{sR2yp^nO<P
Y#|-Ft4mGEI&9$mKvwhXD@6MHvkhAp!M6}YmNjQDyk03yjr(t7dq*f#K$GZ8g*|f`6oFk@t@vB64&(Btv*q(tX>|Q!l1^&k)9R!MKVQOICgB$@
Zu`y0w}p|@2`^^d{1pepZe`scr_-WGe=(R-XS-5IQgvo34mVQ8pc(!&N$-#(B4`jZknRsFRT@NYKc(>b12ek*cO!0#P+-OHa^RuD8tx9;$o9Ke
aCc)4Kzhy~<}=xvJL1~R$BR$FY$pSFVA%unbsG5#<2amFyF|3~Sqb)NU9PF{nu^<Z7J%2FdAPvc4>andL_huRz}WTsd8w&qv2~LlMs&6EBOdgl
@rUHu(dQ>H?`kylPC3loNjnEt6$|iOO8}v=Je~dhnfLXQb4V-o#m{L1?|bYtKJsxS>8L>N^PF~gzeJuldpv|ZM;bzc<4XMbWf!X-9Sn(%A~wcv
5!+#SN)$SvjGK}qf)gEg_{x72ls#iMzpbnvRPEhKmydRf26I*Tz0aDIZH|F+%~ZDB$CuU@q;d6`lW^G7qZs^O0Ib}(5_e8cgu;ETpt$QC|8@HX
_<YWmymgvU(JvKW{#^zyZDugvqoc@u;8V;9NMU-1?I|nfC+9q21v^sv8=Y=TQK_LSgsp!CkL{4I)xPBa4$EajFD#^jT?ff9<O@!UKEu0SAAmBS
=0e9~6%wQu^79(Qs3mGL%P#2$XA|9_Wt}{FZ+{HeqNLdC^poJ%Ax+a}Es;El&6V65`y52mmVn_)8@OAU25W=eS-^Y?rhHHqDkD?y;m*gHur2~d
WK3kIeFmVOe=D4xwv<Ui<MH574y_h`<j~y>wxoZ?8HLfD|Ljk&Z`muJE&uO==hb}C&edvE@!b;Bq<@0CrwJ?y(8t4Nr8qWr5VtNqoe#U=f)$hB
axr6Mn0)CCIJb8coA4@(3$;Iv+X8#I#dkbdx{e7|dmd&=r6KIWxN2S|Jqm8@bD|4}r@*?NV$8Hq#`MrMHh;<kE-S}|UM4A$Np&GJ&&lDkr{>e&
se0sk2JukaFUgTfzPNNtG;ZgN=wR+CZfLy+jjE1-@HJ0h{NsKs`$rkfNteZx>NpJgehLh}uV51l$AIk#3v%zdjWs8?Liw<_*m%1D3a(e<2m8(Z
#Qj0E_1kk0%NRpi&=;<>U=?Q<QpK4|_2I$E;cVQ_Fv*^-KJI+jR;HCV1?=~@Qn<Q2jcpxDLmmx>qiZ#p@lJJiMCA_-vM)k8{Q`cGXe^6X8%ApX
oOzAZGuRtqK;KpkAeLay4$IZT2m5EJ-D5;qi67XYr2#DRTNdXZ9L@y>4g{sjYuGB^05(IcAv&*J)Lrm^mnt4f@iDn@azZD!I#Z6ONQ{}6x;rd#
xQnt6Y?)$JBpbD@7=rVip~^0gy-i(DUwr$KtlSoMeRl=-(MJMHm2Tq&t#WJ?4`HdYCbUhym_Kvi4j<K~PXz~zY5QSa8fqSgO5Uqj#D`QIx_!TB
?a_aGxNXSkwC&>RrEK6_-C(kQa}n3RO28AxgRpQ+7R5aMio15H;MS%gywU3<bW~U2tQS1T`{z?2@4X0p`HfI&wincf|Ki8ANVtnDGC90bhF>17
1zNERovgm1;o9>x{V&hPSEI&&{eKOdnv@af?K%p#ZB$9A_b*5vRu;XD`V8{DRq*kwGF<#SnboF6^VV0C;hdv7q@MlZu*hdEf9h*0S6eaw+)N|j
RhI!>zqx?67O0BGsrs{M8BKWax)hUkH-K3|D>l#AA=-9#E+;&;WG8QzV4Ybidfc>QXUwN@i+j8{%j<*So629_*(?Rrj%0J=Yp-#Q0Y2Q6A#X)S
X|WD6&pvSOPko{9$4T7xREKsC`^1OGjK>|XB*?!$hWj>(dHbIoaAN5rH19qQ8AS?sX@xpovYP?-H%Q^r6VB{oXMkjN?glI$q>ag1seGh&3paI}
C0yO&LXRG5(a&)_X4KpR%hg`&mV+GKn>`02J<nn$%D{d8rD#c%36$&`50`zWK&<*we6UfD2Fl2h?n4)_J`l^T4zeTj(<?DD{wJ@qXc(gdMX==R
J<;0UUr>^DkJIJVSmY;t-qmFQB;PS5-7}Z?R_7MfxZH=m21ZP$d^LA$^K#nyayF}2s>2K)%x4#V4PaBh@1@}$B3A!w0WIAyiTznLikAsgq*{#}
YTl4Ule|iK$@Q}|^o&JK?h0pC?w!wt-n$9&Z2QrdX@78|$3}Ena|jAGCcv(w{@6XonfstUk9>xB((vP2tZ>jNuD`=c=$aBnfgjZAgM16lo?u7=
LK=W%*1@|o>7a4mjjFPO(dYJFl9<L|Ysy#HX?g{Ai4w@x`4p?@%7tA||D$OCY4p%P9W*sM(dkvBXy7XuaymPKqPL6%$$@vGjhS^g-8O_RNWBg7
Q_?y6|C;$_e|6Y5pKp??WJC5h-y15Hx#6uL3n=l&Qw$HV1$N7j?J)6xD^YLxh3oI5QRzb7SzVWmN{!&G*8-Y2PZ4CaOt5FECpE}TW2Wa7XlV5<
d`P)`;M4>dmd$g^kIW$DA0wIEy$5(txn43}+zZQo7^9-UHcffwNe9;{;DO*FOxw$j6%<M1=k2HX5I;A3so)52db4YG&KiIUf6KsU#zxL^K?436
WrPJc_Txs2Np!CJA}?2+3NMzO1r?<xT-0KZ#+tDr+exO9<weS($IS;}nZqE?n%(C1`+NY)nbYXOgBWyd-T^fVshB_GYt51AnqY7%MHJC>7cM!)
<A+WMD8lz#Qr|>wMay~K!YLC2etzaWJ|@E8O+l!j`P$BEiZZ_7jQIQSl>wU-*@p0Z{5(>c4t&%@`HTu|?0yXu?+?Rq?HJIpn8R*5^+De<Ym6S#
hd%-}z}UkC#xK|l3-1r1?BqVa-BOn-r!0ky<DA%y)<((3Zx1nX?*dqr?#)d1Zh!}!rf_}y2JT$_F#6VG#QCLrF_Y#P{4iu899S9v<E3ozx7}&H
;~W9GE0*G(H=p3+`d$3FzrNhvTe|2y-->Q|U*;PM-RPm+Saff{%$x39LlFF*WPfNY7njqFH|I`3N=xP6bY?P-+tRRYMmCuDzCe>JlktP|Q7)r9
8`dwqh6eG<Y^PK@t=Sxlqc6IVPkA)_R8U6!_f2?ZcoJ8%K$V+$e<w=!HgJm89k}MP8o%iJPpBVs7hc?qq!l|Y@b{K#INTfn{TAxO4oeA0w!Y$J
gNwo2e1PPnvn-UQX>+Bc^>AyJF8;ox!1{BRG-sL!SIS-EF1E!%#LLn2MEwN3tU19SY}-v9<NRseK38_gRhN}7YUD+w8@crn^0;DEGCugh^9?~t
__Irc_Rrzqsj4cbkLrK{$!RQZ@dK{&ffHIS@gO+Z1v)<t^CfbIBt%RgTy}vw)4v$yYKKs|d>GCcuEQGSiL=zuWbY1lNOlK*<6Cvk12I3z?_PB>
Qy9XQ8^ww?_Oryft(q)4<u?C()+20s5{x0wKY+a9beyd95PbQc4rS6R?Bpy3Qh2Y)6(+9c&dyKbqr4u$m3Vb{7OIcOo)07ie`)%tAWff@tkHIs
HM4&{o?H6Z3|>F}Pjqzi0@&s_fvuN%3*~KVNuxbO^vQ4t*Kfl&{<fbxO&;RI$Jp=UcBjvx1%Wawa8Nby4VBm!>Vt7w&naQV5|+?l!#Oz`QqlV&
xZCYRZ?9*;0`@=ubjzctZ3DaiLx(2vbC~GY2mJ6S0e;$L@CT(**^|*n*nb7jF)X|Ty&gS=TI(~gDme{?o4ev&!^>FKbAgi$&H=3(vTWi=U5qnP
;vP1=#2=PktSos8&Rc9<Q|S2-XAT@m_2(yIh~6l8)pnAvIJqCc7As)+pEAz=$_kh^$rwU+pTn7Rqww9gIaFHZ%7>Z_X1{#hn5D}v6fIU`eu|fH
gW+*#|2%~|ADaVfI_+W8!yBT``(_k9SA&0fdH`$wr(+`?R>FVn-YmX~gHZ-ntow{(&7}#)MWUlFpuaSNKchYt_m<4z71gZxZM#+QuF@cwc&Zws
C&_W;);X|rA@V(wF7THw9>r+Y+x$eWcs!dIj@c_J_<lvFa76w#yb@T(MK5=U?Dj%DRg=%1`;`PLt-nP}YV%Qfyt~9#2<NN}kKx3u7OZ%cD+>K$
fmMlxnDghOXkSb&9y2n4)~Ie#$pklU!C?`o3;^7IVjR4SI4!Z87SCIJXyA{2eF4LijL^ntKc;$|uW50VM)kwB9NF)MrJJq!>Iw49a>`&FWfzN=
U8MLgYvfr;;Cj%X`yYO;6LYH`cJeW16}-{$6zH6H6sm%}sOiE4Owk%nevk9P^WcAAz<9oS@G4%RMvuOqI0JTP9r%hwZI~_J$W0VXQQ}*OoYDa3
a$b*_o73?4YXP=r#6y)R3&|ynYYn&NYx8PhuTc@#_$Gx*(22p(_t&Cb_)mVm$tDQ=Je~$SnQ+ge2h$+0g_6^zzq#VP%lu6@b<(uBg}rl1L<j%n
;F!GCSkg6><~B^HYCla@(e@U+D~`kJ>isMj71_IFH_E&?nM;3h8!JyHz#Csn&VJcaI#@}RoV<oBdiaUYu5_WLff;xxNtqn#<N1t@qv+YD*H{>`
g4Ip!4|?iS>}ZV`s#YYRbVUj-TyhkLDVFhP^heRV*Z~+jQH2iJ^`np44`D#{8mJFF3itC);GZRn(R}hID9sSj@o@pv8|99QGg4T@xO#qxT|X8-
dN8Z^lm(ILVVLTy%a%O#V3ptN{`tHT`fmxvXa2@e^YbD;zpl&Xovfxe{hY|g$PUeZCSblKTol#Wk48>khhO`;@y6mb48K+-Qkat?3Nce-y~Ctn
{6jzd7-3F>j=Eu3uP1D^OQ6uWW7JwXfx@z%@Vl0m^ReaUIiD}t>}S0?Eq2<&ga>yaW!)j(ee(fUKpmjfs6a){ML4qd1c;l5@(;esv$|*BA;GT!
zwLR0i`oa%!_ham56eJwaZM!;H;?fw&yG~L-Na4px}-NY1#ho)#fIR4sCzRKZu?cj{wK${3Xj2TwEJ<CTcHaDEAnu>d@ue^+#+$EYXIpj`Ec}8
6Iyw_$F@{;@@X4KJK8kJd4mm}eA2>ymR7>}L}%#SBM;G4vZ8Z4-@v7o&76PhVcb0=5`SC|0xjzma7;>oCvFKCvO1fOsr?H1j*g=7KYH2dF(({?
hV-!13RPy`mdSQ}JBvFUa@mbT<!C#?m^p5qjI(5n$$YUCIhOy+C3^dD+c{bAQO~5GcOP->YkzX@N14&J=_ASAxf6%%&LWG|#k|4`X)HXxntk~j
$;o;R<@~+P{$&?idQ_N!qogLWEt@Q8=88-*jeI3hI2Mg7Lm#rnPa^15(qJ>~&#^LXS=J-x#9oZ)kBWEZvPVk_(ZyvjOdnz=9=3fR%Mv}M$lxF>
*ngh)n6w4^Z%LtGm&2Gl^sMCQ1SNL5H<k_lrbjVrE!g#cXR?dTXqoyUj9T#=HUyaA6`yf5d|D-+-kbyaS3D?johFS~qXw6|qxq-W99%LoX0hiY
Ff8#jm-k1P+0?``{q{!i-KLL|!gaX~#S6&4^fi{faOL`}G~w?D7q%o?hh_&?LYL1g{8Bm+K7Mb-)2}Y$rp!EG>BnH#xDc}4<_os%*<jJ_$xJV0
aWfCgbHXBP_%ud?)m2CG5{p1^o|O!N+!Subu5;W~ZZukU%)+m~=HZC;-`H=@BfjsuHO@Y6gnvdBaHFydp>t!fL}C=nFS3}(MTtu}$;?r3@a!YW
D9dAT=jU(!l92|kN}0nw+N=s|+>UTRa_qqJ>3%#b66052eSUuId#*X(3!F0h^F4E>aBIyTh-i=wY{Ru&W8+e6DRkq64Z1kJ!5lwbQRk=iI}TqX
)v)+UJPtNWl#IepuxF|%%bD%UyQW2<nax0WxM(;NKF(sQ>Wbhuw}_2hwS(NZ#loLAC(*Qe8C`z;mY?%>Iz7m;V;zAUlb>=1f_}NckG%=tLC$RZ
NFEFJg~4DQRXR520{^$Agxz|-9fxl+!mX4Gv&P)yLPzD|dGiN!YU*i(Vog?(@RF|_RE{0x-dsS*KW5HSCdC&eu-c;!ls?Z#t0rTTn*0u@)}Dc>
5f`~BJEQS|Fq;>T9gKsk^7(-?hA{&tD{AyKf{am_4w{ugc=_57Y(1n1e=Ce|TX!=o>zqPAX2~+=<%iI4?lb&2<Bnw7zH`{}a|NzFCC!>Uv_yro
2h-S52HbNkEs~Ssn6KSnkSpxv+-&xtVM2e*n5013(KGRM>`>^NIUee|@*uxioj3ih#;;E6Pshie0<a9Am+nfGzkdW8jf|uR4l(G{8Gy$%e3`7a
1%;;M;H0=^P~<cVPv0AWSM@i*tcd}*^y(p8WtYZlino%Kb|D`(w2u4Hw4L8zFpnSTcmb*}9e`=!1Mu<bU8wE21|}Izg!<*C_+9@o27QkJok|U^
E$cR1l<$XY0$aJOd8OQMrDC+zTM9!orSP$3Jx+6S=ADEEG$Y*$D{kd-8;0jY(x#(exa|ZN{cSGy=6H+bb6ymDhF*TmkAD0_qy6yq<ZiH5iRDC#
ieO5{6z2YT142d{s!V^!?N2G>DyB??VNJWy==W*d`&EIyBq@W}@I1KecNvNc*Ro{K+r0nl<rp)w1<qHe;sA$KEV;gsHz~Y;&-KI6t7s>V*q#k>
PTGhsx5E0eCQ)#~CbVsx4yV^#<X<_qz+(9X(e8oi(4pVLXTH>8Kg_JqcFZg+>b8JiUhgFpzY_V``{rFxm^}|>xqssD={|n!v~ut>3WR~nMR>Af
21J>Uz^j?(`FMpF+^O&v{7to1=ofnc6rMC<`ei?Su-{eW_<apC6eX~#p3ykS@e}5`-2Ru{+-XAQJlGbM1&fMSk#w#yeF!}XRp;ig?1^(RC)@yk
iBxFjFbyhj>x6k91e~{G0H>6zz;=4uiSDfGgvJBL>~l^s=9txR%3E$=wO1c<x2K_L_-F2PnLNAecMeS>EZM?TWxTYm5+3b&28Z2VW81h|e&sTu
My{X)gZKlOdby6RG<U#L>am=o#dC1Kl?b5`X*@Sp4GMNlp>|0Ol(to(U*-!)J#wD!x}poVO2K^4s7^@41~xochE6JEVuf}E{Fzb;_oVfyP~!y#
*rda77XfgM3|J-j;IGIe{>Zfb%-+QVzTMmjr;`SP-xDKf@gBw;TF0}vTcNDRT1TSt^eNvup${;4I8B|c2-|Dc;hoa^u*u2_ZZ496g{M>5#H$wE
^BINw@8C#yu&WA}-Cx0-8K_J1U5Fdyl8Q&tvte?>a!9gM$Ee~A$ynV2ELuCSX2#w{7`pq1WY14C^g6nnE4yosZPMnby37~X6%>K-&?@*|p9F*E
{L`h$?UMLC$M`J=Mgc!>JPbUei!*afVTAf2*g4?<KCUbgIVS~k*B2&YbA=vXlxD=)resRuOG~lpikf79sR4W+WXD@>apt>gE+J-V(}-_ta8VzR
^7kxYWuZH~shN-ewN%2Nn7uf9q%^Z>9>J=X&SkR~{lV&#yXbcCKVJ8tE;%ex#Nnd_2nibi&%ExU&M|u`bNbD@6`#cFBdTQGeV8`5Mf3j!jijqX
ydYz%KiA<j3Xhc}l2f%ke2%HY1^?LZmenlEZx{;2OOBG9!agzv6B_4q5mp`>iQ1iYSgWMVM2<Y@$n;=-%mliYXUtw1%z@WO958IhNtiMAHy2Vj
pZ|lW;qwv&)->0Ence#j|H$p)LqC|{&v9e9ITowfowzfYXZntxyWN=VvnuFfwidf+8xP@S&dk1WheMp_J1}JzQ6W2woob6GvrW4}E8`Eu%=?P{
x^&2L;9$mv#DS4;h2FkegE-_6`0k#{c0L`*9KYz(#V_(qtGt(6`}P;~s@}(y8E&*s*VSQTeLrr%!<+ow<Up*qO-8r6;b47X1dab_N%|k7aDH$C
<TPwxy7R^|w|Se$QSmMA`5VfAzn2cWW7cAWjXaC~6%OgGC!uKIO3Ap=K5XoHg6{`;LjLA={2>3aEHU>x7gpULhWR<s*N11gf%<aPxM%@iUpoe5
-&gRRO%thORUwv{N5F6STul3ziPyr5aMF`os8i6x-GB0e_pX}^F~UF^B&0)1T{BLNScCeTB=+0l-9R_%7-zh?ADb~FlApgd8sqiuVrs(z_%rAb
%rttz%ZVEBILJav+Dcr#pcgyj!$9?%Eo^*o60YC9z@>QGvd|(U-1Ep1vp$apfvd+K_b-5{jykVrJsmeB`tgh2$N$U98C-0WIhf@4gBL;R+~+qX
{215a7Zf||(foWi_i736@NV8yhuK2|QCaE*j4KkrVf12Xx)#o#f87eQi}$0+?su^7!DML2UBh25i--LR^ZD;Gs&HXI14dqy!*4DQFyhHX(SkQO
Iol8y=)b`UEW?Mep~kuV{`v}guU~)oSwUxU#EC%=d0!f>m#DIi5eK<1tNYX2pOZvU>C&uN`yKD7n$M;@P$rdBF-z0^0e|-!W7hX_yuign<cFWU
sp3A~B|8S$ngW#SM!d1v0&I@Uprx`3jg*+<!{%jVKe`^Sd$?hXUN<!Jp)AOJG#WEmw&C>~-r#BkJARVm^DATF(#&cIKI+PP&)?@mhKF#)7S~|L
yMC-j<182OL=%)_1F_083Z~AHVJlbaLg&ID7M^3r()UckCEFAEsQWS8!&yuCjXBBi>u4}d8ML15sG5hT{I_sZ*R=A(I?wZMF<D@;gxK&ZJqnt4
htE2E5=Tskg0t%~Aa<2HUHa}s4VFC^_9_yG*zUkSeJT3(KAwK-@2v3%X}vJ@<2&5)XdxMVOTiSW1g3t@1u7pO#Fu7)lxFb+q3<C7wOvgzEcPe=
O!_Qt+OP|YEwgZwg({i<wkF$&zi@+<JPp0~2=q@|u=&<vws!1ce&xjjc<!wYyXBM$4G*hu_j2MY^n94z$WDhNcRX?2`4qUn+g(z(a22$k$m3;t
*5lr5mUJ}0gU{nv;m$7^HQ%{7tX}X@)Fs7<>^FuZmp4TcIVKY{NBgq(4sUQ|{aIL5?7<XYUxXPYDs1QK(`b0n0aI_cV4Gwz`0xG?oT8oZ?B8PE
-0?buEPc!G{AdmqiVwi)?q9r?Hkq_`r9k4scI;07i%(Kb*piAbP|4yU>c$oBc;H7azdMcG4$F|mbTxXsxSzx2RWY!{CmdEwyqWvZgXCu>FU&YK
1v|z0a3Z6MnmQthsh;KrZjQ&^z}I;2!zskl3OqNffeH`zV?Q46fxf6??D6~=6#iX<EC&oCw{eN|Q1&4n9$bv0@2#aG6IqBpeGR3{Yq0zL95$i%
7%Faj!5@DS%bgoB5mHCUft7_0PHY`Vm#6#i7q33Y>kmdVhZX<oIH}KW_{eC^*<Twsiq`Wsr<cK%y9`wN@i-vhJgBO~v(Uy2IKxX(6gPmStZd+~
n)_k%D^1*|F@V0_m<`o;x;WVYeJE_+g9|%#c)A+_!EOxs;4hHg)`bmfL-_h671n0>Ql#E6i^W>Sz{pkexC8xH!>Oo`u=<D`3$@eYOQzdnT*!RZ
t(eNowY!n;_fL`@I>tZhuwgfXqA;quKNBrHfU&y1l4U_B;eBWc+)<53<0mtiK@(%MFWJ$pU5K(?I`o~hg+CXhpsi~@vx(k^1M6I&&sl<{D-1cO
LTh#<tN@x~BVqfn@92;<hS{I&ffd!E+@jsj!2j2MEXoptfkQ8NQ9U-7T?Ez3eWJw0UmzmXg-ub_BhNj@9I`9J+1s`sxViEqf5>SZnuRFh$ADMx
<n~w`vswiwY`(*NwXvgNg~Z7i#^EAgP4-m=MT@*A;ii=J=)G8v8NFQwiM8XHzkvt-O`HW!f(EiUPj9puaT~ie-tcYL24Q@DKIfY30#92@?GNBM
KCi=(IZa4{$^k~KzitmY*6fAx&t}1SX?xoG;3j`qxd~UV_rS|1?xB3L12;B41QTB0<K^C^<A5heVSl0?zT7<#F8AH%HE#XI$lfW;UT!FPJXB?g
gU|8mkJsVBz-WAvxEj^%g4ol~4<K{(5}Y!o5_j2O!ar%xP{(mImp-QjzJ$M)Y}HO-lg%4pfBS0)9{ipEF+QG)u^Ub&(?=uQHigAp(1dRe^F`mX
m0_rc6uWh8A5L5m#tu#KW(mGan0~h<lN#T_R|h^P@%3b!Ir0!53b_UG*ADUz=c!QA7d?1-X+D!F9ZMK;7fmLqv4CB1oLu-NF5|=%(Ehxh9sW83
0^fS$usbW@=DAjM)6?cJ|6A{TqpMIIp3f!hk|oQJ*{pT&Mp(M#tZ1!c2Y)#)9G$Ww`09~KxPM{>j2s=oRxA#LlqZTT;$jElF&Ua|RR$@EhV0Ve
*P!JS#7?Mc(c<Ep$WL+*WqT#jv#QyYEw_a`ap*F>vr%F*2U~%x^`@Fx$Nr%4(q4!j=?8`lPoVQpF4{Yu<cy>>*ytBeuzNMn@BZA$MK2D=3F%L9
)sktrPC<b@<8DK!f+79<(#-|9*@Jfd6zDxM5lXN3z~K3(VbK@`wl!o4J=bl)GAA?c30DMWZonr0HiW=K2VhWmIh_H05a%jTd;WC1{bmpAYCMI1
Ri$b1tyOsQU^~*96u8uP6bD%pbDx5IFz@z2x+m=kk4EZ9>ZfJVCtGKn_aK7oc6@@J?cd<<+f>NuYUBHT2tkztJ7CqhGn`(>S^n{0EB1QoBnr5d
$wjH3fZw)fp)X4rKB_mPN?{^9lW9SBOVuc-S()YBt6_nUTKUQcqj7iNXu2;g!*&L#v6_p-pLhQZy4IFhQ<cVbe;h%3Zr_lo{feX|aT3TnJ)iI7
{4sK#CQVZ`$C2xNX|DQR+_l`3@qJl*TklRb;+88;dvl2Ys&a%+R*HqoS60BUgtO=a>ZIMxSV4OhQ@r1wR+PxooT?|BO?f%yWE$eFF`5#mNh;Vq
4VcgDc09pn;QYX^kT@WeubA%&`4(N=%kkbgp(|5#-?13<%to<ExdZ9YmIu&y?G5zy%jcvu3-EvKe404kwN`4m(hT9zA~$-{ZA{A&(<Q=RA7RAz
B&yF?FT^C6iY<Ox3H{<bMAJUb5PzTC&9`mZLg&l2vO>9iY?z9*5d3u&1sVr{hQ=6*uu)+nq-4Y&qnU74vW|`2JWP0W@DpeMct5EHHPfF16U2Vq
&gh+ep0+>VMe5@dgsoe8;QFm3vG4OFOo&c`fd+~~#?JsDAn+cGH<A{{oKF*<iPjUEPJ&?mvw>!`2MAgJ+}YFR3gt~`r2k`PaiX<r?eMLax3id9
O+M+f2K(`>1G~oMGN<o3Y+n05_Fif@Ynfe!CT}Lt_LI}u@QKISko0Bjc0(pxa?PH3TP>jdr;<c>&WO0bpH?&b4QtpRr3=VbMo`P-*)&n92i-o-
VE^TQf{Y*sjNV;Buhtm~Csj1bE87+>D%5cEZ(A_=@-VJc?>4!H{;r91OlAt{E&q?N^M333jsAEkMQLf#P$4vgMD%{0^CqK=vR4u%BYf;cR?${T
p+TESDMeDf&Usgqk&KMYO0s7{$@;p!KYy?9UvOXdb)DzAACLRG&UN^p0Z1d2=kQA<J8ryKNW_uYBf<}(a}s&Lz~fNyWGg>%+QrUOX7kjqCOkA-
0`@vx$l^*Ne>=N@chA(tqIFUDwk3<ZERT|f>F?+Fi?z7z^B6RmFhbV$Vy|@NLpdDz>H=HJpX0z|M>)H~O4`rhxnR1ffN%8N!XFbfWQR_^rP%r+
?iUx#dSP>LZK@IM{uRL8>}IfQR9BLkwbT29TjA_LFI<#v!maD0#gTqabla;=9O0fxZ$6&Jo!6{bch76VX4+n^D6hkVM+w)D2<OdCw<xTk4>kYT
K{?09a{31g{!wIt?tQZGOxMl$qGkaO$g73=otIJf+F$S(rzBl5U_x2OH4RSK?Fsp-3i0^N11vZ06U*YP_?G5Hczg8#Mn5Ye)h^H3>!&x*%Lv7u
Mw{vO>jSh!EMcwWvAou#AC|m1h{NC235)7=aY2>}2P=8vlihtV?&ATxa-j(BYfgvBnoe~8zA8T0)K|LNvK=?Bi2<@mgkk=<=x}trR3+I7Q;(S8
ThF_qneAQr@8bZtxcvl-Tq3}2%YSq^u%B@3K_pDX4`qQX3?VH_bjUw0U}5Sa^m$YuN-Q!!cYqAO`=7;=Lr+8F(IoslIt}9Qor0^$fjFs41X>*0
3ZKrzi*Y~R3i;a~3OcbaP(NV_jTq1f1#T6B=J2^(^<W1d>9v8sog7KCW}apFMZ;LG_5}WI{VR&2Kfu?dK#s1t1&=oO;h~dm3IPFKa9iL8?w{WW
<0H=SgysWm6kx<pIDkJCc=G9PM(F9+RdDY}<a>9QqFLq!yfnz3`l@UcUp!W4odE}Mlw2NoOh`e4xG?<L&zxVI*kVD$d$jt`2Qx0&OP4<!#@<6b
xq41NF0QM^WZ5L#ove*3_7zi4rFMFGv$yP~$G<K%szgZ2y#)8w7h~?yFYx&Bf3#(HAxC=Gqe03qNb8c%jke*CupphE&7Fl!24hHey+v3xyi@RU
8Od6`dr5tk8nS0tADF#ohBV~mbUv<j9UpwS$)-c2dE%rbY^YAg*Tbh{?^FZ$T{Qwt!cB3{*zPpLQ3JD2X3}+OE>8RE0DljTCH)HuILIjkJ<|W+
hq0UJTWAMOi(LUb{v?VQ)m1Tj%VnsTG?L!AD6@BIC4s35SZ3x4K1&8e>KF%<OSeMlu8EY^Sx&1iJt+NMTZS8bU&Gj*VbK1g8!j|E0*?8yIQc;~
`EQ?#I(r*&o{b*N_PCB+d`HngwFP69JUsvN1@uYjgVDKrLES)+zbKkx!O)jN;3DLVp2|{t!Aa`*?HZO3bdeQRRO0m5Jk+@i(p6Clq+{e=(InTO
4ykvQ6`LNwPaDg5*N|?UT+j~o$LhH9U3Zz*8ZZ9sp@qg%SCaGKZD{p38)kJZLd&K@RA@g8$M?7b_HTCzK9j4&e$Jm@#pG}F(>Rdr9zEgxZYOy0
HcR%OtHT)w%XqVYCM5QG%d3nGc=~Bq{+{g5bEX~UvlsLEOQ$L4_Q|5@#(~tE?YYa_9jv_evLx|C4&40N&IQ+|v5o3c4Ehy}Qzp*l8Et*Jxgdp(
_N~AXFEr`WY!g`J?Zzi2rJ`K;1I%8#2EBt{z^)-vd6at~bbGu7?N1EC?ryI9dvQA~&kKi9b)QPLmVKcnn~yMlqaGQiKH#UG>GV;<5?>Gbmn}<G
sgcSQ>F85t(ri6_HhP&&dlS|1qW5{UkXPh|i$9b9Oh-KLYR!)gHOS9o57&md!QqO9;4#aO&iuKCuVZ>ik5(MRul`mPn6AQNgFGJ`w}F<+tR>-^
;bk!&VrYuF9Qf7D6nlp>QS_(1wD7(m{M5V-h2}@ZeHtd5A6r1n_gK@8s2Skf_miLybd;ig9~Nr+-=~I>6O^+%ip+bcQ1*CJPCK#yT$ie#%Zyfd
W2lGr4wqO@M;#ZLhvMp))-Yh#09=w1%?C&9!?@17I7ux6{Hq$_xA9{>ek=u#xUa%lN3&5aya&zQzn`PGo+ypY%Z0OJ_v2<aMQp)epjvfTm^Q2z
w%-|wgZnk`kd~!<Sz#J)DpO*$PsKFLYClh!f1C>z3}DGBUD?OCqhwdZW}?aa;bPa8T6)^5C5!zT&Y!Z%ssDTxZ0&uYq;pESMtdJu=F7`W`&+XZ
JzLzc`VYT<KY}Ap{o$vl420)a_R{v|ZBkncJLzES13cxXf$VznZG3P*6*79B!W*43o+bZ|XZ1QK)f%{0s&(=e-k&KaI~a9N40X5yf9{v?mKiZz
(0CX6ubY6`#s{F{g}=CRYX^bdC+Oyui`z^G<G7?9eChjf@#Ktu^nIxApY=AufW~zGU6ah)?S|kemo~xuaWNz-sKM24mC)R{3vT^VhQ>-e+TAn-
cU{w<#nOAi)V`zecF8np)QUi9LezF_Zpz{a>weN|&HtpY|JCE9MkQ>yWzJNvP)h2(r7_M0vXt_xwDNHS+8=p>-Lmzh2XnN!NO}&>A7nARYZ7$v
eodG99K-lf8w?Imz}d%2C1dw=;G=Y1thZI+vp-LOOU6R<s@#I>?Z0wM$pz9sY|opUj^N_OX|mX12ifN12x-ERdckI?4?637=CvaSz{dCb{6a32
Y7d#w;ONa5Y}HlPTDM15S*XaR?xmFPc7qovh43lOInWH2!r|;)Bp99K-oq#J+H3JRMEx#7=LpG;dCYg_KIXvzruf77ns7}y0e!Moz=T<S_>QI?
zssFNwp|oacg-F#<?K4_Y;PC;{=HAFmwM4jVK`rGbi|ka{3%cU5iOe31$VXVVeb*2FvY->jU=h8yK(@|Ty{}Z`1=5&&%Ngj$9~Z4QG-zB;S3zv
yacSWo6*x-US@yrF3b-e$=B}^7r7WpSKN9@qiQ3Co}FvB`>ZjX{bMbk+drHRS*wdd!y-`c(hTf(z8gbbEJs2iM1%xLlk#P#9@PoSx0X=P)NZV<
oq`RIGqG~-0r0Z>A`Z?Dl&mnYp{X5xapcyMBs>qHuxppVCnyJ674pGH{+sZ*uO{qjy9#~eLh)gm8U8dj!Wr3lu<*@SP?~%|DCju{Po5qRt;<eA
P><QP$Vmaqo3)@|n>pLR4JGGGs=~ENYlYOfXo&3E8{>-(llqDdGVVDR6e2}<?mCJ~`wi!MO(PzdS1%5q_zB0KEdk}5+B|KJKQyXM;cB~a)KG0A
T^4#y;JY3ixTy#lN1Vc`^AqvZwz-nE8QFAf#24^4u7!#rcVOdoRe1JhJnCy+L)+3(ta9`hH*DP{=<GEDdGBU;HTs>99Tv><#%c58L%n1km$GF>
b@QYaW<8~gXB>xnzq`wVQclY%YonzRH#MaJ&;hp>`E&1%7yO?>wIJtz8N9y6bFfJ<WJbyH16L(6$io%Jtc!uru%Z0wu&Z!2O<qbvQt<biQcn0|
$UjWW@V4b&QEO)bU-un?_fLfJ2*)k>H*Jt`z&(y%{|&`f>ugfeO{UhJR<Jbp5dOD6oVClfXpF{h+||ufnl^Bp^meQz*Ru~7SZebN+a#I&l4&e&
bqR9PUxDj@d6YS@zcgrfB%cm=LMf{j@%4;o#IIv<LBtqZQkDq@a@|;E$_28Y@eAW}AE9y|7MkabK<Tg&tS)!P)6zu2=UzNcXbr-EJ6)u0^UTop
$PqLw^TH*g=i#uhJE&+sOx&~cB06Z_0ZkzhgS!@@!Sru9!`wvLW9ufoIduSZyqt#(JM8f6_idOw*#~b0U!xmVlVl1%1lbs$ByQVj09MHsvO|tx
vXqmv;Gq0xn6YX&CMisiO>Zscv!m@WZr2oPl-*ouT=W!~R<0|$=%1HnJ-#G;@T?fU0u*E=q8zOl@CvVWSV_C+X7IUVZKAVwJSA@~CC3d0P_vGN
;YE2u%Bb#`&@N@g#Y!NTkq&X{H=xOX3HP59jXg@nu)fJ!b{&!{{_T>^S@IKQrja)|$|;h~t%vbALwo)^={ePn>o56ar@<2i=dv2rMI6!3fxzsz
sN1keQ1AXtav10E&#ZoAs-_GZyN5#MyyCK*tGe^<FCpafV6D(t`xxq@Y(TTWDu43oCOn+)fZq?P;KW_CXvMo~alS_f`LEdq9>s3BaAzQo92$m=
)5b{Yin3IB&Lm9k4CR~Q@u2tDoi#t6rPKO^?%Ta^lI94RWU-~RYF<C7;j;oZ{`(juY$OXvHIy2Sli=y2%Q&m?D21I&M*|xxS<IZX__pgIC``YB
>)S3v^#u_V8p7cA#t&Gu*NFetzMwlfKLwY|Lvd;-uvX@5JQN^ESKZI$SI!Hh#+84tb#`BwYJ!n$+4X(0elm4gbN*tP%ML}_RWlI>%@{51S26+a
8XY9Zztds5%>%IR_mlQVtp~5WYG~``Cj@*?p);#uu_$6cP8}bF&Y_0<_TW(2>}TH~-gzI-9@v*(BuIGj=AE?0+fQa${!om1^_PO<*K>zie{i{K
BHcUd8hn+%Mn8NM>08JTiL=Eqxbp3dsK3mZ!p2957ffbi-R<kR)8#*y*scj}lk_=hTO5mHiaF5U1^ZTgfv$(b`NHbeGLt8+vU9J#i*X}VaciI5
G~KtJPij<ihx0lb;`)Q+J|(m9sW%kXri&Ze=ZkMW-1t+WI=ieN$zQeWNauEcY05Gc{?BL<_uQ|}RSUz&W`(O%`gtWJ%znz_YYVxB3VGz7M`-r(
8azAe4K7EXva9-6TL0GwKMwvSdf7CH*WS34J?K?Jk8@3_-)jfB+f@|%?yzV1A!Z!ktST;bN~S+=*3kSVT3l!60}<+({4lkJZra@<wUT1;IO|*z
WYH$<b+(1TBUxqR4s_vJb?521wHB>?;tIzf9-vFBT>0(Ju6*UM4qpk?rNQA}DRS6Hl3n>vP#+|RV#YSC9?_rux(^akHZV1-%)$ZIhw)Iw5Q@GX
LA(BbrK`{Kh3>|sus5nZKR(w1HF;xT7oLW9P1C?T;VV4-zE`;0$BC!v83?+QT(GmulMTy0aC*gK*6<w6mJ57&q~$I?k@JWbKJE^mY7gVZ1rO=^
rWKH-=8YL2RHZ!?T@WjS;QCxUE<746raj9gpUfO#*{a*Ln9}LD$~>O;VwWJ~)!}S|rRW*qC3I$Oq~n(+;kD9ol#UyRCLyYPJ^w%abTR@D8y%(1
KcYC}WeU!G+kqoBn(<Mu5wfa<hO(~HHQ?*d{g_hFL%5Nh!n0g%^O(-Q93^ar;N4%vHWKlcT9%+x><cT*Ph*_=aCp=&6sP=nj)~n?;wiJIVpCx=
j4nM#UvI|Zi%1Rp)lyG?EAF!T4k}YQ=7xpa+UVuEL722k5vcVPjxC6hcsQG|p5Y-FBkRLk20s*^9aMmt^@6x)aUg^RjKGasyU=CFh2Wy#1qM+e
LPV@74)TaX`<gqne493GX-$_n_Nm5SeHWpEjTdiXBU*2(k7FM9!0QQ1z<6gUg-$-t-=ha&rORZtO4Aies9MZ@_K<p3&5@o+*^N6NkAk-2>bxze
lZJLmXrFI2d-eDu*}h&E!~6`{T>ToEBn^{>>>kH24H`-wwY?FmR}E(i;Vi8GD3Vfk7aXwro*1IH53L^F!nuipbY$QO{PiP?@42m}Yd>S)_?!$p
RX+#~dS2zCjmok=?z8!^^<klW@d>VwHFEocZ*+B%0?W4^<U=cpMAL|`6la!6J^BaY^{{O?|22yL_s`vk$>s9exdUZQTMMNsul7p=^Bkn7zbxe1
v-f3h5(U|!MwKx<tc7p%n9S>sR?6l_t(6UxucR%bze^o=tmG4hU1gDGYGbnB{oy&0x1~ioM`R5~V>#{USMmPQRB55#GHGXk75dXpPI0`<OLUd#
#rO>Ag&VKoZuiZyks4iOcD^xKaA@V2^Uoxh`+W?zG~5(i?}SV1+8#*3DM_lMKWvP7#uXeHwo}@0-W5~U-jg{lnJas+2B_)Gy|VvrX3>6ffV1D^
$2hIu<kAgg2PrfBY3XJ^bLeazE>&}hVf-`$*Eb)eDQ<22?$I)Gjp+rm_atNO?maN4dbqHEk~imeKS|d@FNjwg{mFOqNV4d4Rr1Mo1NWW0o|g`(
7d6w}p!=vsZoRt+@m-`~KXwH6-=%`RYX-7@)CzW*A<t@mN7IeUVDR<n#`@b_L3N-Ft#OHjAG1;f&r(I%*P1{sYEGq3e!3iY;Rr1m6-jGyJkdbE
9KR<|g%D>&cwpO|hh{5?OFcZ`xy%H-eFWS*?ICys?}2muilC*x4dwJ$C|EC56Pg{5lk{pYN$s{j|GVq#$rZD*ixMM}e7rBv*X<y`F^7ttT!D}c
XQA*v3%VHmjoQA&K<kx5g1=)|{4!`d>@m)z1-nj4#`LcfB>m=L2mUC-E2i`|{2>_c@P}`j$Emkcf7+-gh5OF-P<-8rOZ76v^S@kqb;SWOwh3Y7
tZ16`YBSr<9e|OU{^Xi=f;vK<Lu-Gj@Z35YtDFCVMP~#~c$!IeNy>O*#1km*@f2qnwBdJUf0%Q5DeRb`%tfu*9A*`O&o_ia%xpDY^C1<2w*>RD
&%dCh<s8^;H3Cn)!8p^aSn!+}!6#?^g~0Sfc);ZkynWD(9~{%;>w|V6r*Gz-8S~J&;}?`RrQ;qecW_r*%lp*+3O}=hFkjq<y5W)7wQ4Muj+rYN
*H%vzqBj35Z=gB{J=k|MqU?E}(_sH#tdMFQ#M+Nf3lq|r-Q#{yUCwpdl)jmiW-IXLoFI_JWI}vp4%~XP0l$3c!qKf4VVQ+IWu}yh;~KBh5>JtC
fBp@}{#tUnVF#;hyUK=L93&fcdSji^7xGOFAdlDOTzw#pMmamth$?FyoH3d2YcGU(?J7L4<Pp4=UruZM7I4zpu2{c(pYUs`J*j#`am(jk{AwbA
o_>uOWNL~p3qO+XeP_@ZISG0m=r2C<dk62l26AWNQB0N#gb9XIL2NrF#<&^_e^!T4)U2uedyxgX^D3%1@mlg+^$OK5PR3nz@5D<fPiW$Te*~3x
0@?<Z3;xRsVCeDYvJ-1n$Vx|G6{A$K=7A!O&(h}Mk0!8Wk2!l?*oa;$bATVak>R>}6vHgg{n#iBwo@Q4*KF$JvySc*9%7xkL*S6NoZS?fg${jv
$QxH**0Z^gy4lHrt=3`K@v9qt>s<p!2gcCC^azIo{+bZ|euNm(S_4MMn#eGzP%?So06ttjmTSf-Lvf$SLa)x*;w!b&FzuHWyVyjRO-XbVM@?Z!
@aVyR-EPoR`9$IKroZr|=p=Z{EydAWE8yJLbEU;*b77)qDaH3~rR`sb&={qKs5jsrP%caX?_5JT9XpYW68BTR!w>jq*dnRDkjoOCBOKiLf;QAo
hG@+IA!I_mxV@VPUs7{`xTx>szk38n%LhZ=ErCDgTotcv`3|3rXOZ0zcRqf<3m^Hfl$0|AO1HhP6JKnU<N2Rs>HFFOVfVgYv~y8EntxA+tD>XC
O~;SG!_3=4`M{;Z0nh7n^y&?0pL$X}5j<Fwo-@P6*ShoATbB6T?t=Ju)(LPoR78t;`vlv)7CdZua%sEYNtpH|n^G5jrLdg_g5H!(U}2doG^?8N
kk7er?vo=8S{upIv^qMU6c1UkJxTxJQ{jBQCl}@Xk{DO_M9qx8w6CMS%=mr}JmRn)&o%@>i}QZ*@6sV0<2jl?7pYRO-WNcB<XSL4t%06X?uqhu
mkZZkl#-<H3TT*^1rx`sfZ^&Ha5*`WQ#<5wSYHnaf*|^ln2AFcET9G}7FQblCiVL}Axyym)t~6YvpqFp+A;;U^d5*|QST*MP6=h%XKo5MS*kc~
xhv&O3FHl(0kp(c11|(kK=?46-2ar~xhxm{wat{5mI&yTkVdbKGpK2&Im&G~441zdvcj7l^!?EV8tSnHG9RDfY>f)|7S)Hl57gl|Wy|>3#Q=Qv
cn^2gY#}vc0kxj>M~fz7-jJlhF7sDIL$EK5nt7fUh~Btkf+<+83dT|LJ=tQzO01o=8T$lWf*}^JoThsCUoVM8yN7dmquXtYeOO9=Ht(ZXvunW1
;S?#AmBFra-$ZfEbBgLc8nS(N(>Q|<FskBriBe$_MSriMkCXIRebzIosSOnhQf`Wd?<dlnCOJ6fzM5wJDH5hUI85Dh4%6pJqsx}aEfey#?Weaj
!y#tu>#|?}y`c~CAK?5_IdS8$Z&a#(qU`8My|Q{Ckuplp(AJ{Q@Gvci>;~)LjCGnc*4h7`?Nkdb_GzFpa4#*o7ffSY69lb>{Se;WPEgLS5>-yr
iqmyvg3z!}e7PbV=8Z_8$qjNeDf&ObZg4MHGs%JPH4G9}t52X~V-NVzl1pdP_4!7|2C+wGUuYX$O)D+$h}BM`L~mC^4)+d_$n{sj{#`Apb(J-w
@5mF~n{z;CfIJUry(H{f7s~l>4se;yZ5rG~k<3?am7ERzD)gQC1=_#qa;BOS_b5I?Q8pS3Up~;nE|dB5<6Z3gW&z~(Sc4`9Tv?@SJSYv3L3C9G
n5I9Y^Gox2zTP3+a;ikwN=fv6ix-W{SLB%8F*tSl4DrUhvrw)ZOFk)ssV>w^>V7(e71!xvPlrjop(+vIE;=vXOVGy(huh>kJ`WeW93jIlmON+K
Qy6<bhHo|P;z#E%k+pNKsDAGi&G6Y<wk-96prw)vv##9YQBg-&-S`aL4Lt}ydiBITFP6~wFf+>eqYrOpFGZVugSaVA9W88DQ0Jo|SUc>!P$jtm
KF>9H#6%6uO3;AKHkV+~+(vN+h?MX{!pldR;Hi>CdiQj!m{IB>{4`lje{l~bzU)Tb^1f0+<xk<mWjo2;m%T~pJc~t6GbpF$7;v9ZPuk@YGHP=J
*X@ad$8i(*&+ZJ|xc^KruL+_@8Fdu>Rvs?ab%95thKbHYqlNc6TB6Fb6rt-rB`W<jPRN*Yj83*rBoEiywBpEiI@={1jz|3xuKu&j9O-z1q1rsx
gCKNr5`9=<OAG2X0M2BRS=nf@L^m6{$4n7N?EFYxrSo~m!28tnC<O$|UV{Hd1y;05X8rf81^J=xBr7kwz<2r2;^~XCImvAkjd<Tk+B!-YGWP)_
584e1?|0yXD{@#eX)k1SZX#VR8#sP3hF7@$;BNJI=z+#@x*;DV_#d?7zFWVDpSw6wR6#P|yspJppPZ&Z%c;DezZolBl=4(<c`Pu$1Nog&iuhWD
j^F%17}EwleVWMe<st6wxDG;f<aoK;2Y$J3H=W!ukS(Z*4k`A*+VCKFH_4856mE!9mY;!<^Biaroq^`IvpDf<F>O!(CcdhALC+PIa9MsEk7_c+
OM$`Qzw3r1X467!Iyj1+eFzr&&EL%TmRj=>OIsSJ5eB2@Nx4VrL4Gn|U)i66?H69m-O5VWva#pnG+Hq-n3_Efi=ongWE1cPJr?)H$xosXodX1o
{7&d?dxb^UG!(y`7HoIia4>O}@g>og`kPon*MyOH^3I?#pJh)<H3l_G&d)St-<K_9L&-3xsyjDjmx(ijSCjw#w-RS<GuW(TE_AzONOH#x<HNUp
VwdCw8g%l7SQZq4!tnWm_Zm0e+`}90C(IVQ%}sz^mS-q!jS{XNxsi^!ZJ_uO9pbx?DZD9ZIJ?H0h|a6KuwR29N$_J@-1JN2OA<UMRR#U$MrB*c
N6Z-*Croyk3AV}(C|Re3r`Pn9Dcx+R&?IZFY8s65c3SZI3HmrG-kiKAxI@E+GSS838DvO3ae#{%b?uc62i8PkW1=<(INPD+)GS;x<q?TVRy=)5
KCK&I#%&+A@~Mk?G`Xu5>s9BY<_sI*Q(8W4J}8f7nM__CcPMz5GFWAOWvvaF(3$UxD?<!0`BVz@^*;&Eb5?L%^ee8*h(owC7#5!><>w{Sc%#iZ
yp^GavlLwUa$p{By{yGHQ;+ajy&>YTl`}v+ZaAK)cIV6e+_3V)Fm$`7g)h&Bvw636!7s%PkFG9;`Lmy6L(5eDHDm(kcYPu*Kk`BtC8v*<Hjih8
#IxiU`%Tg-DUWhfCv%LCp5(dOWua$@9rsxDlI|5Ka@Mvdc&ON0l)J1=cjYT+$mJ|}^1M4LR!rq-`8D7$M3D#0m8TxsJy~&JF&;ZPTH-wUr`Tei
O>279Lr}sUN?lb=xxNHNFI@1!^&z-vs2*P^Yo%Fh|3XyD3Q8J(5$dgKNcJ)iUpob}r=tljdEX-3jMNkoJdI#&FB`!$R6<c*4B$~!g;1XCUgmS}
2%Wb*!jtC(2`9@Y^X<h)*<)uIsUNvVjqVz3B%MJu<0E-{<RE69MQoNhm@D<}inm;H$un+RS<shw`jj+EQqtsDwqeL<ae-@Z{<>4be`1b`iqJ}P
x1PWj(^tZ+&xh#0Lk8^HrA9oyJh)`cliB>usg<fG%8^r>7Je?f4$)HzME`TzY&@w8dOL-}e_fx67KsgIPp0Z~^Fv?yTB*n((-OtzMJMT2ML$lB
c}8w^OE~0WH8;BT;41@FB`x+|^hH6H-?`1=(<xcv_U-TBl1~a~yz7fM9gL_pR-YS!G_ic<RN|Puuu9()H(JLCCc3``*OLo);E+HpS?-PPPnL;u
UgklTk)oh5pi&6!ah&hFuVVlAr*UilHEg{j8Eg+auy3szFH1N;S8FD~ttumyD#W6<MLB7WH^S`W27L6DGS7Qr489dRIZ#pna;mFXbNvNqK9obP
A?MI^aVpBrb)ksTzT$!>Z!p8mKqf32%KZjy!%;Os9C7E9sC_<w9mn^^(RwC4Q_Tl8E(G!C^Y-YN^&MJmj#IUfJalio#0N9KfZnf<LV0&n?y+JW
j+w5Herp_IN?IZL+?vEZ`QLeQ4@mZ7F^*a2LHbsGr4~O1;eF3=(o_n^4c~f6)^<swva!`rVsH#EE(pdWHtmAx&BIjhqJ{NOkFv^3V{pyb3~j4T
d00w0ZSgt7@w2z{%zky87<Uo6Uo5A+wJ)IG+tI9Sp^0Bly%4|4=Cjt`=R)?mW&FUrJFAX&VyC24!s~^4cy4+qA5+*5ISW^E?0sjxt@!V5l{FMT
@w1q?qaKxPj4^l>aK4`s_&I$euRBS&a!n?gRxE?mr>W%X`;wJ8mflu};mk|jB!i4%skd~En3JK1dF{s7efKK5elLV3Djye}w1@C8`&=@UqzGf*
9TOj2IW8E*yrCUCd-3W^Yst4r6(3sGLF`j~zPl;V!9O&JR-Y{qFC1OW5p}_6p7M~!me$j^>wm;}9aGeKy$~ny2tLuMk4rZ1<F3s;c!i{ZT$I;B
@>CM$EjGu;t188yD}7<^t4Lnx7%4U^`8;~XbXVcVmj7^iekf-|-l4bJ&mix8KUf+bRCaghRhn$(%W&iz`S1CU)>RgZmwr4HT~$wzADVN!Rz_K8
@GLy4+X0q~jrq&;(Wtl?Fs7~?idPkjqgD@rQKL;*H&YL{zW+x1qC$Dmt~sFWy&25PyTP|7-)W4|JeIo3iyl6~_|DN9UoA|8kh|kCeo0rpTaw0V
euwE`-?_YC<`CBW$3w$ftEkfEI8O;qVjcT`wW&KCLZY3xZQ};KZutca)HjOTEjMzh=V=<-5QVq)+wu`}V#i5S(BIAg4xF9M{?Ao8Z)++y&A-U0
!MkAB>mQ|t4TSF-q^Q_gOG|ZBa6-jiT-5tG-!TbCV;=)3Q@u^z9R>96{%rKydmHYZS%cemsBm4SI_Kx;afXrxcIj45`!2nQ(UB7V{MHa7)bhxB
-ZyxEI19T^y$ti*dSEwYBMzPM8|Mzl=aMziv}JS#XuO>aqc&+_)Dl}(`mTiGTmR6*_9C$?DV-+2$iQ18$8&whe!dy}OxT&5Ma!SA!B+-=4%KIc
tB=FQyPp;450B<?HG$aC7|Hwe`?7*{ch)PuAZ$$T&Km}Z)Ptp5HLg>va^8Xu+q>WneO2z0rbXITTWF^9YaxAbAUllMizkk6Bc+FlX!b3HV%-K}
i{CDkyJ-OV!xVURm+oW{uZ88NUhL_60F0{)@lje&a<S9ps?B@Jec5vGT%0N1FuftxTR(#lv+Tt_F=uJfxEsRwJ2!>TJ)7W~5};?-=P<9A9ePbo
f|(n_B|Z+XgzV0#RQlUd>^*iZb_AY-&DXLy<cc1TN*czu59DLTvFR9B=S7c?`(SzXN73_56iu_eK|NoMq>R`oI+~z~AG&T7KARr|e6NgFG8_C8
@{L9r28rMM>C&OBWSX|RRrp}J7rpX(P>RzbysM9F>*plitILIrU!Mp)@Fci@xe4WuUkWbb3Fxh?C0bJh=wwQu$DdI0om5F`Plxj!n>-Sgx6#b0
^SSTg3(#xFA&~X1724LV#t%2D0A48a;gqR({jN7&cvvm?uXPm8yepu^@&P>0_YG{7$Wz7fb1<d2qs*aGl_OpR)4SRO9Qp8H#+IL_hhMz;sJAlf
mumBq^-(b1{WQcWAE4(i29oWH0=R72i>i$GbHVz*;&mSboOz~>4HJX;@5YzV(tSS*TdL_s!2^nzx)ReDYC=r<38oVdC06c8?i|LoCjG$Z(KYV4
>dCp0!!Xq#59EsTV2ke}b{rdr7j`MZ<~MK3j*fZ@<Ims1n(oi&sjm}-eqX=|kG=@M{T>N_ckPGV4tXK({Y3H3yf4sUlnS=DrlAJRhsj503kiEy
LjKDg@a)-c+&*C$MlU!)!mVE1bSYBQI{FdqzkT9)mH8AOu>h<L`to9f914EEmnSrSr=xydcw^VE!tIWDv{stTaoZ;GgqX>wc>m@<Dmc!0>t%Ge
*@mpecg*PqDAu=v?$tv$vbclv?scbUn>4VkO%J;pXR${}4sM<sgq58K=-TaM{v%m{R@<}LV!|uxI8zO{YJu>r^`>ZM+fTaxpb;kHaFj_Mxzyw#
IBrSggRxa*p)Q)z9y)q_u&67Bb-J*mVgmLo{!D)SiFZj3qs!VXanhDK|K9eupugxADCnEh5ZMBHZLW^dZw<MvCWb=)@wjh`4DJk_j<vxiLgx%$
>{aqX_~e)CP}s2q7i^m=7&rQhA#%pxQ`{mp+crbfO9fIj_{V1v?s&*zA4I-)rAP7Ftmb)`+G1P)rksH<9SJ<gYcE#q4ux||c0uTkU0^p?3NK4~
bG%IpO}z3B(mM{Jvb8SvAN+<)BHVEC!Wi7p|1j&7P2mmKO`xeM0EhXzLUGjr&^?+40Ym0+&KU<(`|tr2Oj}{N&0Pvexgt8K9S{<FPeIq4gRs~!
OFX$tlisS2z=t~*Q=bcq#P*YwLhbcX-dArdJQEznn(lTy=;vN=c8!E*33)XCdW&fE`U(DbWdq$Bph{pA3F7t)j#1O#jeQefky5x&TRTTcs8s@O
_aRbMM{DRDx&jAyl!LRTIlTz_1ZMvQ3r#=o3R}%iK>`|MbJ0+=Xxu}K8)ETe(-#_tsdRMsD;lw-1IAfbiI+e3hB#*%(YG@X61AK}6W2QNp!Xa;
XljNV`z6xcQT=)E`vgkZlusVJCx}0S67fruVOhCPD*SorhQpl9`K-GaRg*5?y*`B=x~>*B9qv!Nd%P9Tzu666wPHk*7GsW2s-YK~705GFj*tG1
g(rtv#W$;5S^l0AteSp?<jwklx58?0`Q<Ep2~eX+|CNxsN)dcg3=~VJ&!avABS0@{Ca0;%@fJmUu9;CQ999W|b5l+L)J-E-Q41#D{Q`a};b_p@
ms`wJ`RPJmUOE4kuz098Y;pPLD%Pg_@m3YCxj9%gyQYk{Tvy@X{sikMOUZtYD%<rACfkwv9Fi^*6u-<9I}RQu|1NFhzS<3Jn{vdR;eX-lTx}}#
(ZewT#IIE^P|E6NT6**#ES^<CXM6O7496I(Xf@~i=ey8%@hP2OUIvSbooQWrJpD8*A<x+!d~5xBao*W>Sk#gXAFcD*{$+oT{l`qd{<)3LE)Vg!
$}V1BnToGwsj**<zHqJBg|dQDaOk;kbhXRn1gMe3I_ii!{XUC6zUR2s{;^P5)+YA577ml%|AoajO)zDl0ngJtN+;f(;O<s^IoMA_^j#^>YT_}N
GAE5k&0m3aE8Vy~UXHJ6r(j8y4(|1o$0YyLtXesf4^5thfx8ER?(f&&BpJdzp9Z0c&_I8~`=Cx+tT<RaivIS~DN#F!T7Hk=68E>1wlf|q*9Gyo
%Dqti;j#E>jvSSRUxtsaHZ*f}rm)&CgnVZIgq91>Xn#<ggU&=ftnOh5CVK<vZa^yCx9iJK171K-v<?rsvc{ok(d*LmO%I^m$AO&V-jaK996ae;
Dl`^42{Von`ONqwtTBEA9fzx-m*Wq5s$C^~zL*YI->IQ2AcRxHH%fXbuZA_r0aRfoEAvt|#(SEMJoeTYj@k51oIcQp>zA6-$JP0~bHhOKp5Hd=
^2mmBqgM*M2d)-sEq(Y!`#quY;VF9O^pheA$5OA+#=L0KDq+u~+hCe*jK+NeNL~FlXC5i1u<2@i&Fr*fhRy)c*ZE2#sR^v>#_;l<8Fc?%E8lT-
<`RS6-27F;;YV!=c&*t6qM<#G9F@o?3gRixei^N7_kt-Nqj=Hz8(4EQ71M?#a<36X>7>DF98W=F^7BFT;rju8zQt2`kTQg))mdTbkap_!bdy-(
JOjOq?QrZt1HN!jq*Dtf@Fjzh;tuT})P7G%7Ctkbssc5nUjjoxVX-{=H_On|W;jO54d#R?>gea)lbfBVQsDPf@VmX4`Um?1cDQjtWe$ahy#<53
@tE+bhE80J7T5V1ank6+@FQNHUMp#H!AozJnr_8b4>v5d3}Dlm_rlyQn(RJXzbx)pfN;wAq_ALW5T9t#;Nbh^^q_VME>W=K{f0d-e7-H(kDi7`
=N0hPhA3hDKUb*KUCq;XOyMxd1haREIMH8_S)X>`<vwTN`_xf1yYnzz4ob)4H*>Kp-=FN9Kf)h{1|GT~i%+Vq!!vdlxW8K~jD%QjT(cF?F+?(9
O&(m4E)$>5?}ZiSoithzgzcY;`B_H*AM3M#UH|mQB|9R~POglK{D;uySC-=3lop|NjwOG(JcXCo4dT>TRXz}-#i8BpWcN-xLHJ{5_<MPQps{%=
c&mrNN1esON}Vf^vh9v==G8;klGz6)3?2*StzU(Vf?Ub1XD7MwZzv5P)K#4H$X&Ema-u9Xf!h?fiP_Khz<K#Fcscuy5c+yH?VFb)&a40B@Z-uV
IP?66<hH#Wb{>g^hmOl&yum429&=n!dp{A1mVFUU{BnY=v2O$&{{iG@gB-VijCeCJ8&tR3QbV_Y*}M=UF6_0J3U<1}X`ez!oNEDn!s5Z9R|#~l
ACHz@bE$fpD4gFu3N6YMu;I{jbTBv$i#Ht<D&C%iZ&4b2t&a+~`8HtS#<;SOMREMtdOWm0asWT?6}V*ZO7!=?Pf?FV@ulTD+7hV9>*71a<Y+Cd
tn<cE4d;c9^1-C^wG!t09u`JUF@WQW!zuCP4RN@2C{@mx{O|qk58G?k<Hb{naCO->RM=2OT7jWrtn*_qESf0>{#^mj2iw4R^Zs-o-<)Rk$q-%}
t>S|}0|nKSlkrUOT6D{cgV)i+WJ-DN6uV{`PcXKEs*j26yyzOr)$S2Hedpu1QzjU&%mn>L7niLIJtwSsn1)^l8hEQuFP!dFNqZB+gmp;~rLoR7
@M)ouZ2Haa<WX2o$F+1g<YWmiwMb=UyV3A+qzC9HkARK-TC{fX5XjKH1zh0=SM@!_2a7yKs|7c>q_`bQq7=n;b3r`+E|TWN?ByiK{dB*%O*oL=
jh_zwLNVVFh1&~3(c~djhMl9jtf6e(7)Q|lSMZs#Pu!MMJ^DuCe0tOSs@QW~A(^$E7A<rq;jlP!+-?h?x1&;`Z}SLtyA0%yD#5%d>n`;eUro8a
ZD33f2U_<wfmY?UKuXd|dY1kHCNBtwqh;p2b!rRMdF<xbQ3Ek&?KwDps+z9$Tf|2<n!xFAS3$1yp>VkHoVZl?Iqc9MP2pRVp!AFjwFId_{1-Vs
;WHnPul*_v93Q}Mdl{38w+!Rw`O<8Q!R)qVBZq7|&Vh5gaY%;&efl^6yOzqyB7bJ%`4V{?aiA3Ee-UAgXEpuz+=FlWuVVGJqhMClakyX~&Nhb`
>izV@T}vaVbZ9jn+Ip8F{6YkrVaSUf+<^w)CP`Qy0^k2mV5aIoa563u6I65f7Dw@)lb5mnl^$qE%EQ7s6)@f)q5ozV;8mSNeEp7PiMP1~><tC1
|2r0TnwsLuP7!v`*1@5gmxbnilhH5n6-@QcDhu8n0mbWGp!(5%Xjdv02K1^XA!vXwPx&m3J)4Wm&K1ybqr0FL?~9!YDd<+you(YQ1W#?R(t}gK
p{~mu4Bz_!lJDFTeLnTZfub?oBMIawzoe+`jhOPIA64ihp0<dGd0S@CEq_CJWNC+2zeEZ~%i^)TES5Xl3&oQg&*8J^QK&xgIXLINmF(2?5oQFh
gcg-lS{r#rvORMwT`JV(5WNY|Hs=WWXK&&o7*Bpr22q+>B>ip-7K0Khq5teG(bM<{oY`VPD(CMA<2MA7PEH1C$+T#xmy}Hw?T2rx3+dDR-qe4^
MwoJ#g(3b!d06&yT3Cs6y0JiT+W3sF-N+^DIbQ6sDV}z=>rqwNUy;;~3TM(@)45NYV&t$yF#S<MY7gD1>Z2C9`K6NW<c}0Ly*C^99ijU9rSwJa
sgT@%ki_uRQQ`FNR`FA2-?AfX2GHP5-{IIU2MS)X7q+Dj#T&O*u-ByB;C9}W&lMm&v;Qp2X@5e~n;Jy-vLvp2BH+hUmDEx1PySXp^gwqTnd?^5
<)0d;p!J$I_KTwjfr}khF6x8H5#y*x{)pJ?bpf^8PQdMh;v{2tCxc0nz*QHS^bW|Q-u98$9y~y5_GJ|>Nm<4Zf3dK5NH8eWY~$osbIK?`f^Ow1
>^1O*m>E6|{IV87{NN_)YFI^$FEYhi*?RDddJ8*s2EnuH?%Zzzh`|?Jd6}{+h0k}!oiWw0H|-?dpJxtnE2at;-sDryvSmU|XockI7(G6GCluAU
EAwkxC2_Drp=8#z1U}U@n%*xv#&SuOc-38zzb;XOZvD6LyU~@xv51|RZn&1ci`R12RT3Wthv2E?CDftLpwumt;`>P1^|B79#j4_m4L@LFSXU_C
BjJj)QUCXz#Sx<>m&+gP+#oFv$}Zip?WZg!=z(;M*>@r7_&lj^MiXwD7RPoT(bTCPPx_Y!Nw11^9MhzSt|tadt8Q9L?~Y$0Rah7$wO@j4P+l(m
IWSz>?(QM0ewid4G+e|ThjOHP>-O=?3u*9X<Q`dAw5K%1*Pb#LGAGTnkv-Y0F8g}uC^bjTkj7rE!WBJ35F<87Z#`?m7bX{^^DR>F^`{H6-xpJ*
&fB(P`Q9e@FI>BPfZRjrlT8c7nW+c=znR66LnoJ;Z?xD#cP$PG7vx_H!EKKy`;r$&t!aWaZ*GbcK1{$(0~C4Y**Da4l`@Z8pGHE_LhQE411~2&
fGxTMaK$5{b4@|i_I40%*qDJ=RhQxkFA2XJHiAd4Tn!K0198GOH5k?}M|9fxUFdyg8r*&91IJgD(~%LeV)*V_h<s~<#vw_f*#c$UqGXA7^(xZ)
cOq!!{!Qo>k|pU?JqU$q$6)yPg;){4AMO~9#0h`&A-U9vw`BIk_$|5cP1S;|)(wIZr~O>s)qp-HnDT_OK(R){0Y1;uVHN%3ob_QGXWTfzdj~u7
y_h7(2#W(}KV@!J%%F**<$3D>6;ArwDB6Bj<=dTBT=cmwSA_JS?(5zX2F>B?<F~_nCnel5TONP=UxKmQcHx7COJR!6A<9g#rpVj?@!1zI^wk;!
Yd;)dr+e%1_0J-hP-g*$Hb;Y_*#X|>zLNVEdvZ>o0kq8i4zny>;rQK4q|;Lu3vCT?%g<Vxzbu5dPfx(kffb-V!vyB8&LrP}gF<I>G_JRPgFAay
!*0!R2v%s~K%*Jr*2K-c)?q2mmJ8%B#(t#aS4e6`52(ZLvM78yOWMN)-u%D?GFFb@J=02HqfV$OZ5)H^qxEQ^=26KcX%N?BB%*e-9}Rbk#W8ao
5URDX<5L&7=+z(B6eUSr9IZL1*b=RJ*<gB}2&cO)rZI8;l7kzwuy;qZaPnRsvR~lL{<DhU-IgCz^{5A4T<8T?K@D4VreU<kYPfZ`6t3>+B$G#)
*iSzMYB%`6oOU&|zSRKI2bJRS?^9{F+!NUKK>=r!p8!1@U;gi~6g_M^V2CUo^oIfV**Kbx{i}!KQC+a;XCS-k_mT`g?Tx(c5?sBi0luRTkbcBt
A*N*uuK)8)k`f|CpOKS5Gd!DL^e|&P$!Y8weMX4UT?Uy?f0q5(u%BP64C4I@Tv+L82YBDmqZ_g9VzcH>XpLUVP98H^SAH(#3>b`-JxW1mYl*mL
t*?09U<UW<oe4po-cX<X2=Q3n7Sf+}gtpCZmP(aN@%MvjXjS)yf>~J(MHNFy;dmmOEcfHVH`c?m%p}3S<Nzx7@q)g>SyKKr3o{nBfy<bDlHcAH
QVoOnj!`9gy-UZSk1Dd(!riQ9y&fB!b--ru87!(FEgQK0PuU~OJ-E)`EPY+Fm4ZV`Wi!7VDf@G|kgsP(qw%s(VZ8h(+3LBg*>T?o96I$b9ZML^
zqM8Qjhi7Du6yASHpBu>`tOI-e^j|?nzJOnTRSXx^H{L_8h|Il_hIFo5@_6M#CK=EfwWH<;+N_Xys2D`CX6{t#r^(eTelnLj>!}?Xf@sbISv)a
m%{l_MVxYCIbI6whVAPLp=@jq)ZRG@_e%*Zx}JiHE20qaHw>P+Zv~}4!BAYC0@rutmTeNIpki}16;EuUr0)$>lc9q5#qVOm8FjuAxsl)IpA{3|
4H7DBZZWEb;ERZQRNMcP-C}0)nW*cmpfR3*6b_TU@E9uf-?Sd{!xV8&XRb6}{y*7b)0;feX$Nh1<-@@mHD#fH5~Nv2fo=?E!7pY8m~K7Hi9LJa
47~%qzxgrZvPhV=?mA5Dx)LTI^rZP)zLR!Px!5u0G`b`!NVSX7BtI+C=vY!Ut({Z{*?~)?pW=5y&)A9h`du(<7^!jVjRDd#w!X0B_hjL1z)YT)
rb=e>rk5EGw4guJ7K%6jWU}xf2>yGSL+94oLAT4(@#fD#c($~b@5QU)HLKB_RuIWogN-=2^)`8(n=37ta~(bZQ@}g6$#iAKL|nU84kf=&KtyCK
MC5mo=^tri>*3xGXH~k<w5UQlRdhi-qLKgu635`z=+A=pQdKCsBNcp`0nhZ=O;)Ry;bL72c$C!wHr9Kwu;d5-m?^{T?t?J*aR9Xcqj6=yloE2+
;AYJ@iLFHg4BnxQe|QG|zE}@kl70z|La4AmP6g~%-xD@3%@w~ps0yc6n8S_5sY1lNi75E=g;R2G#M$!}h{LU{FzBCQ-BB8br&m>oy{6`h+pBV5
nzj|Foi&E+%TvW&3tELXS|OyRE5YI?hXuKLVX%FoG5L9xigFr}ls__=c5kZ`rAq7R!p$dCy?i%0np;B;(}UEqzJ~G)K9*_^^$>+Fd&IYbF8}=c
j9L=|An>RS6dt}MEN+pbpW44DL+i76P6qJBOIzqRbvMg$ld#@Y8T0mbMX8?=E^Xe0*3xtwHY^oVn|kq2<=15=2fM@Rc`<NdXam>Os`LEnqeAJ`
3P{Z8Oa3p{LE*|csu73qR9{Vsy!;aq`gl-uQ3`djG7^$n7vLPPU4q-EZs@l5ps?8P9B7@)p<@jJ=w+1;6FzO_%GcS#(}xidyD<W<!e5$Spa+vQ
a_ELmIgFiXOAmy8`0Be2?!D|uiCt>RqlC!jjS9ZlUX7Kn$Kvkc8>qQv4;AMR=fhPwBCT4(Q@*|>wbw7iDmxpRTX7%NuV~@ZVW!;VIG6nO2=&&i
k%sw<#+4~3tfcR>Ozt2pGguFf&ot38^(^%)Rpx$uSMj9Z^M!pOZNk^JLpW;rB^Z}pOUjEbOCDU?4DG&e1-}Qsg_rRupkj6tUaWlx0j0H&nco8^
rs$&P&NP_q5l)uR3qdd83nVD7rnqnFWSdq2!tdR}?ztb}fBH7_Xso~J-y`#wWUNfdkRn3yeD--Hgi=wOQxf4@QPC(FlbHx*79uG^$@AIgp(IT-
Aey8^GZiT*x8MEq-n;G}=by9oTIZ~@)_(8T`>egc{z(Jrk`!1eQo``=@nBDUALcX%(e?V`G-{d$mE2@O=kbO?L$?^6{miLGX9%{N+{CiK4QzzK
3(R`?nprGhOXF`G!7Axcbjqw}?>`s7qXjZ>`=T)}pR56Pz3(x8O)&-vb+c+3f2~}_eNq0|Alv9VpXzV7qKD5;rv(?J=!-?()JssAcy|fnPK((@
R(ux*5OdP)xsQ?R7(nUDA~^Q(AT9M7f}DzS_~ZQ-m2{=4%GCWR?!kvuMw5sXQKP}~%W=;{6Xx6>XEIgi<Em2}u+|hJg*DmezFmY~TkFik)!D=B
qp$zvY7O*kdw{jEQIwoaq-U&S;gtVO5_jw&ocb6}7sOs=KioJCp^v?wMmh}NHY8wQy%^!Fdj)0&R^(dyNm5m^i`@SmPQ8pMZJm0Z{LqO9$B=){
(^P_A^>I2Kb3B9J-7M+zUsd#K=L=e>6+#St4YTGO4^YF#Pk3<8JbLDR8o6R#K#klM(#4g0GV~;a>^FZ(^A9#NO@%L6UjbnfA$JAKL`FeSqz846
%TfE1ATV=Ksb3%32nHG*Y&w`w&ryGRcp{E|doctK3zw7A|3LBFG&QO=W=@UL?!)|xhaq4vlxH9;MqOoi?5X%PW=WM4p1*zw#^>3Q95FMNak~ed
WIOf{8}M(nB+oB8G0*P}v$FrG(Qo1LWGM6sNWXC<jYA^D%=9bHN!~zS1SjHkRUvZI>lZTL)p<+i=Hs>>N}zo_99L8qg4!BWd=hgBxuuP8xH=5t
%?<%?qcth59zfm73|g!?j{Y)2?4o~X?KG{S-q&5Y@B21kT9-U^-eZ6}X6z%<mZJ21zB^mBx*WW8P61BQhkM?O&}5|p^*kGf_w}Z;^UC$X$aoPd
Ux-Ho{Vd$O-j3BdsZK(gQ{h;-5AN(xr0Wc`;QR&^a{bC>Qrp|iwk;WlKPd|##?ydQl;qMY=ewBxOe4~DUYe1Udd4)?U0|d_7Q=MY3J@Jj1J6DG
k%S2^a*E%@-ctF?(2)bU(P1h%aa9Ck+q2>1@q<j_`@LAd=rQ@P?HB15G{xWvZBT6<g7hX^vQSNtK5|GR8S@>W`w5Tda(Nhby9{ET><n^5W;)I4
mM6W3-ov>A&Lqm|AIF7Cl1*RVz!_x)+PfhdO)Lu_&}<$Vh>Ifk7qp=9=qr4bpg?`cb%|)X3F%7~g0~Mx@ZGvaNYDHQr63?5pUxsak{@85vKr}G
+y@a6Zsd(`1{2rwhuOPAjQfz2Y_&GJ5?3Fb3@u_Fe8qqT^xj=-_@B8qcazz~$3&H@F73wWdCjA<eztJ3iYQxqe=)y1)0$s8^b$OrE8sLWpx-=e
s8MY`;V4*euSN(^r`}KXrw)HY6~{Tav`37}g|*|W>{al)#*QrPnU6ESr?XzyzoLS_6rRcFu@6(ez>WvznAc1(*lIJrGMme!=c>S@^{Hsn?umvE
YH?k2BEEa|0c$Q_Md|HB*gEq!TV~LV!_{S|@u3wXCLFNNdLcW*;W9gYraJC8XN+Fg?&G7{C9Jl!Hbn0a!qPK~armh^zFgzPPFs+SR~E)&QF<{h
*hR7Di8ZPP-$sXx3-Cf#E4%kt1nbhXkRG^n92Cw<f!V!Fu&=?Ab{DGC)gMbh{#+V;iWjMFVLSV)QkpC+{6UMImvB1{Cet;WgxQ=i1u~P%g)`Uo
GY-1DFypx_wVU@7^djcNfSUmSPu~=}=Kc|gGWKW4&LrNpB|7vKslbu4XlkMI6dN7(QBCB*-~9)u=DI*SX{8S(7Cfrl)ko`|MbUGQm8n}#2Rpl|
g3f%%hf%jI{7Qsy$jXLQ^5{TeEnRBxJ`3{=BstIQA{ZmZ%j}-*j<9gB1s;{1fQ8!?AtGOl$cnyZ9ty~z`i=}H#D4~f?+hi+1!c+0x1MldiVohF
ItLkKFIh1$l{l4ug&6Np_HxS(e6_O(9!xxBY*i$f7k|Uy{IAncEYc5iZp1;b_X8-uev>g?T>*Z68f5by1yB}Cfy1w)$h{fY;ppcfs<-|Sd8qdY
+Sdq><osU{H>6AZ-&qqSAu*B_p+t^(ijxITMxeS+9lpO$V;aOK!}pq4y6si~+&y}bU7WFlD*fumw<hMy51VA-0sC-IQ!nS&2_INrf1Vh(sd7JW
Jx;=wFF|qJckn?mfeE)>K<?(wB#xWJNXyM!{8(qm8eWhFf%XV2liNgHgHs`Ur62rfvKwWu6fr3`_A&p;6l8o<CHI40GT+Z#g&PxBneFX`AZlTT
Sw6aCPvl~<Y}){|-w21H_Z)Cq)JP-cda&c26mU{C+2a0_=(8gP9<H&*-=or?H24ZD#HZ1z#;fT7w;MIuHJP;!n()~ab6BxNfwnj7XUaq#U~uVO
+_=G<PV=2X{>q-^81kRu!kE|iGOGkTtU^ir4F{A=uEi%s<=AJp1RoZB!?V+yai+=$URBx6JZjfu@5~awtVKFxrQ!f{$F%?l_7u_mmp9V+t7cI1
-$G>U#!8eGOJ}wPS8^YZRiL+-40F!9fDM}!&gR^i;N0m1YVS9KWZy6ZMhe36WqM#Up-qqG7P6glHF22Jg11y&;_jW!sOK>ONkNf}SJx*zray%?
$_1m2)_mI9s}BK}rqPEHy=1R@6BS*DxOqVyRf@g_B1voL4>5IObGrc6x#^J&!pMB8OlGg#7XeGxGSHPPVs5$^!}?eA$(dub@Ss-}XZNHqylu0T
aBud3mOvNCW@@qC_NlOBkV7W?XK~+|s}ug=b4-$e0rK+;*y$;{1dpi@*|T+^adaJaZOmqaL#}|4mK!HmxE${OyaduqM&M$A64@&x1Q`d{!^<&!
SQR5kp6hiIrSUeP&MwSh!BAYjp_bTZPvv%zcyjSV6ytxh5%i*3V9uk3%qDwL^5&c^Q+CIg$(Q5OU#+PyU?WWAzj4X2-x6RrA&BZ#xnQ=Y3T_I{
WY%eSKxpDB+A-%j%vHO?8}9T*ffq|Ti39c|D6E&n9@Qeg{<1{=bPKF`1n};bHM>|T9!!D~Sr1D)lKfx?<EzCXi;O2@+;9sv35Jl7b$#%A@gUW|
mxofv7Lmbs%gB(W6gQ;OltjoT!j|vZbo!!nJWyUrzvMol{FEEGJ>&+i<jx`!<Le3Iu$fF+p2ft@Du95FSx_FBhUI~(bjr12DkBp^{+~a07A8&&
f|phZ@}1w@<-4v*;l7{d&UaYo%ib4y$Uj(m3pMj<7}1kf{Q5I{xf!kg{NLB*`Pa?=qo$w3`GOLgY2e{^)O~1SgY>U$TpcEoRv15~!{2Yvb~iu%
_AoBD_=^KKRBAalrD+}4Do~I6TsEAaaruMQ`4>_As~wXX{Mzr3PdcXLh=`1}lGbbPp%2Tr$2=sg^@W8S_KxN8&ksfOoidB~CkqU$h3#eeZ?v4b
c7Mehwo6Ahcn6;2+dA9g|7T{=V!l(T!@#Ho?%X^Kn=g$s`FR?U(AS4si*m@W)2Gm)YXZ~GP9>60tx0UJ8ZM2NqbvLK(Lp^IM$m|SjP+riu7;A;
?_YzOsxKY)JOy+1e1sjT4bUA>25VnFhL68mfv!{_HIpjXHTP<HixR@f>C6iZ1`j~v<!bQVa|a~%Zosi!@*r=wpVk@2qq6K5CS6Jcn<`I$tnpsX
7MRDlsjfncv+1Oy{5f<UKTICyiZNfu?U)9ceVE_+o87zI6D|n}v(LAA!s?z1=GsFkoNTBEA_FRLBzz_<mzH8@-780P$rE^Tcm+<(ih{1a3CxVC
XPL<w;;>bYi;A*gIJ9pPyenGHF1zuJ?JG`T4k<=+eCCdEoXs-W=MT?7Puwarc%TR&<~8gKw=_C-yoY_Vi;oi*4uG4X2jtISp};O1TpV)Xy?iNq
_~8w9ca;>~6+9iY4B`MUs?&1`0^q+kl+kV(WINtH!v2dz*R0)_p?P64fP5iy;8g%8yYT{S(3%VHRlWgx+mK{sND#+I;qWM=m-l8@HV)QSf>}xr
KKVM0*=BMVc6UxkgLV60<`!v^kVM!Oqg&Z;#b4NI{W?$^AqA$nIw;U#2Kvt?(E{cgpm7HCIi4k(#kPRAK^ch6PQV@O&N4zj_b|e|D{QXFHRgHZ
TB1?(f&J^Ah$0I-;pl!#@ZuXo_h=7%D1Ohp9}dMn2?3hDaUrrrr!e`mH|Pe)5~`ko?sbur-|UR_NtN_{wJdY(W*;tn+ydLOyYQ2kEIrksN;k=E
p?}7@U|V<wk*SX&28+F@QQ`s8C9i>;o2uZtj)MDSZMu2OVRolL9IS~G=KX4RhDA@sS*6~;%&{d|)Fa%K7D~TkSOZ6@${vKx4oWm@Fp%AwHH2fq
Tq-)^Kr&|>g(A0DI(O~^*2QZh+1xgd68=G4_1&JB4XCr@EyF1NkLY&HIF5By{%n)%TvWWagFe(7Wt%()a6`}u-hCGx3^^<hKYKIqo!C7~Db6e!
Ds>oBUvOE+VQ~h1+nD1+4_O_pyLg%NfGt_RAG;Md;@W3FLBLv@i27`WIi*in!z?~dR}=&3s2dpE^p#EdTm-8=T474l6tZeZ9tzAAAdiddAhc~i
ES{-DZS&9I=RcWvzI~LJ5v2&R3ccuIpaZM+d*ZxPw{b*i68XUKVddTyF>5!x1Mx<d^U9<YK1?X0>bD5ic0(e#7MVawXA>(fZV8>uA2~ay20khf
XT&nk!qLcA&~fY!lV>3T`1~7GN7;d^K{}Ikzl6<rBaW?Cgo(F*B5&WvB%JGajv4+G#nPuM;6t-C<TuIV>d=11Hr@<7#|v=Lab+6rk&EA!r9iFZ
8+`d%0;k^E0O}h>>C)aFd{AM6+s0>5e{p-FHf9I2uE&8uz$$ojDiU@7skCp-Uv#|nkXiHKI8`0E3tIEbA){$CT|ayQG^Q3|NJ%wsvD+N#y5%DZ
SdHVEE`9!`b913<c^95{-UIrs%YeD31Fxj*sH*c_aCsMrwj<N%J%`W#$nX=?p3%f12?{CGYVe+%EG_sL4PUOlg5V>PRJyeZ&PCf(J$DNJb42KP
`zx}zYZE?aj)H528tJW^MZJ@zko`JFw4Bq1GbSCP#lCf@F}8#l#c7i|;Ra^a-(o0<8e@#=L*VD2B-oGHk$cI1;jeBiiS@}s35D5g05hGK{^!iZ
uk|8TfkUuC(Ta@Bs%J9xRYCCFn;@nV1FcoMtYeHT{c~Uz+5U7nv8+B0ypW$5Cj1&cr-U*?Sraf+rpcVRp}|HO4uR&Tqhz8g1fzHVWHK)aF(uZK
JgebEI>kEz;`j^Dz;z1cJzI_nn*?dWQGL42V;L#lBSr$={({Zl#E3AJz^)aNuw^UY)5a*cT-uCk>(q%zY8daBjtJGy%s{~{0Wdu26|Sq=g_*1(
jlSNAg-3#@N4h9ASCXdl4maa_9%Z`<B_L(pBubNtm>rk0m_se`^()_<f-7?kVejkzSkze$oj+f}T)9dd+jtBPAKHi4Ew$LmO~2rioIJM8kV5{I
y&(BJl_bom$G(l%;2p__^rJJWK9di2J{Pfmu^zi`>>1b%UPhS<IgC$qGTO+WVIref0}7Y3+DT!!Y}qpEY<`8UYZzv=AM0UA|4ClZbP47)MSLQs
#jeebz)o9=TQzp#R{X>SrG$ZSyEJd`urAuJeaLa#_?c}dF{n8n4d0L7W$OKGaBG_}Hi^z>zJ1t;wftt}2YAqjWwWsTEg)C?H2nB<l?^`h5gNKo
;BVbA;H>@13JIOzJQxeavSxQ)|BXHDa%Ww()36OqokKY5AOEA_8C#j&TS++hwFpigc8C7_7*v0}8f`d*^smAwGi3J!?5!;ELfchHEJ)%BXCBAt
pGR=~sVx2bToanKYH(!p2&>+}P=i88jMHj^$4f79Y)@Cg2Sa)4TlSun$dU(X2Mg+$7KOeF_u)fbGTs!@py7f-^p*2bc2p_^wFjh0^4KFrR5}&P
OS3_cf0BuCZD;3PQbUuzw{WrEoJxxHGnd?+VC2F;=o^2?%>F7wjrL1{P1}6bPKpHCPfN*+$EC0_sG8MMUP(50SEI#BZ}{TnL6&bg0ORgIVWHjz
lET`;%bg;`w6ztVd>kVC7hHmKavJ25(RZe4)haSo<~0+<)1_)hXTfNvGCBR05AK^R$mL=`vfLw*6I=8NK3!BM>W=bs^Z0pos`*8XS}RR9P7MXc
z};kU-5s29+?`yol%k&V!eI02Ryh4ek-zrqD4I3<V8ho4B4I5;1sYAr6m$opn=z>GY(&FOo`c!9zOejl(KKi3ORG1#U0L;GH?Ta7V)T7;_I;Wd
b@9rgxhC;6W7|#i9k3w5cZ}fi@fN7QtHwV1*vxS572qSic~pF!Fh-r2O`|;1ne-*;pqgk$|C7##6U(QQkY!HjKYJyOTzinV-2a6m2OBV3YZ(OO
q*H~4nRH(+2eUrRw({**LDL8!{p&jM$*~0bYUn7@sx&|sB2O15D3c$Y31<J*Fh+i}J|5Eefz|pfeo*J)6uIMcd=Zb(9eXiAvxYhycOtgS&s)tO
NyM<7ldzlHh(>v?IDg_Ny{Vdr2B8f!XtE;-P}u-}if-`S%La!75mJOLi2g_~e1CqPBVHHDC?|>0hAXRS!<VZlO82n2IcJHW{a>&@$|W^}arHO-
#j)c}G5lF;f_9;zq}w`*e#+Jax!f`$MC$3p!6{^O%qbX~c?9<sDPfVI0c)F{$QJ$Mrz-y+kaD7%b-X%{qgBMA1J_H?+{Kg$C_Ba|PJCtzo^NCV
TsNR+#8e#L^bmDl7UA&uX(0Mi6DsukAomjoSL~Bu!`GZ+Q_K&rH&$K3TSp@qwX|nE%`cA_%XCd9X7XfqrQLD7$mIg(%UR}jB4U}_bV#eE?D-}+
v|jTG&i@qvXU$;t_4I2%eqKU)$b<F2c#k(er5Alfdw7l$IjrmDSXSbC1^dck5xy@OgRc3Ftl+VmOky7}OMj(7$ha6iZB@hO4u5Bc^9MjNg9oKh
2Va`Q;9*7s7T;5$#<Sl;rd}9y?3+qh+d1HDnuI4C)L?hKEP2-Hh$5c*@L+cV@Yz!^ee@(8y!(g^Y>#KfZ+?bR_A5KxHUe4;Lm<^fp5vUm10|O=
U_|eJFt)qP^qr|?8}Ax1!R2o-CeQ?CBzUt^&N#5*?U`Vk*9gCi^Wj2D0z2cvTQ<L90Vi66MLPc#4mVk&5@X3~XQyDs&s1h~R0ipfY%pAU0osBz
U~Nekh|ZE@zb(28aotaO%6fgc`T2ZM;RwN+t71&DPYP3Gv4I|K3`a}NlW2M+j&ZV&hRN(42>34q##RwdK|>kdTpi2`uZl#;$#cO~tP0iq8nL@L
2u0R)LE|(bk~TLSrZsP2qxlZhMSLsk_C=Yd*Ds|izNR?yr#1#;a(NZW!eEzpjCXx&FX()(MTL`Du;GXwd30k5O(D5tO~qau);A#~PfnBeR33af
x`ukn2x2xWuqSd)Q?^}?rL&fi>WQ1^<#LT&ns^I}%u+b6^a7rJSEo^D=hLrE)5(icS2E+H8JzO_Nw<(3{5m=proM6_-8ohC?!Z2J=v^uP>7CD(
YP-@4kqRXDya8?49s_nNeA;>_3G6<rP|H47DxvtDZvHQpR7#wp-}L8@D8oFmc>WS9Wx0aaT#`j?m8D3G<x89+JqZT93ussxLz6sKqVwQpR8Tv~
+RF>l>@9UDq<Vr*8h0XQ_g$&hu1MylrX<Pls$`Yq>cO{5mYiOH417%LAYjXCI!Sgdnm^IN{OiA<%jFC>yT_1c4#MPWyBHW+9e~$G8_1$B`5?UW
11C*VgX?{09HY-YV7t%mCtL0o6Z0uE>1@M)=+JQkGCrm=?Pj7xWRW(l_F74|eCkHwSGJIG{0KEm=kwmK>IQ@J6`*>qoR!V50n*Wp<=dMvH2emW
QM?rIMcA_fZ5>v<yG=mkPfFdgLuD`_84b#hM%lDzX?V9{m`yhlq}xJ%GuoX4%!cI-ta*|)7M+e|_Jnb0?e<7?^1sM<PCJXg7lbo6f^RX|d&=mI
TQ%5rn1}srGBo<lu^i7*WEZw*!j&!0cn^Pm;GGE}oX2Xj=&VNzz%%a^s_)jL?(VDM>%##i&5Z*pMGTwUeG?Dl{pLxk_CsP`89ZF^4X^Hrr)f7X
^VUU{)BnB{U|*dVie=iuZ<laJR`LfHz3`@-ryrnmbdWLo8qeElvWao$6Q(fb1>TG{q8335vGP5aDhLMgwBmd~@Jk9P3Wj2Z$x#|U*vhl44TKfn
1c=ec1~hb%q}!`LQh(F+&>Uh-Kh&1N7T;tn7?FeFhv8U#t({i2ETu{PhBPua9`5I;Qnw~!S}N=cqg^TgtjB+h{jFr^F;aq8j#a30UjYScrqb7S
YN+AIV-}UJN3CfA%$<l}+_h5*w8we4Cvp<!{MV=K<!v>ro5|gJ>#atZXk3bqimza=uMp%-ZDxWGJmB36lz|<qb<i|(H(FjQXWsuffi364F<>+u
-Nj?6{R)C5o|U-&crj2TfOXwBA^Vdiv>mz$pZdC(g<rLJfA+jYE0-E}`&2!4RH7OOpX%b(eKNeiS6^|~pDD)j$9||5Xhz*`zF-r6Pb0r}XX0U3
J@Q|sGcK9gM#a`?k^WVdywA7!sP%r7k+|weHwg@KD%~#7&OhcfzGNybzO$9Fz3hp?JqW?^nsi~KB)Jm+IIaI*UEA#ruJ8M>DN=#1Uh)9e?=XP!
tVgK*!<gK;-NO8QyM#nm<$^`|9p;-okLfsmnc3g4iG&SB)6$<koY1~ha-LqNnKzTk?b2v?khBUuFB^v5Pp5gwm6sXy^(SFgngI2jF9LgiRpYCK
Vi+C_V2e$3&`wp4NXB__1`eNwNhX;%mNb`M{re0et_xs=tu&pjV@Q7Yu_*W3ls>xN1B;IOGyZwSR*$q=IR<k-0P-Zrq%BV5=<9Tpjk&;Znk<-}
b-&otetED|u9oma+Bo92agc-yiDSnxw*2`Te8l<0?)X>V98c|n4}p&OK;=Gk8N`zo?dgPgKEWaNd!Q4!kN4Ya7y1aEMZfB3_Rlw4dTQ4(>{(w4
cA^$=@|rI*cV#7XFGxhr&qU(2j%8PrM356D3yCSGkBwCwWWt^1lgm!Y;O0<@xnWyjAaXxb<)cO?spRtReBMmQM4hb~7QBI@g`KQg-*aeMUBska
>cQ<YdQhuBmwtIrj`z66w0h_W<rE5_(urwsO=1A1&z%V#tB1kFXa?2(mowu{?N}*ON?liRX<hkkcGuz^NGr1-_3%OxI%rIB{vTFf@fNh)9${n#
s#*IvC(up&BCgm}$JV+vu`foaQn?G}>>;P8nERp!_MFK?;+=v1!rMV$aX*?pkA~MSBG}cFf?iHHaX|ATFE;3Jz5jG4-1fK_&4$fr>DNZ)NZ=O6
XygG#y?Bk=Kh&VcNCwSaG8^d>Vd}8fj9sSR0lo?nuuEK%*&mt)PqV(Uoj>PcYsMrxvC^0mBb9<e+G6yWp$Pr`-~f6?-Qp=EOOSU*LW%X)*SvO7
El!2&3E*6iCciB2a;l@1XkFMvvWhY!A@c$(T>clLtIHUrubW`BLIh{Jeni8myCK8P7u`EXul=b%1bv<l*ptt;vjXkY;YRF2P(~S&F&a+Re7uT%
vz0;BOpI)FQ)XwStD%oe8!?+HN`C(*4MFEtliye7VcVh#{GL9O{g^hw+SlKQ;nDeU@QnzG>4+tdCl`~nqFbz+P8`%!{D$d542Jf*LDsS)DAUrQ
*G7v#)<>4Y{i6^NU&Lz0O`)*l4-N|olLPP4aOvTb_^|CKIA^@Yh<*k7f$PjUlIe<Kk6r*5eq;5(Ou9l}6ZSu~rFQ3KL9x9NY>W>xo7QHqFMsIM
gsLgHQhqrx7mtFiTLkD5vur9fFAbst@A4FlQmB>VMNIZyM3r^EF?XNw@p4xMjK@vGCl`vC)PY<|HXovK#p(3q?M(KFpCvt@cLYUG1QVs&$#lE$
8*I8g3X?XjpehkXwEvnTUGdnE`S-|JFl##e2$p~wGv-j)GCsyl`={^IWJzRpB0U>mOq7=;kR@~P0Vpn}Et|Jd2So+CAzqG-m^_8Sxjo=qolE-P
+W`O9CR&nv0n_q2!E^3UMn2h>w6^WVP$!mma?21}Z2N^N&Wc=RkLBdQ!6o$Jem&G^%_K1~get6Xr=DxANmADo#<c7N@8(YjoMgU?MhHa08NMlV
WMV3nPt_;8wj7}vr{<A?@Mq}lQiA#U`E+Gt9|l*Qf~c~7+*>C}1iUZOTc1Bc=*v)aUZ@Qfstxej_B4^$$j24JWu&fcg3WPFgva4>Y>LfU%1JK7
H(_aT{NYvhxx5(BJr@pZd!)#zm|D6jb{tpt?WM~*V(9JZI%HSrB{pvNd&qM90lg*XsIg<Dm2@j*BUCQX#_Kjj=u$oj(7OThOcnl~yZ{>W`J6!Q
)u<C>3+*yjfPYpOPV_lKck43Ny1fES&o1W}r^S%*eM4}^bv~rGiIB-IW+c{Mk{q*_pm&#f5~ZE<sgp$>bH`nRsF<XZ4pk9U-6RXO&zhk<mId2F
4RXFF3)6yh$W&1^>~)tUSH2k%wSy&WeR?X>a^oX*WoyHN&uc-!Gm+VSXN(y%@gcP-US$8?3%H2uhx%Q07?x*9?nvvCgK;}aa9|@SjhKVvg2!-i
=|S3a<u8&IT>9~vCOyJj!XN4G)IHV)b_LvJ&sM%7VX4C4etH}EsFDMA-eowg_!c~O=z{Ru8N{kQ2$kLrz}B$iaP8Ys7#!aN0y1?t{X#bro|gkH
R;_Sh?<^9(=@L6-$0B(DYclbx5XVpd*!-Q-0$4jE=$|J4frO3b_(5<tX*S3v-#ZtOf%kJcrGdi`wJHfVmc-Jl;e+tJ%@smwWQhNobYw2;!i{QY
vh;ij&MWE$NYJ&Yvs*$P4|byTgC@ZEGFY~7D)!2ZL3*t+J~I@eYy8JR#l?zL_)WrHHl~<#$$=<-Qz4tw7lOo@Lxdld#b_N;#T6n`$jPd4Fbt3+
v1e1s(e&F)v*RP)mG7bW#8raK@`?iyPjf64R{^(E-_fv7lL@Vmf#+{@>HErWV5YMT+iLFO{#`SPovkkQUZO?U^8`uXf49-T$dILVB4p=z8_1cu
f~1$3p?={-FlHJ!%ORBG@^l?mW*I=<q9V5WN*3X0g^|hG(u}TkD7bbdp@rOH(vyD_UPi|=f8>)0{i+LRI*W0AUO5;wDieDfPdFSppAq|%3eDM}
Fmx!CthV#xyqS=w&&xUknu&w(*RBPcKdd3WJ{2(HB?1oFhvD1lBbKvDkCOT`f+X4IEks^EK)C7xWQvsun-;4_49DZhuyq!E6Ix1Mttf?t`voXJ
kpVUm8}R3MUkn&iqOnh{8NG(x^vOnbs>g4_1+^B`u?Ermu^5(_j<co`EzGI505n{@fJ*4t(y<OVay&|pEI51<-8Fu&Yvtvr-rgbB@A6Uf8dWF0
9x-s<bsDRAR)~zLj520cb-Yi0Rjkpg`S2bsX!i|o9Ig$3?zY+3+Ut!Dd%mzvXI&W)uT9i%y&z<4j)ZROR>*w+2DiV-gWw_qSa#wA&O0Xp^9A-`
tBriUgVGc{x8gP^FRO;nS8PG)vkYGHn@;mje_<jfelc6N_wWqdirG2+=b71)Hlg2!A<U8$q}_djOnVH6{$AJ*aYBtukIxvo=@6*LJM1j36nb?I
v3F#naAdtBOwnp!b!8XvwvE=2WsfWCb$VvusjTI6Jkg@Qai#;D7BL}L4$P(LX?x&5ffVSqM#!|!#pxaXY)*V3`+Hp@R*q|dU&R($nEHsh^>r@X
tlrG1AMXRpM;>7AV?(y?a=}dJr&dujRQbAd)nIAB64JCb0N*OkAnOkO#Ra$9(8;tF3u{hOJZ4JQY(30;`-~{JSQM(Frf^P2OVgBuGgx?MCtWJw
iXElRJgtoNRC0+fb+M>q3KXZ&RIQ&lcEk(JKHp_$gy$gdnKtG5A7V3#*R#sIQb><k5S`ba!}(7}kQ|j<iThRL;L+iFW}e7WDs*cFnbx`n2JE+^
;U@=}Y`z;kTSYKydK6~Pm!x?LzBnLe26{QcjA>&N<MYc7B=a-aMK!mWRF|*JoG^sJP2TLfn<c29yAE7tSHhF-t2j3-gudv^L7RKZgqJRf2^%&r
$*Rieok`JPWCk4ey@G5ivV|QCM6c7u;@AR~b-clTeWgK0|CF<aj4ECEQ-G${@^G4LD(<lrppBC|nE=yCR88Xo=eCqBJ=*&Wv**4=6Co42_XY#&
HMT>2l_`jn-G*}_1$0%!c6$7$E@t&tzz*LtG)>oxRyEJS>*GE6N4^}+TDC%$<#Mv|wF4@vI?*lP3aI{?0@mEU3bN-<C4~+X^&Zb=QuzdB8gpkd
%&`f>k-?`tyKT$J#^PM~oRbDjo-JBkm7=YK-*{}6HnkAbVSHR;acRg@y8G8mn)XqcUG3cuBSGshRr?ki2%n(8o(^-SwLC`g)k^fl)rIIWCzM$q
oQ&C)iD1;sK$5H;h=_bbPC*^-vEdXDOVvSz(q4pPcd<-om|1;I9mf=I!0^ixoJflZu*vy{6i#b-@%wV|d}KO%vbGT>Et<g&1lBW+L<`SKdf`{$
WVZH#BY4d@2$nk&;F82w=JJW{aNu($WA*X`1AdbkhgY7cwjhfmmv<73%rCLg2Nj`OGlAoiQUc?<MA=)n1+mm5fOT1}0WB^BD|=#aN#;0Hxn(&!
x+9d?tm%#wZ*MVcj|P$bP5Iy<oCK>*?m<|%8J;ODp_XMUnZ;j<*%#kdg5LoVvNfa#`wt6~<E_RxuVoE=Hd_|$-gsiF@^qru&V&A-MKJRI1av(A
3!2I?crJ1fA1^(NUUC2KKevt;+KZ7fGhOsF7o;{X+VG0~X|&o~1OwZI*f`lTJRA3y6%Q1K;`z_v&!3;L{<kG^A4k=zD_D^|W+!;;%5!-B?g9cT
Gsz3yQ~bJdHqLIT!#9Rs!T*^Idx|>IyJ$eVP6rUF$y=!Zm(PsfdJZorHV?nedQe@Gln7TBhO-*;xb*aAeddo>Gbkk$qv*%QM0iUQsSX-|gf-3V
A-O`@m6%9b>j4zF*9PBqo`8_EvE=P|7W^d=L@J=49eKfnlgpA&>&gY}tqMiIt~G3zzAa2snNNyT47mxWvx(TuHyC<Ep9YzYakei=2I**F{<F>6
tda>AWYQG=?dR9GToYw-q%MQvjF(^&sfqe4tI+RD0;`o00HTJ!U_Ji`*vp)Oi?tc`qhg|P>(NtqYVO0!`b*&1`O9$5bQuOo3zG|{?HRfFa+rQ6
6t9<mf%1_SEb~djMZN;;ny5@>(cVs;twASeB4sv|i~Xv%Ul9&Iiwj`Q2t$mFXEW9*hnO+nS+Lh-GV&b4F}S`4ve##@Ic<F$8H-Jzc48JdPLrlD
l#|ey6AMLWhv0m<F4J*88N@$s0Idf@ob<g*sfA1>Y;v;0u+6Qkt<7=XUcGAI{cr&{qd2hGafLaq#U*8pp7q`e)nHLtflH+N@bKs+;`dXMl*y&S
moFRGin0MFe9lSaEIEN38!5UfH-W54Pa$2(lgP|7C$O(|6g7-K<Ki!a=qWG(60feov$@t(UBwUr<5;LQenPGmr(xn6H>i7ag%LA%!<H9Pw0Frg
dTOIH=`PR2-PMz5Qok@fSyu&jMzc5)TjXK*BSYmy+VF6EAX33XT5vvzE;{!dl7qvjh(QHptPO*XEdnI?gE-Cg7{%8Pov45F9P!=s&x_u=&x{ro
fk^!;uvvPS?rhmcRn9lE^EyV@J$KgPqIsg^UWGUbWD1$p=XIGc9x?b{ISRU0JOHi8<1|+0B}Xpu33dGN8|{6Ah=GI_>2TXehv^imAMqB{cL?(L
N~P0OA_=QjT9R8^)#&%-33S(<8Z7d-49+Kh;8c@~7<0g#s&w>$`$i+WIdV6p2IjDGSe|wVdSTUqVhHMg26r|((Vuk(@pQ#644jxjM@8>rWZ(fz
#}c}2jvVne4W+_+ZsX^~ne`n5^O$3|P02g=9#-|qERs2L1+Iu%;ApTSFZ(+S7gGue$(ut@tEG}E0eujt&H?q9AZ#MmnCGL$*A9%KRT&@AT+4=z
iR9tJ+cvEIZY%1vs|srdxm5F<2OZBcLTS4a3^SjNwyk&I&qx6X?b$*T7G%+5Qzz4A-(fV3nL*ZgwczOf&E$wz5>4Eg2w$5w6U$U9I_cs|V6FF&
${Q@X`{fy{Af`rqZ}D-Z_+mN`&;^0}`_L$4J=yAzhkHEI;T+DR#TP|!N<s<yHrX2Y_vX;ZB{F0M$)H;@>X2h6MSeI4)51wkG@wqD|0F&R-fqpI
8|9;DNs0&LoOdG*vt4LwRSjE}_aFX99AgVMoyAkb?Z7WEf!~>`?3^8Uadq=H`lq{?DVTE#ytc-}j@z9q9sbCBV^9bi^48(Kdl69MnQL`??Jw5;
@_J}f9bulWF2~~ub(mWBkm;_S4GM1quurCs{c9V}41IXU%>Nb#Wd*6M(urc$T2&isI`yeX(kA3)D?!>1DYE;v3egq*3Uj8Nf;oHZfEiP;><wMP
NUqOd+#|*DMN<Og>F&lG3!kG|;3O1vBFz80^U3UgI-iPD`Pp|rkk^~z__Mcf;>JII4Hsj4=$<FrN&XxU{u@aT#%Jqf?p4ub;%b)1cgbM57Y>T@
`|mwQ1uql+x9Mkyb!s+eyD{*aE+61V9}DL8pEBfr&$~{2xM%pggk#aMG@m=E;~Rf<*($C;a88}JO9x@@pX1LBsp4DwS<e3{FWE5V>1-~yFqwq@
_(HsorV@Yq2(scsIt_WehX1pWM@vF|_%GkB;5U6)%1zf^!1eEGBb6<a$p#%s!GlvYBxi^VPEnN<5*Pg6OLU5`$Id{1NwFy+J3aR9@Za_?D(L@+
68^uUY=kDu{4cP{(MS
"""
SOGLIA_RICERCA = -1.0


def cercatrice():
    return Cercatrice(zlib.decompress(base64.b85decode("".join(PESI_RICERCA.split()))), SOGLIA_RICERCA)


if __name__ == "__main__":
    sys.exit(main())
