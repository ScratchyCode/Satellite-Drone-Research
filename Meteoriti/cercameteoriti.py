#!/usr/bin/env python3
"""Cerca possibili meteoriti nei video di un drone e crea un report HTML con le coordinate GPS.

Uso:
    pip install numpy opencv-python-headless av pillow
    python cercameteoriti.py CARTELLA_DEI_VIDEO

Come funziona:
 1. legge i video e la telemetria (sottotitoli nel video, file SRT o CSV di AirData);
 2. cerca oggetti scuri, compatti e delle dimensioni giuste rispetto al terreno intorno;
 3. tiene solo quelli che ricompaiono nello stesso punto del terreno in più fotogrammi;
 4. una rete neurale dà un punteggio a ogni candidato;
 5. salva report HTML e mappa KML.

Il file salvato dal report con "Salva i giudizi" contiene foto e giudizi: serve come raccolta di esempi veri per un
futuro addestramento della rete.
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
import queue
import re
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field, replace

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

VERSIONE = "1.0.0"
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


NUM = r"([+-]?\d+(?:\.\d+)?)"
RE_TEMPO = re.compile(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->")
RE_GPS = re.compile(rf"GPS\s*\(\s*{NUM}\s*,\s*{NUM}\s*,\s*{NUM}\s*M?\s*\)", re.I)
RE_ALTEZZA = [re.compile(rf"\brel_alt\s*:\s*{NUM}", re.I),
              re.compile(rf"\bH\s*[=:]?\s*{NUM}\s*m\b"),
              re.compile(rf"BAROMETER\s*:\s*{NUM}", re.I)]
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
                     prima.focale, prima.pitch, prima.yaw, prima.passo_gps)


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
        t = _da_airdata(os.path.dirname(os.path.abspath(percorso)), durata, creato) or t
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


CROCE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def rileva(lum, mm_px, par):
    """Oggetti compatti più scuri del terreno intorno. `lum` è l'immagine di luminosità.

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
    trovati = sorted(trovati, key=lambda q: -q.contrasto)[:2 * par.max_per_immagine]
    if not trovati:
        return []
    # La stessa pietra può comparire in due fasce: resta il rilevamento più netto.
    v = np.array([(r.x, r.y, r.diametro) for r in trovati])
    vicini = np.triu(np.hypot(v[:, None, 0] - v[None, :, 0], v[:, None, 1] - v[None, :, 1])
                     < 0.4 * np.maximum(v[:, None, 2], v[None, :, 2]), 1)
    return [r for r, doppio in zip(trovati, vicini.any(0)) if not doppio][:par.max_per_immagine]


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
        if n % 2 and len(self.viste) < 4:   # viste distanziate: la pietra si vede da angoli diversi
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
    """(indice, punteggio) dei soli oggetti con punteggio sufficiente.

    `viste` contiene i ritagli di ogni oggetto. Quelli chiaramente da scartare si riconoscono già dal primo.
    """
    prime = rete.uscite([v[0] for v in viste])
    resta = [i for i, u in enumerate(prime) if punteggio(u) >= minimo / 10]
    altre = rete.uscite([v for i in resta for v in viste[i][1:]])
    tenuti, k = [], 0
    for i in resta:
        n = len(viste[i]) - 1
        p = punteggio((prime[i] + altre[k:k + n].sum()) / (n + 1))
        k += n
        if p >= minimo:
            tenuti.append((i, p))
    return tenuti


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


def analizza_foto(percorso, opz, rete):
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
    trovati = rileva(q.y, mm, opz.ricerca)
    e.esaminati = len(trovati)
    for i, punti in _valuta(rete, [[ritaglio_rete(q, r)] for r in trovati], opz.punteggio_min):
        r = trovati[i]
        c = Candidato(e.sorgente, None, round(r.x), round(r.y), r.diametro * mm / 10, 1, 1,
                      _jpeg(_ritaglio_report(q, r)), punti)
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


def analizza_video(percorso, opz, rete, avanzamento=lambda *_: None):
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
    mossi = salti = corretti = senza_quota = analizzati = 0
    scala_gps = 1.0

    def associa():
        nonlocal tracce
        futuro, i, H, q, d_max = pendenti.popleft()
        tracce, chiuse = _associa(tracce, futuro.result(), H, i, q, d_max, opz.conferme)
        concludi(chiuse)

    def concludi(chiuse, tutte=False):
        """Le tracce confermate passano alla rete a gruppi; le altre si dimenticano subito."""
        finite.extend(tr for tr in chiuse if len(tr.oss) >= opz.conferme and len(tr.oss) >= 0.5 * tr.attesi)
        if len(finite) >= 128 or tutte:
            e.esaminati += len(finite)
            for i, punti in _valuta(rete, [tr.viste for tr in finite], opz.punteggio_min):
                tr = finite[i]
                tenute.append((tr.oss, tr.attesi, tr.migliore, _jpeg(tr.ritaglio), punti))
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
                reg.prec = None
                continue
            mm = mm_per_pixel(quota, max(q.largo, q.alto), opz.focale or (p and p.focale) or FOCALE_EQ)

            moto = reg.passo(grigio, s)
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
            pendenti.append((pool.submit(rileva, q.y, mm, par), len(storia) - 1, H_da_ultimo if nel_tratto > 1 else None,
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

    for oss, attesi, (i, r), ritaglio, punti in tenute:
        f = storia[i]
        cm = float(np.median([o.diametro * storia[j].mm_px / 10 for j, o in oss]))
        c = Candidato(e.sorgente, round(f.t, 2), round(r.x), round(r.y), cm, len(oss), attesi, ritaglio, punti)
        if f.pos is not None:
            _localizza(c, r, f, storia, origine, q.largo, q.alto)
        e.candidati.append(c)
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


def _localizza(c, r, f, storia, origine, largo, alto):
    """Posizione della pietra: il mosaico dei fotogrammi viene appoggiato sul percorso GPS."""
    for finestra in (15, 30, 60, 120):
        vicini = [g for g in storia if g.tratto == f.tratto and g.pos is not None and abs(g.t - f.t) <= finestra]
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
            w = a * complex(*trasforma(f.M, r.x, r.y)).conjugate() + b
            c.lat, c.lon = in_gradi(w.real, w.imag, *origine)
            c.posizione = "pietra"
            return
    est, nord = f.pos
    c.posizione = "drone"
    if f.yaw is not None:
        de, dn = ruota(r.x - largo / 2, alto / 2 - r.y, f.yaw)
        est, nord = est + de * f.mm_px / 1000, nord + dn * f.mm_px / 1000
        c.posizione = "pietra"
    c.lat, c.lon = in_gradi(est, nord, *origine)


# ---------------------------------------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------------------------------------

def istante(t):
    if t is None:
        return "foto"
    t = int(t)
    return f"{t // 60}:{t % 60:02d}"


def scrivi_kml(percorso, candidati, esiti):
    esc = html.escape
    segni = "".join(
        f"<Placemark><name>{n} ({c.punteggio:.0f})</name><description>{esc(c.sorgente)}, {istante(c.t)}, circa "
        f"{c.diametro_cm:.0f} cm</description><Point><coordinates>{c.lon:.7f},{c.lat:.7f}</coordinates></Point>"
        "</Placemark>\n" for n, c in enumerate(candidati, 1) if c.lat is not None)
    voli = "".join(
        f"<Placemark><name>Volo {esc(e.sorgente)}</name><LineString><coordinates>"
        + " ".join(f"{lon:.7f},{lat:.7f}" for lat, lon in e.percorso)
        + "</coordinates></LineString></Placemark>\n" for e in esiti if len(e.percorso) > 1)
    with open(percorso, "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n<kml xmlns="http://www.opengis.net/kml/2.2"><Document>\n'
                f"{segni}{voli}</Document></kml>\n")


def scrivi_report(percorso, candidati, esiti, par, esclusi=0):
    esc = html.escape
    righe = []
    for n, c in enumerate(candidati, 1):
        if c.lat is None:
            luogo, dati = "non disponibile", ["", ""]
        else:
            dati = [round(c.lat, 7), round(c.lon, 7)]
            luogo = (f'<a href="https://www.google.com/maps/search/?api=1&amp;query={c.lat:.7f},{c.lon:.7f}" '
                     f'target="_blank" rel="noopener">{c.lat:.6f}, {c.lon:.6f}</a>'
                     + ("<br><small>posizione del drone</small>" if c.posizione == "drone" else ""))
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
            '</button><button data-g="no">No</button></td>'
            '<td data-n="Note"><input type="text" class="nota" aria-label="Note"></td></tr>')
    voli = []
    for e in esiti:
        v = f"<b>{esc(e.sorgente)}</b>: {len(e.candidati)} candidati"
        if e.mm_px:
            v += f", {e.mm_px:.1f} mm per pixel, telemetria: {esc(e.telemetria)}"
        voli.append(f"<li>{v}" + "".join(f'<br><span class="avviso">{esc(a)}</span>' for a in e.avvisi) + "</li>")
    avvisi = sum(bool(e.avvisi) for e in esiti)
    alti = sum(c.punteggio >= 90 for c in candidati)
    durata = sum(e.durata for e in esiti)
    tempo = f"{durata / 60:.0f} minuti" if durata >= 90 else f"{durata:.0f} secondi"
    quanti = "1 file" if len(esiti) == 1 else f"{len(esiti)} file"
    esaminati = sum(e.esaminati for e in esiti)
    riassunto = (f"{len(candidati)} candidati, di cui {alti} con punteggio da 90 in su, scelti dalla rete fra {esaminati} "
                 f"oggetti scuri in {quanti} ({tempo} di video). Cercate pietre scure da {par.min_cm:g} a {par.max_cm:g} cm.")
    if esclusi > 0:
        riassunto += (f" Altri {esclusi}, con punteggio più basso, non sono mostrati: per vederli, "
                      f"--max-candidati {len(candidati) + esclusi}.")
    sostituzioni = {
        "@DATA@": time.strftime("%d/%m/%Y %H:%M"), "@RIASSUNTO@": esc(riassunto),
        "@APERTO@": "open" if avvisi or not candidati else "",
        "@VOLI@": "\n".join(voli), "@NVOLI@": quanti + (f", {avvisi} con avvisi" if avvisi else ""),
        "@CHIAVE@": f"meteoriti-{time.time_ns()}",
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
l'errore del GPS del drone, di solito alcuni metri. Solo l'analisi del campione stabilisce se è un meteorite.</small></p>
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
r.hidden=+r.dataset.p<m||($("nascondi").checked&&s.g==="no");n+=!r.hidden}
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
$("giudizi").onclick=()=>{const g=righe.filter(r=>(S[r.dataset.id]||{}).g).map(r=>({giudizio:S[r.dataset.id].g,note:S[r.dataset.id].n||"",dati:JSON.parse(r.dataset.x),foto:r.querySelector("img").src}));
if(!g.length)return void($("conta").textContent="Nessun giudizio da salvare");
scarica("giudizi_"+oggi()+".json",JSON.stringify(g),"application/json")};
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
R.push([...d,{si:"Sì",forse:"Forse",no:"No"}[s.g]||"",s.n||"",d[2]===""?"":`https://www.google.com/maps/search/?api=1&query=${d[2]},${d[3]}`])}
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
    p.add_argument("--min-cm", type=_positivo, default=d.min_cm, help="diametro minimo (predefinito: %(default)s)")
    p.add_argument("--max-cm", type=_positivo, default=d.max_cm, help="diametro massimo (predefinito: %(default)s)")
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
    if a.max_cm <= a.min_cm:
        p.error("--max-cm deve essere maggiore di --min-cm")
    if a.conferme < 1 or (a.processi is not None and a.processi < 1):
        p.error("--conferme e --processi devono essere almeno 1")
    if a.max_candidati < 1:
        p.error("--max-candidati deve essere almeno 1")
    if not 0 <= a.punteggio_min < 100:
        p.error("--punteggio-min deve essere fra 0 e 99")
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


def _uno(percorso, opz, rete, fili, mostra=False):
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
            return analizza_foto(percorso, opz, rete)
        return analizza_video(percorso, opz, rete, avanzamento)
    except Exception as e:
        return Esito(os.path.basename(percorso), avvisi=[f"Errore imprevisto, file saltato: {type(e).__name__}: {e}"])
    finally:
        if mostra and ultimo:
            print("\r       \r", end="")


def analizza_tutti(percorsi, opz, rete, processi):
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
            fatto(f, _uno(f, opz, rete, fili, sys.stdout.isatty()))
    else:
        print(f"Analisi di {len(percorsi)} file, {processi} alla volta...", flush=True)
        with futures.ProcessPoolExecutor(processi) as pool:
            lavori = {pool.submit(_uno, f, opz, rete, fili): f for f in percorsi}
            for l in futures.as_completed(lavori):
                fatto(lavori[l], l.result())
    return [esiti[f] for f in percorsi]


def main():
    p, a = argomenti()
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
    uscita = a.uscita or cartella
    os.makedirs(uscita, exist_ok=True)

    opz = Opzioni(Parametri(min_cm=a.min_cm, max_cm=a.max_cm, contrasto=a.contrasto), fps=a.fps, quota=a.quota,
                  focale=a.focale, conferme=a.conferme, punteggio_min=a.punteggio_min)
    rete = Rete(PESI)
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

    esiti = analizza_tutti(percorsi, opz, rete, a.processi)
    candidati = sorted((c for e in esiti for c in e.candidati), key=lambda c: -c.punteggio)
    esclusi = len(candidati) - a.max_candidati
    candidati = candidati[:a.max_candidati]
    base = os.path.join(uscita, time.strftime("report_meteoriti_%Y%m%d_%H%M%S"))
    scrivi_report(base + ".html", candidati, esiti, opz.ricerca, esclusi)
    if any(c.lat is not None for c in candidati):
        scrivi_kml(base + ".kml", candidati, esiti)
    con_gps = sum(c.lat is not None for c in candidati)
    print(f"\n{len(candidati)} candidati nel report, {con_gps} con coordinate GPS, in {time.monotonic() - inizio:.0f} secondi.")
    print(f"Report: {base}.html")
    return 0 if any(e.mm_px for e in esiti) else 1


# Pesi della rete neurale, creati da sviluppo/addestra.py.
PESI = """
P)h>@EdT%j2mk;8Appf{Tv7l3|NsC0|NjO66aaTHE^csn0RRvH2m=5B00000^8x?>00000o9q|r8xYCJP{vTLo|0OeT%>NLpk9+{sIH@+o|a!!
Qk0k%pI?-c3KDlq%qdO<iWg@j7Ni3C8b&5M3dRtmsiRP<Ksw-(Gdq9pwGyxG=V$8=HBQ`k`u^w7906I1<-&$Vdv1Na&bjC2%*HdSV$83ueqFWW
y@fHOxMh&KAmf~`^II11J(}zktz%;uQh(>2s7;Xl*OkAQ_u57t)|b0{m#tUWOxF6|GHu4je>EPW@+(;nwtkfP_G@*l&Z4)*UjCd9#q}ERJ!LoP
x{`kKQMQ<(kglVTSG3Uj-CQ>(HLjU_(8BPn?deynjQ_fC$j<)}w^h9Us*lVJbDm447yt9yJU7s~{o%BCedf_`&o6CNzAPmAsqf+iCSf~Wwx=gP
eZIr;@I?KjmAT=Z7mSzj@0`z8#9|nCJ!biASwp$~9LBfRPyP7!N>upfsXdK%Pj5P{YHX+Qhf&wx?DWc+kGdQAx870{{PfjC(wSSAmGzy15C{8b
^LJ{(EDs(l@7}<r<MH>fIPWnfod;sV*Z;n2ysKrZDx&h`+!-AgX^-goLUo3}mWE#(^z?7CJ-7QJD=u(P;NZtIjhh{qH9c;By0+Hj?3Fur?P5%H
Ro=_!vDs<!-TQt2(UCPrWWr6p`DN?>s84(s7WC7Yf!|&BEvGb-Os2vQgI7=Ht!UhOf8tAlJG)PQI>x^3!p!45a|F)5d$cn-q9#PJUOP(c#%>4c
`M-l4zWipd54pX?;NV<|vk7;nPxcnpHsrm-{risCdkv0d?O`^JD(;FQm+sqtyZzAW%42T18?4s9)mXI7-1!vCt0hpMe&N<*3E6M5KL6Rj9sL$`
P|T=&Q=`ox7H%H-pdafWKh(KuCF)QXRiCM;=u~#3^A+FPzG=6PK4#+9QG9f8lb(_F^Uy#qW^u+J^QYbIYrMR_+vbmkvmS4l`Y#8qhbkXKZnbi$
Dk<oz3LbB~$8_<v3Hw8}6~+KiO9KQg000080000X0K|=?F#rGm|NsC0{{{dQ0CO-dZg6=401yD+0000000020000000001+>=)`A5Xs0;#!#)E
l3JWxq;934Zj)xBuA`uymS0p-l$aNvUzCyx5_e0?DNY577iT0EqyqUGMkYF%ItsN4<O8mk*WX!xN}FtL_iw)SVv!J=TZ*+d!I#fjx31~1`MM**
M)m1sn}A6iHcNk<v)1|k&)RlYyR{czjScJ4c56;=W}AAi&(^Pg9<_P@IoC#T%RB4f3sSZohRdw8%C=hbJXm4_08mQ<1T6pn00;m803iUn^G{6w
|NsC0|Ns9602BaXFfMLzc>w?r0N?-s000000IC20000000GsR=>KhQr$WX>mt)7xvoLr=CrJ!z;W}>d6pq`drR8o|f7oT60k_r-cOUx-w1&SAE
Bo?Fs`5HzhI+{8PwF=||E{Pk>HY^u!?33h>+3(}4yDw?Q?tKrOCfi;qZMIF9^|RZ&{DNKf3whfll}-DLmj~^CkhRFR!d7PgS-UVhv4wN?3C29#
_wChkyYr26Z7(U#vt_Ebw%^9`)Gmc<>Ruh;URwZAO9KQg000080000X0KG1j{{R2~|NsC0{{{dQ0CzDiZg6=401yCx8vp<R0001T82|tP0001$
m-%xWhn?lS8;$P9ecu295+K2w6c3TQD9KWE_(&A5kJ!$v<Jiu4W>d+;+1;wG?39aDyHk@%vfhcEaV6s<<16D!vMlSOZc@B&f&>Wy1VG&P)eSTn
jc)X6{)Bz?{pG!%zQ4WCd*|EFK6T**5cu!FFPyKv{_|JgbRM=j|L5NvaCY0AKl<sL|MksRe)959-+b-$|H#k0^5dVs{wV+X8?XG`>yLc<;6S%+
V5r+R_~<&iZGUh3|CTW9#e6%iV8mKTG-tV!Z2z-D3w9_;4YqcrgeMF=zYw2zt0<DsqgJxem16j$^n6r${EM4czL>%9QMUW*Y=j<hb^X1<RnAN>
^vbIbvi;kpeyHW#^3C~$c#Kl@PsNQZ#A&PXMOaaUTl&Hd>u0lyFT96VI^V>6Fm4KL^78UM54Ri;msRb0jl$<u<&bnMLYnkdExmbv<Ii#jdE#$y
0ZHO~Z@OFxr>0qWyZN;nv(b%8W+xZMl!)3n00@uH#6)!Z`zH<G7YphH3kGSHD5*NNMMjbc)b(~zJtiwGHU^C}LBpv;!E6-HXM{u%k?~Vd3m4u@
#<(tbthH-qIz0@}$OdH_O?KPuUzPqUSj<UfiGog9lG~M0NQtB7wFl~UDjk&+@*F>rXE-L{I5pzAnC)S`Ihf003|*{XyoN~7$chYHt!_{e3AJvr
-iwT@?W3z3UAeWYqB)g|<*^hMHIkVFBZ>u&8veYwTUgNATYNE1)le-~q?sf?=SCmvuWjRi)$?_~nC+A%Sc_J}P-@SOftJl<UBzzM6eG>fC2R*1
U+cJ{kYdt#cOI!#S-mtXHZjj1S}k^tEV}nK$gh5YVz+($-qhun2IJT2Dv>CuW$u3@5&T+!JW!Ul^Tll6mbq6;Q4RHONL3o2o7YS&^qrW#+#XQ!
d@)8FqWpnfaggdU>0TWE;syQ316tS3lV7ht_Fc;*ip#wJ!C;Xonrn2lm{TT-jDT3moX@A89I}S%P$^_RI&`e<ra<8aSymAdQmY7Cfzx+&elKP*
HrJAPiju>;7`Anl39KD*$^hm0NVRP>s}y18GF`1?lE#<biYm{3wOLC7LU|2}RS~lHg(*P059Ufx3x8LDQ{9FmuS%Hy-G*`b@@nQ*S|bv~1Np|v
J}*ZoU@^_6=|EgD_yR+p2>M7VlQgJcv>M4=n=D*i(*nKOPp&0Dn(IXcp!y`b?8oDNOsP23UqjSQunwzmI%y%AR3a*^cGCy?@84ejYU{!B1cWt$
RXn!JLCFE8Vj!|;8x?AT65mGR1XYHph1D3MP?}}zxQuu8>PQcHVR{U^LYEAfSO%bxNI1*cc`0MQH(BeQF84!4CfClK(v*`4^W?|)#CL$vy#mFq
_YL}aXq&LCmWHL&9g*;8(iG<4qHHN%RofRJmBhD8)Qz5QY!DXjr^BusJqGz6gYGt~JPxD&boA}#(D!kiu#P3gqIVt(&j-t1pY3WapYdzZnoXdY
^?&ocW4r5{)*<+?%4_2iUDkx4>CzG4lDp~2g~RV=2ljy^CKBoR1#w!{SZS1Nb>{lTcYgEPig$i{dBYXJBBe@j<5DQ(_RYGY`Hf6uZ(l3$@1cig
7dI}=Qtsu6y;&c>;4Yg}seJ9u@BQqgzg+P08nMPoaK$}$bsOKjvHjtfGn>hU7K26+=L8aX#^t4MZMmWwrw^PQusmisdghRlwi@)q-4akMF7Yya
w(0Hhxv2^8>ZOO<C8h6nG+LsX5Oub!Wg4m+91Lz<32ZMOI(U4zx&1=_Nq;;WyFVLA<Tk^FrIqzcIC9FaB^J}ED|{X~g8{@?KiBjF@$VK4iySff
J@l&xo^~$gsVOjJgjXQGYtm>A>wEYC<kOxNTVJ--C@MtCGE`OFY5&82_NYd#cEQ}mHhttsyOgzbCl#&t<K6b-<*)A<J()%&wV)H{vI6|_^)1tI
B@z{Nbw|#1MUENjdFQD=t-f*dPsY=&$mMBS{@-%7+D)I4SC;ecfV~6ROh;b<3IwcVsS%{NVkeJECnsxyGhlQ0a(V5Zpb!sCENxEHz%y@2X8+I4
%+vA`_uj~f#(@_Fh8p#)VcFRym6_bArnB|%g>!I7T`#j(P1>t6$<+K7VM(+QDF%Te8hB`cvS`Y#)go|GMp|H$t;vEAh*qkqf_Kg`tm+<-^&THM
(>r#)v)fF{Wt5)63`6$gogL1u5l0)Z+Mg__Qga0fT^B0EJWOKN%G^8KySab$tyunt^UPc3WAI`1F0V32N^n3;yrd`}6!9sg3UzWslP1$s8&FcJ
zGt3!^_7>N{l#|+M$+`G7CB%y2#%Ku&(>y)JB49Xh7u8OtTPSBAg&;?Xf1R1sC+upEQpQ&a%moxGSX`~K)hP5R*G<kU4cFJ9Bj;4y7+K(!ld5^
mKNDiX0iPAXm3@tJtyp_Heqy3r#AJQ2Q2jLG_Q3me0?ds9;(dVzRxUP-P)SXFHH{&Wd#Ti2V7(&mtwsU+Pp`0*2Ijf4F7JE+Pk#Rjd~E1;BH0x
TP9$Lgj`}ViYMXvY^71W!JIoX;(_8jiA^t?X_yao1<R}tLe|d9%_rcCAO61Bk$ea<g+8pyA?2_Q1Qe9Y#Yu&1$=^ifJAqUk1<))J1B_FoZwoDI
pKSZAUwa46r4y7afgK>|6r_L9*?AvX^DZB|=l#iz)`MS|gdZI~@R1`Dh_)E~#b!*<v37_G^|bhT2W-kPP*0Mwx_NXW_rf@?{QxBQEtH6Z8%v4<
uEH3PPtGSSdjuxa_fRi9;GbW?i#Z0$cGSh8e_IXFQHg;n=8DC;xbe)crSIOT0AZ^&6(rC`^BK1~#cIpL|A3x#*|Zj^#l{liLXMyn^0KB1s$$y@
ydfH3+PZFiBe>&knqRXd^2th?AjGtxYm_QTtHs(3i|@xCS|0AM?_mpbghEAAeLYh-%oDJ(ww?^a2f5@y$3eNlB9uAi7hLNT@!LCvd!dO?BWFVu
XI_1)-E7z+6QPByP*p3Nl}3@yq!YrR5WlZM=`6}h0G6uT%8U$u<B%Z|t0(Ukr8*^>O+rlVXFnV)aoq2}U_2!(1p`P^0aF}{sN`Nz#^b&g3*tCh
E^TxzWHkd4wjqV|6cbB92~H};D$F#q%~2z25AQb+jL`)Imyi%5;%S_vG9NI^V@<vTgo7^bWAx*E+47Qu%`XK{vS+5CG$lGq!<8~1GeujlW;(j8
V6YArT&ZM2MW7YUYKttu_dzvG5tquNjJ~QAC04xF`8B6qt@1S5)2l+YkH5pONh~az#Zi!>dT~>pCo0#fFj%RF5Bo*qt*t|jg|(<YpKk~%W-_O#
?4jCh^QJ)!4lI#tl88rC6_+zmL)Zu9*K9|dva+Ly-$k1tAKHTcWfmCKkiiiairE`YyA4C2!NMZ~3bz~*ep&+lc4pgo=;}E4<d6*cq5qdN)?ZAn
)($phqmr&hL1hO001{q=s3%pf&+4rfl51&=M+97O*Y2p3eKz)C9wrQRC2Nsb<bDBgxzwxAlD=eVM_!;|>x)<ZH_!Rg%52+yQF_Qz4b@6@YZT_J
xP)349DHfv`mVNm+sBEbV!KJ?@$w5%7F9lAI?+Eqw4b*{U_m1Wlvj5)>aE^ZSwq}+Eu_C_mM5jcPo$L(UW}|gRjWoH0hf@oA$~V;Pi5MXnkO!g
D?ZV_7=PLvY^ucVd)E~W%X?$9+M}P*z&x{T>3Ya(!{GzDCL7X3(G;{w@Rn<K-qg~Sf8V?jD>-(e$b+_(#8D)hr~pwqMNv&wIG80T!;`XB{*WD0
htSmAjpLcMA=3|Vm!fq(_0*#KcJASn@-LfZ@>;z5_Ss+eYbtfpW*3VM<z$+J`l(X?iu0=@)h=vH1FUiMGOgw_27wqb2?4bNBG&7Rmoia*BD4Lm
)VBj4ZsvrfIk{C2M1R~Fd+SGhm10-)ol*G{C!zs^#U2^!FX%fl6^_ewWD{h0rXP6m6l!h~)hm#DBL;ecR63DMZ^wXIS+QX!ryIG%kYWC8>sF^V
oYCR@LOO(1qNHjm#}CPM_ipjt`I?#u)wN`EI+ZQm$umXu;}McsdZ>faoU#DXl#`h`Sa6S!k*&qWSU$8{a$$QR(^3YVS_9c7tvJj!%l$2ClO<s*
6wNdzq^v@VjPeQbRhdC8IYQ(LANu2MnFbvb$8ovrP@6p`7lUqQ^nu2iK0s|38Kp9K`pYXR$ogSlyW>CYwS64x9^BRMS2kE91@VVD8=dFXj4A%*
u)u25!RtzWWZrE?TOxz~#e7UCl~)jLbx+W9hZ`o0fQX4s%$V>BbXJk97trcwIz?r$M28TsW8d|6sE9)}R5}Q7ZQjRE%<hl37t=tp0f@RCVwUz6
s7Fu^pZr>NO_{Xk&-NZt%x}f+x%f1~QAv3hNAO$P-p+KV${APLe48*U4>4d@X;(|3nrKZ8DorpWA7ngFA6>UyDDd&s(=cm#%~a*P&%7V{f!!Sw
#9FgP6{z*DlF3ge`{v!4i#U8Y@uUF0pU3>51$BzCEx$AkpZ8|n>NdW%E$DRe3R<+bLZy7V=6>>%IpA(2SeCGVa{PEEKEB)H3prn%(Us`5UV^h}
9>2-~+j;G*AfG4K3;F$kdvjZuzQx$TREV}J-;KL9+6%@v#%fPKc6G(G63Q)Z#p@oTa&3q7E{OIj-cqHm;ORPY6c55VP{Jy#7lwtS=q_>%_7?=v
aP`p~l7uk}R%(~*N6HvL57|{jpAqSy@0ISR)+c=HK{=H1Y&U|NQW#bi<3d@gWFVzwlrL{r3T?7$3)8dP-nIGokylz}&+E6V>!!C}MSt@AN~xx3
u9k^JW9v?Ga-*r@?rzjbOawq>xkh9YtPH5`cS-_HKRG2mKK7+=y8ShU_%-8Z^+r9;RDil;P==8e9hT|0Zg3M*`V?^#NqMeL#6x?Q!$&T@N7iSP
LLrv?JXYVn?qn1@pZsGhul#&fC<$L3roViuHA(N?Iw+RD*5XWp3(c8ZlFi@q+3-t{|9e&_9iMF1N>2_o@8KAi1-tEhtX4{+B8ddOdhh>!?z%|-
%i0zRmSx7}z5Hq;8%5*}0HkJ@YM#)Ees=u5rAxm|ee>=&zj=s%U9Nu<B-VY^%?P`=pX`xcreZUnyj$K1ZU_xBv|e9I#0zUVbyU+)t_yhaqr=08
JC7>lQa0>D1W7W+<N|?>YZWnHt7*0*%xwuiH1DNpv;?yGWF++Xch$!F&ZXbITMt0)xH(^Ju?@DWWjj+}j6-2DUoNUc5!0a~Bwd>S(+B=CBa(7z
L>fyWELTvKe1%$#4o8F4#(^G3S36u!-OE<UVlIivh$E;{l#3FJZoNpw0F|(J0_G4ny_yKb<N^VzELS}sUyPtQB!G8Cgj!~03R`pS!_Bo?a$#xa
<m2CxG38l579jdPRY$tWqs6i^G)XVdHK)}oHD^2^(^bu+l@K@W&1J2tJ%4@YoP(f61g|qG0s+TB$n;{sa<t^#w@8*wB;CL&-!ZS+bD#Im^IvwU
PLIc{p3bP}+z$V#=0;k9?-Ge}B?~30(qz1GxF*Mh`i4iTz^!uXdx89OrbZx}EakloV?#2ue{(Q5%ZRO6Fa{N`%`uLz@yF-%*5DR?7XbcJdt8+f
014f4iISpp02#XKKb{Qm#Xue0+e#^oK9M45Mt4@!HSqY7wB5oe)JR7abKYSwZxkqnC2n3e-mVsFQM|1sA%rb*$-Go_b56m{)pmHssi}H$3h>Qz
;g@ZSTifpGgA@Nsoe<%37NhCz37tz5sdatoHAg)*R>jjC>u7YsQOc{R$j0ovg$lwC7R2FPwtZ|7JonH4B-p$ECE=Pu$(%GUZ);#`uwD@t1y!?<
cW%a_9;cqKMfCNj#HkC<-ol|I^@z_JBA{qgh~{d8pOdX3MA{=ML6kz-ZgrSjOPp{kr$Ye4u+hlpB<3u|td}Hwpc<-{c4BoI25@2$le3(9?Y^nv
7$D-wXdsPcU`S`kXY1KCG9a((YGfNPWojeW$KTUfq@YDz&Fq=CLiRT2#%D2*kk%Ur0q`WW8Y6g;SV_yuF_tx#E3#~{N(&%05xAc+GdvwFf#h(Y
$mTPiXkr&%DNlWLcjMv&B<HUt^zximi3<f{P9nC;0l7q0k_dPlWU?#PKK`Os7gRy9u*66CdXxr{hDw*^qNR0GU_$V+GUJx0Q7kKxK@etS37=Tx
q9q_-m~{rS{a!yp)i97jMb%<PAOqP(gDBRpdoAZ~brd!+#HY8!V3nePBiioqR*(~k1saHE&`M^%W?7~bfD}&9?G&enD%A*IO(N2)FA)*h3ZR6m
AZoEhXA!7`ndGdVKi!ZkEdDBzOUmSkE@KiGqas~V0HbJD$SN}>mIHW=3XiHd8Z5<6zyJ>U;Ud6i83hQy6+nj*`ntQ#L<?&K$&}aCGQ?n1p_HIk
VLN@S@3gLQOb46n(tZcf@|5a8OCZeJs~SU5CgFhck#9Ghdbx$x@Vs%D)HWj~5<T4~d|Y2H>?rtB1P~^ZF3@5>{!E`dw9qPU^yqreHV<_=nw;%T
`^(uRht|r?bCEkOD#f{<U09kVmbTc1sd#@M@mIb2L0g`Ji%QU7F-r?xZws1~wN`F?aQ*V!UNgH^+S)aU0tjqKY>rn8w>x_4w7SqY&<+dB@aAM!
3)W=JA2q7=ZT&R}{?UnhBW*Y1x5r<4;jl%ej+frok17WGtc9ILdQ)E{kGF`Wl_EkjWSQ9CnJN&8w1GHqg_gM5?S%uad`(9l$Y@d|3rk^CEK!P1
*?}$y-wxh-_D4s0o)ck`VyCPk5ESdukUUt^RS5<Zl}dj4UIbX)+VhkWuJk4_=lOiubvvFQu)qC&_`Km}YVKXUsG=wds}hO11)vAv+pSW*9(>ed
sU-Ml1C*WViorUa9t$~ta_W0JWl<{0q<qV9R*18MMM62R5Vk#M(hSI}PzyLZIx^IQ4(H&PMOtaWIZPkEK;zPBlY)ga$(``}4+qNU4~L4uzr3^Z
#C+)K+sd(?zc!IAS|ORdGC%T%zJu(DzUM&b?D17weyT3gx1PbC{@FqFQ0KstO$l3le;Y~Oy6yMeJOAv^!BZW_j}P7W((~!(-!y2?fv3bH|E2Hz
^D?Ur6}~aj7`7_)yV8NX27RbBb6L6nzXt2$NRkQaVpTz@swfv#sy-OE3@2n-YqneKC|$EhKFz?N9O>Ox^zM@0KgdlQo>pH&We_hH@o(U3cV(d4
VB9@CSc+Y*J<MrNKk-T-yR8W0#~sv6zGr-<V@+Tl)SP<(9PCiGCw41;z7IU{*b~-oozib~;%lR+y5Qo52FK2g>LNP+Ro?pBC*YhWl|9&o*hYo=
V=YdTK+sK+1b68Z)W<||hABp))hO$pMKeJ|lcdBEn`*UiQE0g2Z|gF4$Hm7&lAh^Wi&`j@Idui3Vv?Y)!00&k+<esVM}O&BOy`w4)}bM{<Y+y*
kJEbI(P!H`R9z);GoVi2UC2g5*@X}oiWLoNwJth!{lThj3?4bGy5!T$m7zSZaV@@eAD-hKYHj}VJGR{L6u;fSR@oWcmK}RU>#xtvjuBnPJtDX#
4O^elNk|P|R*19wt;GuItb%!X<7WQG#pzvM_6|pm|9RswM7g6Guh)IEAOL)==^0Tt1XUU!QPqJJ>o&yA$r>WHU9~6M(c|z5;dGSPji=J3rjd2a
Z82f!;5Ru9h)vo80=2!IRE)~8z|Hlb>`kAu4)N{#gdxW}=DJs$_;7LCwX0~+HW~RfWmaW&iV-niq@-~%jM$WNjkvO-<fTDyUEAzX=IgYVRKuk<
DDod~*bO>PRm+wu8`8NuTd`}tMSmiOuy}>(b-;bil%*MJHg#aM4iuovbz8OBD(*gl5)Oos$;$#zdg-nIW*B=W*l#`F$m1CnjFw<VE$Ki3xl*s7
AZalMiDWQa*TRgFfoT$`3q_Sm7*T?d9JDrcq6Vu-azw@@X%ww$<0pTd2;5k`vwWQu86k;QU?PPHkj1k`P*lsL)H29!>5Zm^^j@4-V@%d2V;=`Y
kXSE3QC_~zuk-d=juEzRA&NM!O@oz104R4_kANHs;L*VCf1iv_rbCTlvdYS}xrq-SuH2rzv9c;G<8q3kblggEHCbHwblv^cuNGGR<$CD;wJ+Yk
=>F$_T7PdmE096;vVh8OByp`E4f6niBzEB4L^fzC)}7rsso8hq!(ZR{hxf04^qcMNWx<ZmyZyNel!&c5`o!4FYJJtU1+Qz^yco_YG|l9rLWO_3
QeF>fswn)9z;6`OrN>||1@EB>o3V~{z($x6s87G}=MKf!0$3&8-lm6*lctk>H*f0sL-i)e0jU%+O@&AMA8ufK5e-5puat#Z(Y@JXfoiA~4ocB5
?jtP(Nh=iwRcqfPSXfSjGvl?wY)_%Q{@VwUi?=lTlhCJxs21PSE5_3757Pl$9v8D9Qld?L9yv`ICx&_{Z}OqPmfo-j61@*H&`PjTLi^@qqO9`&
0Z>Z=1T6pn00;m803iS}Q{kTf|NsC0|Ns9602BaoF)nU!c>w?r00031000000LlOW000000GsR=>KhQr$WX>mt)7xvoLr=CrJ!z;W}>d6pq`dr
R8o|f7oT60k_r-cOUx-w1&SAEBo?Fs`5MMXI+{8PwF=||uG;3+R+W#ntRGF6u@>L>#VX~oi8aezRjUb`<*i?o<Xio}yWWcFAHQ`^=_9KWu|8{t
>C)D_3m;fz=xnhPw6nBc;qb;PNtny};LRMXYzAfP-qqi%ludV7xp=Iw@_Dkx`puFWt22V))>`heR!Q5oSlKEuS?`KgwKh9oVHNy9!WsZjO9KQg
000080000X08#kH3jhEA|NsC0{{{dQ0AevNZg6=401yBG0RR910002X000000001+>=)`A5Xs0;#!#)El3JWxq;934Zj)xBuA`uymS0p-l$aNv
UzCyx5_e0?DNY577iT0EqyqUG#zs1tItsN4<O8mabJ_M4`0ucj=r6Q$`L@Wm;`~y(0#6b9Q*wfK)3&GX->`Xx-O5`Ac5-bT_6`UB*jQX)uvPc8
u;()Uu&-h9%-vfraoIIk9^bd`pM(9vKkD|=^78FsbNTF!FL`DsaXQnkTdjG2oz|0m973-9-A!EgO$mNtXI6J{UxmnYJBR%{Z2?eA0|YGq000O8
001EXT;?Vt|NsC0|NsC01^^TQcQP(+aCrd$5CDKS00000003e#00000005P@=a(brmF5{h1OncB?-D?IpIMn%S>Ccp7HyHDDAQ`0?jH51ds=g5
XJ)sDCwp{G_nc|<t|UroiJ~0IqA$<#E~~OKE4@L&CcL)+7ZE@N5Wv>{3HzS+{qWvT_rtxv=Xri{_S}mvzeNN73-EtBzW4nffA=38GbYFX^*1Aq
ev{(|fA<gn`5(UXqi_G+KYZ`||6l#&cmDRr-+xyB@n3)E@4x@--#tFnZyFnY_MY9Ie$zji{(m1%tLj?bSi2J|)f#v`k8ps-j+$#Z+GiZiUcP(p
bLZ{P!*{OTyVrqJi^LkW;eneRJSb{K3AkF3r_;kchM6jgQc<4@%vtC;Svh%~OvF3UBF8-re=aG^;h~MJxBfJf*@`b~22|PpP6_zc#{5-r_s<Lr
^!?lJ`Nx5k%fYC5@qQ3Xb#!|q>5c){?yV+hz6QXoi`Le*2Zwljfz>b8a_1xQxN`7X2))qUS`%hhO80YHn|tX6g-*lci$xOX@~@WOyPEjytDD>L
jBj&meK9yXVcD-M3<3=nnGvKHxbCZtso7bnP1{Jh6Z?u2ulSU`;YX`$+fSnN3v~UleN!*nC(f)~;a&dq!|K(XQ(E|)ko;l<N*;K1kKKJ2<vY}z
JC(*YdVp=zMCsUi4Z(DDzgoJ@V`SQmMu|}`(8XON9M+)>O_oK$s#MsL@msQFEKz&{nKg2MiJ=QyCd-33eUP}L&N5iw<C4)usfV9G>4ij_TzN%K
;j=1kS5FoP+7N>!P}NlJU{>(3Ks%pQ&23b-g7QX^Dx{hmSO^b^NDeHfi?DIcW1{eJ5zFPXZiu!i2RZ^7DP{P(n1z0NR8cK5GF=E0<PW+4p#jjr
DJnXTMt#H%(@|6ObjmdufpT%Ni$z=jLYIZvy~p8rw3eoHF{GA{LG>2csKUikg=pa%E-m%6<JzFay_AFQ)G}7MTxjAuZJDCV&4D~mb&AOos(27y
t+Z2P6lKKhvb_@7Qc|#hhH$OV3zWUdVkgHeH|R=0AeYjn&L*ktR_Gdy1+!?95u-q<(9s2A_u8dFlaOx?^l{c8qwFBtSGX|O1t=*7k3&SWekV7R
(o{&HWlTopx(kn`Rj1wjG+Qq3<byRx8Mk*klxjWK)@JC0_Nh`a8od3;qN^K4?!Hohp~-6aD1({kwNEQW3YY|HK#9RZeH(vhv}9~hz-X}9u}u@F
IANt#aTLwciD*r(V(GaBxJt|@6)K6;RJ3~I!lj%jSTphkTnfcGbjoPwH)+Xm?18q24#nqL{?GsGJ2`!~_tDPf=LI#>zx*!qFOi{MR-dADQi<AA
Dr}|NT-0Ps^i)xthP2*d%rQnPhU<a#<lcI99p|aE#Qrf*I&`Pw!}w(vE3`QL!;_Xt@vOnax3hTp>MU3M-2ZXln=fIpjYq{#QG8RvHUdY4fdQ)7
i6`}W;kI8rHJR=kr$u%*!h3NoMb?!3l_Hm*DbhupOfUw&|E)8Bvv1O-AJ}!Jo<7u;#bU5PM1vL|zowYgzi2Y)1!EQ^KX~zIvVHb1PIK9`?JM(L
&60%VDj_W!*5g7)5s;6uf{3pn&4cP-UJ~$}p2Cp=7z!Tr5tD4Lwj$^AXoiyxS`XeBVnIprWn`c2JSM&PtAZ^ZVp|<tBk_Ybu>=224JdlUs-B=o
H}In_w}EvjOUF23t=$X_9Jt0mbp3NyASy<xmu;nbry50Hc;&)PcAZkdH)m+SoCfCZ`_FtWt)JcL>V~Geesgc=-aoC!6CC*Uuc^+wW;k3^^>#k4
0f|0q)xa-q7N0+K)+0J}<$tqwDs>G{Jm^}m@d2qTr3z%APROLeL6dgD@#?R^18dx)gR>JYF>Ay7P?b&8LTqU$k!6+E*mX$#%~AcqeFy%sg^82G
;Ri{)nv##HA$9lxQi%6xL4mpyDt1~{cQ)vJAQ9Ab;^oC#UuBnAUtOeyFG+Yo27rbbrXZ+Cp6`JM_m%utB?I;Dfq<^B#+@Ai^LrRCt0Rm}5`yzm
0p_u=7KF42?<uyj7!O8eEh1Cw5M_?UH0~B2jx@I74>qbECs^m$o=sY;63B9r(By9Gdvx&&Y@yPjf|B$mDhZ_94o>rwh-V{smaXBfC!Yn>|GvZx
){Y=lfB@<QQBbU3PZ7+-kaavqzDk#%RVb3?Uk=kQ?XUuMW~7XzfJQ0e!MIxkJ^2=WLMb<IbM-3^qE8mU97@k*pp{r#pn<b_vG6Sge1Nf+Zlx1o
ha+I81YfKfKD;1&7@(E`#kQcoe#0MjZYw(cr9bWaY;I;PaP;mi!?njeusP1>l&zFgismN$^>2ffC-X5CBctJ`s7esF5MkHNR$!T-lhN|*HcUt*
Ih>x8#&)}Iu4h*K+vOJDz%p>C9)?~bFH=-jv=>}0idHJdJ7uZKfeZOfj3_?=jq!u_l919&$s~O;frLak4O6cb-Y+Nmg&kVS%#E|lmR!5+4AM}R
eV<-CJFF^yR81HR*o>`53mlba9W5GVd|{h1#c`cbj*56WajO(=wETv;$jYZi_p`=FHk?gB4;DH)W}=kO(L;%tR1Jmcl<G$ZMGCQ2R=3l$3VKK`
?}Y#nURKwX3P9F&K%!>Dy*a;F3q)7mpMNq}U%#g+?y2tN8Tpp9&1m!ZS%#W+P$hd|hMjFCivC*ry^jpP{qv!NM<Dc(d($s*uj$(K=}HAd3SDdW
ChFy>K{f8t;$byZL;bteU<5fNQoe-ZW~}1li=7Nhna!aUngqH@FRilD&2jeH0cA64`N!)~Ug!En!2>4aCuvnaJj=lTq8*yN@Ckz)EQ(F+LAn~b
r7>-awAfsx$8*DDk7o~QQiFU%1Zxq7VXG;5LW-HBl%#`klv~lhR`O=pl_a~Cs9{X;Zk=zkWSdzu01NmEtPUw5UAAHnT4^s$nFn<MmshX(wm3~u
7!}5Fj;&MHP?V5f7|TkFPj_;zu)V?bnYqPoT8S~Z(Uw0f2qeHZy%W?L;3gY6$SawIpmS}l;!BV<U}j8VZRYiv&u51$GA;AF&(|AXcXZE>>SjKF
H@!ASf9-F(;m$J=mD5r!rXGYj<*TW&LS9hvT|=+l)59eu{)dN&v(lID@s}U%(AjNTxWoE_p7QFJvcW@U^@~Tw_EW<JcNc{-u@YpstHKsQ{6Rfd
4JE;xaSy0paxI-T=s=8JDZ;qs*a79Ck$535vzU;^#?l`z$l~YKog<#%zf<y;4w;spYgeBytPde`dgl$bQaE1cwgMp23wLgBZ9UpqdbHaR)iF}t
HDDh;)aY)1rGY~Y*Dl_`Q%-E4Ww-S+HdsQ#w`NAzWS@3`O|TQo+gmp_*0Z^wOf}XmAv6sXJk9r{1!!eZ#+4nHM<FFMsr=PP(Kg2p@wu5A1tdvc
np#?q`Z_~plmu%q(WGNJWHc^TFSztcSE<tUC6G=@f_Mq5GvI8|rQVvrOPP5clxry08yJm>F9erw#wGIhZat>m3z@oswG9@3cA_?|P?x+kCZV>l
SN?Z6IJY5RsRHt5M0qGII?Qn#B7~BPOi)t+T=Q(9QzjTJs!~yiXnS!P6Vm7vC;WAaUzP>+qTN_&JKSv4ShrV@^fGs!nx#so>D4F`sC!XbRbcGx
I;iAiU|CQiD(0&Btxh_e%xrpNI7?6l#7Usxrf6HPii}eLz&Zoq+~zcIH_f!#bOpAS8YI57Btmedy|<tM9B<KkzSl+Y+PX-_CZal;!ON`Vjn6Vg
PP1N0w1W+xT?)F2aCnyku)Cosn<{j*1KW?O+Aae_PHFj>0vT%NA4H=dzDJoQM&~bAYIAp*Yai2u>gJ)d$?ox0dNa2`r58coN!cC`bgl=tQfcr1
y;QrqFnII;H*dOjb2;m+WuJNlnH_eqVJlJ^sT5Adn2bJ!uDh2;327PqvxSw1H3NX&#4fHx^#-sHP`=m=n!ANopp!IAAe7<CLbKIIOVO{W!XuM}
1&Ertn6FvPnL3-Yrf(&es(4zWYLlH!q4k8KoCNE+R)*gy783OlL%7my6+u}A9O>BVE!H0%?fj___K<zZYP$SeXytOrrz&J@lsnQI6?MJRmQ>pu
v`EqclFcGv(|z}Ii%FOlD^~*rX1pZD1*zP=lFOsBX9S~k36G`@ZkBc>5vO_?;5<E&Uirxj)II;)r^V6-q|`*5wCp`6MF=Xr!Q0CX)Xh3!Q2qA$
0N>?{FPj`uvsMV!1hhP3E5I%%1*uY<qC+C_7N5q5mj_wc0K94SJ%V;U!Qdu$V^@_-z)#~Xpn=}sWDudL_!~@#2#!9DT5=VH7D`v#8<0TS=P<I&
qd0|tvhX8<*fg5K1La4%=`Dt|qsBaX$epkV3l;{<;<MH_*PGLElNt4WFb3T|b$U;AXqGwia^^Ap`h&J$V@T+Q{`~IcdiIx0cwxsS6J5&mxZ1Fa
1bC`)Lph=Hs7$zQKQ9vJZ$EB7-G%>t7&&}wP_8R3htmZ;TlLCBC@=1;K2Vje)niYDg8NoolK*wJ=3KWzcy0Y5Q+QXcATbpgo9s8AJ!T)hc!S!y
32Gy-T`4<Z=N&gxkdm(!FUJyDGE70z?Z;_DF40|_Q{dOG{BZ@W1gwhf2L$-X+m)q1{?4ErVaEEMF>>CwzMG73&k4VAH20Th8fW`BY#P}HN?4}M
wzVb(;MoHscGE74bhbDB)~J7f;XV>kD{9R~x>R1|v&2kQnPlL!`^h4ti9YvQmkQQV7`xE%w;ThG8OXt2@sMlWyZ5Xt_ub!L`r!8;eRh7%<gn(I
$7|wAb8oL;c*5Lcvv>C$*>5i4eO$Q(lSAbaTL=NXmOqLM=^}NN*T?twAuSq<!^uh0$NC&i=3h|*-{B96zQ<Pl%>i9Fu(in9Ao1o0zh3#%)rIr#
dMu(IahAkb{1+zsrUr##c0L)-M4D8GRXEul?UiJEEvesq>G{{Kcz%_Pi=W&_({XAgWn{L*c+0pc6%@NfY?Xy2;*L&^P7J)-3^=_D@#Py=uddKQ
7a&8_u-ME6q}>9LHhko*kr$8Ij_*g&Vr^|Z>BA&ul~81XOtPz6k1jjcZ!SLWuWCn>5_`G82}MN@E~pEU^2C&~YS(td2-QDSX1#M<?e?uVORm_{
+_~wl1CWH|iIjr|I+tl+H;n*ld0jd*G?oOgQl(R=5Iws=-3a^itix1pl$y}QNr{Qb0-KNYb<g3$jsu#m{gd5$9K&&)_&;kH2gfa1dwtY4`1!3{
7vH~k=QlqmrP>jhxc3L39SM6pckl;^mRy+ND??21lu```$b7tsEYm5aN<ptHbAE+uXIw*Q9ZWOPna~J(xzcG^`g-4R_a10jynHSTx|bJfMResE
)>|aSgvpjE8sfURcn+)|Qww+tUv^TpW7dA5JLZTXef(K&xfh_?&g}Aoz~UdSt$3F%8=LdJESD-y0Dd5s^5c`%w|_X(|KEBdUpullbV5}Et0CG}
x{S2}W@HOx>XP!h4<<r92_Qf-ZBaBMY5D6spf0zfA_ZOfO%PH>O##7}3_ht948dG=m%PRwWkbA~!y=}AIxc;gCep9)_~t6RTZStI8XOQSxrDvJ
#f$0}&NaVxkTnA883bUOVDYse9$P(hH2cn9@sw{IG{1T}JF5}N_yLQ|I&j(|1nND5v4la@CD5GJ(JA=EE9&mIW{y06yfG>%{Kvn_;^&Oxywhg}
hhOb(o7mk0`iY}wq)@Zh+HDvgP;()JX(Ga&>g$UfdWm!5>nG@~jgjX>_S0Y@;PXE!$M%qZ37^y}($!|1%Mm+<5Yd_QmVd-T)ZghNyeHYQ53lw;
TG6oJ_L#6l(oRb@$L#g!fqgcJq0lN#Y(ehj<G#`x;cH@X)HRb&J<Cd+Z*`Z&Hc?X<(wz>F=id8;&3Np%W>g--=?6{{>=UmL)x&!tJ3a3ojFk4r
myE^wj;UWWoar9q%cj8tuWpXNc4}8)5qyoSeNBTKjHx7f_46g)Z*FB{Ik^BmK80>?!~!ijYG7K8y@K&$$!=@)t0H+NtS%<sJ6~*y;+An8p_mCE
XRxcTd@5+DJ`@hCXG%`)pXWLcK10smb6i|&rsI*j0ngQY`+9?AciVG64>GGe_e0{xdsB3DK+o?zA(kCI^~!&r0S=0M^SICxYk+9qfF=p<yKnvL
+uPEL(49Rq3(pQJ^Kl~y*}8#9M|$NCS@y$B6;&*yz5d7}9x}pxx-F_Z@!*r<=AJZDJDpT(6Tq&U1_$lVh}=7&YPr*Gk4q-O%m19n%-y7^Sm+9{
NgGV?RUf)G<9PzXSrx51KXNpud=9)<pnth0$u;wo`SVg2QnTPtT5kwVnPYUvnFPbQ;1WHqIs$yVc=q`(-uqyybc1OED~)xi{o(!-J;Pmt5XYR%
V)$M3?jJpPU+<V*sTo#qitP_q@x4L~k<W(YtlX4^Ir~?pX-aAb5tX#A!+2sKNY|*OoE|XDz;<+ER-#r;H=6ZFSotx1h;9(b4Sbr2YLLPXxpX`G
>BF+uQ$U)6qCmqEavE(G*ny<I!!fQcnyNqB=zOl0Zd3~ejq`?Eg;NDOogrp4Ax1O;v*R{UZDp8LSw0to=tw%hl}fg8X%>-ge}W)?S_s@)+n8J3
S!fK(QfkOa%RIF6VS@<L>tUzOde76Jtn*|#%X(EBFEF!-T|T#JVG|9JIaq71`yxAaT178pFiip;P%aj@?)46u?o@ZhoNNc9aj{05CT8fm(sxsh
N1F<^L@eZY<kD7$&QP`hjmXGgv3We9P~YSoO)|QXY`dngK8eg;S&+tQ4Y^UyP~aqw3$}r0yeg5RwT+^*C6YjFt2{<R%be3kMJKi^f=yWo{YwQn
P;0Dg+~NyXG`9LEN0`lEzN;_?)V5)62M4Kr_6n!d#CVk=)~qY)<qGF8cay_lNth~y*)Tc58dC)8`KB~6qsl;BB3(fOP#jV<_rJAxX8NH}rZ$k8
)f%_ii;Ik6Kb@aS-MMSnMBK^#cfP@&n7no?S@SHD89!U2)4%q*P-Ml!TpSE3q^N9~PR|9E8FvGl&pDmin&%`7<Fs|#LNQA&i7XHXyM1f~{QAo?
{YR&LRI7(Zh;t;F<;Zg}1w^kmy1K>dqQrwnEHThslti-EfdR_ptd(l)2rCOT;`Pd^4-T07x(0a7)#xu=YZVsu!pkG-vp)>Cu`jO6&y6b5f5`o)
l%`P-;{bb29Xq%a9=)~6K4HUn!dANBODFe6ebIMh4L{Spuy*skP;zy3_#b-*zXwKf-~Ao_yL38h`gHnWH}$s2bds3u`a<U=xTg*s>p8bHIn{#K
l=JJ*gGTKDLcxU^i&S8;Ls+BuVk;REEYp^RWAE$EOsfr(5|(^%iI=&)c|Nd%Tz&dsGx<9&(`_zu7xMk0!oL4Hyf<xl@IOCv&V9tQP9yHyz<m$6
&Ar}EdJpJ{SfY@~u=LgEj##>oPUTtv&o}R0uesa|OII>+XYLT|Cw<9ABDz$jJL7lnJ^uO6ZoGF_8b~vQ98x27y9#gqkB>W}%m#&tBMl3SBNo2!
QD?*-w&Xj5kt$2Mns#q_1ZuuST_uy%qi4L<o^%Z&OEeuVCEat-D8<n-zF&g!JKJI6K`UvJ_>ISZMwqJHN=MBc85M-;L@C3s@D(zcr5oY_R*k?s
HYfZhQs|+#qR)W$jY4y;m{0Lis6tTW?vBsWljA0D0b1wcp-IE6P1CREg|^cTi#P%>%bT=)r_?hOWTTd*+<&wxHmB*GoZJ7K3ki7bsd}u3L+GFs
ym{&Bzq><i^@wP|u0&HX9+0;xq9$6bCyJsF*edWl=+F^)5!=L4W%F~88F5RK>4`B#cIj$jd6m{~F*<pM7!LV%dkzYyH&1_fEq-EbhL^x@eB?>D
yLK#tKi}frm6}>Mf&QbL%#YU?tHs107^A0Z*;aLPw~`m~So&_i_i4B&oH=naW^O@~0#x2rYJ}9C#J=G|qjv3$LxfIs;laCite2t(a!m17@yCaz
LH6Na{&ZvIlN6~`zkhSyaqfUU#ro0F>j(O8@fu6MCkx{zYDW&SJoR;I#GEmS9&I7+N`g$rKXbYd9Q$k3&<~`DApoc*e7~0_%dZSq<d&cB-QDPM
Y*vW(DiW30vhU#J*)GSx>5ha;Pwbs9wJR|iYyQd3^$tYuo;g}SKL+2EvYXCNH;WZ;IY<1W<frw#RHHNIHqo0=Lgt6z_+y(+i!uBbwHMn<gBUx-
)^-$DQK{s1S!Dn5Z+WK%HZ8}FpYHiyFM}qR5vtjO#m*FGJ9{YE3_0NXQJ(hjQMIqgNmZV4onQ4n9^eK0fs(7K&OQvKM9}&}6TR~WoH$5Do0`!#
0ogbT2GFpawlcHFKejac4#RPvDGJ#t&Rq1u4$I(fLoorjj>bak>BS4&O;Im$Oe1tTp*64g;W8Bi!>f5FE|Fk5XBpf?%?}w$Y>=Z=^M-N>1`SH}
_LfDEqlVc4_RE6@aB*$h@lJSh+KcjXQjPlgqk1^m<9RI42i-9=i<H}Wc?B&(WU!asiK19z{cfwgTY30C5`9!lAWWWuqmxS7;vy+W`b3OQfg_C5
tSN(nE1l_O4x1xSHlA!#nd^#3P`tT<aJ;wd*cZ1h)|cLo!M<v}%0#np9wlbU`BNib@Vmk!`{*Je+VUxk*+lQ5xS{D^ydUcDmf8C<G}C@E!)z9E
j4yw$qyN_Us<Y<^)hh^6iuZ1;KeJDcNS&J~u9ILbt>BdY^cA=mFv~eoC&OB_^^(T?fO?auy_J%CK!nWUg_KZ9m09hKxw(4t+DmjFD@q50!w3Im
asS*yOe5^3xSDhp4gQAT+}jiGkB;$4CP*@Xwqk6iEFKRc{ah(uWm2+q4qGNz3!q5l4){0-7c!})Qbnp)mTAuA4Bn#TG*SU$pMMA){$*#lP7HgT
f@_~gR%*XrDBu65APt*DoXdp|7CrY0P$k9o#iNVs;*=j;O^H)0?RHC`6Y&7~uy)svELAtR!jL?KtK1Z!)08cYkW}3^H+KglDL!3WxoH3sz(}Lc
G2J}$_2BXS8O2hpI`<`~gcPc>y6KF3U|3<TbQwDaY1S9dpFJ!!4t3rh%?`tDS~uiv_b%|p)AVB(AD~T%qv8-?^o$5^V^FkT4p&OZqrK!xmXF*r
badu0X*6*QGbZ|LFYwRy3&Cw4t>P#BJ_bV(hYU~eP}iTditTa@EH^uO(PkxFbi!L<4@u>_TGLP|LG-Wk$E!q-s1?^IJPdU0&>(JY26IV-gS0zr
W*19w{ZrY6Yt6Y_tY~~jbsu{(jFp*$OpyvU#YEqLg;18ZBLG;bva2;gI@C_3XC7wVmwYi_$x}>Y3E4o^{z8+Zkk-mpO!61z!yDW1N>vglifs@!
4WwY&x3*T7|2@XRmy8-)Z6tqZs#T@b83NoJ9>Fg+$R1T$vyU672k~x9d5V@N6h0ivZee7m?)6r76R;EEtOu&4G@XR<gv(Q1q!-i9@X{J`r-kOJ
r}4%^lvdfo+5vlS;%q#DR?98}4UOgMi%4g0t6G6u#%A5l4OI!&y&F$A+(_53puFlS*3GvHzH47yf4I9V<uaJ`P>bJimiNj7NNJG9aj+`1FfJ^o
ITQY_F%`5|N{hNhDGP?Jd2<pW&u*2d8o*>`Gw)9`*~(%IDR<zYYbjs?N~4;{9_;b}v?>#*24vrIa3_U@Ou<{i!r5x9hNaR@)d(ABG=$;~p#ofV
me(i*tt_H+H?=cgSTC^Jw0fh3Wy%m14v2ExvuYu&u-1$q#hY?QM=WUJ^~QldIgbGriF`DNDy0%lw_H}+j@*B@%s>dJ5d~ssJ5H*Z85*}z2`(*U
emb|{kt%FmqHYxfj)s_=HdRTM%Q#--P^~U0rqSzVUC%l%RR_96LYQ`c$*04pqBG+0QO}GSpDB^ls@uV5l-eHbr+49*5e{l?H(c(@(>b;`t?E&T
qya14Cy)U#dy8Qex2x+b%}BNg<?C>h>cH7DLvue0r0>OZdjXW@0V{>F%nllO?b3dg52|EmMe&p8bb?g?$nq?8z_hyX-OkNtX@+}=-2OLr@M^}x
9cm3LY%d)Id$o#g*v=O$J}p#7@aNuSJ@b;Rz)HB($qcEo=k|LIW{zP(E$&ytx}eV3XV;z>d0E>LNNhz&oRo*-qM}4u;F`Mk%N%N{Nk|6;^hB!@
C3MzaxxrchTSBx`bP*vx9BGPq8kt-v*8zMS-^&G;na`<Zr#W^e&1<nNH_MBGoeo%o+qG7e+0bz~3dgf>WtuVU>oMsJOyuMkqh_p>y1x1%UlWWp
Y`l1`)M=%0k#PC0b8ryto~1xKDwKm9q4=wuXLHdPuh{2zQ+vMlTCuV1-^oo4#x%2^0M5+Us0HJQ;<$#*h{e?0vXWywXN(S<ko5H2bk}1-S|ukt
GWmx27`eDZuZn=dk*>L)t$ZRJ@thI{iyaWJZG=*vB%;9@udK8t<UO-5zRYdPADBS<IePWrbf*zeI9e?<yZ$+T%acd)t&UJajZ49P1rOVwriJ|8
l4<Jjskd#<P4z<cEQ8ijlEBA7Db606?mmHK@sOJD7l>|_8?x~?WJi0Srh^p4&eBT092;npTd7oeHJw<=2l+CGy(3dmMy`bN-P`ge?-ra)Ns~jY
>Dwi7qtg(J8^Q{M*$(H^M9{4k_4f)yWA;Hdox=#=f^d;8DMI`@4Ti+_(OIR8nO|s%<)}^#+lVmAQHXUTP&RY#i!XmV_y7EA?%gZDe0cN1()N3M
kFopr(vS0Pmdp~ti44I{ikT&)hQW<yITC)Sn@J*Y8<kVdL?Tj@DiUpRNiSwKbA7~?vJq@F94INKb@=Xk+0aHo4$vs0!y@lFJ)&5;`}EGWe5g`Q
@jC2QxkaHTmHho+zPFx<5`q#5)<JfuBW!ofHc|TmJoFpDydxx1xqQy$Y?K>>m?38~*mOE3vN41J9m82~2yc%MEwU!R+WM6$_!J(uIs|2M;mI#P
?$=unT2zBqe&a(7?JZ;E-pRZ-Q+LIfSk;J9Xjs4m#I8)aL?VF0exPX_QvGN+9$x4glJb1(g~e=^8&OZj<tNyg@4k6WEA=5gWG(RbGltN1>Q*a-
_Kl7o*PgNT+LPtX<DKm@<BYGpL@uZoVk?&}=00;fmhK|qrBnf{<|Q)D#Kc&i0h?@n^M{=k&!v21^$$1YIqS*2P@{)auGvq3U5N6XeNSZS6eK4f
Ek0O#FdW1qSFW!Fxi{XQpLdCbrsKn!8I@25A-Fpk^G6X+JFxh33g{WJwo}{AEl*t5WNSoP7;HAt`D?qiZC{`b>>;8{p1KpGBr-S2VdVRVxITM2
&Yb5E=9gGB|40_y*Fsf-V7@E>ORwz&gWf=;vgb8M5QPc!M$-$?>b*iWT_k&LpdtSeuPxEYjh44<-+gEH%X@S{S^T!Xs`ES%Xqv3Cw@}QAthHa3
g5@3VeN2K$;28`%#1Y6<+;)|Jc&zd57xj3W1j;KKc~*7!2*-N%DPNcXD)WhljHtVCly4lcYF|84c&JvN`U}SoMA+3**Kn`m*gjj&H~Xd)|7l#j
{%?g^QfIJD(OF!wg85e;<uPfQ7>XivfWhyinwb_TX1*lR*p8hzQY=r$4)0@I?6r|&QJNyjC}-BAgm)M9#?=+pk=J!1Ktv`$hJ3Up=(_ytjVDX>
QcQcpdAkB3_W#fhIz>fPK(8ox2lM@hZDkdcR>~<m`38!6{Fcb>(R2`2#1UTQswj3LTb!a-b)he)+^3iLPn)G%4!lgP1S}g3A#Ua}vFUJo<bQqI
zOcqFsEjr~Fg#-tw7~P>N?5E*v22|>ZqyL<d1}5w7g_sYlx~;t#rakG!o~bnWW)kBHa1P8oU6B)D_Ipgw<7D3bPWp1=hw+gdte4J^NC9OS|U&9
&RrbL*&OPlP2+HbM<@DvgDr-PreLx>98OUw;Tw4rO#+FSo;(;GGfSkF1Weslaq^D%M}7GlaiNI8>%j|#Rj(jsI$q>(FK*O6_{GMJ`Q$HjqrZ3U
camoHJ8#8B_|-rC^CHuD0~o&a^odRRkV6DqDY8QXG+v2rWVahij<jB;pD;L4lZxQ;IKAvuTi7+mfz_8|$9}cS-$WPb<BOT@hHZSp_k^`qWFKao
?>v8N_4Q9~>}b+Hi7WROqi_1bjUNBMN-v&ouM6zxm5G&%oy*ea0utiWKwJmbrSvKRLCNJn&|;&ad`Y%C8GD2n2Q;ieqq8Ck%1qvV>Ggn@sWv+d
N@3R^^QfZPZ(-+lwZ#}(%;y5DMkay5Oew=8ZgmOxZ9W6Leoq&FvO`3<Qoz?G{%HIgg8nWZJ|<{lS#4vvnGAJ8r1I;+V_k+RX8vdwJgDiOoi?to
Dbj!15+$Y_gD;da`Pmoy$Z$?>DD{q%2hL3nkE_u<fboUQDoxfFC^vP{>-i^FojaLkY70TugJXGPZMl5wF~TUOTN7jGp?>D2OESPNOp$gSZjnhz
q|W>^5u965;OpA&d`I&4CneuF8`SmS<8MbDKhA%Jbr{1*=48%Q3gpaUgsVF~0G>KsW6C6XksXtEv1PZ)&zJQlaEV|-v+?rR!e>tIf}xuh0Xfo-
d{fYFR;zF)z5C#^m|;@)-_JEwFNa4@JcLL2;d0(b(89<@aX2D55a|0){1(;nZ@K5M9Q`(A8A|LD0+H3yaK(aqab(Y1h}Fwc9~lC(x;Fvl04)`%
)AraBeyQJ%YG17O*L9rQMh01Fa_iuZMjwLpSUOmF<;&eem&?z>b1PkmM16g^#P~Z>>|5aWqW7yWH?MyIynU22XkQi!7ZM&e4wRDLo=M&=nO*{i
`$#2Jc)d2C_?DqEGg<oj{?1{h0LhVCs#FZnRTWr=jdunPL?W*ne}8D1K+-Owk=^?O9)nrFocX8M(i!Z&puD+#b6(DHwY-T4RH<BYanlS`7%t|=
eI5M;N&s=KEGin`tl#=s?6VE(-v5v>g9Q%akCa?o1TMwV)!R!%UfO^y>6&~DuQb7Wz?ptqUNnob<?9T2WBkbi_TI-HTDm1K<}@IK++BGyxB8u9
;kJ&pQI0+cvb}4cqhH<ArU>@kMDWhaji<X5&kv((xs(TJSD|XTSOV&42rw%9HKUNF!D$ptdb-yu%lN4zXt(bNM~>Pjhf(JU7s(YLKF-OxRUAoJ
m}2oaXPECWuB_AW<R$a9`zCG1m*|bMC&2DOVcQHa>CNg|>9DP>=_}ziy{~lpk@qQHI{%o87W$+T3!X1kxcrHON8(tRr%h?xL3|6j^(pR+<rg2c
^Y^JxUEQt}U+!m2N;}ghtgh4_FTDFPH`zi8B7uU(YYIbGk{dg%N>htxc_oAkU+tuviD(2}hz{LuRr;HWe2i8W_drHQyVEhl90b7ha3o!d({V~z
-wVEf#e3yrUbjdTqW}Rnl8q^!iS*#W{Kn>ur`xUz3(#J!QZLZ9cC9M7OKx-U_|r`woo7lKX`NC4w}|R)I7_V66o$4={pj{rn@cXwqbN^JE+kwJ
GM<9oczrATW%`NO%cIsS4WzARfjSF^Xz%^>;@!EQJp9*RKFB?k>@C3Vn<;TA#k_KxpJyStSSi);?G>=KCo-N`#Ygf9$`_@ltE~3Zl_j_Hs~Zc^
maMRo#IXw0D#4)~ERxOQeTVqM(=EO?y}f>agB!k)qMIRbSS;;AK`tm4b}+Zz>8^gZjx1K-@(0+)oz-A*#HLi5RQ+6DMJ3}(STaK={usaZPl>gM
_@b{JuO?Hi1%Xuq>wt8*fy7d~&YCab^`jw|FYa2-Z#-W1h2oJXcz2sE?;bEpp@zD&7TZWwmP$>U9DwK!WnJ24CvR0+8&#jXtJ0VPA%W3Os>Q3D
{`Wrn+;i#r<N42U2Kv=!pIw~$Us3G|;><zwOH;A6`_%ShelDmhw8%|oV|AW4t`g~X%8_|p*MLlXfMq^rKRY@!rs(ey&h$=m8KP%G=a?AO*y=RW
8AZC&u)N6-${mU>9igS#+X2&J77oNoJGXyoO!a*CVM(o>trIND(PYWGxF(xYm-Q*=9@paa%g?fdMhP+^w}B$NAZn`Qy@eLu>@+~s3u@6~>27o9
ep{yl4;`g<DR-EnY^t{3y3M#6cqx1SP3M<PBB^p<vWdZ0#UI*x5ep4!v|75xF0Il~oF2*9zkzui%THXf#f`1oYupJ;I)0$JzdH(-s_@KL>+HTh
xE)P|_#OSUxpn%;A9!aytXBseY}24Z5c)N+5D7F0B@3-P)P5FeR3{28N3#AV_YmLmW{%?T#x8CDdG5ClesX^ElV8!D4^54y_m(~nV5oIcFHmMV
K_(;0M}AuNzMl!MHW#jV*5+dhaH46l^1JtSa7U?9jf7n(B$`h}mp{Dm_~MNS8Z9BL-6knn^^`xnII!iidl#O5nKPoX<%<uzzqlg2Q?qFuJ>zP_
v8kE2*|uSXMpXjqwK$X0F>0Mj^KwP|d^<^yvcvA$YkeLAKhmqL^17L<O2v3m)>rGz#0#~KhZarkn?A`Mn(~JQH}406zrL|}X|-?6xPMB+Ae9vl
!)ucI35kf12vkr@Q5`n$MrQXBf+2X|^?K4^)2V1IjA(Nd@(Huv#v4_M71qP2;Qf=<ibl`iXD6TQ48JJe3=ylpoqzA&7K0B~kW2>fByT+Oc-`?*
E5|2Tbf!jS)wn*7Z2Z31@@BqzymasS7cFPS3b%R&UgA7wE|p4~IS-a6NVt*tbmQ8)zghKVGXZo9j|Cn+3eLSxefm?rOu_Wk<1X6W73bxDK419L
eD@%2WLPU6=|3{2J~Sa2qRS0kc&m&*eYC1c%e~(GqpeU{*<PT4y<AbvMffeI+}JfFmvJN{<?|V(bqUNga2*N+z$2hZ#H%tTafnNB^@V7SJ_w!|
0sKQ8nu;R9rhyJ5tDf~@u`!r2*U0*Ve{IQxTbHh0PDj&h=1Qiy3AB-xvCflm5Ns12Sx8cNr4(CN-@g%D$a@ng8|_GQ4MjZV+p6uB86}nw>S)6%
(n(^~L@|8v^Ly-CawWd=L2iS`XxE@J%qPbA!C;^;_wlvmIQX<6dgKqP!Fn@Q&FnQA#bC4;&2~xyJQn85)bnCjY36FM@6isUmMjL^{1CkX>o`^u
J}6--+w2Y-QrI}BCX~>qfrOgi<qDR#&}`C~^{R;(?>l9HRAQDAB7nH<<$dwd7oH$&8JK4_OJtT8M|xA|MbSTJ!;6b`4#dx<ZwC%NT{6?7md#UA
?dwMsu)b5g=8@YF+c5n6%;vxgwdH#B)78|y-BKprc<Yqlg~`GUxTWKP(=RdyrWg1&_YdAl=%=ufnuhdtaEzHLrBmr*%@f(_;%>6I1#-(WQ5rlo
ar8ygVcOt{wQ}`$+Tx$}{Y<&Oqc4P<?sAo)yh~N8Ybqz}sC7e19ptVRpC6)+h|>lvq}OXl?KAS@18Q=eo4(*)O(<WH(Kz)rW|Lb(wX~d3u86`6
q|%`mxpBkU$INqnkSpDPpw}_oaafxh-N(M?IQ;cP3-Q~U*y0Q0JxxuX1GXw$Mvn{Fy%x<>buB?ACT%ZcdCvhXeB&+;#=ZXS9lzR>WJq6e-}=@2
k^{6{qid;tY^6l&neNscF*^ghnDc5|dRSl_iTCAMavE=3X`8#Z^W_qktr;D~Wo#%^ubs6%6{70ZiSdE&@Zb1b+g6$=yWowxe(%G*4w>%a@^EmE
#pu+jn%tgO3G75g0>T4}k4g8uFht{5RUHDUb5Gdj8EDuxS&>ARkz}_`MVj|zukE_ef3UOOy!LplgtB3#QLxKaPZ&~`Be4%MkFOv*dqX?Fxt($E
sJRF248#DE8B}y`rfTAQHh#TJuLcu|fJn60Uy*m^7dbdxm9HY@MjMy&X>_SlU{FiisDfKi<+19p(!^76)mn~(00b?TT+D-*6if%`APX(Vcuje=
LAd3|>wp^TGsyXH&ABNF<c(gCxV&7i6k4}GVtz2UclmeC30ZyEU@>c?d=Y6Iglz_=52;-*@d<(-Cz?AO5~^G`TiCr*cz-V^pET!U8bM7^l(1`@
9`n9VIZmTI3SE#b&+tuYvz0V+c$yMmm&+9`G>Haae!c?J%S|e=n_KpEoU27VkL<XDyQ}G3g)3b^#EW+%@x3ak6`;OxWZhF06iY2M<`e=#y#TUk
SbD@GDOPR0QcBt@;0;0p!;kaY8+V{s?8()uUu@64M|*U+0|GQ5zfGcWBchOaO04zy@G{mYC)=r@iQ|%*msbGNo#miaDP7H((SZjioDJf^qun@K
@o!34I*ELC6qa#;)_Oxn-ipD=FyZpmvAnnDegsrM#-a-t3k3KKkPqqwS&<?e=PTrzR?j!(rU?#JWH&2FI^@^#{S1MNqwsgAVxkq3@E9#+NyBGA
BrCH)`uw?Po+gV%P%s11I*Y$^XQMEetxi;1Wh&_g;>;SiBUaH+dL%`r+qEK%CF050&8SgjZt<35fBK(`AAAN@D<~dS=^7$EQ>5S#Vpt{+PQ20A
?1uL0X0BSy32m_p7%EN-O*fgWHS1yblxB@ZZ_;Wgj{%sZPapWUHUpJb0n<{bfF%f&lpkL#EN?0OOI}YnQcq_$Q}v72#dp>uH#^LBp}X?g;}X|^
Carax;e3Mp+YRy4YncL8Vc2zfzTVjJ1^vN4Uqx&u28J!%U_P?tab5j0ZT%87bM6hJm|x*(cwhPg*KZVW_(b8HQbGtdiurq)Af&=e<h~Jflub~6
nha02YNV|x`SO$PPZFsl)HiVa@W~&Z6>u`8Tqa5b7%WuMWQkLotQx(KL;xZU8FE|y{L342?*;E>pWOcK{JbnQHCR|*PkQnlNCArB78}Zts)3iL
yR8jxAoBkLP)h>@EdT%j2mk;8Apj6*u9^S;|NsC0|NjO66aaHFE^csn0RRvHKmh;%000004gmlF00000o9q|r8xYCJP{vTLo|0OeT%>NLpl*|9
qOPN$o|a!!Qk0k%pI?-c3KDlq%qdO<iWg@j7Ni3C8YUJxnmP)#3giQ>x)ps^m*kDDrQ`Ulf4?|o_2}+btL4eY*01OATN_T7x87ax-Rg1=n{_sy
q4k!ie^&dLZd-kmS#OoEu+ysZ|5U4WQD3br*Na<s>Zw{6?U1z&aJXwFeL=~(ZP`bwsow9bZoFWzUiMMgI)3_Tt7=0N>+ZFR)*f5=t<@QhS+UKz
Z{>PqgH?`)oHfhrCsvuv$E_R}zqGpW?X%UR&Md1t={;7f^0!+}b((2q$Fa$3<AHZpTfZ_|7k%QgUcFY=+VS;QD*#YS0|YGq000O8001EX*fUrZ
|NsC0|NsC01^^TQVlpmnaCrd$5CA{{00000000mH00000005ip7wQ`j$;eQ~P_3SlTAW;@Zl$1ZlV+l>qoAIaUsO_*m=~X4l#&V(cT3DEP6dh=
XCxM+0{I#y7CM?b3bhL41FkANWBY(zJoc5h7514dc(U*1Q<?pnkF(luW7xWHQiGtq&bDWJrsUnW`?i0N-OeU1`y-d5?Rs`@-j~P!W8YM@4g2@<
hV1vbQf@bYSGxU%nO^%hwI<kIkXyTN&v#2ZK3Bf|Z6+%Ab5H2odouXiTRSM)PrWa^-^EF8ze<yU{jGa%?b5G??H8JS%kF2ybGzWc*!>3-PTDcd
4YB{+?Pkwieb4TLiNW3*@)!47mPOlJd{N#Xl5%<PhPAx*u2;J3>o4Zo0{~D<0|YGq000O8001EXlOa6c|NsC0|NsC01^^TQcQY<-aCrd$5CDK|
00000000$a00000005M?=eHx*dFG2$1r&1588|pNI60rr-KU$~&CpGX6iG?8EXlMqnk#uU*PfYmXW92^wLMq%%q&Z`EMHnwAZb#}>~40>eR7UC
2nRXmP$(1%KmjP!?fDaCul;4eANJa7ujhTA=l9Q-U%&LqH>s5WLiwxSKl}b)zV#QqM~%II{qIM62aLTx_{m@Vr@#2#fB4Q%{^HNR|G(<zzxU(6
{Qk50U;glW|MC0J&i1K^0prBXfN}iU?i(=v-^Ty##a1%#N~Y$_i<x9`E?Qcl>8@@0=GNLl4KYe7?Iv=yg96-!301BIM=MZQEQG26m%;+u`MNmT
j3`aF{d?K&g6_M0-&EtHXIx@s!bYz=VY+CkpbiKFTt3WnFbVoG9=5UaaWS_gv6Mdj;L20aSCDkErcp!mum)M(``tf;=C4-kt6VTTJjg%tEq^oe
cJKa2Hoy}pe~Irsl$H|U?%UYf)37`>W#jdKL;fePaWqt(UWuOOWwrvw><eYHbuWsNxQuLb2!BcxUg95mTAPv69?Lh=c=-V|%I;N7l#mCA9Bb~5
?zUH1>fgFx%A=)+)It$XOQMndqkC~r%bN;97@K}UrKjXpknUFrK3h;})w$fdE$pkX4ByPMMmCwhdjuI=D6bTvW+<rml)gQs!PD~Gx&G0Ko`Lj!
^ijdRj7i+s!zE&Mhm)_cPG1;1ez{L6R}7z*_Px^bBewhiN32XeovKu+PD&_{Sd7!f%z>ZqWu&wIpz3`r3}xb-bW`6_h*Mxsw*m<;9i>kkL%AJF
m#x-q9BRf+28!nWs729B!0BuWXCJicF%o5ETup+D3#BTS&Cn~{3m3eB{N4`7-s=eSUz`O|f!2FrbnhGzpW<p`6=P;WmqI!G)?lh4QAdW`EYGAw
x)CPs!o1GoL<ViBn5aP#HeqSusEI0!ZN|EvZS8!ywOT+@FcM%;w-rG@P*X=Dyeq%lyZ+I}7Y{R)2<C3#=n8G>nEdtr)})H6X|^GD&D!D?L(DI{
Z2+oK2nJ8kjh5uoGhffrjufJO1`2zl$7nEsN*dFw5(`ODf3bzC0AHa~#Wc9lELIL(!vP5qs@J$}Z>{*Rsd!X^;<c6%Jla>>r_fiuWYV8%0LtDw
xmL1dGgF1l^z;zrE7G>><q2T*=^2e=bP}e8<Q3RSVP4b?@R6yEry*&YsX4Q2F)rct2+@*~12u}tF-1+IC7^CF;UBFEMEyq123v|0-~m3=#h<2l
EF(3RVk)=upn%HyWHq_#?MBx-jRlvk4Ui21VBt$fnT=lfYA@e4fR;|N@7+U*CMo9FiiMKR)H0eO#z}Lulv8nH-}&0??w8wPeqDRy(#n(2<3Jc-
BcY8eT!#JqHC2{pwvXBybY_jHK%ySDKRD8S3U37o0`P_LZc$3q6Uppuc)78AZ41U|d=A&=rtTvGL(e!J?(n-B{lwtcUY<njf)*;r50h5HPptx)
NDjAfWOAuNgwkpeei{&;=~A+rOAv%6>tG%bfb<fRxylCfwPJl%&PX&tq>zz9foLq><cp3?F2`z%Ydbhwlin#N_>`@f+w{6#K+|~0Q(JB{pQiX2
rX<OgN@`j<mr%1s68?kizI5hnK_dqcD@hadotR`P%ePY1MXVFn)oBqh?S<7m(R{f~1sK(0GpXUagsikluxt9W)m2l!s9GdYSRw{HJa!7w_VucD
wki!IT8La>DW=4QI^R#`qBStrWh+hEc{)8(luh)}noUQYW=*eVORNMe<nm3-ls`{&YsUwMp}jRUf3PU1r0w}_&lh`?=WE_WPM)kU(>O`Wt90UQ
&;0A~{jp%+1ruAhJ<mDdS?N;JnP&tqnx|hR@lyK(;!pmMOFs&Aq*2`F)M&PHe;r*+>42U652Q4pC!HRBR9O6nS4TEqzZH40Ai)2V0v-wNTB@a}
dnBDwV-37icn+%zo)-zI3zYVH;{s#+G$3z-<AzL^T?v)$l;_vAg*~cB>F`yjUmVIlcX#pAE1?MkYvy+K0^?|Zlo7a!ALG?Z<-xi<IUUT79e~)!
TbW0qAN0anMs<rd!>~+Fjyeu0>)wLox=Nf<mDK6q&g@5W4?n^>gDYUmwE;>}wH(smK2td?n=?)(juX_#=X^XnStCpkTeuTrm9$5h6;B3rMcKnW
e>D+*eLKV+0jaJ}yVt5LSxZt_v5tI$>x+be$>WwIm`*4J*@ha!<W5XK-MP@T{bwmxHBit|;I3MI(ja=Hcg*lkgyR{NvU1Cl6fSL}6J97NJxiio
1NPvb)vy(Gw%&h<f?=CMbCnKB)u$y(nz@}BRvT`0bM5xr1e7;GAPdf=VJ}!}xF5z41_NMG{VS^w4FgG5B9=1^Q2S+++`ZdowNWY8a2ahSm1l@K
_ikM2Bva{KjsHeSTRV%w)D994Q){g_82q9lkvC*i**XY~a8#ByQzt!&P=QKH1ZRK@#)!1I-gpSB08B{jKERE68V!}gWi5&IaB;l?<zZd1S}kbG
XmkkUlR)uFiATpoNf<-;x;&rj2h&ZtyaO`I-Fonl&ZfW(-LjLfWZSD`He3db`UWByTyW+XRFxYR#kp;Wh@veVW0vJ;MM1Gt81y6J_E3+7%Ts2{
tmQ1R*G?+10t2n(%LKPjM;d}qlmrC?t<Dz-yJQ`#K;(mKw*-}{xg_B-X*C8-R%;fij8^yA51J1<;zWj)s#gN(-8SEbQ-sABh6$<Vq97LVYq(Ox
t!pBUEX=NB73cDvAWOG0hXf#7-zhNp)JjwmrdmOS*=6qY71l;nMCm{sfw5bnR(;8#UaCm<=}>WAk}|<}X}O4L)w@>;hUlNHYWX>S#YrY{{pw-u
Hx&-mpaEP^2+?gb^!<1%lO4#`W}jy&8~5a{IQRW%sl<Q0WKih{xZvN|)^zJVmIQPNA3q(Tq^ZnugdvLWD%`Atx+1;7&X!DM2%%Ke30Kx~YUJvC
ccXSPodt%ntYU-ua4S&}B=^gr)dT54nW31fb4$1S_GrRvasPnAKA?K8$m$uY(&hfmYQeXptI`F6;WH8XUTLKrit`p9GM^hPR$Gsh{<_@u;vb*1
oft`ubF58qchXLBKXis4<k`@P0wgN&XB1t9e7PcMoC_TGpc*SfLGPPD4j({hrzY$X`}0f9t}>c!7@kO~z!^_YRIu45q{7Q1qb<MxrcZVU=W`kf
Aezu+9Gq7CkIzSb@CM`cX)#qp9Ug&3%xnp-eQYQ)S!@u=a2xSY#f0RRlPKf8YQ~iQK+kyx&Pba;KN)jG4jHzJ+I_Vt?WrG=E=~)uBT>b{wdVb|
6Q?Fl_Jxf^1tfWmUOl^q#4-K9d{}TD7SqJM4*K=q<Y`JBf3W0hgih1_39ffwj2cfFmXmbmPdmZ)Lnu<De^ZEFCzqO&T^0K6|F?8}=lu^qZeFGC
_*zYsUMM_teR&Eu-?qFU-ql~@S&Pp1;$c2G#N$*P6@!NETK=ew?y>L{PDV@|Ajs#DOyf3_=j6(77GD05E&_)E-SP6L<~Kqw4LEJ;dvWbx$9GWb
A;$=+Kp>v)4tAOwiBedaHIkOlr|;inM@G$gu5V43G>x;`_?A!5eKL8=d_PDFYw7=2ycEQ2$vTfuaVDPFtxwjIzVqk!4u<3HR>Sp>VQ5w}22@!S
09h*Cx4k#pk#W6WY^Rx%A$pH+kA(B-`#yjARr&sE0&bQP`Gn-mbx{}`>#YG#Kk_tNnkc2kM7GKYoYD(<t);<l4U8IaCc_3pGDoQ?<0Am-p}qjF
)%~?}&0wR(T_Al)eU%7$1WNChhI6u=m88ly#JC8B+Cs5sW9I2nL((k|LT;uxvw}w+cYp!yfapLoduE`It+BM&RtBQU6?$bTqKIXi^|VYyad9?^
$ojx`jNC}PRhRt;pr;qN!5T2`x*xjMusLg^E$9YM`u0}`c}4q(m7_EXIS{_n=9QR28EYdSyDp(&XNGcbTD$gU+YtJ^yH}ffx^`j2s1y{h(*nPv
^4r6l)MR*lw9{+O0m4!yDeehF%1ZyS+V29Z8_JCYPoJtbnU7PuSK-GbaQ}1;u@Tg9YE#5$jVj8+%!a0pnD*UiJ6PPZ2<z#RD}SCae@jsEM(W&1
RPeJzhv2M2blh>SN2zE5U4rG~YVMf#S9%v++H}v%O&)XiT5D^+@peX85yO4T$V;s&^HHrM#O4N+aHqzMix~!CY)9mSe*{nT?on6|!{wWj%hePe
XODM#%sX)7ne+Q9r9%q$wEX5VYCtM2n)?qO#?0elBduB`;D<cz=}v64racx{kCsHIz#}J_AnkPj3SSt-h)6xthcWw$$l83GlZLEWO;a@ectm;?
q?VLe!;KyoE44z{PV0ZEX2ehQB=X|Sfk>t7EjC&WW<fBJE3w(yt{m^fyiU)&O8x2G5FyR5CQdYCR}M<TYIn*}e(aG;`K4iWRxp=3!TIbXmVkfB
3>X)Hn4OYPaQS`Re@%QGBcjLh_XZZzo8|cUfL30}%5tS0*rn;v6?NQS3Ue!>+IhJYD+?YtlM+^Ce0Jtxl!0fMVn(6TL5uk&OC#PeWZD@0YYKYc
HtNq&O0A8)mlgYrdfGn<+H0I(GUGV+?yZf@oR=jJt?c=Du{OcZ*PEUjg=BK}#Q*s6v8VoMy9M}i8zrSMRjnS?(A{puBi50_B|oJEMaFunk7E^j
B(l2`>8Cb|pWW?{e7SKgnYoq8!zpIP&l$>!A0-FNfqWUVJOjx%F3|WI4-yD1$mL|bhf@RjVh;c2YfB;d)*(VtU0vNADUi@;duj5p%Y{z&+M{8-
AlB8unQHGb31@;UbAW|(4AKm%?Q4a4Bq!ANDL=WUg3Ft3$~~2t0SwrJ2YVHeB?U3F`gZ&Vrkv`*6P53ox>f^KMt!5Q*0z<pd<Vb6ghfHrGzL@X
o75F=%u|l6P&cZlu8^Hy0@S-9pi*tN!#Pg7#<U`8ecCv;S7mQva$>bGj3n3cS%ENNj@@JR1k#;uUEwRI9&YACp?GHLz$L2RZ5ImK+wbDOs_1o@
%_{En+2zS>6Ufm`r4rkTk^x4}sVF&p$P?P3tMpQ-)uURmi(<=jcQXaJxYa3AfD)$aIRLYr==^-ezoq!>bLZYNbK#KY+DN&c(vwRg^*#zI7hZ0b
JWJ#z#m(-9Se&ka#h;W5&xMyNJcSoyB^qF$(p^q@OEGsj0_;AaN@3}-A+_4dyYiqE3$Al&;Bv^CaEfWLZu6aR^obzsQ}U{`#D_9Vqknz{+}Yt>
-=N1CJ4|U)1Eb;?mGuJh>MPOLxX>}7a%#N(f}!%mf$X>KPdW5pwH&9?L8+9Z)eB0r+RMz~WqZURt<NnKt_Q1+B0QMMimVa2eE};AS&X$2?GloA
O6C)BA1acmzfLdrSNcrT%+47pS6qERo_t8`?nWQebUlP0NCo?h(;Ws97&PnqjBFW~MS;bm%IZsLI$eu)T4D)jz}`0!pZa$!$^>87J2P{VZT|u9
<UsI8Z`4dS0ouMm<ON88^jA}h0yJp$ZfZe>&VZO_2Syi5Kqh%MTzuKCH?Jq<*NVzG_ZwC0E#}lW`bq=V9kCWyROA*99cM*_i*>d$1?8FvZEv5k
2Y&|plY%p^)|m<j1h`f{O$+OKKl#Tb4VdB_KRL>-%UJ#jize$s6z00l#uu(7+c~~F%izV^<zO?5bk9ZV^knTskD);D83N`3Pb$*G8b@ukzXpiw
B*7tU9C`^97+DgvNIyHJGo0&t;hW)N7ZUiL8y{*O^g=t6H1kingZ+YjSze$TuSQR{{c`hUF|w(4L@cv>iz=!kwz#2rXW(Y=A8#-G;ZVQ+2V(cO
x_oP7ApiuD(h6QH-YxY1mSat=XZRVS^(+S)An4MQv{g6sC|9`U%`V=;dc7I(9!gL8>CH~(T5|XC4ZlF{lQUM#on4%^*Q%kaG>LG%#D18Xt_X;f
y48RrAkL*ojZBq6cJIqG=oJUFM`3G0k=l)mWCz-lHnKUhupsK$2T-4*LTMSRg+f}KE22tjD8ZF&%zAD{{m*9Hepm5|x2|lXLEgeYPPX@kByE1*
hKZdFinnSVvce*1T_3Wuk$-xhfy6hD{&))(N9(Bmw027?{UjTw4WA`Ys^9Mu;$=qn-g9rt`D}S47H4qtt-UP?P>$`~W_5b^J7P|UKp|zDk@TZJ
1-f&h4k%k0FnW)`R+#3d3qW?=;kyN+b&9)bKJhD$LUCl|LF3qsk6lPMLV7}n9eR3<UZWyOxJqHO_si^LRA_WG2$B;i9#+V8WR@++h8?3lpkmmW
R&tZ~&k&nq=lkoEhZ0*?I%ukBqEbmHZ|G2)c{I7qc5q17SM0S<l-#bhndc`S&lveV(kBB)35iW;U^hsJao;71N9hsR-)Vy0+Yi{m{q7X2kq$6L
v56523=^zku)oV6vA(R}ixiV$NsY>;3LnmI#TX0)H}r3Je#_3`Qi=TSyPj%?EAOfc?gPq<oIMQ9b$m4DvK&<5nj(kyB+fvt?ENj5FeuT3*!<^%
s-lh}DJoJLA{7g@2zpE|7`~(!YBy?{Rs$Dw0%fKI_?(~|tQ^ia#74c9Sey?`Q#^LlW-jnggT1hk+2SCZx-1o7v=v<Hz*ti&2hXbvT#*27t1_`h
cg)!B(3dfUC89V$K`bUG8@qBwf?N7EmshA@;#4+xq+deocJ?Z9_hDeI5ZjjBf&AE@R?DoqdCl``$>3L4<9xP6ZWU&$YpB7%?vr-JO`9Ci@D-+x
zlbVYKJ4KicI8%t6vAQe6Ep9qnV8a382;SKYB0IEe2qTHlaEUb9k^r$P`l*DqibOiD-TqPk+g_lXPZVG;T#$3VUk><w8K;P9IMgMgZrSVt3tA1
XssZ!3$4+x)ZLnns0|V%h_Z}ybs5LJM3dO-2)98bs%%zgaQf6?P>8@tJYTM-zxRXZ`$#D*x!&824brNH3+Sh)B%3yS(tKaH6ryJj1*~|qo+1^%
=(ze+_WbEfy^bGlp72Yg><gzxA3IH>RTWRxSETnbj*uDIct3L#p=WXs2?SACe|Cj=5`qZoz%-vFr(_LKi4&zbOmzjX2{a#PBT`i+NA9h5jD|r<
+m7~}OSx4Xic~RS`Ycu3s{+ovub$7XUHSRJy<fREqZt96!8O#ex`r|a4ZOLFdKD6faqQI}y!rh{e8uTE{=A*-y7;o1<~x{GgR7DyJ;|B029?mP
GTW;VfE2zCD|-(@+p&aSApL5gy~`h8O);rzVym&c2PtAwsO!3W_&@%EV(pO+WYIw|u|`Yk6=BW=U27sBAIAs!-}&dHs-^(@zq@kxzBj{V6i*-y
sm(y9Ro(VWy|8%KJd|?0^hT%R#I{yo$C=9d!Qr(l9b<qh<!XlYWx9glP(Xtg-MCQ|zqYq{J9YaLM9r26Y&>Zjrv`$uLDtlN$;3L#_hV8`VrOnX
-(6#Hbz~Ca7piIl<M>JCnd4N4k{Hra$i4S;mAUD5vL+G_9|x_f*8Rj`VUsRLTnnxMjK!#kvmDR$De^D>Ddpu$G8%VL7hxHkKzlAR-=4d2f0s@o
@}}g4Qj_q~wyxg%;_>4>=UP7cm|w!DbVx1IWpC=}q0Z9H_`zybDyA5uZHLm^^tCXu2I=K2T7E*u=F52mxVDOH`CM7!q_Nk^eVwDDl|BmYZEhbd
71^0KPf3$7H$VH$;^ODOcHJ5n(LDL$li%N%$CEkN?Q5%FM(u+%kpX(Sr36|<X=0NnY<8+Sy`E3A@~QmjXC(JaH%{S7M0T2GuyvGId~kTHS!bCU
s@GpIzxv|oYId`nNaYT$2Yk?8cfXeQL-A$*s(Z0onNXHY(!8>nYs}B(Q}Ksz^w>DhE3@rEYW9Fw&|<4O<=Gk9X{FdC5Su5mua69W=hAa_P-@cX
$cAWg!t%nOn@3(!UOFQ9I%vOWGA5obh3;Sd^|f~xDb7kHu<!^yeWLTmcZ}bASvjev9)U)utbIB`-}yfKr4f_#OwZ)R8(s6r$z!kfD!9)P@auX+
y6-yxc|DGyc7@Yt>ete0z&%ta1lo&**uTZW+#P)njXyQP`OcA!f%Du*gDT*9(k^%qYhFCsX%#rrg{p~t&T8etLnau}CF;nEjFm84JpVQI*r>2)
WVamkr+iL#a4pf)>8fGQ0cv|O-#%Yxn(^Y<C%5p&t5HH`*gbP1KKe%pQNj#xJRKQ5|L><A=WVv>EDrB2)R>WN6~u32mYt57)2Vlz^ss*5*nm-V
SUE~I`{7O_n^qOmU(34RaIVR~q$_+cwCbu#8=^`bp>R_sbEFmEi$~Spe&c&Rr>6QZ&@TM6LREpb0@oeT2m$s6$~Rf7$&CnVWnX@60M>SH)tc@g
?zE_>npsSEk}H}}7+>!@DT*z6?>?PImrwRTC-v@Oj6Fom;Rwye6uji|IX%Jnf~$1%@zRIy9lrbX!!NdCPk-azd&e~0drtmzP>}eE&^QI0Iz9A%
+MqM3O?7O)^2yUES1Hk}>jhVrT0jk8sDP(4VUIr<9ytMAu$Y<Ku1!zJi{07GEI|UI6D7$*yjpN?$=h;3yy4#rE!GAv$yvk-*S}S_zqPVcC~&;`
V}oEB*bGw`^l1$%Ez=g|FLt*Vqtt4wp|MOU?#@-DxenxZMhw~2nHgds<ja@|(RtBHy`xhXZ9kytE!I{}fE4PYf!S(~rcSU}VlIPzX#Jiw@wDvY
^^&V~cA*~K#7w{Zr(C>oP=Om`0*4}Tq(3Zj9NP%S4dO-PtoRepW2FYI|HLH6_F0K)&)_Jl!l^MChlbZ1>8u-CkJzOslf_XL#l<E<Nx<igD5EjA
fQim>B)ay$)C$K{^AIa;kt<Z0J@&o(&cIw*21!M~&jq>Ju33L#vN-o7lUREB+hR>)wd0)&ZR?|3`=YW_dZeGJYk-+N@90lUI(`A$&NOyTpE@m<
+SBVP<>*A6IpqIM7?VWI4jjBRnM5=E;X3#EL7P0E?g|ffYR<!q$o=b6<H=|kORXGq2E{0&zg|+f{ytvo7yzX=-DAy0zxwJyVqapP{+g+uA%V6Z
Wzt`dr?pu6S7|Wyi_S=9uD!GiET0qcx~c8Bk#+#(kMCeRC7SNHGK=WFFD+>m*TSFvoWJpL<&DpO^B=|<0*&6M5;z}+bEx<7(?ttsJsQV%q2Bb~
+YVVV+dOc@nPJ&qvE2Li%u`$(&YWV(XRLa5CzF#_%T59P{T+w<Mlf@{{40W^kq=Wo(f`>%&99n}Eah(S#_!Z_8xX-+_Wvh$tnZ<t{do7~z*p~W
5RHVI;N;*3qWQ<%<*~IwswGI|FV<>;^va(zLy>b$5oq4}5GF3##RGg`TYK9?Ed|eg^GZ0kcmMu@ar_|i$)zpC#j*YhOWf`dMd{P0&40MzhgM`1
<t@XVcXEj#p}S-2XWrT2B6qh=^Qxf$y9va<Qr`dDQHu17J8TBKMbVu3iZ(d`o&O<c>xPSWOZCPXs=Ak%bcc&zW<{30c{hHuC&60V8ll7P86kO?
7W7?sX(ax;kE)^19^d?aY5C`e`poip?jT!lj(z0G$%DR3_J7`^-Z9cz{|s`vtoFe2XQ#LqrDuU2!3v<sRz)js@BQ*%V~1Du(<sSG)@;NdI6<Wx
Rr1{s9|ET0t6{~TQZ$#IBMujKG#o!q`e^Z=H#@CE$4?EM`{S0^L;r%4yMTAdo0U(P#sc|&Djk2Fv>Wu@ssGH80C!hXB3lT5nQ`Z;>kv)cS@cHo
yBWJq2lTtP&{W{_FDv)b4{ie^N_PK$#hknO)$5|+2ODB2o4A&s&EZjC=jp!W1;=W$(SKPh$WBV4!g8<9(oVs>VB8yUnUCTNu47_}P(R!YAEemT
ijB-xy!SN&5zAZaUtA9zaWLj2tM2@*ZPs{Jn%rj;rrK>9i3S#kh<m$gD(z!qosv0?nS#n;i${s-8rVQXB*5KktU}VHVb+8%ER<-ph{}3@NT7H$
z^a|MY==ByM6N`<k8bR=w+m63{T%A^^cGHxw+1-JvyG-fQ7E=bMJbC=>tD!hMrr+u7FST*m=8v?oG<-CAzPu`(R~BDy@s=-5ti~2u^M=Vj+PCz
LRVGR*&YV!TQ@?2Qls}2P2F`~9Om^(5k0e}7hhzR36AqxDqrU}A%3SVF*B+aBw9`~F%uB2OAE4GcpJmIn2u<s^A)_wtEMK#O;#)2?rYgQ)?U0!
t(*GwQeh(3ZuW4^)o?>b>w;?IFjyO{wb(RDmD=!>^PR}&!N|Rb+<PC=$QG+ZpX?I{W37X)9tZyLA*BR{BPCu9+K+fh_rlihZUGlQet6@n&)=0W
%XOd*1rF(HgxNKXB0{X(>Xv9wx?j}F9UgeA_1z+)g&lCjSa!JE3|5JRFF0n=fc1)&%^eo#dk1W6VK0khcMyawGG=wEw#uyO2t;L8ZtGSvo}yBc
xl}S3h}TI0=<QdUrqNWrakxo$h19~cY(^iH7?XQw5)laTxiM8wwN688tqzTYC-Q)zW2GaqNP6suUT-an{SiHpqKmT4LR^T_v@|X~;m5mW1>L4(
)|f1l4Ft?hOo#aL!rrYiy}XE4-N8;Ip3l~#6Jj>Eg7ACeS9hNL<_}BPt~>)b75|tVLKIw#p`@}T)ORJ`wJ!NYt5KtQNZt|W4VLg^OH23FWP$Pa
qF4s+htsU%nVUxu)j9!AL$}3@m$Jsq;a%(dA&20T<5h6Z1vT^8tSo7AgCo^oeyjQh{AH_<d>MbT;iN8$tAj`VVkMHmdALUqOw;RIvzWX0X5xrh
WK1k8>RU4dAbwgP3coTARoa<M_bsHX5CED5*HLgJZPs(hN{?j6LwR5tf%Xze4=>nX%j0o#pH3C=Wrg~@Vxi5kviP1#`-$t;7=;Ss&4U<WE+*v6
=-tLB8BeSQk<`vZL6NFCvyF;smCV5%v1)rsgl!e9BT#&hl90j-amJ#UC)V?4k#!JDFo(TM?5StLW%ABR{mN44%Wj=6zk;ck`FbqKSWd6)w^okQ
U|*DmL9xLice-#RY~#>vr*!S{J_z@7t)PKFQlfVh6^A*%*p~~#c@|HFN`2it-_UL}I%i6MN1<&$*cu5;i6l1q7bS6ZCEU5^squU^<KY}jl|~x+
T=g`!BCF`|`4RZ=`EKI6YII&W?6!R;oG8G~4qGvMSUtAEKZ$GKNWJ#cisfv``sQf~tIxSToMNI!UI}sSYRtf?+zD0)jy4sIlU0!|i#A%A$}K=q
Dq1H8`3`D}5YlB_<GX98Top+5QWBYMZ4zVH6Kmq_(X#I%`1nNd?jVgpV4|+~U<k(fxQ)YZaY~W{h9q4Tl(2fKnyWRX$LQ>Wz!1rg<y~lwVxe(5
0t&H@^73^i4q&`{!BVhdQ3YB<e+;lrR;c|vT#V;A$NXz+)U1h-A8F4qn+5FPiH&5gEmAjD`ucPF488AdKagCnd<m<b`A5i;R0o^_{E?NCD(~ns
kqaqe7_VOLtkdzRBqi!yWjb>HaH!s}jY#kpMx+zxc5D6q8xZ{<RYz78aEbqguODHa&ge!3i&pyXTgUl^x%bY;Z-0MMqD;CdAWc9W07<~mrhsN>
uysXR@fgHReBko^((JoiDlMi#%V1@hP<U1qd$%s<rBo`O-fh-P5SM3gIH0~>1-08Ca<I^v-+s6_R}t`R7@i_QO7`-IZpjV7eZ<J+X85&N1yc#K
=n`pcjK2yf7q^QCRG*Hve8-1NS>$ViW+&fw<`<s74KXO;vQdz-r6~FJ7*_qRHt|~V0s9SB^25keU%WfK%=)w3M?1c8wV`seQQe*!pbW&QK&PW4
SC$uUB+@>=$SB5sz}l`ineD~PnZ24rYQ1-_RObac!+8Q5_-=v(ws@yc-Gn~w$vuu9F#}KMI9LMok+k@<w9zOiCk)o)i;wR%#we+CjE3X^H7@rb
nN2yVf_~|pbZPNMXQ}@%7k&JU3rtVqbBj~ew15VOK63Q!??bj+p}qkWb<g9Tg)8iV<_|=4HnG1@Zj!0&iL*1RyNinvJ}N%bPkiJ3a*=J<tnaNY
LdBzz#;@K7X@G8Bv^jmwi*?7Q`bQZjrcNCJd<D1#145OTey;FpH!Naw)D9n`x?RpwmYtpAk9AqR$W)s1=s)0v#zc$umx&}Tetdm1c0Y8zzn^Q@
Z0jixDkcVH>hzlxRd5p-NunZogCeg$(L)gXQs8_Fu;~$KrCQzU&MZOw!D$QSI1iC~QE5&w<^qS4lIUi{I~60ReVyqe`=uY2#r0z@x3~ByX7x_;
c!!F%yj`PQD^loUZt^?i<1qQC@&S;!k`DkPjBm-XH9rF415dw{-<t!<thhfI6tfUv8)_SpX&Z&=Mw;1Nxs<Jp@S6zWuxY<g3ISP2Azh&MamN(c
86Im8%e4>U(nPq@s={pw1K<Pq;1yADNxpT;3JfsS*v8`sTUe@u@UTr%8U|_V6d|p9YRlP3ps?HCeA28GjKi%8?e@;}7oC?2Ea}~uZ$09Cn_eu4
Fi}16qF>eipaHE9Iy(78A|%60N3&%wP6rbO6yaoL-AtSMbY02dGe@hm*Jd?`V((YAc7>1eV?kz@HHBCdgM&;>`oP$rG{PR>Akh)UBY<D5ITR?W
?8pkIemFGEnlAUAp@?fJ5?1NFU@zlag`;nIqx_-%O_<?M4zZJG25?8igK*MAqbEoBpR?S*QL?=Xtwm>|`89>d)ejyLssW=)>vl2_v7Y@ku%*Gq
l1{HUd&1ge)Wn}s7zcmqp)gh!X^fPx#m1Q*Qk890!C3dbuoUNfN(5rJuDVU|X^L18Tf)jZw0ta8{pR0?raz+INBw*vGg8kh0>e@^{xRMCuUSJi
&he&OyEJj51KoVsSt_N0CEpL*;<M;3MbCaz7MJ~cQ;zTZu%4h{5zh8VHaAVF=F!%V6^~y?E=;ZBmm(-Ld}s4_jv#GBathCNDk?tM=u2Fcbnbn<
!=@18UyQU=Y)A&5@ihMkj^v2itYdK|ur0|p?egg@sqB7-b~)LpWt-NaK7`Su!6cBiHmhZZxpPBZ6qwb1z-tFeUS1*a=OL=<QR56XS?HeUiTL!Q
v4#lURkzR4II8AI<ByJd<Wxn}uH90z^&>;Q0}>ig83LGUD~ClRK0U|CKPS$j^}UzDgqT@5QJhHi97axvnZcRXK3NOQY*KcGqTCUd-9vfPsW#?-
h^2b)rsP>VxpC#8_eBMMs>%|_L0KI2-lIwj%^T%hKI?}wAVy0BYkkUqytO`1YK^c6CemUi$#M08g+@H3ynIH@u@CgqMwFRvNXkH4`7}Yl#m`lq
6UEEr(`Wcx$$0l6+|3&o>eTBg-n&-z+V}#Bex3APOsuNQ$<6jFSMb;Gg0maEZxmR6VpN~J?mST}%p#JvUfqPhNjIK4Gh9=#(cc#xck??jsJ)~A
*5FYgk0D)33^%u@G)glJT4Utsj)}tP)~YOAqi+ogQtao2lo(Dj5`M1b_@Y+58uw!IjE`~DnPiJOc`}+g;=@IjoqL%l&Tk!IdZ8UZSlw%C99wa*
0kXcRlJ`o5a>!y%_up$8c5Vp-g6fQT+X6H>g4Xgn=T{i=o9&E(9kaZeg6tx&RuBo0)u@0t2$0-GrJVcZg8}FPf66gn)J@nKH0m=4rokK)N|l|D
$gEMp*JjPHvPFa3$^IF8v{uT<5BWMFZ--Rl0!2k4S-JllFK5))@2f}uhM^&f<eM~`StBt`^0Y&L-P5uNd~_bC$}n)4=Th%n-@D;kUd}lIFN>CM
_Qdy6oIa|7X_%QV17hGslVq|@eXgb)I-!+cZjD(+j=k3R>UWFk*E^&N3sHK<raP^eLS#9JpS18*TCsZ1dx+}d=BD?BcuKhyi4}`Q<E-x3iEOsb
fzNt=f$m<*@wNK!A_8O;s+>*}#>eT_7vG#bGdnYV=?DJa=j8&(mRU2jaWDo9f{@FuXJCCsnfAHMmu4?=wBIGnY_(RUR`yx{<?sGR1_@=le@Cwo
{bNI<O}($1OrPeibRZ@2wt`D*#!RP75eC9#PzlY;&t@_(Zk1{rpqj%7Cr5?o>WtAYaeRkHQYkH_hBCfIe6`Q>5Ot+qdr_+5h;(NQ;lH&W->0%y
n)T#7C+4Hp`k1=oH8V%k0Tm+Mpu9ABsssPJ)5C?u=eTzC_@9aj`g=CGt_BmWLiD?TWIy)Sb7y}1)5{m8-uRP0edYX5rs$9KZ6<)Ij|NtU1XY7U
l4K&sjy5gNADK?s*^6a6JN^A{>7Tna=y>fSvo&H<S|)`cc%)B$<P>jW_}X*&Tc&E-?CDy0bPFRTiWvuO0vUTkA#JOaQUc?%2ZzgBFYg}wvHmK-
p+Yh#S7|VptHZBQCq{fFi7<P%Q@zlOs@uhBph%%eE9ZMMwUeTJa0`ojO718~;r3Kz2BoNvlly4A;X5e~QA#0|^g$%C21->Oc#Kx3OERW{tJYXc
dTA^l#f0|1eo)T1!pVhbW!gR|Ji=AjIDCXBJ%GpCzMMnE1XJ<C2vLBHNG~J2B{xs=NJ38Grk@^ivzrb>*3rya+53Xz2gwIFity7)AyCVvORWq=
%2o9cEv*o>>PN?CF#Vw0FqQ8R6{y-`)$?{6$7W15%9m8}L8d}(FhYhV4@ZlLj7QNA7*3vNHs#OvX-vYwv5T6;N4=}pM)<3888J9ihN{~sR+=Ri
>;u7H{_M)X{rX?;-}!H$U)-YH_&MMC>&m_Bjn98m*<Y}#B38%3h%_X>c$6mWQPpNuT|(~jTDj=_El)KYrEqf9ov0A;NR;fIwQS^{*LUu$2PJiU
oSCK&_)KA&tdzM1b)RoO8K@0V^*wdJ&!^`ySa4SY3Ps!;E9c3Eax7)yIXzQEwz!P+iT<AxonNt{SGH5jzI?hd><LQRM}`c1nsY7HWzf1vxiTwh
=wP-+$jNm5Y$d89;B0d_8QW@OTPfdM2U=26BLQ8B3bbhA3InbvWrRu443vBo*aZ|~DPA6Bm!AfALISvorInNjHy<PTVbSSo*HMP)aS{Y_)goz^
6#~)27+oZ{^F?qQOIU4y1W)vqKN}O4^4SFn;-xc5E|Xde9E6FC65%`8p$fm<zzW4=hz)QP(4aHE;%U`3gDEnRpaL$AQBsc`BEW9BRSDEUXp~<g
g!gQ}_igTD*dk3)OrgPSp`M8E6KJ_Biz-ncgPkMz98ABeV>Mh=H+3}C)Kb?nc|oM9r`fG0fvBE0m>7C{qeS&q+teuDK*j7XAERlZ=7TVh7m3(>
VaFq7xf8Xejyr*2`DkfB)C5(a2vkI7TJ#~FsUN5->Bn@5@)11Gl@C(`O0570Vr5P&psbe*q^Tx~z#>b2ZKKeB0A^px;DTnhq9VksevSHW<5ZI7
?np|U{=sid2~mPu$=mJhF7JTP*!OYOe7htA(rsi<JWWqUL}SNKoX}$9b-dWDKCe9^Jvz(r+ZY;wUMd#~yXmw{)aDxXjEIO9*v2$C`-n<OKB}_j
uJl4pPOhL%8SXr7m>H_sndikU`Cfpj5zfA|7U*iHpb>jCmx7;3Q)%aj>BSZAC6+1<cbZk*GZ<5LX$&#0<jDaBGm!yLx6K-dd3OgY+*a~vF>fKu
PuGhTh|CF+*(6k8@I<q;FoRkUdg>g3hu7+MG7X_%f+{C|%t5Ve_D(OY^$=@w5<TRGi;>4p_Mc0}D9wRyMB`{bUpFFT>031@)8rj)Gb4vvDSraT
B`P!QtfFd(adx^7XezU9LXaKcGo56S78Wl=GHfT3@6ffDc7w|i!v<(~y^9n@bR=1dvd9%&NZDyuY0~5haP7V6^ximgudkfWc|+a?(`CaDN~_gr
RnqZBk~G)$@%AH^<Y2D4w9_o1%8``Gl%l4TN7cF$?7Ad(uz&OC=!$=N`|EwO;co{xvy8(Yk~H4iXRlocbKA7lTPKE2ONJ*;9Jkos{rth+{!%G~
v^$+v_*oL(UiJI)t!f~b@eq`a+Uaoq{PW-EDxbGgi&>RadHmb7ub*j2zg}<1=veeH(u}!s>iVR3{_a<iYxU$VIUnG0O&WH*rvmt@?9Ok)an6XM
N6b#t<iINDDE;`w{xdsufT;i!BHRG_IpJHL&=wkMC0gT6sgTWEcW_+LAj_LGH!qsOS6HiiyAPQ1Dw$YIMGu|qOgf$NU~q0a*}Sj<2JQ?0=l~b4
WGKH1+pdt$0VEfq1;{Ez=5LAM)^p=EKV8}8R(E0v{veakvzr<%N)oH&_<d$yjUim99d)x_qF^mh4I8<lxs=q|G|zLjWwC%q09!CMf+$mLUXCbN
OIsBgw{1L8?NxBc22lR^Yh8%H!KB9`!nU$ul;b@Nyw-HbF}~IqBPKT1#SH|)D&9o-qrDry`|J)(!p%=P!3~$sw;g`e{pk3pMW`{@6NZcH!2(d*
+qlUg_8a{{gc={|zogL99=lPhikGI8g#uuA`_6{P{r+<4h2j5)B|mF8b#c6*(+JtGKsjn<kg2Zrj?P@0zrCc5G}2FnMonwlQdY5>IcCWhNAfzr
m!S(?&j!eUzw+6?`ab;am$z3Ui)-(G^xwAc{p0Ol3LzZlJ!5@$TOTT-3z_?F>W#I--PI#UUK%V|#8CkoVYi;?4}mMmRE5(+3UWd{p`_7eBHoSQ
5*y~i2Jnp|XQvyT9u0Kg9XLD;0YX-?N6Oa?9hseWeekm{Z~n{b+yD3i!*|)FAKGpggC(r$ueG*9?-qFt|AW0+EE&^@v^C1^<r5C(YK{uR#V{ON
FOz`gFud$etu3#97;ryH?7=s;AKE5fKHHj5H~X&c96X53eMSb7ol03%7uz9W!eZws2epz0#TwEas~`D~**YZ~DPP@&$2&|t`#=xv-aB~oN%W%?
aMx83rT6*LcG@e-dCOR8nnU}l3l2VPKhHxIvFb2ix2D-w*ESln<%s?rVZZ59t8L?o;1vH4Ag8Co$#w?FoU#@E`0Dkzxc$LV&DQDKO`cu%#di4C
G1ZgQo15<?hQg3%<Kx2GcDVuMuqssE#*=(DoR=1Tb|e-S;<BpxP;s_akPGMhL!6F`-mOr>K}NMiusUTPZ}{l$B&zMjDU<GfX^(%YUGyvo2|=N0
NTjJ$9zd@X_xdLuwUotAyWPQLU2i#DF<XT&nCjwDFMcNUJ}E*B%p<mDh<@_cQ-keD-Rbz_&+@0sb+0_nNP`a6(B@;^hoAMIWtcU)aw@UVu~I&i
y+!+dhxK8Yc<}Ra9sBn4ov8T4$?M5W6)UeCEo9gG4?4eGKSRHM_P-Xh;p2veRTeg}w48X>9xV(~%0*SWO={VKB1KEh6l6JM9T#@N9@FUh-*Zk@
{;B<S1dDYvsythyS!a$0U=9%*<z%aLo<At^+%XJP5)+D|iy85&%f(@#Z<ZdL(PC#QO^S!FgB3&pDW_q7qLL*@J5j+{8J4<0dq!q%C(ReGQ#Ug3
niwmGBM*y--KE&-R>AOZ!MN*6m*PSzrL?7^AvnUWylc{i&BIJ`P!i%L>*&(}`ROAvMu`^{bfzW}cRN{~c;X;ffDWErjnzx;Fg<*j@HW}(TBF@<
mTJ_hLsU1P>$RLNHAAT?;w;DZWhq|_USvWgiszt`Tdy`bo;Xbf#XONPEmp@0%ywgIFLopS)pB(?lc!fIa3^+yLJC@4S%JcC_-h$oC{0O>9vy5w
bLmtRRso1j-ZJc{d+0q<p~EDMS4bI+nm;(CsQ5f#iY`crBwDU=PzsG-;|4q>xY<zX&3T?4AXKGf&Ka?0Z?x;)!(^)K?$m>e$xymOv}M#>abbnF
UXUCX(yf*+Tgjw~WmY=fs=-n(lLif`EYoUmgkJ2bGn727Bmr4ndcBrlXEwDyR;Q-7tITv_bfAAj77cJ|%s%b6^eEh1p&Q96yOk5>J0?YdIkWH-
A^W+1U;$evGO#-8O!=W%Mw!Zl=3M+^bjpD5s;eI1f_!B<^Y-No_c%6C)*V;UpWe7DzwW+urqDXxWtH~nkE^3}M6jP*-&XeLkR89r;)owpcN0Ed
6lAZ^)5Qkr_e6Q!o7@7BM)LQfl%|AP>ynoJ3-(&$#R)Zi3SNkvD8)G+2jwZ@s!j3WO=*OkWr5-03n|;T%Q>>f8Yv)&)f-pe3twr7<@!Yiy*bLF
qT;;nazuH8)<GPfKgwOt&`$(-ai;@nD)w8=SCIPA+|ug1sa9!vQ$~2GA?*eoD*|$ODzm7#8&4dnA1iZ@+q@6des@Pt$;(!d^|WFQ7pB{(FZ-U}
hU6`E#<7Ynu&hw)j;AQ`G3^D44<vzN0y_v<yLO38#cPO%*v35D3Lv;m&(^fUuNF#FKTbg<4yH=mJthf}$tZN<WH!9W2FSK^Q$Umb+FTV(Rw?tl
`UQ8LNo4Dr7IThI25v1D?rCw5MGGEY&CbkZ0Wg@B?>~;V?ypnWD-Fy2kmmg|odFIL9>zzYUZBrv1Z5Is-fw&VEyeg$LNrKLBQR336F<vo5371#
Byv;34k#6Su50`8f(M}aeQgomjF`FCRUj<%bFFoMx3Mqa@Adb6wGz)hZsxygq2A5y5@)pv1y+$gMuU~c!cuL>63KyGfa5FF#1%fiVb@@8j`T(_
6o*pWiIRM{)NI`yum0k^VGpUxMBWX7<gSbAw06nk1f>f~ggJRn`x+PB6{tK^-I})fzNqstmHHt+?8<JfqVAxm9Wrz3dU7e%K4diJ8x>C=6sKYh
YA%B-M<0;AKl8C@B1lWwch0@vH52SsyH3J&DruU+yQ3{n6GG~x>dLySL2r~&O)^-%b%nFLHUzFzM(fP_{C@7qI_$g8&|MG4*Wj(sYu*38zsi)6
<J>M+x-Ag8_1OhT6KSG{@l@Tty+CMP9iUN{gj@S*Kv9F}#YgcEp6=cKfW07{oMct|(^(D;D3F=mSmOyx%B}L@j=KBn>cJHb?o{LcI+)96siKMx
mF9_Bf!k`Z(1sxw#tEvtmmC%!ZnpxEJxLoVmk76qC%J>HwI7tU$fuDyLIO2h)h0M)ZuXWFRe~E9D14$nNiw_}OVvZ6Hc<zbS~#yrt(Gw)UE?zG
?EmU0wjvQ}IWz4}oX4rwjmA>Dj0l)&R@ov>4Pp!-ms#!6hTGy|4}*bM8D^EIryQS(n+L#FtybV+yDRez53jINO(K#SlkAqVp9uQbytGAcEzfIb
aL1}Q$JLdKb?mU1dL$!1t~T6i+L%qmim0}?nv#j;0mHJxP-t^3ph6EeH4%aTe+uh+7Fie9X43!~Neb23!T`4BkL`o73u}|ixk({r=n>@I@Qzwr
zz`qI@YACHvDvFl6Mu-Mwsh&-+)4e3KBB2%(E&a!YZK>j9wegDMPRN(gt)u)8pB^__40No{i^#ePSOuF^?Vm5P@%+R!uRYYENvNUmNMOT1DA`W
s6koop%qIilp%-G=>DgqBsEP5c38JR+iZ%nEm%39C9C6wa9fX_2U4x5@*_G;ZV7dlgKk@nYA<r;n%A-n;C!C%Tb)_keecR20!zuNhRHP|cKCM@
4ln}`jcghe*AT;d!FSR%kr=g9s**HiKHGFIl*7eh9P^;*aGp)%!-d;7!4zW5qN!7)sGg)74Huy3DfP|^?2@@yuj~6fes$tinN%JT<$+JtMCDkm
#!NthKq4ECZ~lt=m0o*GbDgirn59HM@Fi+|MA#$D-Bx6s8W@U(OAb{LR@F;8V4EfUyS`NX(sZA+EO?)l`AnnJ!NIQZK!j5YE94q{=$}D&*zce4
-_xscx~_7w5Ov3*<|KdQ^Ns5t1&d$Q)pez`L?;D<{DAYlWSMAnEUS1^T#G%3q>jxS`l{S6kHez!!w!i~i;)mV)Xoc*1RxHgRW2u_N#|j7;{UJE
yr1JZ(*r%zJ)tM(JeY(T<P3rUNJ@lAkyKb^t+aVv>pPe2stbF;bzA;ni+6U}-o5kM>pib5tyVcv5;F-B1VJL_0WblRb51?eX=b`79q&JQ>#Mik
=Xt8W$|_@CjsgQ<l+Y;|-#Yf>#3@)`EGQY%nUp!=X9)YbicVhCYL*1yw2eAzJfRND52Lup>8*=Jh6SXSf#+AKAR(pYgJ87oEyxYS(Zuy&In+cE
`o=xcE!@!xYIwJcIw=RLC%A__OZ(PR^1Awe=f=e*Xs>p#Pa+L9v18c3qJ#4|Mn2ehIQ-CPeHI)Q0P$j@3?dr3Lx--zMc+c27si_GW~>bEwh178
TwQj$b~@5p=KvfdN;Q6FU&2UkK4F8HrNeV!Ho<HcfEf67qER<-T)Gnuj$9K_6~?GQEhpJXFt^8;a%rUya(S2BXj|XlYU^GG_;((;{fEWxs2qoo
ld7{M;e)uXbBaL$|1+?k%JVICfhtfNQ;*B!HjbF(ulecU#&A$j!-<yByzVP;{V7#Cca)s-07dfD^h5^PG0va(a^nez5Ync6S|wjTa`3rqo$wY*
k_*5D_+#kx%HQ=8yZ7#M1_&ax%lXX*rbEEOR>Cdzd=Bh%WRE2sH~4|qF4JYj`2bw!8Ikk)s^jYpoIq1~v6c0ysIgnswsRVOtl{TYEB^TCLu}a*
xop!u*#NFdfLwn3-Y4#dUlL)~AzpJGT8fcEMWvRj6y_oEfQJ8_(+!9@@Mk?U&s~ZkJnn@v(sSQ!BFa22?a;OhwS5H*kj4WuZFZ_e0|XWBQ^ob9
zl(u9r9S+DC?1L8x10f_dooTb7a#3gi`@F=29T|4O1)jF#?u2D%^oFh24@F(Z@geQ`=d)kmLK~A7FIF@3T_zE88DsU_m3n<3#1hYq{Lf481K7i
)OFL&D$nRgj0~dq&ieaRS&b=EO3c0EQ_t(wjU99lfgAQ+N2Rlq(8zpF_`AJwOkB-Y0fftlu*imiX%#7H6y&zoyX34Qug}$aK_RP;DfBjtAun(^
Kqf<B)y+L^;Pam~ij`JGJt;hbuP!uqcB896LH45lWVgiTBSURdf0{J{X4%omJxMpuC-^?yq8z@|TdIaQa6{H=C0p@VfBci@zV}!9zMsAJ*6SC~
|AJ$ip4Npm#bFlyl1UW-Roo+qK%}CddzL{N=0>WD=}5t3=KZ(7etB;0ZL4gC(w?(U%}ovI+RC7v@p&}#D>o7-Cc1(ilH+$bLN<0%cw+k@w4UJZ
9(dsGR=NOG;y?Sx#LqpA&Q6C)YerHUUI{^FWMqH8=5Hx=ib^3^&AU>6J+jx9<S+9y8_o4}xOF?SCNZ$O23xpt#^o6kdW!QEaaSLRBHf%ei!By~
#3B#f14~y|@Jx=jz0v5q$rn4>v(Mb#QHE+BBJ|%kBQvov&~P4M$%4-AFR892=&e=m{`MgrXZP32zDjTpmovj08a2$quA73}3r_gIM!ZVK+RgP=
(qVf888``=18f*q7SiR;;2$W}13MIp_(Y<@Gjfd1Q<NezP+Yf59k8h_@fw5wQGGcidM`U#%o;Ztq#r5fSsetCC5~BHMp`+wY8t*;cNFS04q9nb
c+WqNpY-Qk!XmnxdiwF<f6=e2*p^7fS$DZ}WplN3I$l31bO{Xe^hUH@xT)61Z6K-$*Q0{yimdb1=PZFNpWu7T+D*3cpINMOCKEQ@$H{{Ty&h39
_w_v76gt5_$c>faJwi0tqWlM*yD;NF_;$^R*Q7Rwtl>=v2LHrd=($4Q3$gaI{h{PkfqwF+?ym9VH(IUAW++u<r?aBhEUS5cY}38=Vo0S;A5<d|
yqd~0^engqewNOXhO%6lhA!|LZRO%-diM#B&s0+q2<=OU7d!RNsL4N_N$_`9EX*GE;mQn%dMPzo9Aa_Wg`;8?7>PBw8JofdGPElx)<V%<v0jIn
s7!*v8fL3&JKSu5Y_5!d@W6i<J1kG{+2=Vsun|^RBS-P$C80OV4N2ou)IQh#EqUVn#2}rIM9Ir=>sr3%@ztejkc)At`ws(6e?G+8bN7+Sekw-a
*$8Bwm3=Ecxo-(X5HK9kXk?j{eh1wuM8-%JA4VArfGNUT>45=pCx1UuvGeN)6K}{n->)Uu!E}%rf=qFHc*iH$Y;)2|uuTu;L^)-<6c6((Ejqgl
0YER#W8M}nd*C)b(jN8(`KiZw--d-<tkYh?Id6Ef`JH9An25AQB}`DIvw;4(&TJ8<jXLd_epZym&*oSe6i}ElL$(C{RAF2u18EHbfvWg?eNS5^
7sQd(0(%{7*w0p6YA_&!5-r8QVaZR4wg>ZmqR`xMGA<{w+dBWcMR89x=aO}k;!`|`#qRYt<(VJ@@JkKFk%>5#+AHlmOt~D=`Zd%!uPMYy`ZYo6
rU2fO8iQ8gF(@fA4S9?#4fYg<bn+24<KJ_(fGL9AVJK$J`I<8#3gI*dt+&Y5cIxURQ!zgVE(<E}2;d@Hnh-xRj^H9F@bwmtYUP`i(C78S@04^J
r(DfY2qhPn1xk%hJE98JD_5T&5)#^Es$r&BI6SmJ+$|X&Dnr#+GTSJjC`;~+mF9D`RncV4U}20KX(aIx8~KQ!<v0qsLJ+tdOJ#$_Tp(I>M#&6D
gd1dJki9BxmsJv=R$T=7ZMK%fW(Nl)Me}f8s`+@3`H@xUbT@OZT3n1Ct50AcyMpND@s!A1MI|yCQh(P`+KJ$Kg|cB1@wyePNdtANJ3euy^7c<=
PR!2Ez4^NN#W%y_{jUzF<syGn*vL?Jnvl~Vk=IU6pf0@XN}M_&X2jCsfBNjT(C0-Q@8eo&HV&iK{;AwPJNj^EAkTS4?d~VLr_5q1Dtx)l1J9(k
J7<tMEI26ObtlN7pZ{)yly}{WdA9Df*;ksvonR$;p$pv{aV*Nl*4_2O{8~{md-v1*@KGUeo$;{;za}%E?fh{kv1Whd)4%k>)AE6Rb2v?wYOdJN
s(fjGC0aYZTL)j6>%F9q^1T(K;R3pp9uZ|%f~iy63l~72K2y9@+3GJZA1;3wgb!&WtbJ9Q4zs>gN+f}UiIdRrl<lQC@nOe$dHyt(tP%*;+lwh*
oCu;vayFY8zQueIYD%86<Se12JE%7^BibK)&-Qbj_L&LUQxh`RNuDSo96>&rGZ5#0A;PxaZ9|EZuOlx#uP~h+bu9jR=kRe=k8eI$@LqYZv-m-B
soJ@}#8n=?{#vq+cKfF<@(0=KadM(y{-FUJ`1T!7Be%XEJ)RmOjD2D6JvX+0yBA2k|0VVK?tN}??dcyrH*<E>`uxdnnxebe-BjPGNJ?Q{n5^Hg
0pLl6@{J3xbN~zi<hbee%!3Ect$&e*u1t>eE}d%s@M*0!wmLVl`&M7}3ahF69~iD;7&U-M=Za5tO`~i+^b2**WHZ&F4;0u!>`#VYJU#Q=_g;O0
cJ~8id7G0fV9e#wnX6LZ(WPnL8NT?<sZs$R!K-Mzv_UUcYEAV(UtQd<RzpW4sQ0{XbZ|h}^+NYm=Y0J^h(o6K<(z}rb1BsN*MIg*cZk-lyf&%q
V0ee@8yMvArYQPbPvNH+H6s==R=$iZq&$%X1s^yzqeQC1qO(!ylhc8j_|Dg#{kiguNnt^x&?_x!J%o!@XI?HFrb|K|%l%I?gilQFy#C8ybXClJ
O1kNZ=v2zNnb`>m&CtUc5lN1G?t}YZDWY2^hs+1{eLVH>(k1C+&sg7Be-n-S()NSW<DIK(n|I#7wf6P;onp>&yM)}(a_Y&%U1=xq{P{lHiMI`>
p6k|ea*?fLN732Pbt<SN^?3gvg2k43)o>!#j3qL0MpYz*%RB)Elxw;5a$`TId~_fMTzf8-EP{`wYE7Kq8+Jrhyh&e{=HY~nY5&=fZy=sSdu>)t
cJQ4vm_l9`+>INW4V;{hlu1{jza@G>obd<yU_2A;)_be-+m?}{Kev;yr3!LEBU(}s2EMNb=1LUSN$R5k`V*5Pw3pLRl5F_0U6ZR8Hj6nu-0<sd
2dOSh%(z+C_jO05wNgLCmEe@Pss3@5&wp4h<@w_TXkR&acthx5D9YnmiAFR6a7E>!mAKM7hB}DGy=#mS7A76l1$;(+7nRVSePORO^iU)Y3I~Fy
-H`APv3Q3~S&lwx<u_xZ2(1Dtks(?j^1FkfCq~p(@X=HtmvY@6oZf<cyGeL{D{;DaUVu2dAc-Zgtjvra1DEQJ?G8fjxH;bxXGiiZxzVU%XgVU0
5_XJLz}zBQ)#qaQt_B;a^JWk~%m&EAaEZtdy%77n#3!I5HdN|1SNfJ^CsB4vF5Xc<c`ihY>CbwbrJNU?Q9^2_bk(YFoA3uO(-$JrPR|cY{7dqj
M??<<fdBg|=ev(L=Kp@<^CcR&5mwm0>7BY_(k%>G5(^XUCI*15(-Iv<V7z}AGvDRPp@ZaulbY;cR#8~^;u#;4x8L!2Np#sQO)$qE(|IoJO_*6l
iq9$@4?TdieEF;9mTC@^O)&jLt-rH(a7QHcNk>dp3xlrW%Fe`@cdN|4a%ZTCtPkl!Kh;ta`BfjgXfO0!Gz+Z*eG@HfS%t3F8290)xOkt4^K*ax
Plbd3;I?s&`QwoaFZIz=ye~?PV9c?<b;)fpD9-WGCWPANYT3e_KW;a5;s4WEI1mw`=Q+j4sa7ThVTaix5wUJc&KDoAZf#T9o~5h1_m1b^+%)yc
fW+4Fc#Fp#3x}01qzR2)UI5<BssD(*GW%4a+)qfNA|2T2QkHt<UKSfP!k(8WV-|vS;o$wZJAXU<qK(#_PVgkB-ZqY&=0S=xdXZ?9793FKe(Pml
$B8S38Mk?Gqu#ll3`%QKT6q4&Dw3-jOtka_Q*E2&4Vw8s7`nu#qiiV8texgP5`mu`={Kpvy<|1axpYY<$Zu7`8#E&8Uf65iFE_u~FWtS9iDAHv
jTYpkZ~9X)dUNEAzm!SeMl~_4XWbsm<kK-9J2FW3Lh)kC=ikE86)c=l!L>vRj<>x{k$pS&q|{F;IhaMtQ1)gg<oq$o#O1qti|d=waz(j}G@L3T
Nj<2%TU}Yn#-hjxoE44?fTM|r51?H%P3@D{=7av!+P1y+uXcXYeQz=4UDIroJs)g6-oHA(>qxq8+(Wbt{V>#0^w*50d2#1&uI`jI`zJZlJlu@5
@BEY%hDVfXRZo~rF1Um7aDx7L$MwYxnc3EF8BmE#&U@?nmZX=N+ze77UZ(=?^Ea>1j-3yGw;{~EvJpcGPW#@mFJO;)z1MX+O}&X9smf!fj{a1S
u;=Xe`-Yw=v0fPbPBz8^O62KRUgWK$*ogo)oG5O}^(4E_DA&~BV7n%)h#xG3Tn|6AKfZ@LGn8Lh^i?z&Ei+-{OX#UD{Dq}h?0!O+@zWM)jZhbt
k>Js@5E1^I-T68z%&HYtEMG4&x(%kLQj)K#jFd$)b*{#pZA(W-dN6$=2t6^f3(vMtIu~x%YtaxZ+$lAW9{>{~Hia?bH8{=AM=2qs<d_*v0h0uU
tmGoXB$NB;zD+N!ybBv+mnFH|Q)EpAxy^WR2+-?5p@5)2)!)S<`pktYqb&%RTZtA%z-dS+!ke0Ih^6e-;N>S*D3!}{`H~iwr7X6EPu@Sn2OO?S
tK4PjWw7}M7O7Op_?aUFEqR5B?X*c0BTLQ1BYq1e0|}-KPOmr9CBBTTQq~hYaat{1T#*?My@nRD!J`^{8e7w9ZzzUvYM^Q8r_rY%QYK=nE9Q~)
q9J%(@lzm&#pZTfpPo3I1&oo+I(Ki6i3j_8d3a4;E-Oj5u$y0C164tp#gFG0(SXioQMXZRD#v9vDs52MYOrZG8e^s2D(V_#&GhNrqJHCEMGjTV
Sq{Hh=g0P1sZ@(l@HuoEMhOIFj)I}&u&g#M5)X;=C{W!BBp(%9hs6f>$Zc;1iw1h$sR#=dQHh#uF;@)?r?`qir#t!P-STD;?d>AzThVwe(ai-b
izD$U|FY}I-{GK3ap|Ctl`!Xy7)8&k{54T9KQ|mJ?ZF$Jm{wY5ro(s|&h2=z&hjyW?ni6(7FB8FlAl*H?s|)Cs`v;)+^ol|3{H8_T~ty<T2RC1
pQ7{{ytlw2JR&p=jiRpnu@5u!2~*A8Yy&FbH;uHOQO{!<Yk<~W%rT?vnzk(k!;~vnX$V>;46b|>;xuDHsLB@ddAE{G@%brQJtN=5Z3%{oLv+Gp
3jMf-jTjv00KLcjc=@YGPw^q1w%vfXkXX9Low=|oT&`XBh~0VBxirXGgv{D<a-qKdWMuKdQCLu&FfW&*#S23Xwu+_f$PFY#FIpjhEtKjxJwZl6
08ky0%WhNQa7V<Y0`AC~(4rzi8PG{pxk07@oG1#785V1>5oi$=hVi07Cd?xVCS78vbELBjhawpH^BF0Z3EP<1L#g)5Z1VEf0Fx}W(>Kv;-lr#{
O1Ep}F@J5faXs=@hWQF0UlrtDTB3%84j){aj!J0Hh#v3&&!;%F3+rmRw#0o`$cQ+^)gmBje!8-7otB)NI(4>(e%?&3pzWht2L4e28E4^&l6RxL
<mp#7d+VjMw_T&8n0w^pP~|Aji<Pv(NKetnP6yz!k}Eo+ZVugOcmvE8*Y2t+UU;^f<l;xqXUc${$h(D4`?(#C-3JB_f~j-R;=U_nY0Bn$FvPJv
SwN@);FMV%P`+e-L8l#LiG{_94H@Ha8R<_HGRZW%FA>F;6V~p>boy^MaCI;}PWZ;}{vjj&f$|`od*{SaPF)EI(O@mL%3L1!(J@1p*!A9A&(}tt
nUthj=VzOAq|aS|isx>-m%>8wJn+?-qXD?hm9UbR_yt4;$cjtGgiq9F(eHHCvpPG#40DvMmPS2V)3QFa1v0&Tpt$GEMp}4bA4@uW*YFAUE5&Zp
do|#bC$du`4B^9L9qjL92fEIT`&=Qi07x75Mx`t%<B?D+5HH2yf@A3sPH`DD`G^1OE3{a&X>k;ZbW=SifT7S<n9-C7xb0Xh4y6bUop^BhJ=2l9
AkKCLH!3u-xF*j=uufFgEl_V~?EtUdpJX4i)22>gM5X2F#DRohWy^mQKdhoaD3*3SyuQ3$C~)+P2Pj`h2b9b*jH>AssJC2UqPH^Py@T47`{5^f
Dwkn!j2vP^!;`~60-qffPvfn&IZ}SSgCAh!`k+9fs;f8;?F}oVOAm^VgF*RnT<PfU#A+;n$I1=|Ds+PksgjCRZKr`XWiW#%)7Zxz3xkr1OMC0l
sJrZ1u<QE3PTNsmbVakgM2eHRO7Lj@5lh@u0xRZhPd?(_ypsx$v~-0=ugf4VVKn+vM5%g2^B^#tq7qTy|9|fIDC?%!_G5ZvQKAtV)cuuO&ZJT6
4eC09uk4p0FPKGgWVL11n@LGFEehiqPRaw9s_Y^uNX7H+0O!z$ZLefes?}~o>v&4Xpy~7ywCejUoO>^EXMyJAL)r!cQUSSB#E&wX7J2G0mu-M#
Q;nnpIIF+G6%TKD>RP4sl=f{0?^%+5D!tVA#z=p?;l9sLuD4FM1?TVriDUL?A<YyXj4x!3RD|DlW8E6tz&OP3RkB9h+pVo-&eK+DI)gY58d~6V
?g4~tF%-=KV;bp^a7(=wn)W$nmZk;-(){2QSC}3csj3Hcc!$w4cZ-V*T7I<F5+in^L49!fAG`B_X7(Z?i~vxJ2C7KQGqkSBEbrXL&8r~Iry4(_
bi|A(+(DtY-ll}CLmW>Oj$CXYhY>~^;T+JEI8%cpMoLM_4B`*=L+;}(O6}uvx@$ZW*)$Q(cl5p95zCSw?pXIAmDC&&BOA&Fzo&w7Yf4_7r0Wng
kgwh1m>P01vu{v0Dna$~!RfXda?wqqqKZUXC?F!)y$pm?VK@ET*`%jL(1J(lR@p^UCd%Bdf|PbrNxHK7K$rmC$I^UlT2inmsl8|m<=CV=Hox!G
e0TqqdXB)Av}~ArSPS2eRH6&F>WXYi7Yy!85I`7!llk=7YI^d^<EbEUf`77&)dt+yutBWBF(t^a{#E7h&b!M@_e-z87KO=rK4W^Cz%X8Px1k3z
)p}$9fFTfUR38JPE$7A4WaQ&O5AL%K3};2wG9+fs2%N`lI+^cL7#?nZz7}a&W9_KF<Xihxt4XlVajvf3|JeR6HxcTD^1TK-AaD;3W?qq>40t*n
+-E$OyMI5!1I2HSj5s%n7WbpKEKP}AYfW(hBcJO=H5o;{f2h?f+Lz!pZq)|^&JFC8l<s5m$J`m!oNUkUK=G77675JvR#9^8w~;DIK_?I%v;6yi
U1|nGe|brq&ZJ`9w?@NsFH6lRHp8BZ^Jawj@ZJPLAgxE)<Hidut%&ziMoqi-u)+P)8O)^q!yniBCoNf|{qdJ%HXjb-M4t@TF~dYlFe{z}%x@gg
xVK^ns1|>;vOCxK%>El!^YS&D$0B&88LQX7f!S#w`ToXyxVSbhmu;G8eo^6{6U}O$JRpqxt{Gle@U~5o)za}|IKpf86=R-!Gr7MFE805Mu*^#t
qO#U{E8W`nC_yBO(~3OwE^{N8q>FNSh`s7f_D};+7m@Y%KU+b@fIf4q|22oNP+hm5*bSW?GUqA|1xqk;;&fTZZxz1HEnl7mmyN<a)p$f^nG9t$
wz@Muh%(h6mgQ0ka!q!Tj?f47^^22$t&br2<tJ|7J}%>Zn75U%YUL!Bys=I_HEpZjyE-doDM3g8q3vl+w9a8jk^^G~SjoNWy-8+$d){02IKv+n
p-^Wwyf;uEgbfP+##f={V=U!){L!k0YzxMjazlO2dc?1OT>+Xh)m}Wl*XXC>M%_+4>wXAK_s*Riem3g8R@}PgON$nYuse)V8ggOKodR{uF(^!~
1IRYWt^fApg*~iD@bCWNi#?BXPeW|JJYBL4UdX08lPBV3MQ=M@xdPwB`N@M;b;lhlrd;)ESoe(VwG-mvs^OL+>JC6mnsd+wfI<+VO1&eUmU^&^
8-#{BXuw6PuRUwNl%220H`DBoX+e&W1|0W)BWSO5A7syG#kSO85*Lp@yK?fiRp%{6UdswhWE|JaOW(D1l8vt4mwx#>{<p!rEFTK=J_Gv>WveMV
)Sf!Xtba5*d(3<)&pgf@nkV5(g%RIx2qJ=7B-8LC1#mj=mW)oE^8LP!K9UF8lJ0BSX&aZy%d-Q>`tDv}x#?Y-Fm)6|bP+<u)FsF62l%k5So>q4
D`pV3c*j{-b!tCb)d9UT0l;^HAs+DNuWs-puVND0R`hDk*d@{Y)yUVbI9j)|s!TS0t;+hAom}}(WWK^E_)b4n5|zZAM(ske>$sK#^*)sz8c&4&
@iR)`9Oz1qlp~8mA`NRL#PRu+bn%E_v(B-Kf3f(UR;&-9*`p0luGhL4b204X#r2hcdHKgBg<(}QW|k?mYKWQV8JhK>a;4u;PoFnMyJGsWOx6E{
Urg~<E2w;8yy~y<V5zqsXC5uaGs*9Bmh;lrzesYw5kOX2#Y{)|VW+fEq0>hD4t8U|W+_+!u-O&zr3S(8cHN9ClX#&^olu8__%_uuu^5X4+Lad8
LoLxHY$eIqKF!6Uc8?pcKUmw@jDV_HuJWvTrtURom)>?P**e<PR!+=30}*;g)t~}1Tt$;nt!oH)Vn23NE>Kl*htpcW{(0r&PgA~7y^%_nGY7Hd
Pp)_#e(~|~PBUMO)Q-0WHM%#jjKxS7i~ixK_kMFL@ZOi#`L%=iQCO+PHSNU3$-1q7u!*%bU}n6{u6t80&}#`2_7KgB)HIs0WS2g!?OLUSO?tj?
0YdY8I-A7SJIt;#<J^3a6F*Ahy+dZjSpkE~I>u35svubEEUe)l`^E1BlWh*vhB>&@<_m84Z>;-W!@Njf7?I=j;n~Rxl}5c&m`9r};z?gN843wG
t`ezi0Ls=^rDiTwsn*(sobG|!ndpf3%bZXaWl=dgYe!*Fs4VqUx>kQ5snP0%Y@yt7EE2Zb@f<%O+&=acF~6cE*4UV4;}DYu|K{&6-}~KrzxwD8
$*|B$Kk90h&&*Bz<W!d-w~yF+n!DdH*H<>HHbqny{Gb>-RBiYw_U#VrXhn}H-ZOw4xVpFZ*!Cvd<8*y<l!Y$!9hXK*cM=-VVlbUK#|T(bW}l;g
?yKZ71K)Z7Aq53EO0ta9tI;_X?dyB$LzQ+$aIqIdyAsUcR>Z>7@oLNhz0MLEa~WCvIt(?nqDW0Mqg$Wf{u&!C7ta~1`CDbK<kMTUK<ctn!0(bO
M4AhU24iIWFvI4SV54yGwlq}CAN9X_I^j<}auLwbEWp%%lLNuVbHz#rs@&ohTy3kkUP+v?R4XOUQlF{;ux_j%N=1v`68~zWqM|+QFVK6ZPw03o
paaxAs2o(USA(T!ICNZKjm~)jE0OHs#2drP5fuknTdb6q>@i@^KGiYHc+C{s*FF9H%H)qaB=5`4M?X9Ja<7!fMBTc{lUAIAul$SliJtN+Jr}u3
Bd$>L2ENxX(Ts_tm^An6w70qU=<Xnc=1+m|I|^<ii;J;^u?X{zYncKqpW84iU_~`%$0%x2bjV*fKF@^vVf8OZPR$9Yj5~RWR!nBY4~~k)kwV6E
--|vZ^>LCD=;E>k6T5nFi=z>81vnC_*9Cb_l+^RHYd1ajeSi2$_c>3rgCZu)UqsBKXmkqm$PU<&Rf2Q0+o4^#P}5mlZYkI~vDgq^>(sxYh|hPu
`}bU5+Z!8|`VO7t0=Y<;b<CjhEV+-<@{fvA8r|*iXR2qIwfqiU1RbHGnB-iYs)brrY#1moecRVd54k-jCti*fp5$=iSfanP-%2xyNNbr3lO30g
%y)HjU@M(s^Vk9k5+@204j#zH?}vU!ixe3+#;b8HV@OVz$qlmaE*~npm8IAY*@$$c=w6vjR*o0q$Jd3;8(*MHhf|ndc3sWQ4OTeV&T%Am*vM=(
M5Z%ZzLbnL0akOCrx90h@fBuC`dw>lq?J<NpZjU(Db71}AXRM&k1zr*0g8?^(J@$F>bhXknx#62Ot4?mt*FkIk>OZOa5dbBB{wdf2`XB@b9(Hl
b^GC+3@oy6_+nJe`E|H#vkaqM!GExEU8f7kU+@nP!%b<sH*W*zTop)HRQSh0f!C$l<{}GH;|GQAI3mQ)p9Ew=8C~#i@5^*>k7K>Lc*Sk+z&lr#
9z~3!rZe{;6|E0_N<J30)0RIU-kD#}C3~gO)pLXVQR~>9`^;bO-L1ugboK}>ohL(Be9gtw1qz8MlFFC{<m5oVF}4ZSNRzNJkDeYL5&ZHkDJ!(C
Y93tM<0q5>hne{atgIr*Ou$FTVY%u2$@XNloj(NbP0CBFrTPZW>S4^OtRt&oGF~{Ja%b%stxISrC_DN4C0d^#umxYkPcD8XIqDQXW>%}}a!G#u
J%-JC@htXy_20JDf#=U$pW%PFo4t8E{zYozs>4cTXRVDFgXQgSL+g+8`Awnz+Z49A(S)WdMd_fotd2_*DcV~Aqp^t`s;mMT+DaB05)IfVVrZz4
;y=Cyj_7-Jm7%9!hjr7B=>6`&$)*u_k0rSQ<|-*y`S#72Sv*g+xKE1!?JLAiQe-Qhd-J5_`5q^G@h5*e);;sOwYMnLa!Pf&Q~)Ov_Bh^s(sI$o
X|cLy`w0$@BA>OI{1RNsJ{;^SQU%ZSRNt`HR0~plBC>|_{@h3B{0NL%^SEeF8g6un1&8m)P##pIs>SrZZhY>HvPjYU0Yq(~TGThYVqIDlbkPw@
kg0dVpo~<92m>x4noM=7I+Q7@B9)*ezTB@6x>mN5g)L_+v{^{~>sPMJ@4A3w!OT!{J8C~CqibzjT>*E3ujRw?MgjGt0HifA9QWa#-Y%k_i|CV?
em$>k${9CZdUy3z<#DG2@eDYai=n=1w{pkO3Uy<xW)=a}?(HLtOL~QYHV05O@oGHIQpE6bT{vu`-wv=?oI;HVE$LD=5L2{qf>!d6+xxWbl`KF*
OAP>N<R2OuwLV%-)X}tE*<ObI)T|FuQ+c4mMB?Q-3uTrI$nhm5G{))3#Vco7)PzZ@Xo*7g05gIH72F)cR)K-?LN>wOq36pWbeqMZEtBcJyBUFh
AsJe}v-y4n%1WEzZ_tIH4T96LWn=ec>C^){%FVi4si?*gW~TDQR<@jJBRnzHG*)>!ze1W8AjfSAWNR606j!#Krv0zm>{Ya9F(NF3q+qv`VF#L4
8PSDQL;7xsSluVnog5)}y()KN-IEIi`TiIL1y_7a51IaZy$y~8OF}#Q6x9NfG9D2MGAW{1Dd*bULLE=y2rlM-w~wiMUWk!-BvkC=(lIH~M(Ajs
tP2}$UWimMS)5F!HmP}K3zKqD9N_TiLgu>1o2?7?yw!~;tt6LjM;m@#56qG$IN-h8DaYM52Sz2m9D>CQx^s(&E=4GiWLi#!ZKw02ZPsc{Pj|6$
VLHO-;pUqxfSIIDVy3qt_qpA{5r@AA*wUY~NVryhxn8-y=*$9W)F(bz&*+P^YD}`}d?%i#0z39S(iJD8?yWU6LhmXdDvdZ_71RVUH7LXcK0*hj
GSP`XZJiK!ou$2WqgbYj8BwSC33@i2c2ZJ|8r9ThWe82Clna6S?1Wb{7C19}vso#;N+o_o7=LN?+gm#u@Cn9T@Gwti8fv1to(QzSwe(Oq4HbNj
dN3$wl?a5E>d?y$(%`%?(x^pz{>%~9c6)_U{<)O256*R8^`^z?7!`-Ptslj>qs7crs9huhQB!J(0o!4Gp913DVxhWVNVwW@4H=V^4x6=4x9h<I
(?t^ql-^{UD<Pr&e`l_LCqt3Pd{`|lYe|;=_vG^Jcp))nyyo<}VNV&xQnV_<SJw9vw~oH5rhEWZ3p6?f#)t>9)FpjJ^ItZZN=VD&oKm8SYUJ<_
k*uxCH*#zAOn^o1;d!2&FN%qkz9<9oKSR4`TV1)e9~BxpGqbDem;-`=Owr?`Irq9Uar4!@>O&OM(um~x_OdHcZ*~?l?TW(OF$`=L<YMEn-#i5O
_ZJ3?X^AqJp^lGS@n+)FJK1eI`+!b-HV@c+#youSo<ZW68NUnqvLuEzI#^R2i|kj91(@&z;%N}6t+lNL7TfVNgJ^8yZ=R$Q$^y!??p9(%gp@-G
FL{_{-0-IZ$y$qCO)3vjD!^`TbO)hm${o*Xr6tqoz=H!3O>5O@OI~}VrZ-EF%w@pxcr1Uf0gZb23P0>Cr>?WKwLZF_yi{#ON`gQ?A1HppGxNYS
KLC#HNT;b5R$s}%M4g^yX7FIX9dX4g7>THT+q7mD@?&(thN+L9w45gJE{^}(?(?Ti*#Oi&3b{`#vj$T<rMOhaXIk1GX&4D%gK|c+=1qPhO~ESq
MHh%2vs+oq36I}$XW;~%s;08n_%Nxgp5@T@0ZT}puVwqxd*iZq!;jdESU=W}?Nn&fRcWso5P`~?SCV0}0_9Sp+QAoZbQn3fB+qy9Q9SLtiVrn#
c~@3_`)*<#18AIlX;5y2;y?jy<R(Xfcq1igTcWw_;9#JTGVt4?@<Uk#FpE2YdyQWU#y}v`)YqvrC5M`bQ7BrSrBXu~Gy5o@rBfU()oyBb_pr)Y
wQ?`=lLBQtbkWctYOB}7a@t<7951nL+W!YoO9KQg000080000X0JCiclK=nz|NsC0{{{dQ0CO`gZg6=401yCx0RR910000|0RR910001+>=)`A
5Xs0;#!#)El3JWxq;934Zj)xBuA`uymS0p-l$aNvUzCyx5_e0?DNY577iT0EqyqUGW+pnCItsN4<O8m6nhUH<!tPu3L@-<DO+RV1Do)9I?~f9z
nX}(ny$XC{^?Jo$tLf(>toCa!u{vVJYt3Z;%1WDmrImPxn^n!fT~-&)-LP_(+i7)s|0b)Y6DzF>eu!BI{oZO7c;UH~pC_yJ+X7Z=*|sxQGYyQb
el0&{#iq(^Jx}hc)hgAkR#K7GR^Fkrt)fh}StXx*Z?z=(wAJL=i&ndC?y=f5>z38_3!PTtmp@n;WS_I*UdLno$ab$)ir5@0&3B^Kv!>0rx?Nyo
^=9HbtHVN!*15Hhte!^wwK~kX*J^+63ajKrhpn>T{<AviILpe`WU<w*S-n=?llraN{T^8DZa8c;u{y;{%7(!j08mQ<1T6pn00;m803iT@=#X>&
|NsC0|Ns9602BaXGcIm$c>w?r0Du7i0000008;?~000000GsR=>KhQr$WX>mt)7xvoLr=CrJ!z;W}>d6pq`drR8o|f7oT60k_r-cOUx-w1&SAE
Bo?Fs`5I;>I+{8PwF=||t}VwZ?03D&vJ3dYz3+qUrG4*XX4#u*9NQ}ux5Lg<mczc6+sgiB+&8;F{+#<iW-YZ-`I&6LQnGVjp1alFNT)^nm&EL{
yA+pWe{No(T?|vRoyzp7b_=#Iw7sRBxbMuD(|ac{itK-P)Mvj!=(PPx3cvS#-+b8q^JUikPAg{GJ(zXa?!rVjy9sZ7>@PHl+duT-bolXnh24qT
cXm0Qm+hOxX6-MzGQmE&b)x;ILoN1KvSjwlZ(Fechb)I(+8r5ts}Fqk4Bgz;5ntTw=52Aezs1Yz@L=&28>s`q_TQxU+HZKLVi&KOXg_W9CcDc?
AMMr)ytHGg{ABl+t;b%`m&HEc!o?l{P)h>@EdT%j2mk;8AppY4cuW8P|NsC0|NjO66aaTLE^csn0RRvHfY<;400000EyDl+00000l)2}ZB<FRf
89p*1z4xXvtFnA`x%R$+h6e}|6iJa3DM}(mjgyv|8O_e@E)M6zp8cTFSxKYSYGg=>6iE>zK!N~)1{!GJUDeg)ZB}~kGb6)h`0e=<_C4|Cy<g(o
IOqQE^PKq0*M8&G*MAcP{v+^T#((ddfBd`O89x^r|KI*#VSFYw{;fa!&cFZ8H~!t%|L{A%_s#!Vf9@Oq=8wPmwEoB6{>C4D^XYx!?5Ua9spXm2
($i;hCicI_{(m15OL(dyPP12bPM?KIA!(`-RY2|Hb_sQ1AnK1Hj+T^#A<SnUn?U=XK0lf18BhY(jWQ29tj!>>pD;Pj>iU9kq~Wv#n=fn^;6k%m
PVX7psdkYV(sG~&NwmZ$vY+FpVpf=j&1}VJN8K>IJ1{l*lGbjU0l}r!=ECKrDa`GgUrNv(iiVcPNx|VV7{G+XFgpuar#c;R04MFXK?t#^g2}*j
Bp%TN=75f4EpgbFO+A{>%=!=&h8nMTxu%UIK>(lykS!O=yCs0i9CLL}74?W8deEz?V?IQ|92N^_g<=0QzrKeSH!O4GvrOMeX-TWqU@>8k9hUV7
SCY9hZjM;JdY{xADyB3wwyv`g(%=`#am8l#pynZDs*0e6_V>!K7Y2p;9xL}+#m<FuBg9;SIv<@J9V7B~t^7I2z|=UZWXzZp7?4z<STheXuLA{`
w!=Z-l2fKS*8U7JkOq3o6rb2uTf;dRZzDQ`NSNY5yZ~tgP{fZQY&C8Z&jb{m9(GR|<Rt7MTS!~6U3oK_JUy4mpODt;*?XlN)iCrFJ%ZsUjIP(8
XD%j^FPw-39f8pp78X5&mi?~IXx2Izlh#4FXS058Ttqb739#GlY}p|-rXaV|p6$pD*)~Lmw2^R{^21zvewT}_9+ZByk;`R78{kMB*QoqFT{i-o
@A2%`t9e(v4}ls~d*_ya#W>zET!iv98XfH~4eG%&W!ryxlz7vj#q(!Or8A*V>qs*)vJ&kaaQ-{D$@IU_tI*}nsoxVL=ZgG|A3<2h$W$k$Q=?x5
EWY>Kt6R>EUHR^&@yk$V_HYgO73e5}`airUZ1s`M%YAlRVUE<t2h!cggS&at4|iSf^gPmrWu0!979N9L2WEfcX!=}!^GN^EeidCOp8X8xd~IKy
M~H2S+Zj08jgOP;f!f&<>eZ>-AbB_C^jsZ*jbk7n{||gO<6FLe?bb)k`8+Uj^MLzgI>^21dHm%Y|Mc<A!~6>S<HNi0)7$oMJ%Sd^(gwQN9sXw%
*DSBk9(3k~pB$Tyu}=3^t`bcO3jz2Htx>H8f)rmJzk?eO?Q^?z=JAm;t+OA1a4V(M*5>Z6WmBD^wby-YGwuxURBC(NLw4)1*5J%sPCP!U91Z}{
<fqwbKEXT)#6HkGZ=Ik2rSYp9yX+y(Ypm=GS!|bHI9j^8lQT#V%=VTj9xF%tH?I8l+c)#vxFP*WJ{A|6q`pRLAC3*X0R8U6_uf6%55Dny0C=mM
&R7E6!QSLA@ko6@|Mchdug%xW&G{ePrSF~&aby0@<a|Hc?f#a$|K<DdJP{i7{U_>U2$zUg!P*Ju+ZQP0tHI_Q%}-;t+e>Gv>b!#z@ysSv-4sB%
P)c|A7&cF@4Js<`s*2WJay;GjlTqR*H2t1n=!3O3K4KzJ!lehMBJSA4IfL)yX<<Cf<QvthCI`q<D#$Pm*hCGCfI+C>NEg!0^^k8w%2iJcP4m-+
V>KlhDxrwk6mcQ!rn0{m!Q+QorM~vdT4_CZJ%pZrq1YfR=)43?tDr|9dWb`Fzi5I)!GhE|J524jy%8i3e*-KW%_;I(6Ownpk#Gc^9f`J&lPuXV
l6VkZe(AYr^7+hrg>u2YW;@yE<wM-6%syw+hrz>rb9zIwSm}HD&d^DE0s<WbN=4_V(d=F*)HrgeabpRbhzJ*qNHQ^so;K-uc|st42CqEpa7>z4
x!`&ucwFUEnVwl5j5|kSc8|@*6V_8Ecscx<Hw=4ox6y};qFCbU>}x<OK=jW7<wX*-heE)qixyDMPMIs7lkNTy2CS@$rDFrVIjU982@e_pxb&rP
({pA5%n$W#`@t_nw%^<X``851%1*QnPAz%_9c-MRmaZ6QW&W8{w(HM2Ct7^^yX!~)m@x;Z4><c)+d)U-Df;r`m2zyvU;VRBmBYWSN^{xK(=>q&
NQ<Vs8CmZe$D7#PTCcI)lu8BqNFgnEe8#`MKi)4lr$)v5Uh@sVyI-FKij!_ft*@?{j6KiX$khDw%yo!1=HW|4&=&i;GSkGI)~oCro~|31&8bZp
j4gg~N%~FX${(Fc6s=`MY$ZZN>ZP}C*M2<haIyGxgLSfhGlnjL89wbhb7Ah<px>>Z=NkvE8&oleC7IBvL3g@wM?3W1g2(EVvHJgb_nbx|ZaF;%
K;@wh^$xn#w;%35`Yt+}Jqk3~@P4P*!%x^MZcV@ed2u@577Bizk``<Ln*?$r*25~PXp{W_SDDHOw77c)6Qk9>!^lVs@rQ{QhP81Mp(KQ=uVX%a
^<*@pCIuj=jnE0V@z`zE>W%1wvczL_%fixy|7IEwf!3EdAxUTAyPM1bviAKS4BuUM|I1%mgxoz|z$urm^POG0u~c7un<)N3g2B<*VEFW<lcCpd
4QjTx_d_eplE(yTs<Ur1jpAMjjsY<Sq5kmR;_D~hcu=spXa(w2Wtm4#3St0whVsGjk>;t7tRFU#nUYB?y)eqlo3!js4=ldP6f5<GEt75#9k2T=
U01jAJHN~?d&+Vn*V*DzH&2B;%Xx{}P|V&Sqf;h>JXSv6CliO`52UM!G2>}yl3QwaSbz1{zx#=k85tUw0n?}+oVoEAxBlWIpE-$io3MW8rQfI*
%-_HK_t^i^c{p^N%VkZxYW(3#D^=r7_OAxz;@WPh^?!ZceZG74#o||mbS}2CUlQ|3ZIfjlWtnF6!K@r~9*sKi@24OCw2}jAbiTkh%$U*f%(7sv
73;%_`a2`4UufdP-l;Jwi51oSVBSel##6HSM8{nR2)<1TeE%e~71c|{F-SepR2hd%Q&x2TUj;sMroXG3+ESCD<*o%XilkGjDgC-JZ^XN$cBR8Y
y=wn+Unk!D*2O=$cEMa>4ZOfGXsgjZ?j2P!bicpZ1-*>XVIp*;sM~4HGdt~lCRq<g2DU;;%{seu5Be>+mhj_73H4{otumb+qSXe~5aq^DZQ%nQ
GfRFOZx}*Awy$7pMg$vG7Q9u*_cNwK_Q4RR8$MUH6&~c-0fA7pP!XZZ=9t-=ur<e`xYcemf<3xK8@qjx{|p|Q91PivtR5>I&P0zO_F)?TVXB9B
I<Vd}c_<D;d9ptQ$U+OL>OEVJ-Gkw7yO-}5Ed70~kwc5EL3Gma&KIiri?UT73!A4x#uI(NiJ2N<CYET*0JBCI7g@0ZYc*L{KcFDnaTv0PoY`Qk
J-$3r-@Mf95B1K<q+-r=2d1zOo3Ntz0u%95P<L~?aW{|300q(_WEl1i^QWsFl3Gi(#QW9##;<-f3w8~AXq9yhd_nA`Z?d)vHA78?2MEe**b89p
y2Rn`jxmZ97iO%t8*F~~bT-UvceIxw;3ieAXk=d)@ln0{z7cu?O2la6h+(VVwt#{}=CF$g%@x>p<hk0aF6P1cRXqC1eaG?Pneqz%!zLW#&0Uv{
!e;Eb=Tom=MmXTi7Z#>$_RKqt_}(YY(Kq>2EGguCSUtMXFyRJ6n+emT$FbN6X%w_`dV+=rKYX(Dt}cYegIabQDg5ltNvs1UnBv;~Qg(&nONajG
Sd}stkN9kqeu|}{G4!erTMl(yBf;m6-MC;;+rR&%x%RieuFSr2=Ih3VuP*z~&68hv5x}p@36sGJL4%0puG9>C>(G1pSfxIy4e#XOd>w52E**B9
g`Qk4^GG`d1@i>+qY_Fn6daC+_BhFmk?#L9cLHhneLj1tF||{g8&Pn}`AlL;YAdfS_)X!8P!k`@gN7OhNszc?dR%LGTDM0oyi~V5lP!_JwfS!3
beL|Icw~^Ln8vRC>hCv=&$N0{;*rxSq3b#KGv6K=|IU2dyD>JJ_gqdn=k6Y7KXG=lyj0=j{n=o_l-~N)`F7Ehgc)RZ)T?KYPCWS^xpEI4`Xb)3
+1I)0KMYCk#XB?4eFROfx=s>b`-0`%%)LsQB2e^BTeK^i2c`0pzO-GXtIi{LqHxe38&t1oE3eFSi_uf;eFr6*01Xr%b9*^n_nj}Pc{EkZ4eWGf
2Qjz&`X?7+Klb$kfF6_KP?{Kh`AYc2qyZh!>7&I@AzwICYBjDh9@)h0Z{)%$nl7>Gjbr^irT%z}Cj+1-I>B8S9;;6c!26^*54rpF(Ntk|??6@W
HqaZOSWKAIQ(*^e_$d6FN3L(|z45Kx@MvxP^5F}w-_?S@;)7e$_RUebF77v~H#^Sx4so_8*bYs@=CrL<_n0os2)W93C*SZtY~iI_N=;#Dsdx{U
(>wlVuEc(dpBRGY--!T6ws1$Etl3WF4y$`Cu>QpUe%ZUN`O=dHEUs-_xqcY<Y=*NRVUEJ+OwJ&t&&|+?!BeAqhHTNyFy1i%a!L7G`Hsst2*72H
(QNApjtd&7AiY1X{Jrnzk8JB=*4d&5IauoiTetPhqZjBp-{Ou+$Zid{j)?M@L5KF;#m#4d<}(Al92DmnCW7X1+q-Ud4c@iPB1V5kYjjKwukpI2
?lA92@Lqse$!L4Rd`SnTGF@h?pGe@As^x>>$H<irTnVKOsD-_bzn|)5n=xBQLe{#ScDFfbg4*OWH7{O21s8J@tvK1{p$gbbmGBfte6lpZzx+~1
n5YyyIeJ9#JAO?&@1mD_C+1fQy`OcAf0b^MHlA)8S*wF1*^g2i-$fp$N3@>>dfT5r6qV$m=~7*DzK;k$OR?WeKjthWyDjyg0B=iy{~iVYJfwdt
dp3!qeyDojH{ZxS-ltlRN17{BdL!Ygoob{_Y|-59L>-5NxY{rk-uG|)piEQ(?UF@E|J<Ih)S5+_EZLGoWq;Q&?$eS6px<phpUeRTO5+QdMIf|!
C$>DNo;*32BG_eO$9k}?lt;6)t#xXA_|zq2rHv6d8rimuFxXrZWKb_^7KmlX%Ei(>>61MS8$h^888%7Hv9=Gi*YoQc)8^xH@lIpvvfVy*JUFUO
#+L#ookoxV<LdM{aYjx-{Ls@J*eFyYdRH!MaaUi3j^ftrJe!U5GS8j!Ts=#aJD@TX42(`sT^hOa4L%%g-ER4^6Iaw(X!^P*`9d_Dut}R}>vq2N
5Z?KvpqCFXx?>VTaEwCt55IeG^}oiy%;@4p5FucE2-}E-$x~yorAe_(0a1m70OVTI6m^6|w|UiKZQ5$B)elIedUDCS;LXR-!O4ll<ORp`@g1Mm
VraiT%07DrU!1e4n#mOLWv0=g3z#vOK*NZP)XlZ@va-teOof|IY9E!w?T6rcqwzuS;<;1j$CuIYh@^??v9q<R$GDCI8X^H>GqWESGBIWM;~ge=
DKdBM^l1{G^#~*F67+<>{SonS7jt}JsTZ^7nW04%DS=TjGBJEu8U#}5%?*E;{_OL~Z~)yE$!69&!OU1~(3rK=Xi7aGPn*I6B@dtc@a~zeK0!@J
tNy@R#F|eDQPplm1O*v7G?0wpOV5p8xya$D$gR_<m38US>Y?Hpj*nZ7%?gENyPCm*`q0RN+P=0Fx<_{!HAALf;)|uB<;v`(ulR<nJt(uZt=>2;
KZ#Wb|9bOZj-)WvR^|qcOyBaG<=Km_N|;|imhaXR{*)3lTS>I`_&}L7BAT<w4Rd$4t2yDI^(2^FoIIJJK})yIa>k|z7IyA$v}*nAex-O&d3Wc?
NC94sw^P+7gAMuN^-Gs#qs&;yIy%{$O_-(@O=RNqaE6sV@ObjbK$tK<;so4btGdUIEGkUZ6<R9>AzMl?^$DJ|^v2C?wo5c0SBOtqt){g0=qgxh
r}nGduu}Nm(FkywCdd6jo8J{Qjh+PU5d(`Gp%|5`k@Jw)>WBen*=CRsuDemouFo`n)sz8=;A_@0C4!jC2YBqB{pNtK8KlEzJC~L_M+nl=2b{Y$
2>Sh@RhT_Yw#3)0`jJEiefIOFp=uaQ@Z7i!7Ui0rKk7DFnp|iCyjZH3_1$Oto>y}0vB9arXLPTH@<mz9J_UPtk7X8j<FHcqv`yUHo6O@DRP4XE
pW=G>&=bNPrp8WH`{a9uO5tWLFUV}}2S-51tTfGGW9acG*-CU;T+~>pmgk6#EJFYIqaO6_ZDua>w?7__={v34eF0Ltk`rZ>6wjo0)Z4d9H>;4|
A0hjFM1eF;=M&PlaYEovMr_8OBysy@oXmGJGj1Xrm{fq?@`+~0P_4o4oV~A^;3}@=!iIH&;ks7|1&WqY#A@zN20Err_nGq(o>6~}AeeTpM0H7%
#A+Iag?#!LqeHt}LaRY3YPgyyF`^3}fx-ac??V%(<54?cLFknYCbgASRW*_nsHtIv68(Lg@x+jX+3bRy7B)z@ai^e|u_1;}D`wAy6k;j@K+CGP
tz_=}34Q*0$nA_3X{~2{4G5l|oAOwuJ=)WGnRK82`pZjGq4Td@edY7djLuH5J!@u#0E=Me7Nu&GYaW(@;d-TSYh==u(jn7Q(K2d`lQU6f&PV(F
00P?#8eKyNO}(!MQF~wP+Id>hEO^VRmh%-176}(>1dKtVXb6vpxT8<%G~?)@*sHJ4fBVgav)9jQF+?(}l%b=cGj2oZI3&fxIHWQDAX~~9OYc-{
TwUe(;p&dL)Lc9f4V^rT=`Pd67lO`6z}7V|EbfZpq?u(}fSmS0L(CyMr~OX<yiMV4iS53;@?k%`T>;y>gI+*N`J?Gt)8p#Th8$(y{=_*EN3M;;
L0~!rjyVJa#&ke;*r!5IQ5z)?u|rh&mZJtg&3j14&ik~9XJ5INjq@pYxIOXIhDi@%Mhzws6nQ&y)HQ$sxJ0@soY_&K8|&&uQ9I!1^*}v!V;%5;
hOxRdCk(7&6P+0>%?vic@`Y<}tAk@;*kmhxol(Mb0yzdK>P^IQh;i-YYh@Ox>vZbeSDp;Dn+mi88!PyRAl_7Zowm0Lgt{s#NFsT(6uU`xo5bWH
KgcT39!MP7LK$(yg4l;-9j>YST2CwSOdv^H^;EaiAbibmj0)N7omM?FQObo%Weyyf_e6(8kKDJ}o-k5HuMLbZ<QC2hpki9&o@PGc=gqSL+zCQ>
Z)lG76t!IJ%T-gYr?Y_DitS2{Puajhf0}t$zEvF-^7}%oEf+iHzn`)H^$F!~m-JQxJ#I>aR1NcBlx0$$Q9pDH-yJ>N3Vw`xE;O$8WzO1R+&|-T
@9gZkPsH7G66{1U%aXicG0+^m**!#ugZsTMnxuwCw%2I1N6MBL`h&r~L%-eXrRpm=jW6m)d1lMlZ8Xr2+Ah9LB7N6E$yFfUh;`@Y2eRwu+nw7i
{0N-m>VYyJUK5Z9s3Co5DiXpG2<Hr=#RXfLL^1_^FmLN0!`lZ(|FZFYJWRAmMbk!itn@?Jwjt*K&Yk(L?cP6)<r(L5m6yL(Zw7K{{9)Pl$=%~#
r<Q3j^ypV|&E|)0=@&-J_bkv~nNw?)CTox$b~*=rd801=xb-AwE)QIxJIls;m`2Dze^qP3qdC?K=#FFXY^~Uv)Kqt59F+TF6>#a6aa2aUx;8D8
k-FG|wY^f4(p_+kq-ez+@~Ku;1dp*5Th!rpsh3U|oI)a4J6bRCvB4plE>qpLCM6NN)Zx$X*Em587Q`u7c5!{po6t2U?OzV=Gl?=y-7a+7OsxqC
D34foK==4e%!<&(;+(Zd^o^7Yo<hi&2Qvm*6{>=m?5yc>w^hD28I={()GPSIqSfplwPG)rq9w3`qJ7;FcZ0#j(PdFV=`orJAjw$^)Xqg+x-W<f
)#8w<32FRTeKQ1~Zk4}d(zb0U%)DW+*Ds-cx>ed~ABg>S;jk(KP}Aws#=_XX2Joe3i$jvY=?hT81WAkRHA6G`(VbTTpe<vVQ@|{|-Q1oG3(hk2
Ee=RF>x3+n{Q-H@@4w&bfdOd82v-IbXRE=d+l7s9(b+5I{i~2w(bGI$rAfEi${pGSHqz;j1#w^?Z}n(*dplzOl%-3xZX+v$qzqby1GiIhpzx^L
pAGtpcz(>!c_vx7d*wnv*G&RlKMor~57hs9hAb=uSpUQ?4yTEh%`nVB0ziVL@sT0gqFy-@1lzL6R7aB>fOBoWI~#;XtEq>Xv<>1La_Vbkm)Ci+
>-BG&wuUZad&p@(o-7FiFTvN5B!LNt5{$RfS#{^8wh9<ZRk{42)!UUrfw;&OfzBggKod!uMJQSe?8o`tG-J>t0PygN*tKGh7Bp_kT6JJsi|Qwx
Y>5@TaYDD4A{L9)<EV46TjcO=c*IShaNFMM1MFtO1ErZq>vF$ngeV+>?2^G22?mTlvFOV1%CGMCrxNjJPn$mTtR2(LFI|8Bi*KH*33&(I0cw=4
BgSD~*30PbTfG|pMySg`Ae5)Ewl*MSv~+X@V@xpFKLW5iH*VEW&$h0gJ^3R<e`~i;vY`@`CGEAPu)R~_22HG$C%-ziCEVN09aK+F87^F!KJMe?
I~5L=;0veYfU0-~tWFX=Vq}2EIzVcVSiMt`s+`pIom*b|%z~pF7hyPRuOnzzQM(09wUVmA0aF2+K;r$dw}_~klxsOQ9?S`q?ZS>!%aWIR=5a-V
x2<3;I8|wIjQjAmq?!k9_rV=u&`LKez2jfhatd`a5PWS4YOHp8!6xqnGP0`kIV9T=(4o$B_+}69N=mmj>M>}1-t#JT*6G3?*KXV$yuX&Mpez=o
W?l|mopz63y!@$z1*dWs9i4yZdiLA>O2dqvz{I$ZV+v6E(fC~S`8hc@?r#^3tcbxiHqZh)dN5OxRqVya)zjL4cu{55?7{YGtMJ^^DL9g>8o^<e
pLscQ;RW@j$!M}m2YMFU8$^8c@>s;hwB&=-Myb#(2Jyr)ER~Hb_FxGh-flA57F?+tQhkCrz=J}ML*=pK`%n4yqJkS5T5=wcv%+wVZFCxOfsCgr
hNIqKx6$u9>9PT2alzE`BwM>fA!0`;t<xABmDiQ+qp%luSITmw4+4~&oPbmH?c>7MoclG52N{XFrZ-&^R>9E)lS?RTW<kKZ$Ic_gWi#Gc`?XZ;
dli+r-X~d?BO1~agzgCtY;wnZc8qB04C_qqG1)3tYgeShijd3Gz@SU82-E1A9bP$CpB~^MU5d$KYuIW0Os!^(=3|EgPB>Y^q}`144mxd;cA`pt
05!o$?L6v=P7Cs&=iOAv^?ly1&^xPbMX?W*Zbw9hGEbo<6EU3VAHw`Tb+q%aJ#6MOav(rvM;wg`xz~#9!I$f{w|<b_>{c{Cs3Hzi#|{%lTsF0F
9M*w>H|{WW@+IZX0(3nhz8b}=1_u>@Q5X5%FAk5^Gwp-UV^qAMTZbw>J``1o8&=J654flUFjd{ka*Yh%%L};0xciZ#)#mK0|E#IyVAoKLA3hq1
iw4{A()D5hlVd(>5LFmP=1SpSmKo6FJ>_~yCUy{8|6=6C=;aDLPU!VQ75uma<eUDZv^CpgY8dA7i@T}Z5%AwWxO2(kO<-61tx6}Ux7!nABR(Tg
!uU!9JI7BiibI3TX)PzOZd8tBw$rGJPXoGO(_q+Fm2nOe+wgx{`i*b09kIoF-nKY!oWU%1if^1;TsRrDeLXVu#<f_)Ouh&3I4r`g%=+F>hEiM(
j(p~8(|X3JqLXj^e9!%yt8Zo^RC#T~h#}MGV(~(LST5Bsb*$BXml0{KqqDs>hm{4{iSSvt+M1SkPR5$C8m+d@nVVFdViMKX#TXTiISnq)wg#Pa
7I`TUwAp7E>SfQ+?#2bU=QEl<a~_$TaN7}PE$3c7cdpL<!THFj>mnKO`zqyKANtz<FI$5r4>xY#T3tykExKTnvu%%()<$0JKQ*qZ<h2i#f{L#G
8G3d(o~B2aFe7MebCTk)4FP)v2F;mv!)odc(&j0gj_QB_I<0prsoe_urzU|pRvv`9{7FagOo?LFyFui|K<3HL)`5KG`LR&^DcxCxJ#r~7G!DeQ
(j?Mdnp=?}QF6FB@k!^!OSU<LB`}kjJXObB2BH{LHTv+pb9yTGap!ZhUtx1c)*)s`20<Z&-{-H@@#U|bcx&BG2fwy=b5CW!!apHIs+Zb1h`zR9
AM?{NLK%HyZn2fE$oy4kPtG>77;~B`eRs9Eo;3Hb5oZOkXwYUTq|)6iOpp$%6Dy!5BN^z#y4{*^kL~VGpC}q#Zyg={bH$@najV_onDC`ZvW_OT
n6H3+Gz3n3q7+j@+x?x7epoB%Sg<4-JUYSozW6D$alBAYL65sLUl@q!BO&^5>t{_vcdyECRl0?{If9I+9cLQN%cuQ?0se8Q=H5>g4zn9|@5gXy
-)y=`;Q>bAb{?sjUDaD1I{Z)9kP))9%w%Wk8Fct^r43X)zs^+Ty~gyrD?V!a5|ubt#fbXc`N!ngdcFsF=48t}#SBQDtQ~M%kHUutGE6zoh8U(@
9fCE{12&XavjSN93W)S{+|V7Aqr#t-Z{%M^1v)5~l(IPWeUbk89JM;utU_SUAPhs1aL=L)nShI-f{nVPAcb?ju_&Cha}#4b9oyfQY;Wsa(9IAU
2H^naj58rzw7a^w-oB;&ab-}<;59lWbn6G!gXUc0C>}WQVYevcW}HL{NQ$k}!&VTo4G*Ytu4T4O>790!S(8buKCNn3FCS;*N9ChZrgBHM+$d@H
Xn1wnpVww24(S-sY#l<PHukB2AjV*XWHn>nBm64Dk>LhwhTHJyPLf%<=Gr>ty$3bF8>~HcJkmYmb%-qayxCswy`28(<b0kk+_gJ0#L2u2-nN1F
mP1ED;udyu*FRu$wm+i=$MRyyytg%bT%Sj4qr_^Uu#u4MMTgYVorBkJw6RB7;eEjSi|#w`)8?OT!cM0F4uvAKf!0%E63rlauJrGtntxFBlDBfh
U+AXyIVayF)ZoSJmDzu~`rKbXclEp1{&W4}8~3Jw>gPYVm2~{t%s=R*)4^{2aOe2&NyD%YtB7^(xJ!O8SmLS){_&X?bN+?>73-ROd^hvqt-YdZ
j7sYR@p$72<0vZ6rMoRQc50*j?BKAUE9Hx5G)tbVbsZbc?BDG<`l#HTiLd@qn#SdPXynHHNUGjMDO+1!<b!~S=7eCzYVEPCr#?i)f}bwwY@y!v
cqN5cl`IPTQ3HLKWA^`YOkTs@-5X1#^YPrqncSB8{wdS1ng^enGo7Z~W*SYc-2Yb>_x+QSZSo#>aEB~Ex}GmQ#;EbD<(HF3rA9hi{z>Qi+&n2Q
deGC2Ko{&fZSd!#KkYR)kjSpdsw3gXxZ_TW@VUc7ueVA({J0i;|1*{!IrJ)Cd+V+Bt@m5C?86mT^JZRW3gvf?pR8@A)yVHxqrY2E&ivJLlYh;f
e`Ij4cIw%Uo&5t2!p;4N<3W6WuW7FK&4}&fudl=3TY~=kSl~xGuy5J;*qUgbv2k3{)X!#K!`H~2yQRnfc=pB*9l5_4t0O#!8()tc&b$RMx9i;Z
-~MF1b*aWrX3Hx-`l9JBPQRnvx;L`%Fra>@HQqO^l&jd`4A$K<?x>HqlJ)wFWW(J|7h9@pu}mJ?1+p0Ep=YL*z!Kz`6-Q6HL_|8MDFwdk3doWb
ihDZ!<zAXS6h@j%(HBJ<P=}VpZYotR4l+nN08B9`3HEu5+R<h)3TThSF$-L^&I<r>qR%ZnAupU7f9=)p{O5%)pLC6?N<G8hFN#}Tpi7180@vI^
M9~mv={6_#^=ArC#c;P$-QKUHw3^RY?{$5K=^@4zvhRW$?Q$F+Og4%%C6ro)mAr9>mZ(K{;<@vl7++17Gb=-~^!l@7ug$;mwR5Mt5AMUYwYIcB
(Atf9;K4Sj*n#r2);k@%<Vt?_!l}t%@Fv>=JSfEi!bXPTsk#kp#YiePmUbmvz^*_ay9mWg*hgQDO}#v8N3)|g(Fj5_?)FxP&StzeUXnm)bj%b`
T}E;W^${x491fjK!bA+x&_=5A*x9Z>*#V2Zw;KpRVU2e#OIcfTGBA@|#9I7A7qRPvpDri#x&QFy*!f6?he8)mmQk?_-W4icnW?cx>l*HIJRY4!
v;~bn>s1E0EgT&?o6sQopvll|$ZR(d_Hw10&od)R0TyjGv*X!IUB@$kXT(E806~HUW!XOSkQ;R!o-#;OQj`!j*uZ48OZ92aFrga=*=w`5ANN^T
DMut$EgXxNQl7qtgopqI>KW8bgzQzos`0~gCjkV}X}v0gxN64y@W}bmDFYst4AS)Yn~5+!dc4E*nl1KzE<+{v)Wjg@^k$lJX_!iD&mN?^d&#|`
qn^Fpv-a9G<pt2An9))D>(e0Q0cj{r_}W$esAMi#Xs$BoZJ=9EUs-m8P$#dT8yV9TNL*hZTRyGuV^TXbSlO?CB97E_Koo^0^HlPq(Wr)jRnam(
5gxM#{fEV!K(;=e&{OD;b<Y&!Apw(V?J&Z03X+n^+fX+Lx$CUU7xcA9sX+)dFqKxWqyPb<i9^oVx10THSu3`M!a;qoUJ+?l9Q2!gxGs}pl&yaw
oBz>6WYh){X|e?7Z)@8{TlAB|fQ27ns(z}z0vrHGYM+)nA6B3G6x%^tVC1DgkUbL^cnnvz*QxeKqbRDfF7|*XuLc~0g2r}7Y_8uq4mP)M-Q7C6
o8{_CnQB<r^O8|c#%i&;+1VT$485&Fx&(l8sZhk_-m6l?fE)m1zKWFVd?GVIirBxMYL4=z>&%6a#psgfoFP!yEf(wi#y))9u7dq>HgJ5wZ*nk%
hw%!)d#QaduXV~h<$jAo_v{n@_LbTPPjdHit)Cz4uBMREBwyRx?_7j(qAfMPwrfxfv%ago?Mf3cnZNqsd(QXyvn&O75}V!r=;2rwp4DgaoLyLz
b#)+Pji*>^riYy89knb-c)AV3g?5)Z3=x^jvzyiJf3C0oy4G$_nuu@tnXisRh7dkw=upo$J&PO`t>fidVzR{gglfLqFdaE`zNH-mFRdqkoAEx2
L_6GqrSbgYp<vpN1asD*aVZ?dvAC@kyd0`K-ss(pR~^OGrvvU7$uC~ZuiH?}-!mxbG3u71mXE*IV7Y+S-~B0gRDKLDPE>Y`*%7$;=ImbGDm<~W
%0YYMd}(O>$stU`^V#PQdp3zb5#KuZQY&(f#_=7EP+a}t@=J<10m&;hq6M^SvVj&_4rCv6Zg6HQRM}HSQLiR(aK@*Pn?4B)Kf*=%)HpmOwY8DG
USfZd+Ik~@^UTHv8xM=wmDZ=L=Ecvl{1q_;h|b-u|6{dup(Y%&&C5zUKPc@UzGaP+!+ty&Ji6kuVCmlEn0kt&p*~paR&9|F4Z4AJ>Gj(23cuNR
4tvdCIQ5%o`-5n_fT5|}*5-a;f45mOpuYq!XQ_%UsR5P=-tDdRlVD`J{d@5746=Vlukr7tb-2}br+Wj(NoV=;EBo%t#=g}AQX;_=f|mR!y&6{T
-~Z)yk*{2L<3OOa)9HxANA)LnLrP^n_AdMB{cAvf<_7{1_aciuTBT6_0Fpm|bPl!D%k|#kSl5tTp9^lhBybCj!IxH{=h9Eon>VYC`$yACGF`l0
XD_Z~e?zETfT@I*h4CtMu9mjbxm8}sS+%{|KpIXs1u19gCtSTTbvUe0R)GKu0P>H=!glXzcE>84%t3oWTbRR9M<kB8REj@%+-yg)-rqy_ZMfXN
9Wt-qe26lB84nlpbeqy2K5n3#rWdM&Fl-z7#<P`}kMJ~1LdJ{P7WQthc#LU*$}sGpMzthB&L4L`pE8L!>iN}Ou6@cZMU7tFg}NmpqqY?~<pC@R
!jLd|p{qM|C^B?I<dvRet5}NjXY)PU#>jCal7x`J=V6Ogpi4!S)dWaa)lzo=wQZ<|4SV!3SZEGQn|BC@tyt=|c8=|ohb^h;zy7Hu2L}{yo3FBT
CJsY7G3G?3{loK{|ME#oVM{a<)^z%-tOMT2R}Mdj_4bvF&<dOA;D~508XcFMcoGBn_jdK@)>!q3N~IbdhHo_rX+}&Ni;bXK*kMU1BTrZD>)dz~
p5>Gts;L-iv!Dp7^m;7mLgJv~ItH7Ezz;LUPpz!&OfFsLQrns`P+<&4gD^f)<;jKzaR;GxyTikNKKvi$MlCGU9JL8iRM_v0VXorpoy<zLn9FN#
{e0BxE96QV2XPD{&!4!rv9me?QJ&34>f@F}wOEs_e_HixC(0Z4&A<5W5^F6UAf<Y{89}3tO7Y<xN3qwc`m47d+ti+~OFeDMRk8T_*}q_Z2G2i*
`QD?Q3=%BTvavejvog6|fvm4u_^M>Xfx@{Lt0V4H-i;@;?&pu}M!<@>?Ga}$)gi4AM!q4R|0*z%$ioPvf4Eho5)%bPt5wJ*O`3i^SZ<i=yL`uD
mqf$%{dLY<yF1h`OWw%o-~G)RO;1Kq^4{OcKnaj#*t<B$4qBR{61YqQdAq|38H{P!R4t0FUSO|K|EM62IgpMWZr%C79E{<NYlINo=e;DPG$oX1
NUk^|d9AT8o^Q9=Yi6a^D=S5pq=YH_*+x&tM8Dv6nu1Mbgn~%JN?JNUW>lMdWg#dS+~mmAo~wTDVr+@c{A90K-&$j+Ov?fW66E-mb6rEbRycUV
ZSwKb`GGh9kX!dG=T?iUN(!Fz4ML`#3*clh)WdXl?D+m(zq1E(=9R+^$0~VgkSiHVGJ^5U&+f0cU9q&!U!&P6?6EGcgOuz;OC-5n&}qi-XlkS%
h<KNLlld&Ue@VxZiYGLzsa08~#B!$8wrObBJR9`7(GmV|jAZLgVCZ-$`pne#GM!1k`pC7}GpFolCpi|nxxe?$J&*L<GB~sI#%Hd47iwx~a06!R
>DZtD^{2=glL4%5q}Ynh>^%8}&g-Uy7h;#KYfmQcp8tGxyR+FiVx4infJtd0FUI1>J@(<;E@_iUOP8VR({T%9HP_WH^+^T&#a@9MTDut?4VLxO
t!4ztGf$}Hnl@If4_n8V>9y2aqb*hx-D0Ts`tA9P+qPF5gYNjV&d?+VQ`=3YpwvE_D4`Lgc^b?Z0~iFVgt0$0YZMzI+0EE(2hk<AuJ<`+Q!!!k
f<<CNp~3Mf3vLSAE9D1GeqU#r?MT8RIH7vS*CH~@zRq!L_{v$}+_|E`YYNvzFAD1Y(3{@|KKsp@@JeLPySx+&8|{O|R~-21E*BQ-gpp-Ut+Fe5
vB$!-*6RLo=<t|u@nXd~Hc-t1$Dox119gawDfj>9zc#6x101Lr!X#tR=6Le)X*6dujk+70i{R}JThELMR(U7_jtLV@0Rn{!F42Q(nys}qus%7g
GMl@4a=FD~%u$W;O^Y?J12v@E0=$<3kJmag%L1`z>gbVX$Yo|a18Mf+yy^NWMc#*e**t0zH3OYFuqkQInzs%swo%?;Q?jGxEbKZu8U_M-K)r*q
Ri;9#ZPch+#zu(XxuA#y?)NV}6w%#2WIc6NdOlI>9BS?H!I9K!VTx9fy92VB&ylc!_Z1q7P=b^3o!~f<L+88eqxZ0I$ptn%M1BBdR7;;}`|9<Y
ZgKYq!cYy?wj^8L^u)<hbI3j{e1!UvmH-x@`(ULOYNZ&W-)<v%0j}{68m<{pOl_TwkDq-r(hSbzT58-5I!i~5r*$kclRDDMsmIX76_C2R@CVi4
ZkznTqKiQb9d^6qKrm#3$`{Z2g3C_Fv3$xmnQ>dpYqI~xuxYEzqj=Y2W_f;Sr&!bs&25oesJeg3E!%9fRbtGeZ?Bb(3^|@TyahfA?U$YsnTE~S
{btuWbITdK6wE!j@c9q%smagi&$z9^v(7HJaF`zyzHn)Ydbzd*Ca!&!uv~K1&HQh(W_Z+K9?q);N1@<ni@@j3M8ngUVhb|ocR|<*s!h)NLJ7p$
pl@e#o$P8l#libYONLwh<KK@SEnvp_yaQvnP1Jkb)!U-hyWQRV9$$HUc6P>sO_<Dekt?M423CjVfBl@>vlQ_AV!mmQ%P3v^jPHy);UdQ%k$o|w
0bZv<_@}K9YTY@je8~$9;3dKeFyNGVOs&l%+OM7M8&80juldrHM>YDLw)kX=k-5Ra)^2BKZ$&P0+2$$l>qDp8Y?!BfOs75h$wry$-V$=Zv<&|$
c70$C6{)A+e)*(J)*E(VM%C_J#Qo!r%is9zFP(6`_{P_gqY<+{i;Kj|RB(AaeSY?`b#hp+Esi8Ff0?zsG*mi$%ZY2|=SP7re8m`^h=kgXh!-6u
AZw%!oLak+?tb!Xs^3;-sB>sfTQZ-sclIKB!*M-suXN47-ZXaxVS*Oz;Stvf-`?RYU0%49=zfCbhBd<I?rrTXupOTz=N+NXT?>RzlUKw<2i{;)
=Bd7UmLHm8V7^8IhjxQ@#w>i*dViMh`+BH%=Hwz(o|(&pjg5(@Iy)0GU5ujfS1oLw7WWw(BxyBs`~keSH-pqp1GEOpC#QoK?Vig4<mX%Dy?uo)
C7%<jv~jE4$^GFU7^SP4hz&#xcQvKj1ElVC$|vlYVPaXhV~xXon;qiIj?MuDX6Ep%u$P4~uVU7WQ{?EY!_d6-q_a<m)RZ~)+T~}ioIJfisAr<^
1s4T}L#wn=ETYwS(<bx%a1!_W=hz-mOWEW<nOd114TC&yn=&Kgx;zymRl?ed4Epu17Z9U3GBLBbm0VV~O^R&<PN?^ld-rrBY4Xc1p+Ss1!6(}!
W`S%O)SYMr(1g_bQmFieQv=VxA?1I4ne}}o5wu(#F$G7vwSV4~9=`2u>~8GyAKff+p!?Cr{{0&bqz(ML&l<n@RXB2?_a_U)iO<Jv^FEsBhJ!Zq
^h6_l=w$XS)#0*TnD@35@%bsLatfq;=wmwS;vsIowKaW8UYN5;)FCiA-PAI*2A1yLCNU(bVJ8;E-+12P_}pvKx|hyd&8GNus04c{s?xM{t#Z%q
ZmV{Qi-_=>UmhR%U3>NXi9X;cw>eZeHHuHCMcOJ3Or(@}R<=#U$6{5v>CUB8kL$A-sDM;{LPm2v8nX#D|I;uV6m2t4e2ak3D9?^QWaz$`Z#bNa
4Ud|QCcos0)Ibdk8|y+T>s95l&%z`ZJFRw|B}toE(;_X@g<`%*Co?k+A$V)n-8N-Etv;?;oV)=d2NfyxP^*@PUJE2W6`F3jm+7N^4GJAp*EyqS
nVLo&GK)GH*f}&x3Xe3rip0Z4tl4&*k`ply5^0--T}0M2MFU4i$jPTl#+u@@hM53PpB*0=S}`gmlI7?!rwq;KrrncK!o%X##&E6K-yF6dWDsuK
9QH#_lL-S=wR|W1=BL*G;$loz1t(De^AYZeiRid_KGBV8XhbE<lHcifS{<{PkrSax&s$N{EvFwF_mW{!jhj5t5tAooSd_AWK%~Sm=eTWb!Qqa#
j9dgY%(MY_U(+YCq0tzQwem^r;WBb4)v00n*jyZ7rB&<Nim{kQ?I(QkfE3m|Eo(Lv%%q;mW5y?0G?#}Ldts$^)>!757U1y5$0G34F7<)6-Nj03
`9VKZhp>}L&Y-fLYSPRbL{^d*6|c*b+21IZV<;7w0GtV;(sJv)HcCw-JW8CQYYK3{Gq7gv;^p3G?g26t4hg&j0IqZZb7lrf$ZO^(sXZiQ`)PMP
Fcu7)U~ng$G1>l9tEt`Qeec-2ee*9$cQ=a)3&R0<sL#Ag2Yzen#Q>f4e;{AVx*V0-)cyU*A0WieS-T?eGH=@~09y^)hUxV>J>O}0OtulF;e9)6
s`JE&^v3v|drQT`PG2%ckfgiwo(s$`qP>~o`d0CNxBk;Zz9&qqR_A`DE{;*P<!&j~?j(Zu7AspW)9B(9d|1o%5?{HY3UCxD#l$8#U89%Z+40pP
Zqs>m9LXQ@5>^MqJiYsz%NgRbUB$w8%neOxS-ap6$ci=8RU+w<vvy!b*fLWt71D>f;lms8ohLKR8nBf6ZtliMND|od=c=+IjT)uEpRbGMRVERi
Ls?XyiJ=`<8A}iJW74`VWRUt@Af))hHLMHXSZMv<&5sX>PTOYpxq=Yvm!{p&m}3nGAvPCP4}a&^@cmY9^XOoGyB%PCl6bwrfrefEZ{F6MK6~e@
+v&w!`PKdAp8A3To;+x)Napl%Z_-n*M0|(6+!i-Tz31C|U``$QiP*`SGW#J*-veMtlr<eFvB4Vy@2(f@Hk5l6cn=I1_UV6oPtHr|3{R4p76tIx
O9`DG`T6<JE<)wMto+SQ?I+5XV{6>;_L#NaIrmfTIyZj8$PziaHt>A@aJ~CZ#*wmkI0gTI4{kn@V&;j&->hv3pNg?^?x?@r206Pi#<Y9gfdwC$
?;n*oaUyrWW!kLrM_iT5N9hS2^n2wbFNM{Hj28gchrsC}U&|=#Tb-p5{2+Un2SLxt>!4Y5SP}#%5itMbl33B6vm66Yf$7%$y<zL%5H{~9`k<r}
PXi*o8xUEJaspLVJ5Eb%TEcBmu}3$Wy$*b^|Gpxsh?PSCRvUEqIs@0*Xq_I^6<1l-_vy*uky+3|MT`ns4L{K3_VV*#jPV=|$su5|#XT$-Xoxrf
nPdz<f$;{wB&aTx#&FCMIU9lScE4d%TK#b~)8ugzT;-oqA8X)bIlqtB?>=@)Y!-#2p-iJgsH7ac)$HKG!tPNAJ!<QulMu0vQO9f}15|s`FalMX
CqT{?2uMqEXUJ5qhIj0fRfG*&8kUG;0YN=5nLrzYjTmSsX`~E20%D=QR_i})&DBIdGXjxpX1xavyMgWcVAM@%FztjbJPGR}Pnq1c8p3JlzyK{z
nBqFa)mpdKf!q!X(+?w-PB5W45`IA&6+sZUScaG@X<^`sPzI_6`}F|@*<~_j!FrrL86unv*1fkjcyiZ%^aR_<Nj*(|P&73Gb*K5JlUBfVV8lE%
VK-?<fM$VIUAntBP)}!Cw$kk*QS)y-$cv<UCS>-6SW}Jk4g38TLEoe3HrQLCB^Vw`ASx2G<Im?DU=2w$&v`pp{yl_ZdZO#XNhRs)JI9}3uRe@^
Q|hVfA46Xu5eW+x+lKpEY2{>`ce_S0cXlLjyjp!&qKDe?!P(O*xt9;6$X=)Z5S!y^HzLEwdo2=>vt!;IgXH{R$~k=w%hi~Hb&IO5_1?({cTD)t
DVPJ8&gyMztr6<lcwyIk>a^&5^{BSD{7m5X*!jlb+%-e#!=30Y$EhD?Jej^LH#1(uV*A0^-FRSqmCv|G`p9+RgjM!JCRFPg0WCc0nn43juwi|1
0EO0713xhfo)+35g|rJ$Hl@IV_PGn|rGLN;D+uuaQRE&@c4XI`X8L^jOg`_uDenym-ZYwMN3>&;6g?@!RVb*Db|z+GH`YW4cQz(Mp_qvgXC@@B
IHE*R^lUcUHyS_#XrSQB`+D`f_vwA+mi~i#&pr7&-<Ri6Sw=gw<p+G=*8cXE$A%|thM>UpTK(d@)%T)+;1A{Cy1jK5;?&Eh_0y4Yb!%4)|HGC5
J0t8#t1x78kj~<zBzWG{akFkBy=rxw1pVc-Lkn1WVZ*G>31+JK><Pyr@^?3@_X^czm-m4RKNWQl+xyf(-PqJNsS0Bq?Df>ZS1&21m#6;?n03tk
=El*Zjdn{++-ac84d2flm#(MN>pE0&`cxrK!M5D|h3g$pr76O1eEBE$`Kt@l<*5jV0v>ObeYpRm*Z8$vJDd*vpz_pz4wc34qOIq|5zqB?&#!)L
Jn_HA_6AI|#XG+E(OUQZk?<%8d|zjOlKbtGw9gcoz19IfuupD=eX9sB&l5`2eZ8~4F<GuSFUUOejEsJ~cYCnBuU~s>fN9RL(e0Iwdry5kk8@1l
_daZU2zmocr^iB-)%8Y|KJ{piVpyizePIir(HCBJ_1Bhn|L$t{r~mZ!k5cNPKigbuEEZeuO?UTDSjaI2^+8vy=Y;ue1x{5=z5JXKiC2u!K5vzJ
)sLHdYt`Cu98cnn(OQ!)%3!;grL#|4?>+qN!N#^`bU#_%>Rf+scVGUK*LZHVhrdwspP#ZnbL>y=Fh3D|u7&`nuo~Jw*v`@=@Vn9(gU-mBiIQ3x
FYYPYDe2aOT2C#mSWy<<mxKnUGGa*zDVBrmMyIekw;PexuV4GCUAjInAg09b7C$;ua6t~T^R)eVz2IbQtGjH|YiWkeh32~>#oxNv7E2fL7oTeo
CH_uh|LzBmw*J2rr`A-=m~v3)Hi_{orel&C7+kZ#=6;de+OO;nx`ho(X)OVbMig)*`&Z@8C)|JhiL1o4>85Tu^5mFB(36q49@P^yrj0Ol9PZ7%
0rn5Q_uixapI+s!kDiLQT?Tc5lO2^ZF$e76umUmCLAW|J{}z;+ODz{awmf+9o2`5Gl^?Eh@Vd_}R`Z+JqiXf>kGGY--N^pfx3j+dyYF8otsFYM
=$kFwv#s1<cMjj}@897cZ&nV}P_s6K;ztMfmZRATF44Mu#26hHR;+LzJXEs4&YD&|Dv?5d87r;ywp!~xxY*F1+H8$(x7a$kdrgSeYXPdubn<TV
ZhwC_lP86C1*NO4D48_K;hPVR6uqli`4|h*fIT;QCN`2@8uz^R732#Gc>;J0UWcu1JZi@YI_oG(Lk^!)8o)ZiHVvzYn9Bw7g@y4q(;nY@CC)Xn
I3Bk|9emH^H!Mw)T4TBVU6$FZUHWS1o0pXn>8kB?%sJmoSxP#x5ep72sft$s;+-L0tVmqe8=ajXVTLgy_7UHhvoGyK8XZ>V51+XIXD{$yT;+=|
s$c#K`?D{#2fMfK9xXE&kqGV3crG-X5@r8m+Iz5X%RCVu{^FrlbLuv$>@q(rExz+N&7a(j-DStZakSN)1oaUDj9`h239~1qPY0<aCg-tubz-(M
?YJwLiuv~T{ijkj0wHIHlbWLHd(b=)o6ej;nNd5%D9x6wK+Jc|@nnu3>hR=VRJE$<3*K+NO2>$!v*C9vQ`h+lAKl7kb~gcvpGO8W_-Y4(A6iZy
2Gfbg#_00Fw-5HqK9V1FT;_qPV>oHIY&GKzp+y%M;W$>ItKT{IjXyTW2f5zH#wYK8$kB-c6FB5U$rG2Fqu!sk81pMICP*vo$Th*X2L!C=_>b|R
WClT9D3IT5U3jIsn=9;9@ES{$K$p$o?A>Me=!dOQu=>*D&eBi<Asstj9174dEf0_mQV4$!7&{RNrk;H>ZOnN;f92%N`H|-r!jZo?A@+6CZeQ&f
qn*Xk)GU}y@dn_xrj5c-UL}WW+rYLPK-yS`1~eR>h|jX<S;HSba*mif?%!*LBLVGv<f#?QE0%V#(|b(t-Pn`&Yci=?j`Hq@6&FTC(&w$Qq;B>6
Zr#}Ybfx-u50oj$M6mV#OG~yygrE!V^YdO$+-k8-ogZROrU^H8A|7+9(Tv&ZC9~qt?RtQu)ZnX75bS!R6E8#Ns4o?rq=+G2b<w((o}I@Mf%D=L
$i{m}kfz8MIi?`K<7x4)TW5&nJDmsH)K<1I+;N6z^N5p`z4e11bZ`EX2vnu!&hFmP6Qx}NMW^`~C`qzkKnwRd;-3EUE2qy<j_)SDjJo+SKM2jC
qF|CXBw2Slc$Z^e3*;S<S{5z>&&VK)CfMK*M+||m&qQc9!PJ=AW-!{qr0)+NA4lBN$J;^&WRYVA8km!D$f6e-byvh)HnlA*YRQ^j2_j1;aHq^R
nSF;<-9l!yV=kdN!Ig*F+pTKTdG#_m5ky==UpM;CTy&iI+8a<iLQ`f`hAvO|^3068ZXT?>RiGb6hePpD%E$EK?uh@~x#7>vO?f~6d@N=4V}7BT
+I;*xh0Sj>rmUPT)Cy1JuU?wtjmdLg8SP|~N00eT#Y^0LQn*)SOD(r+K~=<f%;nR)<#(6sKjm9YP!*mK_4ffzFX6|sHv=%eLx+P0PER9Xd10YR
Fox7+Nzn>>BVA$Qd^0iZU9>sl!ODWS#v!u9P6**YL-cM{>vQfB+#aIp0hJ<!f-#(0lx=$2>3`!35rL+91{FzKrUGh0-l2;Sgn-*!XSH5Byt(4N
Jhu23&k(Er{^*yiU--(p?TV^M;h012tmgZ2r@C|0%u@LZ5j0uH9JZ&ceyko4b)ZaP<Fm(BVxkVg{jR(kHkpXP^QWgLzWs};{KE&WH7rPkeZ4e+
EF@joUh=j|eVhlYN5Z{BT25jn)#^zc4yfHV`d^6iE2fk4<OssGZHAGI5o9Pcw*c)vrL^6ey^+Jok?F6#Se$v51}AA220`}NnY|HjTs6qfVdkpW
IC-)fDoy)s>|m%?ZUJTqoN&6^F3dbGG_KZrI4&TL=a8K`Yiz!MLU_ML#DvvKaO0lduEaWw|M0g$u!cQ1-1_oWTZ`i?RjWA(;MOk3)H;BXWvoIe
Xm2UatQ0_b7cx}QX2_jqUcfM{S^a+Z{;!|f)3(B;mp3Elm*#w{rc3WUT)jFPHK&8j@(#oUMR@*+%`HnlwVXrhC2a0g;`vKE>)D-MGTXLw`f#Gt
`}G}}+NvX->FrySkFJeNwFm0%N|K?RSh~lt{WR!FCsTiXaqP7}w;pMsPYz?aQzXpo{eHp$ynBy*&^MRuGiocli$rf3BfZP^o%qb}?vxZ$uWyc(
Jqmg<Gd(qRZhBTo3bC<Vzgj2*=3TY3FTT_r6w6s~(C#SJ;L4_E^inQDbfhor+vBgq>zDj{C2)CJa$Ef#juv{G<xf^>3PAIP+}8aYpRISjr);Ok
@U1&QPd%HTUUJO#`Uzts9EgwfSh(YhkWP=iy3z<-UU+`|yj&^SMfu{e>UJQ`7v_5xz0D`BT<(ely{JrFx^nT-$WUtKsQvdu@|PK_W%7i5;gbEz
xcyPB_=MZJy|PYrHty_r`!;*RPn8Ly!G8STmcBo@m<Ih3HeO{hbG@4hx&yv*sTVx1gGWQc?o^+k++;U4yRFS1h)mx6xFhUAx;C6RadIjH3|o-T
y?$bL=J_Ph)x95NEtowvv2bGk#qp&LA6^~mY>#ye$ny%9m{v{pwQs%tqv*E|tJ{6xgZp6dj<dHps{hiFz4==(O^q%+d@*k7LgiJ#e(ioq$?8=f
>WzMOzm^EDoW1Cf9u*!&W4#k;B20bp(vx|dSlWKF^FQj#k9fm9)lHpjqfAp03+vH`Zid61_x_%kcl^Ug`?ejy(@QGMz^&OGsYPCyO$q^Xt4KF@
;k!K#Dp=MYqQ>8>e!-&d@qVVYMDJz1-NG4f&Xq6~Yu2n9z>$dK)P=dZi`M?>x?}W-XyKyq@t}Z|MXm1}``idQ=jBQCm2(s4<0#KSs>!U8lB1|Y
3+iCO-ls(+Z5AO44tYw#zwgCnJHdsgeXQV0-0IjGf%G~G^cgz2sOezScNx=z!;}^o^ofQUYtj}cW3-xF3pNWRSd+n3)%DKt{RRYHHcm#IQ?_a^
Gc`T>x`#Iyw99=>bn4m=t<&hPnf0qF;K8BUYeo^5RsfWK*k1$V4U<iC*uz4tS3c?un;}UV_*w>F({#&N7<Y|LTBal*$SRyo)s28zki!^Hwn8qD
kG*;GQ4DbZo9O&fx2fn(?8%JsSr95unAUXkSEcr9Yab6gkweZA6^~r5il@8{KwU_zxTH7{^aP(>-CL*)opUA_p1~Ymm<v$#ie^rD+b(iNm~1r9
M=^&P?m!N0DhT)!J;cSMfnXC|D5QkK!T6)HV|n9s4(~CQTmxty%LWG8P=A=f6We<RHGOJlCVgYLw&km+ve^r956gh{{AddU1}YeJ%(Gsf(}_Zf
&lzVUN3Z9*r{=qbWNdua?qw9aF!$WhAE%mCrAN7!8pD|bZV-+XUy9*OouxHyoES$BV3jm^X;^ld=0=m%L~vUdIwZK^-*^|j`Cg#<Y%sZ}@b<E|
dm;SP&jU$~JW<(3_L&K|NqVz=+-4qZz@Ph{_RlRJ_I|nAzVQIK$(xa&RU9-qOR!z;RLxSS(W2~uqsT6d-aOnP@)%d!t~PpN3qc`R_Fer$@6y-A
fA<ZmVd!U)7}9>?mJh;#yrE^&xm<1KkeQWw8^F<|OCSYDNmkyu4|E(~JX4>$LixW?P^#tT2fqYw)MBH>J$6@#ZGGp|Ao7L7u?yLYWb@)!d;iJ-
gELf7X~eE?OuT!ae18M#xDV>2Wjm~sSsc6*G!xNWt4p({wpNie!qG|)?nS=X5-ht4q{bxOvsdqJ$GE)>{;5<1PV3QN*`bQw)GA#2N#XaO;&1Pk
Ug=UNSj60(CG_C~e14^3@Pz}RRygcvVbMm)nUQ{Xr5gVk6xgTso5hm^J~j3?N9TUnQ#Y&IR<Y@F>b<bl>P30fgr6ri`tAKfxwNTa?2ft->y{%C
zfFXU1Ixx*-(2t}cb&r;)G8f5tsb@pShugOA2J=oAJi<+pu#{xsobg&<KOLn=^5|;<>$_Yj|!G*hgvBW%hU|mMlofA$Mmil7629}FAq))ag!&0
QQN#V(fmEY>n5p0Wx3>upAMb;6=mOOZLb9X@#t*5^rj%k(-i1srMds~$%!8-vkyLdQa(FvM$aEao^Sm7bFG*CkaL3zH?!w<@>9J>p5$u1d2jN_
BnyPQUMHFTH+-vK_OL0!;`4Q6Q9nP?-_+mx@#^m1;`@V6Sfm`=N4(n5l!nQd=+c$ixNIc7okkWKN;W#Vh61z@5el2(05g~A9P^JSBA<%i9f3Z|
UeBiK7d_8>F=UeKib()?Ty;pj&{6k<4vDUKcqa=((C+K*vVC<0B+9dK^i&8im9`5!Iz~ozt-fWB-+HHe>T2}zn{nT8b@5De`19W$xq3yHA)hDQ
giEBu2|zUq2HCS8g-_YwH}<8S77=XW;SM5YU18Ge3M*pc;J~UiXM#!PrK`?o|K#Gk_p85NE%nEfWK^}-Q~t~6dUZ?bz@6K6O^)y%zPE}!g>d(&
nVI13UUzM$^fSbMLpgONp2Q3(0Y#>wcGMA%4*c1=#IkLfvRO#@jjz3eyznLUawtnGnxoO61w|qIOvbMEf?f!lIBQ38BSYS#>ewjP{l2{S1lg;#
oAYFI&eN~)f|+-Zi(S3zWp0w4hZ<$34GjFiXy@;+P2RXyvNmfMp1m@E>VNebQmmvxSU~9VE*Xe=kS2xV9f^|)SiiuzsunqEhqB@VedTM1)+Z0I
{e*k8+;@y<sxxKGoh2gC7MZ?w-!*kAJa#O*E2})Gu}dCz9BLH^O5_9bo@Y3ddF~v&T|9*1Y{}#*y9Fh6^J)0bBMiOz>~B(EWfxw?y4lKJu~XvQ
_JpYFBGL(=c<2w#oxl3^q#zAho_M<GmgJ~6+9(lQp-0eAfX&X-wb9M_`TawL@qG90W9T1#xi1R|PU|ZOlDX(&UYc94`o8pe$GK-ir$^onpkQP6
4XAdcwwsyVJAN0!*R7ITJ(KZbbl7hL%!BPWW^pXT)=Tdm0UrNJ-5#?e2lq{#ES#&>%K1|M)=|05o_w`j!h@BrW{nu4+Fjc}b5`NUCE@cKHZlk<
xV!<`wJ4=9M=JW|=`qtEk2L=9^UlOKf=V1`&Hh~t_iT;&uOq(KriGyC!69<}p6S;gOzoH9miPHBSF+}chUvPyx)bYH4w}$z%kmJjyBtf6jxmf3
w7>m6-}=n25A5cOwGEAdR5Wd|pK%IPrYj!EnIT->^k<`86Cgw%Vl`PA)Tz??`pmg$GMErc7UJpz>`8m@7#&glk4+!{INu+Bl@7dG1?HnU2jU)r
E44pys-OR+W9U-b<9#&i{477WcXv%Dwzn+O#~8mp1>XRz#g8U7?p+-_+@F~fcc-+!{+j8nDo-)hIEJO?Qr15>rHsEaUL)q;wz)ow`M<LyPke3G
e6lpc4RcQ%?SA_ZN7l-1>SlI8o+{*LXt8!$b;&l=N?v1xp?=@18|t>hkDi*`Cz9TasanHo-=u1svu(m#hAaC1wTZ)jh9TEcEGhS$%#QrUCGDlf
l!cu3>~25qbpVNkuxLiI3Z3vc;h28Se`c7BxlcM@9ZHVRPe7-fb&K9D|JnJtnIYSlD@V6hX}51FUfKy$UDgl)gVF>=Bmz!%Z%TGuV!Y@ypg5XE
UbGeu{pBWQ$#q{jHFGK)wOA6?xR@FyGh|=XpYV)!YA9}ftb|o}w~O6-AU7X1cyV-QNr%scwUjU&BRxwe)W?W7mK}$?y!(pbHdMP9&PW(J0*WZs
$DNURucVt~)^+fO5hUd`TLO5PhJ9_uI_0s<ncOo@mnxbi18|$H7h!l56A?hLP>z0!YMSApOfo$YG#!&r859F-K^Gz4h{y1=07|Xj<cNcMy;^6$
{m<G=7IQce61G_U(JBM<G1VBTqaGZVx;}H7b=yjAjR@c%;P&E<A(TW-ASe+Yj9_@S#}*eV4w17ctk#hf$=VG`6dMV!riBB#t8C%@YMCpSc57P|
O;g9+zOxn4bn>`II~?amOpRR`(L>~YPpapgPddzqMI?NbLv<>D5Ys&-T#M?6Mqy=5vGFN`(G8oMh0U&J_02#1Vnnxi8it*m5HB;E)9LKyrZxLZ
X&3UoICK)kT`&ouxZ8D7oD2YGd{&<`Fq9DMPKBWj*d9`V?n43BxYH0gG-`_2E0936_Z`(u%vB~^Il<djHNLJNAE;uA0G1n;Oec7z6`cg^(ZIq5
X?p(T_g+1X(kLk>mYQFT05Q#fOuKhU<%3Ut6*H#cdRN^2z!*rSM|=D>J8kwbkPlqA0$XUSY|5Wfz)VyNdSr9x&6l6MQj2`!?A%nEpL+gTg^B?+
OB)}&fBpJs8H{;`G9K&C=<wY`%g%w@|L1n|;*iJZH|5X}V4L{f`A0;U37teHzT*qcS1A!LL7w`os%ng;!(7_pZA2^+BziJpcRpha`)c9sqO7y@
>z^NH1kW2o$(FRzE%kLLIpu35wywWk??zxP&vb?f^8Aa7r{XWAk`tBW|FM#v`p0wsAvNh21GAgP6)bbuKH0OUohv2vpd{uhdoK=AhoQ88;Oo&v
!nMI;Oijq=qhJj5%yquI;P{H%K0D&0xM^Dxw990c3kqq$A~geRnX!+yV`CnRS{hhkev$QFD%Tcj8y2T$$~t{u58~O`W-Z**UwvR*v;XNO9)!(a
@Z@(cRi|S_uD9QB22fi-9RGCSx#jpHEOs&FPG?e`;MiX-o|qdQo6VR_jHnmex~UnQ728h?npDnjj-35q$1-i2W^0y_(D<dGT|t`%Q=T(_{?d(^
rGtsjo#acQZ8myCs_$8hiA$2z6b;z5Dw>&iel>Bn5gcmU#(wJ?+>Pw-&YKW;6h3HR`DvR%A&n=j-ZH%a=f*j4%3-!XX?XaGZOD{B3BzCEK$sMV
%$nVzH)}lHE?W(l;Dd^FGUT5L^m|&<qW4;%dE6h%;clc@<u;x)x#CtT5pkx7`B0{e*RYuA^RS+jHEa>W9=nqoL*;O_2ro>}z3}ZfhG*wob^;xA
)Po(BCwRnX*1H-(g0fjK9C+G?Mka)Y3hsm2QMDoT(4&qCzT+A<3`O7C`$(Wv73oqVdJkZ^?c0N$BGfa6s=bA<<?P8!dyCE=ZL_PpFAv$r)9xuE
manZ@Ryd(vse=Sn;p;`+mT<rpQbv`uH+m*EKN*NFQ;)2=iE!2ZZpavij#y`{QQ`%>?#5WT(`nN*ZyrurJnkSwx?Lv45G(<WGbCEbn?V`s>y$O^
ATL60v%{u&aozy~YF}VEUg^Qb0oHD1t0u9|>Wad`o)kW8W-T7V6|mXu{8VgI7~Ja9Mjc|ci1*Z=ym@&c1ZsovXV3K`7E5lqpDp#pyq)aEhZ_ku
Ipz+GIo%Upe~@lXUGz;%`5<H0T<SOJmKo+DG955jvlYQaj19V7o>9p#^DG>*1Be6llS84P%V|e>FoX9h2*LnPDI7uMqh`O-PFiesnKB1V>$1%m
l)N6SM$1)|euUVXGUX2{P8}iwoZ$jpm_q0VZL;!;T`kKdxJk$;`GXs+_pSjZ8>{DQn~%@xJS!@WS7&>n%z!lYPX<5j##^J_k6rUWD(Nz4)>Mz6
8Q)6qp)cFOVZc45k6b9{xI(>57%!Y!mWODSqg9hP)-d>aYTy7iEnJv&s9uDDq6qVh<HPdcP_Y??L2T!^Ru!Qo9aoq~_v$+zJk+cpo_3TFakDBN
T9#B~JOPd^MYod+gnLRBt%JBi22k$J-OaCjCr6%6nyuwYQ}wL1z4!t!aWdpQJ7cs5f_`2`5@({p=;ADoc>Wn`?K&cdWshfm321u(O<*4N_|1W(
U!i;5T>B$p#xyu@VoMxY<5q4z_fFq38pg3&+Q++N?nLy=h}|)D$yaw4g}B@d4gz=#Ydg+V%3cg&_JPfn+}4sub*E4JqPEFtD01ox$x(a=7CP|R
JI&GAlWt^b7$x;gD=uHlbaP_e(7g+mk>_0=*H-%cTj%FK%DqoPpWHl6JyO=*pR7JQr5xB6Ut-Ta!?kKr2<^33#r(B$tILAvhKa!Ibii0k1!R53
CciX7PAm=Mg{zl3T^oIPEpX?j;OhH#JMPF@*TvV{dbY{R(X9=mjFH{n?gQ=XwM=5qiPt3%r?MtY2?Pi<IKhf~w~?g^YDcj;5r}FztamG~j(c}F
TsQ(|rl*L5)g;#&lVo7f*CZPQB#`7#Y4L24z}A<``p9gbLHT^y1OsFWwHG{0tufdGn^MzzK#7tYv25WTdQ8(r!U&8KuRlv#p;pReDX$cRmQK`s
1{<A55DQb*)X%c(9qsICm!S{3KHt&P`1QYA7;rv&{Gx5~D|?y>gBD0Rk{xTj=8M}%zEyA*QjzAqd1zFKTx=S%M<TaTNR}T<g{KM=MNp^bphMxP
i_7v<zR)Qao?CFV4*W7vL8HcO06B3Qa9>FShDGbyplow!Y{oZznY{Q4x-SB_T}L0+xPEmfd2roJvQ$|&_AtfdodP1WHYoDJ^62>0Kib~-oI$M$
e4{2=8V84Oe%;54YK_hAZ9mQn2QI7NIJM{;e`aHaZEM~dq96)jqR9pjYSzw#^i$gJzTr?HEoseK6R9plf?-<}&J|GsLovF^R5o)Adq-&x4m!=^
NUCqCi%ouP6c{!a`Pon7uM~G2YC)e(EV5u%mD<sT$m9iH0}vUE^bNk=EF{~C2bomL`IyXTUOMdtlOEO?8zI~rK~agC4anxfA=r6&e77_?mpKQ<
J!0RWh3PwluliXTsJQFbn9fP;8{fNl>k+|s+N8$8OyGcj^unBmi@0Qwvfj)#5nz0=zkK$E6Rg^7|NcAwZsLi!Lh>?1q}KL*-L-8bj5kFt&y-R@
cSzi3%LnnxF?vScxKjw7zZm%f#ugu}nuLHveQ}Wp<Y7G<UyAp->2W52)4=btch<LRFoc2nM*`19IhmSs2AY~GK}LpQ2|DNiTE2mL?`Ox9pQ@IJ
^=!%(PQ9LSz3BAP?XmUJ1xFX#%6lGGZH3#nCX-Xs9$T6mg3ReXIsEtE&pQVhv`7zW&8N2x&rDnW;Y*KJAFC1DE69eipF=>GUq&nHu^>`y(J_X2
S3g^rVlTj&yV0E2+jFGZjCG9*C+co>!czAScLO5b2nxgHw&Qd_zK}UepR_{;?2x;THi<j_OoOiCx@qH1bn*0wK{HS+Rx~Uv@Xm(WTDnmz{b;$n
)w{9GfBHy3OkQWr9}sm=(CaylJ!ES~VpDQD)xq+Qjj6AO2YpNdMIf8DlpF}GMnFGaYwx`8W}k`7Lu@LUinBhL0u5^kD5t#jk=vENr6mJ*X0I2J
fxY*>0oL6obM>%<8Sv<rbWg-c$J<iXV~r0O%c43!9tn{<J<i%htK4B<U7A=rM9%MsXM>n}Z)b}G41r9asEO)M@a@mIXk@s5cdxUeL!G+)KwjQj
zwr4v&VS_x%VA#=z4pToJcU7**=d{%l>X&TVd_LNY+;V*ii(+oexcrlC6oS%-h&|bnrZp>pB5h83rvj$EU>K8;}Sa9(|c{<1ZMFb198_o4KFS4
DdpTdd&1yX#8Kf^zbj~KM2GD-@TSZ##Ci~fgQyy{?(fn0-O`RLc33!QuX40JEFu;?G9-8XjMng|kroy$wzm#ljAEl#N=Kl@wIOx7fZFagyQ@1*
`3L~I9Y7o4w0KFl;p9QHrG0Bq;*?L{eR91CSKD43q<ei)D0H}hefxHPC!dA<_=Ek%Z%MIwKo?-5+cG__poi;%TMV=`uP>R?HvzfQf|lbb?#k}k
8^8e#+uT5*VK6{_53(AF5rJq^wqmO74F-pNwMRBYMsFP_Ad5FxTy75N|E5}ye~dLHO6%{53e&pB+}}=Iyn)nw=rKM>PIw5hIV(ocjiFtzQJqL`
kUM#iCP;L@a<F>++6uk%FHbsMQiCAFY>^nyW!StNhm>yS*L&)J%{_TE;8@DTFm9=~Z7GY{I$3HpD7jha^cvFdyKISpo;b`p0!n<*99C&tx!(&Q
P0A2Y_$haDe`Tk-Vy`|;Z>|;Y(D6;P+3jeWa=e8xGwL93cBlf=$GZ(2LzJc3KU^!AfRBIhA)>i?n<Hd)XSMAAFl|33q|a8r-${9H@87Niuxv9o
yvd`Fb88jg?^f+~%JEs7d)R=VN_!kQy6iOndh17Z&%*CL?;q8x23szbd5L=3^1-U~wAU6(C|f)mXU(XQi)hvC+duqN!8^FO)M+f=Znu4h*~4<L
c31!*V(_o~1GgD-w9Kx)Y_!P8px*1>u@Hj{$cdZ-l3L)CN-I+~Da?BzHerQo4}W)SYkz|{G{lX{0O3HwUlVnt&v1&DmGQK}0yYsha)@SY=K!~#
q?HcBs^yJl00%f;ZuF>+e!jny$=lq*XAkdUj@#dkAJdl9E(b37cUy9u?{rAVh`XwPx+}O_=1$kqEe;QQb}J#mbZ#l(?1RUZWL-KiXjX7iqCv^f
Fwl&<Pq?a`zS#lUQ$AJhVHD7>Rp?LF&A~9R{B(I`6~hG$z@OyXC)v!aTU@2wY?mqny3rH`Mpj08DBCUYEGi*`T%penNh|_C`s-b0T;E7n)DnV#
rbx#r2&|+-Zo^=kgtDL<SG?0cbXbrGB=-jlUFbA@LmSl&Q^_{6VxtS2Cu>?{0}w=|hthk5Ba-N-CQFmv)LG5q^M`D<jVHD{c<}dmCbxV12{z0Q
LFPIX%IF%Q;H5&l>jist*mZouGE`XGl2k>++FRSqXw=0c_}cgX-{b{mXFC4DNBcA0fOEap(}3nqUVk;QxpSM<%<ZuI+SaCI%{ml|Ykh_623=d(
hex$gK6avhbd=vpdhCHow9j|OFt=_|bMM{rsna%aNN9G)2-NG+i+4c{CJzP`t$#oCh_(!AAq(I%ta`l{bL)JScp4FjArnWIj3@gxO_@2|Sh(E>
0gH;eSW&1c#Z1e2%I6NVr)H}J`R<k#4WvKb!5fU&)D_(X47IfQ<fc>;1|=0RDF^Px+Gfa1;+^svqfos_ZEL1?|MNQ~Mc7CBXhqq7dSnkKuEzg$
0c4r`V0_TG!mxu+6Pb>wS*}$nYRiUKQ`|b12#9kdcH<FnO6jM#VYS;Idgh`^IINCZ(r?vaUxaK~H=T+PwK@5z@vJ8Mlx&6Qt+K^BVbgoGY3svp
47U?&KRd5c*|E`1*a~tvp_DbR->i65f3N($qoWZJ9$*U*PhHR>$a)oS4iM@D-;Q|9S>->E#+1q3k0!#sIATVf0Ii8c*KsT?+;;KgMrnc8aM|K1
miUdW+_6<~Y;$0<9OvH1hn|b=dUNkPwU7Mhs_x<yTBx8;X{u4;ima`L1sEvAX=CWRhM#}YkiJ>|zSJm7ba$Jzh5{b%zG0``afcS&#~2cHRImVN
4hJoD^@JD2xx)QcKG&A{VQO!%Cb)-}5Krv(or#msbG3CAU^t4;0h3Vq<}XHQy<Sl6Zmsx2wSWt6q3uZ<cKO3!?QyMEvHahE^|SU~Y2X-1e8n-4
wyHL`24tnZY~-Ntgljd!8gsXGE4AiJ7FqN@7|afOgXNv3m<gYvlcQpSXP2XsUUdxak=3A^Cu48_>@CLTpiH;O>I2kfL9l2?g0}(-(hOO>8p#+b
#5*kc$$?GRymz@!QRHBUxOH|xB9gwG1Lm9!%cNN{L;uw8p&{6ou!YBXFV7z!?QTs-k9Jj~B|8S9Zy3^3u`{RhTV^9M{9Y~17>QhG?Jy@JMO({)
4K&D;PBYmP{Q!dMrg9$;Aur#L1KSi)48mH?Y3mpgA$IC96BdAzZu6YzgMhfMnL$o#TLScG_<*8{nyG|aQ`>ld7j-e@B@vX9P2mO_e88|Zr?Rnq
^!Wbj=GzTCWpT-nRTFbsvm?;io(&19=#I%h<8SODJG}1~?*{E701qRwVsc#Q5;e8#jOq<rSNHvRkRvnx07Zapj%LSKfTM?d&~+WS=7!%>{<+Y$
bXjYCcNFsPJ>Jpx+4k6!mAB9yNjF(>8yI)QCkCPCMb{vyhX)1AF2mJwUAsw$P!#NOf$`B8Ba(u(piTDAYsO^l#*v_h@$Y~78yi_M;aS%i4#-^i
v}-e^8b5b<+pXPIb&UjHZ!tEb*MDo%lzq_HUUt$#sH5Nzo@jy4?oy*`RyIX?yVv?9aHsF5SNGAn!=sDh0Z!Mr78030vUrT+5v2O}n1l~@PCVje
V#)SebZRjZbYvot^DRS15Yx1etS-98zW$u+wWVkXXIzda1I9_Hg8`)({k=M0l`Kq?Lfr(8l-m?bSJh~gmj{H+dIUig(4L(S$l)oIgY10$LhOIP
OwOaazkk$O?N$$$W7du#!}S`lwJWZ64VE(f!Km{2If4_*>S^O%UuwW|<m<wLR3ZY_T8p`n?^m*+mNnb*NKIANB&g8WWe+6T_z-A{Vj9+K_qVci
r7~|PGD9{_3LM-4>8?s+cpkRmDMIpC5SwTg0FgDm+T*{Tki#y#ww`4R0Gx+gK*ws6kJBUlM;F}VDW}BA%pzMqz3BaeRLK7Nl0KyEgPh?E!Mr)`
!S@I+5W*b&fa<_)9HT7w;Us}zG>>@)7L_o=D!fHG%mm`aBnwOTjat1Cc-GPRw+n@7izFZxzXzPN?SJ^5&~0@J^rW46^NWrJQJBZ;-#p{6#`#LU
tqA>YO`ST&dXo@CIy68U_|^csYzK|`ki$+YK&OUfm4vF*07UbMy{3@V4T#?nSS~Sp;KK?6+{k<W7h$8)FLm2s#?0+Krduv+e>`2a1r1_NfetK1
3K}_sH6V}9l~T2RYrfgfi(vUfT)OWA<wLgH?<Kc=9@cCJy-t;}f$iK_NLo_;W=!{5kr+?0QeSKprtMz4&lS0pV!FrHX_og^1r;1V61bAmD=-S%
A$z<Fr)DBUj;SjSS4c7=CQQ|7E8Pwpf%rCz*vmr(54RNHMCOX;)RJp><Y3UR_GRUWEh-gJfl2)M*#)z1o7F(0#q<x@X65O3zkcDRtIu5+OG>Pv
r~{s3yDI)!cQcW&#>RMsGvbLEPjAO(MF<po=DGNp(KGH?oZL~p`kqOtp{`I1LKq0w6Phdv59kKQ=Gpzcz1Z!AbrXxiqR`M=Qr|f2w(451&#8@0
<(NLY)!H$ydx{f}pL!O=u-Dq>dwP&;&J9jD*QmKQ%i?&-W2A<L5#H44%Pih+4XPG(Tkhw~CLCzl%ZIsUehv7^?^$oIV=X8E3^=>sab<W;l^K(?
$#)sv5p^l_n#AaRiN1;&MlKen0Sgi^4m0S)3w$VAlw5|ML~1s(5AWOBy>8wRd!pj;`)IK|FgWHSh|<BNm5zMj)z~wqhvpP(q0SEYx-LLeI4s*q
mZU^SLhy(3&a`KcwV5e581`664{e92n!awem#H_OStuWLe|>kmeB&@=<E-Wo-EI@n%Tp7Xi|GX@07C<C(PIW5<8Z@&(H2|)JUHcvhJ8e5s=TGy
Y{KE8`1sC!sBDQNl^`uInNVG`_v<w`ns}5P*)>NRY?`(~S=sq^k9SznQ*&`L<+$Ktzxr&9OfBwJDv%y+{mTc9fBh@0bjpYQsseR22IY!=Bu7Gr
!B_9P2BO17d&csF=TMC7+h?8)%)Ow?SDdwkeLglme{bK<b?64+&)vVRNr+SzkBR)BtDZGYeI)wzOc-GStJJ19^ZxaXSDu^kXd>xpXI>DxJ-Avz
<-unk+_zOh;nO^j>bUewj1EpZ{a>~c-_BQF3VOgs2WdAV#vpu@4GPvM*LEEFWQvSW&RH{3_d>lV@>sWd#Pn?A$JC3?+t}&#sS6t#SaE&RLI-TF
p(+}?;gfH<#BC6&aYqkK#ZFna>m!^NhiQWgP%<j6QE0^HErdpOO^b*F!|ep%i(NH@5t@D+jNwEZbPPgPb~W;p_HW!Qhg<`woqf0u1@fF1ZCR_k
YM|D1n+BuL-`zsj4r-6eK788lJ__#t48l()T#>P!X+|sw>u@kUjMl-K4eFWS!07_4(S<{4z5mRaZwJO+Z<L27AmZ2*%0Q%v@ifVGDO+2SxX|h9
?R5<j^d052iA4J=cbu!6Zw~$R>{k_S=$e}kt<heN7uv?HHA`Uwd=&Pzb$dI<gfE=>l^M$?&+c5vJV?nm@!oY0W`(dK>y1P`01i;LW<QJ%(l8es
P!o-T<Q<?EH)Fm}<pFh7oNlo8GObPB>9zW(gTi>5t4q1$t4i*4%rcmY_B0zl6}g?BySq5jND;gPuzFm$20!)9-}Zb@KKfSZYyY9MfNsg@pCj?>
u~^+~f7)<C2OPRaSq7ktoYA9KxoC5sEFc=}3#5JbO})2|mQCb!g8#MWI2S}<cYt*%ExY%)wk(P~kGYRD(K8yel7woUuyq={g6XzDu+EK{aFPi-
X(l%4pWYn&Z->&C0i<1@v3NomG(X#2ovZgoX-PU3L?Y4b5Ft(yV^Ca|SlLx!C*W)+yfGLqu)zmW_TdaO`68A*aP2nSds*od<Jrd(3parD4zu6R
?NDvnhD5NY$BrH+^*f3UOxcosy(=t)T@@PWKN2t0PQ57~yDY{j6mG*^Am$F>*2sdi>oc`QTqrOG1DAV4INwWO7%iWVId)ll(S62P{Mr-u(ZJ7n
KIc}<wI;UMH@k8Kuq{js3?JfmdKOT9F8GoDM;{z~uXm&MS;VrEId0|w<2}7)x;TKZfF2AR2EymiPx`?<Z1#{1v3=pN5Yinni!EsdtdKHm)oP~b
PtAYm&PCzhCQq!m{OHI`1atY5<joK)cs1rP&AO1}3foA4Tx&1wI;RSY&%PtGA6dro7PZMf!EtnAyqWJpEogK)v`|I#e9)=-Yj$`n&~{smIoxkT
5%dbF`y;8uNLUE!sL91Q+oEc-WdZFj#n#j(ZKl*Q%S6>JV#!btOIQpBf<auR2j=6OD)HRn%kxXm1)KbXr2lJQym<BbGwJ8-d#s6Kgnk1ggchrS
xC;v7j*S0U{~!xWu{{V>@o!9lZ(cSQ$Bcml_RVsO2^RJ`Pxp%uJZy`^T8Io;PSp0hCO=eV9A`73Gt(F6rp<QB<7swWV9RWK$w=GOKoZm8)&S>4
TBS(kux9F;dlV%!6_!!t0nlOjt%d|LgR0c(Gz6m$AVowMQ)KkpAQ<2~({8+nO3Jj)H<we!AbznuH)(Ok1a4Hf%Z;oKf=UAw>5K}x2dhp1?Az@P
STeMp?P)=&br_}Ji>ta{qJW+jahgcDLbpe%u$RS^3jMf8^$Ya@FXd~BZmp7|Qy1J(OVs%s8S|pNmC#6{W`fkw&DJ4U)OC>&J2ikERAG$i*T0&A
CoIE>XJ3Bql(saA&)Jw78bgY-7vr{D0IsP9Y_*S@Gb3Y?V=3%4NmtV~Doi4v2}L_FPPuGkbMSx8TG49!Q47e|b&c<Unrc5Pk6!-D$V;z}zdRY5
uz()N%-F>NAHgP4hUtYbW3HK8P1)bKnMQi@DM)ETCGViJ$*vLV(V?Zjf67_FHJw%<M2`@AM?|qQWGKzHfjOgn%uDRHcOI#X;7s(<aItT0?+kN*
VP-^496jksjE!`xe$fCRgY(;ghCy`%WTYq~eSaV?mZhS+FzK0i&Jv$L*lZ~Sni@d$y`0wDrOg$2iG?swGqF5oDjZg_E5%peeC3(fo(rEE;tfcG
Ig`xg%Ul3xTZ6n58z5}PY8$FSH*0J|GnqysDfj2juuiM5tq^q(Qi?s*$;zAqaq~E+$voWAM9I`{QbwIeEtu3I+HOs^^yxa@?Ld1Pb=X&`UA~du
kt#IVBg`$Wy4lIlB`{x=mBMk4n_LUl=A0KujR%IOJmF-@BU1#+bn2`HX23zM(%Q^ZJ;u4o3sx^@bkv<Xw^P&%#IBkU+~aU#gawu`_tr`SEL4Qv
)7y=Fqub^B)iE#^D{9kD7B`uFj5#tO>rTV4)&%#CQ{#_C02nY*0aF!FrDP0lHV)W<1dm7YKqd%rk-67=<m)rObfURulO#b0twt5<_&bE(D+IzC
pVlZNEy=|rx_h*%hmv*(MmfDv(ayub`6-7<E<E_nFDp0ifnmOE*_R+EjiX?4bSRc+a@F}s40mzv;YD~4P<8`8m(NlfAA(YaB86`=1W;OUtJ!<C
#t!dNJ0pECD)|H!YWJ$Rmwpd1zehW^P1K&P^mEW%Ufw5tW7gCg=Ft(QgycZNDX6S_OlouIpx%BVxof0bteAV1WvsIm_r!fmYS;g#hpz87g;0Ou
YCgK~mUFr@GP>_}^&?3Hcgj7>R;O6&qbN<*Uf8HEmZr|m!t<}e&Of)Z<l}(+(ERbbtwkQn&i&PBw+;ltL14(v#`UvT6`<_5&0e#Bd~2wZaNSum
U(5O5yU&y(b|xGsdXF0J%+G|$A{^{G!@VH$#5=s3O7{?-R8IiYedBmW%kCobDnof<MZfE!%dCyLGxH^r(WGl_yuUoYS1?s06NM@>zsX)Lw8amc
rpn$%K0~bKd)r$#iydlx-rt2U8`kN4=I*}l;ohl&6zZ0y+-f57xR0&1WbHY~_*Mu@@o)f>E}#{QXONuch8w+RfQTo&=aO0iX>(C@IjqFgA+Kex
(fLQ%axY^mEz}NehmY~6wbnK<*y?dYtA49cX(@=Hf9FMp3(^ViC*yzqF!J0d#GrsDc1WqxX&=IKpTT1fpm6{kSwl}60n3J!+R60wxzqWPP~S&`
fyh?W4%@BN$mp=o!jW4${rkBk?!kEGKMjwlBX26^8M4X0Q=5N3JhDu5b@ZaicR^7?_s33GV#IFB^Ebmg_v~9w+=qk6TF%$$Vfv$P^DWax<qX1{
L^Xlddi0U=_%N{DJh#1EI$D8>&|Y)55}KUeT_oy2F_$g%h}O@&S8@f~#m4L>>i*oycyK<ozqfRMmtvDxoui&P7@`XN;+d~JXszC;zjWaZZ;^2~
N5`7w*RL0fH);j0b9m5iZ?|ZXfGBGVP&OX=CD*WrrL7C20U^(o%wXw8|M1gpiK2RCY30BP8X832t8U)9u`<wh<qWWO<5N`=;;!dIwxri?AQ(Fu
0-*BSZ3fpPl!v~#G^smr<6-TIVJzZ){%8hsC;L5*pqb_11W>lg<-V?9%~sA@H@4ec>*oFjx>IiN$~1)zBNx7#2+O}}cNo-Le6*82oLf0~ar@o4
xykqTyGYsG>UTIT;8C+X?t>rMyKh;*hEt?yWb7+&@;&?B<kQ+!R2!4nX0_Wj<i4Im+EXFX^Pqe5o#mO!=U&^+^W6h+w^GT=)Ox$NTKFInR_6k}
2K!gm%ENeW1zzn;$ej+}g2yXxz1V1Gb3m1X^EwrJsivUk%(wpS_y41Dw{NyedESEQzIO8nWD2lpPsNOi2+2UGKN5LW9Y{YrI;dQ))(Rq!khx8o
$!^_#EGV<L-oAV5cOPcU;IsAXeI6?`mFCKL%k-r)EmXQ@U+1o14WU-wx%tWOzY+P(^Yx9$huzlRXZG5bw)}zF4);%f>#p_VCNUPr4_ro!Y?_>H
;K9ay#u^V#R5y)-r?p}&&w&92PIV(dIK0poY$<#jJ01jlD~%rdKfa~lJ!nMPDa#**dErFd8i@^9qyjK)N56nSK>)wazGUs#Gce(WJDl5Ldge;x
^(%>DgWE3cR2%z*f4IBn?&^fwH9AhCc6B#SAJ(~hZk_(WFATkTcK8C|C}|N+KpJqjFSS@8VnW9lw1v8P7EuatQLI%3Tlbl%!0;u1G(=1+CeVD5
Fg33H*(J|R(m!oB&Dh#?r6hVt40JaO1F_y~Sy0HPzz$VoSQXyc8gwa{Y4iqi5zstJQ*Lm%YTvz4jjHVgsbxdNAox;j$>Iz!z@?Tq9WeZ??C97V
OprAU(9zJ0g?ho}&LaD&l-q$UNbl)#_3fWox85$G=6J}a2Rt}8i~y>tn1Oaf+t>+*@@T)+U=XHWtA-B@pnTZ=7dpkN^HWQx9kAI(6zi;9o$|(B
_XQ>m)(v284b^Ex7&Q1i!R;_iq5_W&OwUc1&sy1+W5_}{8VV;pC~77Ohgb?$OLiDY4oJxp4!z`Q?^i+)(`itCd)NzOUSQB$sfD}t1a}3fs`-aE
ZvOT&Q3*tHtxmz-_q*r5d@{ad(jhglKrD<xsPpyDjSpMw0+c@yptLltm-pJOy$MZl_S-h*pu{|=XL^vU+Ir0ZIz0;mHODQu3-v*J_ocVq&Tjkl
dPyiBQVk~C3?U+2cOOIM)WgvH{E4x*ywCoY6EfJ-0Lz730p6rc&f)C%$mbDc?8N_1(R)70j-FSZ01`j~>Akm=nN^kLy}9?+^{)MGZ$u|bq`VnP
6SMrV+rf>EiQS0}?Px+9Bdvzyh@|M6-OVQ3o9k_PUs+Y@y+<N}1dwpKr9S{~yz#_&&N;siZ@_%*terrZL&WOUT$Vd&V{&^kmsB+;@2%6j1e!PH
0%xa+Hn&G7E{y6JX@^n(dZSm+=+vEJzOi39&L?5;u(`6C`ivbiSr(r~_N?pmKRg1)lpZ&tZmN7$!Cr>;a@H(|VMy=ZUe3EdgiN;I`*oMhygDRu
I~B9vsTYi+!q3CSCP3+`=F-rtFEH}dyNC9Fy(4}?ddmjmv1+8S@RBWaI8jNeVh8GR`0}Ukm7l;)mkdd#B~I+T>-@!6&Tf?)#AFRGTJSDu?I^-m
;B%)*MhGKHbWB}b8tu&uZ&!77x_5VHmwZrCbV1O$0Q>x`y=lF84mVAEW~h$C{*zC9M}memMs-7{drb}gps#c=o=!I>`^sN`^VCXpwYIl>(U<ES
$=oLom_kyMP0q8sW@P;XyDBwhIT#%3R~-8S?@gE=lLtHb^;G_eHnsCm)vjH(bj-{V;j|Ffb)gFX)GYtU-@7)V$B<v{9N)XQZh7^A;o2%P<k5TH
FZll3CwmJ^SIGMkboZk?V@zSw4V%DMv;~Sp$eQK+CBXeswpaRmooOclB_sxAbmyH-R{dV`*p46Ce)|QZsvi65kbm)VZddVONB%*puXAzK|H8Ki
m2U&4oQsVsgDw`Yx=}}O_5v@dEu_gJ2<NB9PTQiRtvc9Enes<w&2xE;NE^xwAH&d2m9y$R?k1!Y0z!k(z#wesb<`4&)Ha~(Uahb*1a*8c?$sl)
4y)xbzM-h?ZL0P#{o<n6nKK17DBrkWlJ_1x*?+ugYSvCFxKX3NI(P;)pV4TPr^A+>Y)%&CQBjB*%LexqNzp1)YZ<m|bVU0J3FF-w+H`W)q*x3_
P@RK3RdjI?5e)&jQ-h5Udy&&N95G-B4*a`P;R=nZRGoH0Y-Ub;(gWMxEscM;C)Sc0vysGrhThk@wG7?5Tk9wa3a=kI7P|Wcrq)>;GNc6SfOUUE
qN!Y;$>vf>Q+_LLGqk%YId9Qedc4+-*(US|rtZSprqDei$XhnG>pDeCBx(d81$5A*f+dIoCF|gkzolfiKT`&ivT}#)j~sPakf4dC79g!owJbm$
g~wctD5v!aR1rWG<sL|NIjOx<WC|c<)L>Pusb=un{2))&DkYV*If?X2=>XatGnOY`c>4qaWdt%a>8ZtUQ&Lnf^Gqfe+uiO)Ce&#?VkM1?$#Ys0
F;dzFHh9iv099<gnhBwRvZ${l_Y>IeZmGjc;Yg&v;offrn;kb(G8$w6EQ@kd5<m&HnivfYTaUl`hXDDmd}j2FdIN@9*{FGdisdhcxtF76W{$W#
bs-zLG`Dcjyx{#UEALGLTu&7jopTI1vXqCFhd$)k${w~38Y{=pOV2omf(})FPu(~qA)jUBbYWl-5kiZGji~t;VatQ97JK+%^22upC}-365tSfH
tLYq}>NbuJ_wRmDAS*rZkaNv`FTT=xb4<y5e0_RFgo{Ni^=Z1-(&!BKPP;CPzcWW>_um?FGrf{C`(T3k@>zXhz!d6xUW#eWhEpR0VKuJydQTxF
RypX4nno_S6P7>!I%2=V@YJ4ThdGYXr4+bx56=s?X9nv+#|+i0c(Zdn`O5d(U(bIEICoCS-3W-rOP5^NE`>(}OsAwZ%9c=DzbG*i0}iDGs*Fy#
bzuGEoiN^5Jg?9Xx5u#b^h>CB4AlnGtk09gl-~^Im#!oTysZBt$6^1uL`qvWU<*CgW`A^g@3X<re!aB+VS{aCe{rZO6v*2folg(CZ1U83|I6PU
GAjrVm0;gbH$O}J=q+DZG@DP=zDP}OeEEVi@dDhQ8;m@4<teV?m}6Li%!n?Gu@s08cS2`+fC^dOV-LhAdw6tA_T|jSng?6h!~DXfkm2bI){)nX
`=)--Y?k2Y01Tn68ZI~Xu|@`Hbh5Xoh2P$!u8r$<+?@?Vqv@MvPguTf(Xe#x5Hd%?cFjNlj1Qb4DZfOCNv(mNbSY?e*#E3wlS{L^YLzV6ohmOB
`p$&qo5RYaYZ&!Cs~yoDEL(q0c~O<Q0U2$yQ!BWMbwe)mQo=kMp8VS>9JBT5RzFXCk~%5m$bhh}&Xqa`$IcpOQc%kJK%qlg+!n~n4o9bKu@0>g
KK_(>upQqP{Z>XIj`t0%?W)io<1#WOJMsOK((bp0%Ia}5YsLW%M8{C|xL^rh3i^Fji{9)PlzOx`9&gN!1R%8`s!{dq<$fikFH1Ps^q@VV=^OC(
$RP{n0|Lz)KsM!?R_|6B#I}kB)SFE%Z_?=opK6v8445Jnjqm@kN~92r`)oV)Wu8bRGJ!zZqd`E4(dv$6x{9-+d%)fb3`v$J=B*CfIWNTL)HrPL
cZ@cb*N>V&vj^yyeJ;g_OCGHY_fE**1O!o?bITt#&JGQj((7Cezxt`-f6L0*ra|bQ1)*q&;%sb#^DJCWl&q;{Uc<*clbHaZ=^PjzKJga{eYvV~
t9}Igr4B%rGUl#&Bx%9a8U_HQS|Li1uebZZeWxm$FxT@Ytx#nBem`QHc-;ISjQH~k2E6k{p58RF;EZ2moeS$mf#F9j20Nqif5Y2Kw7HG^R<?YU
qvC6gn(|UCS*_lb`UStr*|@OegKWzDBY|B%$@sI|blI9YGS?(?TZOT5pgRd1Inv7yWatEuv~a%Sl<MtcTGT0mYD`HJ%!!8>WX9Ub4TnGM)p#XK
SR7@S`f6C7UZ@X8VZXUMZc13iJp2gYt>^3hX{bwc49DUu2jOvrBvtx)Skf};)!5J>TVdi{vy+dD19eeDGGYZIa<#p-qRPi>ibr4Nv#S}~!Zh`~
y6~VgIREkk+eBYC-NhPuEo;qi5YsX+%}$fE7qP)-$nc0HRz5cYhhfzL*M}?&OgIIbs=6fzCfVq{;5NT8>KTt(es|FRp8;3gWVOuL@ky^Qa#q@t
v4^eJMqbGAboz^+*I)>UvQ~h1<J;7g|4;R{EE!d(O$`Ai6*_)Sv=0t@Pdl0YhK*z`MElIk!(+qqhqN75s516WHIv7I#`VGeGlM#>9z1*28<?88
Fj2-$nuD^Bk<$y)l5gCsuec1%tDP-#Mi3nq?1cA^a#=0%Rn+@HVt~R|A4V#-#MFu<mlhI7vvZEfsijn8GDJx{szRH5h9nCJ+!I}m<Fb-@GTlAm
j!EwoEPB}#lEsAx)o;yHQgG}4A?|;a)IU8|8=5^Xdj%L>zhgeG5}~t$+NOu!UHjM{sJ}j6w!spwvkG0FZA$&K9jmFv9v5oX{X$PGdg{_h`e*C_
kv(t+whyM)@|ND-m#)}Rh}5Zb(8)Inm+Aafd*t=AEzQ~Feuh;`VqHy2r4&W<9D&o{yi`TQZQdtd7}->h<;(usnV0hiT)rq5jFW|yGjDaeM$EWY
s&z4+UaiTuOG&=xzo1$CQ*yw^zzhy|N4<U#aEiR-Q&`DXm#O8d^{R@<i-nq~jA4?b@He&%sz-&g*@GDDrsVcxk)?U44|cn>yhgrxXw<<9vjuJ<
fquI^Ds!9+8@s&K*6V8D{zm5V3{cTi(LQ3tn+N#J)U`qD@Tie4s`~pV6j3AzE!$tFg<KPUY#rE-3EQP6Vl<tU{7gma=8A2)q>>f;&B}?RGz6s$
q}m*b8Qi&qEr8GtNr7`6AC-z|d7nx`>{1=5`74Z=XSzka!9%DDLPgc$D4MF!&4Z1BXpqCv!y0cI4r$dWL`W6RpKEF$KdqjMXtgk1Y*K}hIyDBA
V2fI5z}0bE%kN(C*$-LMVfyx`D8(rtNYT9O5_5JAc@n`(0!tDKWhs};rv)TmSL3pN!eQuNu*%c!E-a`_FP+);&$oM!S<`Ln*@RZv(~qQ9Ra*s-
p$Yat0BB&_Wt60W;$Cm8C|#@U$b2k6eI~CpXz31bs!7J4C>Ug=4lv`bTw0ES1g`+wx>l9&YS>AQo3vdx)=wCUpp`208u?r*rG@-)#*W2hz6A>{
v1Y<_H4oJ4DxAR?kH5WVOd%U_V%24%EnY{adw$k?I>6ZOl?2Egy6PTmQqgIj@@(E^<(Z~XSA+skpF&mp#(sSXP>j?^M+vooHJW5AtL?X9l0{yj
vpd_!biW##k%RzVOM8`~bJjpK6pAO!0?-`s8?0vYwF{0y|00vB=Z{JnF<F2#HAw3S8S8yo)1N$VQmM$pX2ziq40cuD5Ur04kch@&g8=kQzt*b@
G?Q9$SgBB2B+C};^RYVZ$@~yrr7E#u4_2$o1659yg?AN(WWH5vv~3C}o-=k6N?zGMtd_0^M^uQ3?-{n^l~f%$cGE6XzcXTVYWbnTAQ-%+q>Uv&
uX7cPNT!ZftP>|~MpyI2+LbnuD~g8@VsV{_Me9HuPAz3J2w0=KR@}`$25j~nWwV-o%;(c1I?GEm_&2?&YKu&40_N#c9Wk@nI3eWXr2dq$fs~K-
MgwMzO}&?mvqnr|=plAz7#kQi`8ZnYTN({a`=+hFz(CDsA0nlbJI;;cx~{=l>sjgQ1OSYZzsz?P<*DGP=vOHrv<r2^c6VUG&-6|G{m;I?{{E9s
mycLv;f8D)l0E+5{Jc9n|IGCO>czan;ItoY8dVzfy7jaXAMfO3+l=SB(`8w)7Q<3Y%ofWf_vknb`;U#Pii4JH%8m&iuw(yv)`gt89$EYbIddl9
ns=Rjwr^NFXS8~){#hXMm(HO9?CC1vd(u?YZ{0TFdIqIrsB)_cvoZ++yWFQNqaW`Z9?6rQhE1~)nujzd@5MgUqkb{8FjNBvdenvIrUt%#O;Xqq
QEF9U`>`$Xs8}i3`$tcj=p}13*s?i1Z%@;grFx|Z71S=XeeqjY2j$MUo&l_v=CU14K3@j(w_30Pz+?t$QIB=*15l}ve3;{GxZj6_vg^l%CM;3)
Yt8|Q3qlTGoGq&qgi;ynGDc&bwiB^x$a$;P+$OQ#zhZoLKs^j#M_JJ~eUAFpn@WWhdU<^G%n)oZwro&dcB{0gQynNs<nXy@bL@<+Mz9sBM>Mc}
YTMbPG_uNqU|_^Pv?%ut(oRoF>qIJG2{+*$s|iBak|o8aab;yvhsRg*sm-nCxms;Zt>&f;jr$dKebySmYhNC$ykGg?Cso}`ZgKwUSiROCrDv{>
if4!U^?i}-AV|8w{Iy};tr`nz=O+4xENYoPJ1~Ck&C5nkZ{o5%%h4q}c;A3mQH@k;K$C#PE!XV*nrmI7C5?oq2QB8a*S_<={NAmx>EGzyT&{(b
EN1VHyBK^q=FdllFu^M6bK<o1(uK3t<ebSE)H{*QP-4?Cm=aPCyNCUzK~)|H8-`9z-)-bGPCgnm_dgeQn2V?p<LtCii_<4*Vwzy+s%su&wMN!v
GIwiOtx-Qet3|cv^!3%WUIjXq3>20mt2GiYw#-`D2cT*^;8pD^&$bl9D$C4^7oNwLf-f`a+)AU^Np_tiuY9oVr;ZFgV}sKQ>*4sCMbQ^s?rCNq
6t-d}f9p{O``wP3-NAFER<}+xlIbBdG%;v449m~e%d<Lvlyn)!jg#LT7~;I4kUW0C84biUj-AD@MRj4}X+!6te^2Wd&%dT$P@Y}r8f;ND$0ca0
ea1d@RX-e(&(!+mF`zbozHJq<Qew}KbXk@GM3m<!EcC}RJu!=41)>nkF<PR!ax1g8*}yiI>)B4`QJQ&t@2Z?JI?xvZZ+pwhq=K@jojpvyWf9&s
zF-)BODaB#=5P2kIUMT?be$s_E(j~_Hrrt7yWM`1Q1v^wp5icWV~hD1@cZR~;ePG(lQp-|?7cR8ocrtJ`<G+8e-)^k+~|P2*wy2r?Sw1Z_alWa
V?bZU9UIMLN#>oY=@_Uv**h_Qr*D*#Oci#5>jj)TKso_%AAHj?ji@8$Z(TY4)?0rxf9m&b(&0$?;8KtI6UUSq*Qkw?JHJ&Y$=Yq>m4epd(MsRe
LgQ1;$TPYjJ*4XvZKENBGvre%bWC?P&2R0q@9h_#6y<M37NfFC!wu!=Y^RrZ;BG5TuO1-X!?2#O$P8@on2vTWP|D1qqivCr*1wnyg=+~<!yd7}
cI9{(|5We4W4=-wd-21u$UpAv(pq~7Y#BA+_|>_<D=^BpXOXr8?3Hd>RqFALi+@IssE<=PPB8uBeoMs~SA{$-Uv2&(E^8EAdoD=y?){hdKmL)v
lnt<5hOX^qP>IKACw=q&<LxKNYTG+L0Y5<3?tR5RRg8F+9*DJ^H!2P59(hBBA$@(!+)|OC`)y!mqWNlc1Au^U!0$YV{L3@_rq|x^4)pI4?J2kJ
!e}pj$vrg};3}Qtf5E-CrX4rcuw(K&k$?&?=g6PbvX8dXB5+(fd{<X(c@W8K1@W>QqkjIwXIe3H$mqgJZ<N&;f@*vJx8Cwlb3>0OWe6%d47u5q
XUwSV07zP=%_s2pZi<hey7A_9vlA7b4Bfc;+OsNqw<5`4yfSgC(jEEZ7oUCJr*UL2G_*Egj(vbe!VCQqjvPihoIjsK|M|k=Pw3^1>iPpgSP`Dw
Gdx;V)BwajvhWI0b=@6!$Nl(z)d8(iJ;o{c$2@x2Vexo!SMhGgd#&o7Q@yn`AlKZH()~(}$+*AzivIk;hI+)6MwXc;KeM0HOL9bcytlWroT)#a
to*uuZZ_qzKpKNUmipjq&Y}wpOs2WA;;0zdR7X0X4d@kb_He=U(%Bo<sBm8`LH09GOW2s6C3aXgA2=z-2HAj^o|aHmdyfP2#`HtUX$di+xd(J~
=qOkhY9b}7sUELKqf43rqYCLc`mBXsyUgVnmH@RtKhd%)I-;XxLTC?I0>~QLm1_EsrKgZed(4S8TzJ4~QW?}{!;raGn+<YKMPr7)rD3;nzh1SR
@G#KxvLt=Xq<fgvucH)lzN2Uy$vBRi%>)cdC)8uNDXlamXd4!-#AVdHqQNMe3JB%9NfQQgqjqg)+tbThJ8?j{YUV)PGC;Km30E0I|NhodtxYiI
7AWc?`VqGUp6}O81yu_cl}6xuAVasI^22PbvTbfiplQH|<AOx&JpTvoKY80THHy~2N{xVJg{?m@G_F2n?MW%lAgav-KH{T&kP`AyA|P@|rITF8
1Ev088n;xvuGo-^1gDyo@_n^}NwcEQBhKrEun}|X9L%`4GOg5g$dN9OaT=t2Q%SB2me*BKr6dXRUM;{c+X1#zYK208(QgR5lt>$8jP@4qvt%fV
YT{0$#V`RdW8jY4<*v`s@q$h}L;BejMLw>RMT#ZkRAXsEo*GyAbQ+Z<P-n$fvk~%Cyk=dSPgHp*Vud}N6RB%V<&p#;PUj$E&k1A!BsoapG!-=E
9b4Cjl@}tI1txo)rXFi<7m*t8Pyt<lh8>zAojPhw1tO%~3;`CeX~NrM&&V3M;vJdOsmNu9IHtB57@j>-f{R2->7pt(^-K2)dk$kuR5z6ps?BdE
cd19a`PUXvmo6Dix0y(TnZ=pS6}v`nkpc!7mWW`LKHDz+9;P|>;-9@8`r7NVUF!Kd>Qah?To#4fSQ8PHZ4i82F4eoe&hs<Cu<Zpr>c6$aK44mz
sD5?dJA6Vb+4B33w257+hb53=k|v$>!_G<lzF%k<Ai*?s#_mum`P^5lJGuC5bm;on^$TA+Q@#DU{-c{h?o)|tw#)jDSAvAn)V5pTOC~#~ow+bD
KQ^-VWwz5+$?bR^)^i7i8dctEz)#dy?`D@mW?8YhV=ZL>pCjs-7`ids#Tk`X%?q~Sdg*8lXqS~90(Ia({yaY7a(gU8=%CpQ)_Ss*@PelGf6afg
TiEJbU*9OGimf2;2@X0`9?3?yIfFvhh6ViA%I|gxrCx6{-Rxa^?alD><Hc^tdiD~aHfrvCnW|Gq>JHZx8fER$rpvE$hXli*9VdjkX=ps;wl?ck
!BWZt!ilsk2coH2vj<P~qlD~g-@sYvgzcARpVy969YDS+`}(|6W5jXS>TO|t4IaLuV)1CX0CO_6@O%Ud3OcR&#L>hWUO}WBLo|CGNWG_nyYqp(
OI`=mnJ``p%7D(&bq$WHg?{=_QHrx3oq}Knw|=l(_>A65m|91B;%-LWJ0Q!{gh8YI<S6cjkpOPze$<*!-z#SlS_waCsV<1pw8o98dAB^H$&C-Z
A7#GOu9gL0(mg(;SFEuoPND|;yq<Kxb;1K)^NAm;4uO+%lF#)x?2B@{cNDZ19OI?w{X=h3J5!hQBEFIrmOt8g{w?>p@9^CKdF30YZ+v$;JikC0
VH1uXlTU0t7NT=%ra9RAfq7B{+?HN8Ye$<cO@@`?16DoUwd^IN-2|^S*p(j3%a;ybJ`>q{68kvOoO@<)V5}CpPCd0~A=kia%(3-Qtt-dx{ny9J
&V<3@ik{XVwrX)$cYkQ^bN_R54!4mfF-eN(9r_?TrX_c4`c@il3);&A(%Y|0N5AI&#AW;vQ<K$htpqF74GC5NvOMXN28Z07r@rVaop8S5-bXg*
@wv%0G$SYH(ENF~m8%+Y35ganP1*j*hX3QQ8a+#A2NFK-606(d4n}@1jqA&AT#h{b!d06dP%D}qOBdjbBaOC#BagIA{sdpkYxP7!iwJr(s>9Px
BsUe<vXQCPN5y~sQFZ1;MfmHTfu)(#ePfkb&#xa^&(CI5=gqbID9<uT#GxEiwT?}S)QKS+o;jxvKZA7>#gfI;mID?vI6C5Zf7M=GJ}O+8y`{ae
b>+`9`R(I-4@@L(RE&sj7zOExInAY)YG=>bX06A4EUT=q#26EYP=dP}f1=pBLpMvNc+Q+beQE8Oj~}4LH}lIoqf=7YS{sN`n{9)8bg&z!yf|rp
?(J7jeN)%7MGDe`G5f;hVDECPFiAa@>thfdN$4)HHO1NfrJ&A-JI!Oy&at}vtZE{(^o)OLX4X|_%3HqutR@?8Q$!`7C(hz|=XbhYk5C+<35tTf
2?U09RLivLgh^y9VKj=|=EpqDS&-qKJIgLaJvu*>-%ZANTmHx&XvMk?cUx&z*y_Sli=-;lB#!Riam0?VwFp@<+nE`>R#`zUy|6<lkFWN6wNz|N
z(k9Fz#sru9(^qCJg_~^57>Q6`CCzDbF54RmX@6J#)B-_uaEQ%1!~P_V<vyihKUMrpTj=V=!H!-te%EtLo=?$%oA#j1?-_;%}nh*zI?P?s1}$4
d=eR`s1bGD5_n`E8jGH~aoN%RiA8)gc0I?I_X2rAtT%wvax{ooC-v|NzVxdbPH9qgcv=NsbjGxu9G1W5q|x{9WYChwIc(|BYx)CNa7&j>;B(Ip
J@uzAphFH1mto6~wc&G5kn>$d@LMyHs^!(amDoNMl8;V1Q>A*HCTmWUtc4YN&YG%N_ZRK6#Q6Cv+2-$&ovgXZO5Qb{d2d70J!-EqJrHXK;3@i!
W7gqXn26rYt2)HaW)x5i+J>(L48QmA&IedkYTQB!orFt8>?s}EmgN+PmNBXU@J^6zsnG@^g50O(N@ce~M@>IHQ*Sl^#AEZc8B^+=Pw_D5jiT5g
AxXgL`f+0;J>jBpI<t4wsGI%2<*R{i)!J^d#G%n#=TmjKP|Rd_u2wpI-m!IS13ppxyFY|GdAbWrtdRZkPA|Nun>Uw<ecE89-I}Tr!P!Dr3g0<+
Le~=!UcrIBFqx|N`a%Jn8CkRW_=-ipt*I;OFLY1(2%y8+)^1z048DS@xwI_1)Qld~V~P@3SE&pbBo}IQRVv)3c6MIU%EDL0<NHr|tG!EfZ~gf0
C7XV>*<L=VF|n+CvhZmv(#H)A498nVP|g;z%SkPpFAB0t$QAO7`*1#k%Qa26WyVUVPNgu&V+NDwUL~!BRp?$%A-2R6BPJ^;wv*lngZS;%dOXkz
3l1yqEa-2qwQ3*BE#9cbG^JZ2TLB8hq`zcpdW_<Xr^oN@#{>ASw}S`CcFM3XDLK-i(9HEW33sT<xG(CrLPo{Or8+*{g*T?jTxp_0^r#QY1f?;$
biK;{hab^I1i5}a_xRUuO&BW&?-CSCXR;c>_tEXO2_FC_clJ`Bp}~^DGLriAlk2m#bL}73^WF3F@ZEp;ly0G59f#DR9V%xvK-pws_p?|)Pz|PI
Qd5Wwj~RW68{cqUA4Qe@mS=8!{f+ZOTA!)_HDar4VzX5?;?`k>MQ=Jx8xeWH2_CH0i{%)g3{a?6D4!g`sYmh=PtoWzJ+Ep6O<;enjH_8P%aev?
o)&?Ftp<_J=;p$8rv~fkY%5B$sa0Oz=Z|?Kr9;i&<Bj{-j*Z(ZK}JPhXXb(K#2ip2l}6v>*X&{I1z#g<c?#;E_CP)t4F<U(Y!u@8{*%BiYrB+k
ZfOYNm1cG1{D5UhR~>Qc)LgYd*Fdy5IOZ8swDl(ld`s9D;G?!OZEWY|cB`uIs$|+^I3}u5z4?IN2K3*x_OiSH*g!6u@7v6FYAMP?(pa0WB@`yF
g*-tJCxVrn#ZtAt>U;a8%Yz7KG&nEyP0&2qs01{|uE+}*0AG~dU8t!+2cI2Rnl)6d9L%W{)q1Zb2)pLAW1_v&mQ^;vqYn?g@V7@>LZ(EiMFE<M
fCeX>6`3wC(wQ1nfc<)cpkivhC&9o>FdCsmu%HnMTqpr9DMcR89GrJ(=yJ!2qE<z}SMV6eFE2eacKODb6;q$AeXWU<W!KYhC^&(9>gj9c!e~WM
sR}CE>Kv$%7M1bB<i(4B_|&rt*09tnSBQm6CHi+&$~rTE8vKM2Su5zl#NWLz-zYTg%IAfufYVMTGZXFMl}{fLu{P$$<g#6hMfuf$%`&!d^{mpM
69r&EZRMO5t64dz_Sye>=KS9+&5WbMbI!O+%rqc$q93<)v}V?Ymjk{Q)9V<y8my>6hhz_JjW4=_3Q*)&3L~Ak(%|m%iJ-creSIivohN(r-Z|A_
J#jyFl;nk$j<%r9h13xpLe&#}##A*WwmO9}GA-A%vAyi0u&-}~;;6m4C}>-~YPPT?QMz6a>-k6|(#UChEN11+#eFOFPz^Q*%`LIx6J*Az6A%@c
@dyKe*%ScNhi%G-pPlfX(Hll);aQu(T|~ih3(g&r9Xiq80i1EIZ3pry&1AgU>IzG*ZYYCboZV0P#mY$->D-I5yH8;(m6@spLo&f37f-bSyO+x;
WphWQf7@Xm^w}75AdqfS!_kI6pjEIXp6}dMYm=zdXNx->EvyU4-y7<_{6fhnNlJ&t6WaF4!FxZLEdTuy^~HKF2G(jvwR)|1b6C2KQ`x5iv~|Mj
DtxKfplQG%ngdNN*EiYcp7jH(@#)^4Pt`o-5c*BXSt#7At=pqp_0?+S%o}1`EOhc`M`$gBWp_5(M(YWxKTIbdRt@B5O@z^poEceMu!Ky*CBomX
a;(@j79o+u@^xu9$5yI&5R?At`&9ex!Bx*#XhE#&I~dw$O&*|H<q-(!DwHlb2$Usk$fg`Z@(*#`-{TT_q_KLSb?3E=)>wx&J5stQ)L=n{a+J*R
uvvwf%Jw|DZM8CItfJi`aGY2I`*t;U-*6=O-1UW}#hoN6^x%LBpEBqMjohNYI6UAn%KA2I0zkCQJ8H#LN2{`2KCO4RSOlX(H=NOnHZ`n8>zA3d
g3hVBagjc1SnS~94cgw9D=HTVqX47Y4qWwlS{6}hs;iA9CfcAHhav@&!)NjC3ewY=O}2{EX~Aa9#EyhHSEdE*XLAfz2}XEp1nfe`aV}?cq6*!S
q$39V%mLUrV6&M>GqB5SA1A0h8Z=ZJuPfWO{@A~H4?iE`H>UMAbED>@su}}DNXD)LwsNw^Wl;CcE>|?Af||nG!lsxwV&6N?3gvFO;g%It8^8&v
S5>uPFV=N9lJBt)Wv|MrrUUIr1{`Uttr{rJS8NmNXTNT5J~3L?xsZ^jdioBd04Zfl)cQOAal;<h+-aXUnY^fN4{F7yuhv@t?rimf5K4C{W}98?
H<eB{Mra=Koj!@vy*T3htG5*jqkSWh-!7z%N)PI)I*$$p`^70^e!t^~`-xP$T{P~sxpqyJ>0;&1XdP$MdPhxfY8!9R006#oWM0LszQC|3I`<!*
fpZy;TY^R^X|2y7=_ZZj)VXM^MPy52nQzt5no^gmPycv%ONz%F9i-Nj&`h}?RyGoegd>z)XKy#>_e9_NI|?f}fM>XOlNrl=v>);52?I1Y^M!k+
xE!Cl)aR?$OsS6)R6u8n5|FAr-WwVWnOQAcO2=#WD!HwEH3?)MyG#l%uqK0SjMGstnBrsi+q;n=*SKdC!&Kt_KQ@RRssc6|X!iJhu>(=;HPZrZ
QJh2Py?H}_ywEO+l3s!H#G(6b7cu+PTE?N}wTiB#QbM&CzTI?PC?jCIW`UbS*#avKJ<}+w!O}{D^L}*`-_C6un&i(Y>t=1uzWK$>Q9_Gjn&b5<
P6rT%Y-~8|`!2KOvuM18Ib<-_>pD#hDXYB*)PGbq+v$wbO*eEJBZ)U7=yBaf^~06SIku;wjty?rLe?Fq<j7v1T`~n!KukR9L6m1;ew>+oy<YOI
tn6j<ssh)7>S~SOfDboETA<h8_8B$|FbKtdeNxYZN;{r=7y{x=3ivX5`HRD96VEeh0X^K@Jvg!hkblx9NqxqA73&=4>k7dYKCXug>uU1+xq3&0
AM8D8n}L$ZwVO{?+=-Q1t)8xN+6{T2SveW{JzIEZx0963qw5X4)1}5sm44T7D`w$n9>A>TY1HUW#62igsUf?J+J5Y_vpYA>wDTmW@z{)fL{+g{
MVIol$`|SSw7X?frP&H{G0^tBYBuC_YgH8i5(LNaTLWM7zu2!F#rD15dFq?rMEst(`me6T4kEs>YQ5seJUlAM9E*CXqdb=}2W!c;PZG=Q<@xV@
<J24euavqq9oRgh8D6|(GzvXSLkM-nppfD6Sqo6@W{+#+W3Z>$E5qup)tv6l^eeAS8z1c^RiKiDHB)wrf^BTA*Ev-mKuo6&8u_{zqY_8iiplKi
EEsf3_UuKc``>>yQ67X2B86WO<o-qfz7MRKGOdvd8hVT0$qN21u2z*&t?cz7ogX{`H=1YrR5p+znkrG*R8TdRGC`q?(caY%_ec&_7&|So8X5aa
xBV`2q%7{iT%1s$h*Kq?wxhx^udb>}uu5-0ibfAp7wf!wm?qj}qm<l?j46%H<nGRf4r`zILZMl~jLn!hwdX25J*OM<lyaFS{I=6Dp;0GS9oQ+}
Drb1?mF~OO8q3k_&7Hlt63F9axxD=WO_jweKX_7q<N}`qfWBrz;H^4i(J6ta?3&@eF+D#iH_T=3FRr-G3^w`_MK8ETMl5MRmtPE)fO0`N)VKFn
zp6e-62OIvd~WmpM^$#UgZ^+cuAjdAt&49yO|nJUkI9^vZ7M8bR<D;jAJun6g6k9@NJLQ|_?k`g;@Fw<qr<pmiii&c+-}hfvsA^PFgR6-T8@>>
P{O3B=@Kt5s3ieuI!L=^V0G#1Di>fkfk)lPsf?me=Xuqg(}>~+TL)~x@ab}?N4OJG{~e>*i1A#Ou|8Bh+4;$%ZEv>XI^tNh^WbG(RF$lsqf?oP
dS~O1`(owEzkQV3NHfP`C)U^qtpUI%|M$)>vWEqBC%#v`2|6xP;lIQu`;T}<wj<UEGTD4sEiPwB_WYb_<JPTWcPq+Qr7-Y*{=u+u%<k$hJ6_#@
S43&gbXaYtKHlAnACg%C7iv%oV|T>VPHCMoR(<YDTiUKx_Y-YRGS<mKU7~Q1Ia+>F-`h;r_rT3|q9II%ZCgYviIc|(LI~)qirn4OQmQ>erPMxk
M5mve8W_nvpv%=358@)fNfjQ~%Ns>YHGKGPcwgAhXFq8CLk)e@X;$E7#j%Y*t+K%5{dGkXO|b8LT>Id^C7bN}mxb<~)p&J@S~s=w4kVdU-8sbW
Q$L9P?w9Ew^pCF6@hGq@H=72jh?HcS+&<Bb)Y>g`N#e?f)`2HWT+E!Z>1!^p!f@(QJsH0p+dCHW5=Iz_#EB!fe?+!`dim+aZur)d!^ZdD-Poff
iPcirfz4s;(gk}*T>ICb9NoEj^j<;*DU{-u53-^Ea8`HznQXNG5tGiBHTmIf9oSQ(te<BNU-!3?304U%+9K+0rW`6JfGwC<`Mk8&HmhaG)Da^?
V0+&Xdr~Kd_8vTB*He$aSSw_X>hhUb%(i=!j`PDAhQ9l#<=V$ahMz&V$@<-TR^@;2vs?RZv&-~104ujHe65!OcQ)RC{Lh~}+-a6RS|u~_%5N@y
_0#W@kO-){4c0!NT801Vo{}^Eyd{X*W0SdM!k?%Oo&tg#eEQ!H?l=DaKmThHGT>2@4NgIY`hip|Yxe3lf0@ZO>q3&;$!vVp(zM;BC7-#3Csse9
rQ_+R|F$OPpuUT#NVQ$q;q)@dYs$y$71A*n=_5I`+B?KDSWk~je=$=^)IM1uD+j1sD?K>Iw;8IU0<368ON-jflgtl)4F`+&5B?_|k28nqjn#wy
^A}%r9HR%nn_t;n`%uiSQjT&W*c3#c)|7kqzD(>w2&@cp(bJ}$C0+h;c9f;yAOBR@&`P4&n8V~2VtjsBlA<9`1Bn0o0B^_n<ncZJFdwh(Da_;z
skBEviZzdN<>oIQeY7}p%*aKXo&mhJS&wLIWLP=w*8&}a2%bL6W~<A;`f2R_R`HitAN}SbBg7-P?jV!WwC%Qnlq=L^Y}676rOWFb=oo>WtYU57
pvo<OeAMCGLt#!e)L71*18+~`pS}N^pBT)B4}W^x$r&<T=~VcsR(gX*UguV&-R%eW_gX-C_2GN}R@Q4)zB>5e7r*owUV6~;?@))AZSZ-SPCWv8
YX)U@C4V;$mcza+)KjlCse;x4J9FxZ|KkxVQlQGxAS5&FXS-%-I@DR5PtILBdaeHs7-dbtf7x@tyC$;aSfe}NHCnH`)cP>g!^n~O;ER9C_jS8M
7an=bxlSV_CbpFZzt3$m&B3bS3ClCqQPJv!iyXgb(CT{hF?9rv+ZQJTM(^N9KS&X`8(NrVHtF7GtUzlmI7}Lq#I|Gt4V7WFQ4L3IP1J~JgRrC%
G^%mCap?7eJp2}D{WcQS8J<2(Oe{i?Z&)3#Etr8>jtOIv&pRik&MC(Rtf3}l`lR8nYsXV<+%Pw+JvY`f&+*;y!K&2;bZdkdv3THs79MFSGlITL
zO&W)O`A=XR+|k=?trjBP587W`n+YrW1kRUrO=iN1ga@$5KL9<CLGvmNlgCga4_hxn|)n_d(5wnSY4FzB(3HBI=&U7Lsut8F3-7rquso_-ZC9-
NP1o}jFh{fvQ7X79q2yG)7x<K%cKw9z%gQoSQ~EU8a6;PVw3o=Vtv=KT3mehKB06Njn};AE}H@L+}XNk0x2!{l&73J>yQ~}4WIo;11q?4Gxp&=
12h<eq(=;V*0qhAx`*~pKTJ1y#+?yfR6H(!YpA62^sIxWa3A1Wz&$!xqmV7roea@hCTbmI#HYIb|1#wFe>z5enjtj>>IPRkuOhofpef)ARVM&_
JyJISopMA#U`VSWl0WR;{zu?`>aNgT&(oc10*W=dY^3&;yCv32@a*URtX$WPJ^oDoA9s!o80{=O(WZ9sKTeW2UX8&^&s}uQJl8h{-p}EDOc5z%
a7o3Da#cXla+G9rBRL?~fvPfyG&Gsw>FYITUt?X`P4*CjMMG(FgX)SGs5k3JYikcSa{pHj-inXS=raxINaXGP75{1A81EZ4imy&(Us-~jJxf0b
JMCDQF}!wNv+x&cv+z_m`sUL7(Xg>G;)mpmdS+kx%<4Xf5a0V+VdN!KN3-*3Cb^C$1fZrn|D-!yG*4r-$Gz@v%+&4t(Puk1*Q-?s)p+uoH6N9l
`u-1~Up*KU!36|B4!N+!*wajLF06IIzYsBchgg*ByE7~BtY}Ru3MC*$C!YLU(mJfJ!>5YHDd^cL9=xQbBU61ULs2;RB(8OSqaFHB6g)mH?IU)s
z-#{;(O>=EsP0*C#<crJ_*d-LZ$H{OhN|zIjB)rV|3dJwt+%>1H@mqI{8Zr_(4?JPsp-%D31GUNbVLgTV0i7CzZ$p@+M@<<TC5-WwSPY8Ir|qc
Nj^gR-;?}y%JhUOZ)^5rnaW`v>NoCbBb!-De1Pd5)K2xilRsFj6oZ?nJ^@4t|7hOoHu`)k)m}9wmOeo@V(@ay>-){^Q(yk?lgJ{WupJ!8w(9WH
`p-r#tKrs=`g3Lcme|<4#QXmkuPpE^`L@$NJ~H7M4bDuR2~NA0&YiK(fB>0k<>^XfWHpZeR<^R;_D==*N59?bX=>p+WOE12bOe5FyJV013^8p`
F!r0z{N<dJ*3^$4t9!V7oGg=oJA78zu<QCK({;hdT2N<ye0A@Gb^h1y-}BncUe^c<_v&>^thT@N`LTqWJ)Qt`es-4e50PdorJiX|F9a&2P@Zmc
`ewQ<BBmk4s+8<}xmnolu76&COz5`iHmGcv_n$KFV{F~Z3G?&nk#iQ^wQpNAuzH;$6NS20-)lFk66w|j+L=<5C<CH35O64>FHp?im7z=a_RB*<
ornZ0X=Uxbe-UqQ6T%7&QFucxe734_RMi?tsWdkenI-{fcbb?N2{NA1i1sPwTAp$*?>@x}3RR<xNTf_0rAZ1=syOsTv-zA7&^s`p-ph4O1kI&Q
-PPmdDqmF@l7Jy|l)roNmn-%spIw(~PXF9RapLLLM%O1{qR+gq%XJG02`B{uo-o%rV<0UciAo!##~X%}0g*N>L3Nu)3-o47@5PQD*b0fT=zJx5
@vT7(qo~1cWv@&Fa_2AJxZn&Z#(>Z%ewN4xbWF=_Y}J#Q0&ai(>fl6ws3D&k3knoWNp97w6;!QMQulL`yHqcT#T5IB%@>-rJ+&0wTE;5339Nx|
7MX|<FqEwr@Cu!PvF<^&Rk^oKtpCD%uwG*yv<^GHJ-SU6nHs8FaUiRi{$h+wSS6aMmXCN+V6aJQqP<{Hcw8!8?o@U9LOjh#nP!Qo-%nTUZ1@kB
<SFZr&$d=>*A5yK)hceSo6&tGC^>CbdD^0I^&al=`CK;nDBiztHFWjj(4seyFS5E8Ly(A1AE)wUOM$8lN)FNsK1Fc@#k(6?E}Mp-zyN?Y<X&ZD
v!G}0AGguKQ3ay9SobSpKnhwm+gh}IvdwhwEN*s*38_-dO2B3wEbbR^fln2IRGF=2Y8+Xoas__O+PwFk&|IxHItE{Pd8-mV^*ux9%t(DAI5?zt
@$-}JQwS&dl|oA$DYl%+3cX##83`^n4DCi868D?6$MoSvY+|_2WW~B8xJ{?EakRX#YO0l%2Z%VETh6kLdiI#8gcJ>Y7$oJaTD7ry>JU*(nn80$
))p-LsjBfLOOJ^X)h$WQDmQxtO|7|la9JqHjW(z(<ZQF!R;$ZxH5O6;QaJ3kWMnLCJl_XJo0gW)OQDJcoUdl%9}x(S_xFWP5R+FpN=eAIR-!8)
^)UIvAAJA*t#>=LVPBA#UCQ6%dsNn|XIvgoHl}4`ms(vfefi|^<FwT?;LWL#l<&CKUp?3fw$k`s)3bgHjMqbMH=LwxY5Ta|)r-e5)Cj9iZTuH>
Tiw?o%`tK(o(MPdq<60Zv+oV|(i7IQCOl+%yuDy=s*mrmQnF9KueLyZwxY>!Vho;c-an<eXF=~iCU$iJ^sJkLkQE%tVIK84gJs0YO-wlLG0Q1(
OW=!uX4R_tM0>og+THZSO^;d8Yia?jdz43W%)}=t@B4cyr&*eY*YD*E-woY;?cA=*)exz=1^_nd1tnBL$rjqRd3twV_peyf?OrbxB&)9SlexrR
&|GU`vap%(cGG^Z941_DzYlY%b?xp&i*V){?@*T?L30C!GBWF|hP2x%m802fma@TP5RT3mDp0n>NU!RR-|eHHec2>vX}Z^89RmzL4|a6c0!dAg
xK;s;dv|-U+Ia2o@#}+XtFCFdOEg=63zK9x(@0dTJsDOOfI4mD>Rwo3XlrJQTVdjU|MMHhx68wSv<P98UfYToaSpF0e|Jm#=}m)yUGDVC6jW$#
?`_AH3)IUPedB!gTi?7LRXlW>bNVT+SY?ECj=_nR+l6KrOJNtF%7aM3rl@)>$w4`NS-o!hdPZ0(+^uC_08_8_o_HM(n%CzDy)vJ1IlvDXs=Qmt
^%oxgVX*o1bCmL{zRG6}GH$aKhj1selUN6j7%xXV_UZI9`qg5HBUOKJP49TwKn+_TJrQcW7q$7ikWr{9O|>?*-?bO4i#jE^uK4g>^?>#F@HAdK
tShsQN~$ppR{PSQbf9=}acu5J@Xoz^Aw6AVo`B|(YLu+^kE-)^OmWyJCnMC}i2WU1D3jkP^g@x-eGV(WYIHut2D!nJLHBSN)(+|!epHo=YP#Oa
mhIsO`~UUlGWnT8$7kYb7J;jfb&=_8<gs7npj(@ch2d5YI;w8<{_xwrOG{vgZsKqnEOw69ivZW<QK1d`An9%tE@P|}17bn8hO-}zQu`D9W<Orf
XGN{p(s?uiE2<0D^aN7hk;Xh@bHmYLTkEnVH?Bl^`w)$o3J16;mQ~m9eyv;g%njOgh@vL7-gwRU_8Sw=`=cco&S>Cr|FqY0-773;w_7C{AaqSW
^vX2-%9K(Hf}wt=E3-cMtDp72Qp6RPxFfxyJmScE0b0dWIRUT8?ja%lGPN<F`PlhQr1EFe<=>ysGmSYf5S&zKQ|k|Z^nT<Ye%@&{4|ACoLpRnx
D%}DP^0~ixrvB#3wYgIiZcG}+*g+l6?U$PA)S(+-3bHB2_wTIQlBG9;mGe$vrkJ@vlsw8Wk_-GDv+(1#_~NUrB_Gi<*OHhUuo7!%O_BRetFqT7
_6D{5f0`Y9<~g_e39P?=$mcL^PoY$m=mafsQFE1c9Apla+#R#sH9B)+Vaz!IerXZ6ew(FoCM6U;d_;4Z>J3IQGJiNdia>Q8prmi#d|Ws<s?o=7
_JI)J7K=H|jm!=W<UkcY-)B3fHbm7nYKwPJ`Izeoc2m1OdVXN=%KU4mrg&9p`stE1R6>}-F=#Jpo>$YPgX=`p3Kd~F$k?#F7H;G5hrQmTlCn<)
L!TAmG)V`H!~IsAuxfQSZSRB@s_V7d$G7<6a`}S8KjQ<}Pih3_b54hiZdhIQT((`hYS9Hi$s{u_*$`UxUhMN~&l2jKU&HDBU6)gue|l+Q_H3^L
?n~!;=(Ce=KD{{m=7eEz-{hy<p{(CF)IT^fHa9SCtf!3ht-K+TG??X5+-#6Eg4)|@6|uE){Rh7|UjD!?>}x?~RmNSS9EPG+aBK`~@tGruPH>1=
2nL0auWm+A1W;O~7F|$Rly+6{v<0)d47hhb)N`Ts2~p{cHxyIB!Pl0i-nc%Y1?u67M%4xcj~Tm$STE@R*FS^4^LAc)gYCxC@Zn=kr=Xx$+|8dw
nn&Q$*O(jMtY3e|<q3_Sg}`FA*+Z1L*(^!jPC_ncT^0!El-TfyE;OL^u&y&bE7TBovbn!MK3MCdkWj3ReX=JJ^#5PMnZ?L)Sm(N`yLzkM_kEe3
eP2nANDj9lDN>?D#gZ92P7Eipf?OL&Zi3`qzg!Rj@{)%<BtVb=S>Ob*9m%p}YoRuZ6h#h)<Sad$z4yJVm#XU8yOyr1OTV9&gM<Ia|2>?)6N=gn
JbhM*v2LCYY?WG*xOYKtt0t~siQ4ska$5-FgF3p3>eX#6!~s@cz-ZBTbADT*z?|COn>wav41Gk);z6dJa5}SAog}E<_{C6U70GpBS0Xg^gV5Xn
>#&MK$Rs$lNKY(ff|6A3fX$W$2o6YUvrhR7RZ7<ZTwqTGsH%=Hb`ey22zD;Cqzjbi9ISW%-ri6t&xkuPn4EFxM`xzP!@*?O`$j_k{<WEbVA)0F
Bm{3g-umq)H}6n;nxGAxRwS3vaOH;j>W}ndwB2`(<w~-SY~m>CW}ow;(|TyIDVpj{go2$=GN=ucyV-m(cT~^lY#0?bD1%NPnkRBiwNWYDv}soC
=-hnhaf8ARD-}eGI^Z@+c8X?C5Tdm`W59jQoxL@MdtaEbT95SmCaYpDgL<<Wx7yt=Iqky+3&`Q@I<Ay7Tz51gJAF0}3<@A<6+k<yY4$`2AY_X{
+Y)FMHH`y98rGxLnfO-kMOv3tUQ?B}+Ukq3ffz|MWmdHQw)eiL@8h1Bkt*u5of*n`f>a+v<W{>{^!a-~x_xDM)*b+h*S_u5CH3Vhey~+nYjvi7
O&eOWJLU(XoE@gZ+B8Kp&n2y~DBP8{b9wHCqD@-!QRA{f9pWs0xvK!QGPf8Q>`Sl+HRS-olMA9|%4NpjXmjX9p<HM;%D?UUAN5FKD+(io0qhxS
B9D55Cn7#8<g?KZ84}wW-dH{&Iiv)kF1iaqJOq|#!o)j0dK(}qeL<A-qnrSdI~e&CN;h}Ds6;2RDbM(=Kbv@aq|w8e8{f&j?0L}4XC|&+!;-_t
slAzHX#51IiY*_7wL#KK?fXXe<g(SQefHP4&%A0pbgFnbTn{<-PKBU1&%$omkm$$Iti*B9vcV`dD5RD(kbW&eHulUNl5T(A)b<TC8rS=+c-%WN
;n3ZThbubfUkgp|;oyMW!BRxj_}P>L$Tv)#yrlK<E~5HI%j0GrRE8astzQu3FH<aZvG&ZJDV6&D?~W-dCiRWj3A-8eum|7l{Ky;B==cwIG)9Yo
1*Mi*J3FZz@J3FVbU%p_Q-&-lkhwO$M>+jAWB=3#RAmpySmsYn+?W{pc29MY=@;n~DwZ(YaNGNGV)dN9g?HJW8G~Ny<~>@f#_C<kyt!~dVHrC{
R564RD6_}bbzL;rBbOJ<F4ZY<n!%rV?QgYq_tT4GWC%?eI*rIbd=@V~8H5f#RZ5gucF6UvZ~&Q|347psM&ipxH%qR4&12iY!OKk$aShF1ot#*5
hkef?eOB8w-27Jfs`9+I(+(g%^E8NrB>mCbu;4MaD~G4FIMeNYfMBbmr||OjJD+~z`Q@EEPtB^^`{N(1Tzv`WAGd4IH6{)O(ZUF9^j06`b5Hop
1AoL3PM84XQEao6`3-UF<p6jM0@t0Ohd_&TcaMn&G#pfH&|wv4SWP5{6V888=z1h@ZM+jugfBPreSk3*l40=nA198-PmP@av$18@!^q6;u=Ud(
fcQ)_3^Bc-$(IZ#CTpHU<RzOqQQmhK^bAg}{K=(>CCw23oTJfMlQc0f%iHY(Io0h-12)z|p=XG;vh{4g@I|6`7o&Tic=AN8HGwtS81~uS+T(8$
5B5T{*Fq)Zdi9?7Tue`Yi0mqk@NCXcrYBJa>oq`w1KR`MK8eD9)DnLf((O(oJE7wG;7#e;NbI|KS-W!a`em!D(-%)B11EO-x~HMJOR>wzG77$R
aWbYu4u0`L1+ld9`vBu7@e({%O<pOL8f-I@wyEI_<@_diIlS|0>d+Z}Qt^VG;f3VQB)KdgV8ezgVZoa8#3F9B-KcjxaF;3nrgQI|#f9<F5qz+D
Z|uy#nUnP>n+}Z&g3Bq7kZ--|U4qNl!+*4#p0B+8`$W>|fG2JQZslKtuH5;@rH!ARpnrMqr<G#1tLL>}{l`Q4BQ;D?zPZ=`{D%Oz`_A%#ThkJ=
2dsOi!es13aBMjLbHBug%wPgu8asR9CvW)tvf{Qo8pg&?;pGQ>ExVsl7j#g+arDJk?ZL(i7v0^YfSdt-?`Q9Qk&U1KUyFZrRekG%ShrXkDT--@
N9N4#9_Fc48aAm&FeS$qyOXt^=jDLI{X3zJmtgJO<p?fUfl0K9*iufN5v~>*{e`~lcAF{;tUM<(?O3)|a`URjgR5kvK&<r@aFaa1nc@t;sK@@M
KNoM>0lW_s-FjU_YX}aO>k?q-wlxpAH?pQk8dmNd68nB#8JGlCUD0^h5rrA7*i3!Bb^N%Nsw&dHQ`ZO$9S)z>P$nt$%>T((U#45@my#=QTpPZ8
eUgzHgrM#{D&vJ`>z{o3=-#`>qO^&z9iihM3u=fEW>f}2!MnKF_q?Uce-NQ5ox$?%=SQ6syjC74EUFe=2Lh}$rcZ5bX76+38U#GfVVT;tp`GnL
w72tpe6PH<{kTxn5_J1x7TiU@tg%jw-pl65a<8Mb+gWnSeA52{18mZ_TtmYSLjnkiT(6T+nOw)9ZaM^OEu;OtNAh762efvp!kXn{yhF11VKwb1
vET^aMx6p$kKdBhZO+VKYimzG&oi4x2b)46>5)6aAZ^pwQDIW8T6GTEAIbvb{W(T*Lw1~@;?}63H*Ke&F=ms+fZcpr%WFJ)NT&<wW+cn>pnP?3
<5#WP28T4A_myVPTl3JU%uUJm)8+m_(lgC#)WajhAZrQ-ax2%}eDsBjKdfrgsY0JEZe>4Ve(uuby|t({#JM2c@978oX@!;Bc{y`fM#dP>TI@l8
#eI89cE1EWy>1BY6-siqy8f`TU!gW3zASgTLek^o@*`?dWoo+(+11rs^Dagrf>bQg){;hz=ByV4hM>OD9P)bU84o6H1AR!`!Xd2AATnEqa7jlh
#-5gM`wWWCUvXcOEN&l!xx-70zK3#TgBNeVeqzaqzv3HEK)n+3VkTPTn~+zJHtU|~u&9d-8NGt8(jzyDWj5%6M{shPVmAV2*kX!LTFOa@n&et`
IWO8uYV3&ai-=f<Ej6^yHjI+Zf%%4TKw*21vKk3hI1;hv%HVm}D3!PuFs@Neq#4o~;6#+bz<LZ2gqGAP)%Zp$X4d-^DQX41u`nS&#hY2o9_L+g
EjWd0esR?Mysjv+z_h=<cf7I7TB1!5CRz-~(Pab^DU2k>gi${?ufa-2fL9K(pk$UYm#z*|T};=B+4z7g3Ul6Tc9*%_metY$Q9q{bEK^4S;_1=8
3#wRkjfPZ}caZE>E!U9)8c-dyS6WUV=(bt%fYu;dvSCe6F{@Vo#j0Rm#Ce8iwJ%bNYtSVd9k^;&&9-nVU8`I6U>y++aFy}85AO#n9evZM?RHuP
hlpAdab}04j&hx7RXE7^_&$RpRyK_9=_$(4E^4~8vCBX?f^&J3S|d-^i>$<@?2Mvxai((s&NL7uqt!HRx>}h=co}djqPPv!4>IHSu7wED_{iN~
n~(3>XjJ0`GQzRXXUU~&_S61jc}yC!<>pR)QnD1S(f6s*Up?*0ZmYTHr2zhWe>fLhel2hJU0G5Cm$+K<Qzi%Si&r{1g=mzCj81Q)oU&_uO=B}z
W047|8LnZ?mlL@W->>f1|BV&}gS(an%M}Tt;LR4ld3a|NP5o;}p&gS$?Zcz?(?)f`<~LjGrtr+Q<G~Ah;l_l`D$XZ`z=&zw{omiZZi!s@-Jq`a
hM#`*hH>ys{lJZ|e0sUh%3%FX7+t;co%5sd3+cAu*98CHk3%2T9RuI_gSxVub=br`PI>f=%6xeMRKS1#=3r-_?TvS8U1y<_{X6wuEeL?B(Gr3>
@B+w<gipGbo!&`y2{>|_8cx+yid!vFg*p~BD!609Kf3eIg;`&G=`<>iO#Im4TD)L2BqJWaq>ldPJ<H0~tHCpGV^-@d<pGPa^*!4OpJm}M^zd8H
L;lhajDM%T{z+k7LjUWdXzboZ_2cvSKh1JqrcRxfM&}wKP!9;L>cipx`kSUgknE7+bhT@xKN{Kk{+VRjqJMwE!OxA~98aD7z7@6QtH0u&|EFfZ
zTfT5KW-{i_g>c#Wi+E7KIaHt&wjMF>i^sIaevWn#nzl)NQRv=(6ZS%<tL8FTDQYDxzZNh2h6}a8F}ZuRjpWiHeP(_@NCUrCJxSpGX|TJ$e6P=
pPWf(Jl|#gmt{<^`^tvv&ayME=Kk{rQDG*3=v|3VuZHK(1rwKMM<>r2C!^0#-mLrNC+%8hc5L78--p9XC%IRqQkA3X*<q8$Q~WwrbmS*r`@etv
<2P}&Q?ZJ@)j&``a7N;&`G!|?w#!wN-}OK>Sp9^pWuBM-TB2N*?l4`?03zpd3BUej6{v7+Q~ZBV#UKr4Ol`k9s~=z!qMmn-xF<SWXd4Lf9o#m`
@${enzy3;WFM*W@uQX3}|C6h4{OPNa+cRNjf6w#!YA>+x<f*VaVIG@LuiY`2ULNl{`2EM_g%gQbvwH7?=KW1gZolpn0z0;SMpu$UH68{Cln$ZV
`%n3PM4V22jAyEbW<BH{=m(NBcC241>DMIsh&5?^ZbbzRSZ%|;JZ{~Le74_64ZdQT(;Z-&nM*71fN5KPs2B|4XNrr4(QALO_|jxAm2W;-Nv3DU
Q~lDC`C_~~lwUS$xy`BC=3Cs(_Iro?LplOU$Di+Zx4>Xcij3PF^G<df0U5*l86GL+O!y8MJncU*dqzf1hB=?eocaFQ>$gH@7T_2unu6^u&u(k*
^g*xr(dN1cYpeUBHJ3FH8lzTvH?0Pnj_}7HKl+Nde&@FDdy8h=XQ#e^4QZ5zraTvu^Q0&}jbL4%QE%0Bj>ZcvmTo1X$Qfrfp{VqjPs7Xf_WHx}
un@x$i+otmI}wuY_VFX@FAt3{pgC=6ACy|HjFs~wz1h(dq50|A_`>kQ$z^CIq`o;$X!M!mo^m}VOgOQCHyGPKeX-d&YQ5sFoT3}u!^7Oy#Vfa8
yY-UREIl{Hh2=!hn7BsyOuh<)1rY&n1`ZJoDk|dMQTrefuJ>{^Z9~^C<5sma>N7t4G*hbqJ=}3_d9>R*YUfSf<Rn)CVF@-nO+yw?p9Q;w)fDEP
TJ=xj$VuI{$*~=^wZ_0ZVE4VhyvY4&c-Dg7AG#hH8};_{2g&iFfX~`^s2e%IBFD7#lxFB`(!$oeI|a;UAWQWD%+OA6Sv|WKUdc#iNz*`+wE3Qr
qZ3X?y47jU8f!jBbj&iGnDogm8gVoXWH$&Ug0Ue@-yBLk@GV%dGWi*Z?2evcrrbK<88R`S581&^QG$ki8Ff@K8g86sRxCAY<EzpQYiZ$vUY3)H
_qxlbdl?*KznMurnC^f6bW3YFg#3!Iv9ST=D~q6dd3+@Nie~rmQP^gAoMIaXDBjCbL!R*yvs(1=9KSOv=zsUxsnvmr`NT*V?hc2$S>++&oobQB
qwOu$?Cfw-d#{mJRgR))x@yp9P5=JSnI|94{oaq`Zzlyk!tG-=u5Q*S)5D8BqDe`jBL@-;-R}_fUA!T({vnMLv6sE!h2SX{y2)w9gN({I1IB>d
QM5(BNn?#GdUJB%))Rvo3$Vk<q1DApGeh%>P1BY_v~?Ow)bAQ|*(1)jUaYphK=EzD8%%M5#uD5@^>)(>%?bji<+*_eetcW;87*_LyPY?v$AwuT
DYuHX(l&bkNG#`fA-X0BtmxgQ+)t72HqoY1brIic)u07r;C08!Rrt8hRBLj&Qf=%$+FARsxo@6hYFJT~J#ot+=o#SX?qYoS>Z#W(v#a0GrGgUY
%ll9F`Q46RL;LNqaEDc7r6<<X-7lX(_3kle&@~ad&1O8E&q!9aw)S)B<Mo2jO6hkx$m6~8<7b`tGzjL;IFBmFNWJ=;+GYM;>;EY;gH(ScwqmUU
ds+vReKZSXs%3(wo+APxldJ&K46SYQ<WB+i5x@Q6aiPV5q8Y*ZWJWagxgK2Bv)d;4-X2h?KhHkcJ1SCJwRKTv0MU%wO7bz!PE!yn_YC4AtoUiZ
Qad!c46cJlS;^OG%~rQZtuutq#dA{LpK|n(*_+4O(B;73xF`I7&fmG)Uu$Ul_tAz0VuyXk1OOJM%bVBl?nz$nNL4g7>-M#+E{RH=a<*zKa2hfo
jcp&l`|~Fs*pRPMt9ZYQ0W*fNZ?9aO8Xmp8Qa9^$uFf+F>-c1g)9<(H5c};7G^*EXjsRj;G4w2WIgcQvbhn-B>M{WnA5Zvk0cZ9%4K@AUt@=)?
M)edbz1882J9R;+mrmP)0mw3fVk-!?B1i=5AE*GM7ncr$k`gV2{eYoE=!Pyi;RtnKt48%{@YD}mW@migr3*b0(^*y7q0q_xo#E=fYvX{>dg*7*
2I|3CCrH$XC#KI__p>ll?^+mVi#O)U(pIP?d-AG*VZl64WQtCt1RyQ3(z)te!-0+hTcW1bo)t%hCTugFkGY+5V}$!QPtO36%g6BRW?CKdFAc#F
=dKAM&Y<|J#W@Y@-^j^2KaEamxO1?!c+^IF5s~p&6|Fw2F)M~$ty+Nk3lVCwx|Va>vd>*l_V73^P6bJ>gyfF1opRR!l2quXL{H!SpUwP(N-Dzy
gVQd9WsnTzIn8fRd`^T&v#S$V)a9toVD~MXO{+`wWLMuy+7sEM7N=N`C67vuDiVAB61BD+tl~X_8tB6=eNq)iAR-diQEp0T56+G%ZUEQ$Z1Q2$
H+GqOp@$qV0M7^)+TCfPYfSNxy{-4#=N0X2!(;J@)IiKsu1AH~Nis6^@ZIB%PH#&rG7Wh!YF{!qAK(4Fm3^1#$+b_9MWwqahq7KXM0bCu-@D&j
+cuL2jIK)6n|+4Z?P7KpE(>%=b?j`)tsXAKn?%k*FkZ)A>-{G}1&dgG?9m$7=ff!8qE)Ex*TX~qA5cpJ1T6pn00;m803iTZWI`<e|NsC0|Ns96
02BaoG%jv%c>w?r00062000000LK9U000000G-I&OH%;=fbn(FBs5w#1R)kI&lU?wYvgx?U{N&ErIKNUZKrLvMRn#`u7SqNQ<<@XTn5wJBxbD#
FO@}L(-JCZ5L&HT6hTBp86@@8gJl0g-`n?#*y^gP_s-J<G%bS5?RP2yI-#O*qhQhrjk0n~k&fDB#pV9z+oi*P_niAZlFvQ&hH|sXXwsd~{eO#V
zTIY2yN>Ur*J;ppvS6u#G^=7%1MJuu<&XO`KlY7~{UtMN9wYcE&bFyBa;m}@qbfi1cQHPhC-%sXa9SN?ErTR2VagYd(ra+=VOflV2WehkQ)s@K
qHL4G=HAuF@58tzJosAsnEBF<x!@Gj(|gbyOyDYRqE2&<$@EFOuI7l=-TmZwTPTWNB!B7%A5#Ok4h(as=^Vv{uc(!4sMo~NSKh~(yC2IIm5}p1
FITnE;Rs>Wo+VdG5Q(+&<oQGTZgmk9W+-h?=~$Aa@~a2ugrDXM3Epm)FP3DY)UUC#-h3HD@(MdwbR!?XgEtc(s~<v&6k!b2qPIbXx1ExN9VH&*
&ASoW7IkvBum^{@QcTIu7`kzW%yJWDpI;Cg_VIZ962Ggvd1_mW;7#)vP)h>@EdT%j2mk;8ApoIoC>8(z|NsC0|NjO66aZp0E^csn0RRvH00IC2
00000*#Q6m00000o9q|r8xYCJP{vTLo|0OeT%>NLpl*|9qOPN$o|a!!Qk0k%pI?-c3KDlq%qdO<iWg@j7Ni3C8kS}{nmP)#3giQ>qZ?ZH@$8*z
=T|Y$t|;_^o#Y>ty%7t4?0wwnVc!$9#5QT|1-p573-;$-ZMBa(ad0n-;Az{%XYB1Stc}>`q?d31`B;{{U61Pii|6C*TN_T;N-@l|-%`$LmvC&s
o@>tH`z>tq_OG+~viJM30(*a*bo&W&AKNXs-(c^y|H0m@6ytrtk#crzWqEcJFG}oxyn2dVjXuxbBBq3W59`$TpSJ1Vzagb{f7`DOc1)ib_j9Xv
+R2x#vR@a|Yk!#A+TM?o+rHL{bN`l~Mf;ZVp0?e|zHr|ZR`>m>FIDV#?oYO<&b70@)tkDHBlx&o!l4}N4B0T-<O@1`1<o+qM*Q&JyTj0P|JIaS
`(Jnn>|dajZWHRbZ{GsHBl{RywRUX^;@!XLZG`<3ACdi!6J+;YSYx)o=zRCyqXHNAZIm&v4|G{)FBHYTe{tAKyQpoG_MK)Av{!k`xA%bA9P3*V
ocsT+O4z^dUZ|bO4tKlnf0x*~O!Ttvu{vPK;azHb!I#~(F|ylEqCwss08mQ<1T6pn00;m803iT@Ap|)8|NsC0|Ns9602BasH7;&&c>w?r0DvR_
000000L3E!000000G*fTTN((~_CcDUASxoFB8n6Xq9PXTEw*T4jOmk^OlBstJ7srfcAsmX-RF68IXjchlw?vSF+DMfDaL4QvG?AkDHa3-6saPh
fCBHl|H6B|o!{sC+~>Y;mXsGCJ_!W;7vNviPd@$b{I^s#k@`P>ilIglsh|Dj+rNE#?&}Z#^6e*|{y%=;+?U^d`Un5+^K*aw^pBkuml#QmNs0}N
B>pe)|8EcoYuR>hnG4PO#%9XK89eP&cOgpct4D;Rjdo{w;c0ZMia?r`c@YD80+tb0Ux+&v4A=UtT}Wb(b3X*lP$=7=tTOdcVjLma3dMRVcM|~}
9AFr|#W#?p-9GBKnIFL=@j@!FKHSW6F{JE#WCW$dXF?e4gEMHuhiia-Q={xJQd=>pU=qtl3p^PXcQPOjF`hE#Jv0-3GV=Wj`~40qzsKz0lCb*P
!bmx{@8gM~&<|P`H^M?LvNbDl!q^lR0`4p%d%|E48U?(^#3*h1$*f%~dY6j!PM%OJ2$>WUL$K!8%QEj2{VAG6bW2q3YN5&XS^5z#m4$Ye3))Of
)%92iIs5Pk*EsqC4sd-F<c?!$)J(Z&RjT;F-mAj!r1HBAe}YrJ^6m->&UB7O*1W_eT6+CFJNRT^RunpPHe2<V#Q&xtBObu7M&0g7+fJ&htbDqf
;aa2RR;QidSA#u%>D?5zYqJE(TcbpaE!+}j7+R;fq2@Sab~ml7UP>^93`F}PCT5pnM>&sHw-g45<7Q3AyW3klmVKWB^KG+@*K@u7cQt;C#9IKG
s+JDwp94&hAMaZ@Q?TJi-TcCf`Stn0rcIVw)G*7gj1n%|dey9H)$E?ScMz>tZ>@K?t2@a~QA8JUQqphv<=V4n{0E+|+FonMcg89o4pnUWwTvT2
R`-Y9H{nA3&@DX%DG|zd{I?X{K8qW3%6$oB)aaf3*wb((&sLJ+V+2yOj;mBfS;`gondDCi3~WlKJMlp3H%uAxFILA3dAchA4x(cMF+0HyJtn|-
G4~*ecG6?JG<6mGNe1b>AK741rp}z^3p0WPn_=fYT>p^5Qo`xf-9ujesdlt`)NyMGGBT527<CxAKpCy2xJSmWL7L~SOh-3V+r)_gL}tdO-H8SS
qDmQ&{!7t)>3e%=ZESwsglHz}vxYjv*nyHZV_;<SJn^}F#E-DPJs5a0Ipw0SDGNajBT%D?f?czc0*UzJpmPr2ym%Ox@B#gkGb)eh$Tjia0i-rJ
Akst*ho#79foS(QS{gf}1PVwEHo7E49ZybTgxCQQ%73AvnT&J{CfQ4sSDsIxB)HDx1h-=ZUaRRuB#Ok!7MA7bU`G>Sl3ZAUV=jt6?2!WKNe7R5
yGIgn5x&EpnKM#K(&FN#yeB=S0za_lwnnT_k`J_Z<0cahZtwaOjm=<Y4Loo%R40iIJc`X`Zhy4;zAVXIytnKP<qzzBU)RTG&i*McT=O{nRLK1!
N!`MmV<YRe_NDkrYwe3z>+9<K%cBtwjv=03@es_Px{tgNjcY#e)Q`Ht6!le$udX&qntLu?pKl6#*m$|mMX<D4If3!7Y5qO__o_i^TqL;{I`R8%
mx}9F`ZB!h_ycPG{_Pc)X~;p%eqMK%pcCvr9sdwLVcooRXa1MptW6WPV*Zn!hJ$mQcec%H(Ga%6>v&dS3f;aPflKi{<^JMgOfpakgNBCgpjD?r
jd**i6<kOOaoYcv@sHFu&d~Br9g`d~9pr#+vQ(fTwQehT^()nZ$hb1iPS{8OpB(=?ASmrm5rz9WdV-05Izgxi{>pzn;`paDz^6e%xW@$Ynb&i-
@IK1lLQ+pAWnkkvTsynT8DSI=LHv{f;R(+E^F$rv?};8c;VFq3MfoTE>=9GUshs!C@kw-v`E-*kmDpo7&(g!p!+tp<t!*Wo0q=~pxw$-=aPN2g
kr84GsvEN2f{qbRU-NbwHNVm8m!(p`<}3A!X@IzTPOH07VO=$XrYTpIV;(@i(B;t1g%<tm7h9H{NA;Jk-*AP^Tngw#`SH0#R@;bG^Zt6MPi42%
ur=A2ywIB@37?PSG!xgYgM7DXv4=jym=Xhq$^zYY<K1M<ezY3?tlN-rnmagy+UgRUq*kvDPfpHyY54rmv>$q)&~s=aiNY!vcN)s-!5Nejnix8M
!IxRMr;$sU1pMHZkv4;3Og#GS4uZbcPzh*y{(EQ$W6iDBIGpxitntnLodG&(aLb25EV=ytH*RlQnduF=o97!*D{DSPaPEv{Erc3Gj>Q}NAQ55e
`V<`!d!4st8w9%Fus%!81Uw0?7`YcUj4De1&(@0qE^u4?Ag|Fs_*d5_vzhE|5zgbxX+lBt&<yb3V(aeD8;|_J@2Kk5%UH{=%r#exUS!Nvw5{>{
G1sp_hE{dc1B#nrMPQ#FGw$6iKpt6(${_htMI~mB9M4F&M_j-mfAp3CnC9#1r24_Y9^T%RP!}2d0Hw@NqgG!;v0}f@vS$IYj(rr2vQ4H;=`|MA
pIrk&SuuXTo>9q$wK!9LbUw}*<bOIodsnkd+KR6(eH-Yz7Y#T-<>h9_W96YWzq%)epd75m1xmbB;zgXTit}T|xQF$`8{;C1ec?&%40#!+n~lZ4
n;PLyB}S=v0p_F}^Pr<ZIAY|9+G#Po{!v;=>SN3JE-_=9o;sv)nVyseX6H(>!uEJa1qn-)-u5itpKbG4ygXEAeuw+Fs%s{4HBfN4y(PD%?dKN1
HBB4&6=N?mUrr0xMLJ%(C)}x$aDOgpN_ykg`l9TiQ#8@1=fqsog2O!{^B!LwmKyyND_VvhMMd@%0`PNJ*5L1Tcf?0piO*alyc@5Q|D8~Ipq3xH
{CFffSMCJfe6&+Az0i$q<NTxt@LoZg{mtl3jujDz2flgya|<o%#!pt-9ea2k_MTu2v-i^Gy0Nh;jN+KbpnH>B)-^<<wWbA5`i;j9H%&T|Y~k=N
;Vwytf-97odeyS!szjs24+|G7T2}4+7FVfrb9W@w()4<axjn8a?d|N9?C@82)$=~{>4*f+NsM^XuHx_|z%hy;IS8cV0;mhDF#9+WI-psKw9P48
=a*bYhitl94XWKu2wEl5O<UXu^-2Q4#B~AaC`)Qo{MvkU99u?>c2PvLgZCDrzef&TzS*4v%v1d%C8gx%kI#R6qA&j!=6^=Ry;5I!Z(fOwe)8Ma
ag%BHs|#09(=U9AXkU-!p8Jm1y@={aJAEOw$((<@^ZWdkH-{TXdIxu&_eNN61nBzSV*cw(`$NIyoqt@4G`(EC6U5kGR3q<Ie(+lECBF8bcSZfT
QCH7Z44HaCXK#P`<j^;@FQ2skLXTTt72okp`Kg@s9skSA|9$D$-_Hf%9-9Xuxc?mf*KO0A?u^cfU*}q;I_`aUBB^(=_E|<q*}nPnAP@x|O9&#N
yu+NPf*jCkFu)X*<8b@tZ$$?kj=VBapYc3=IfeQe#5D|%0@VQsw0MN=yWlhQVOETe8imKF>VUK~Bg=4+1Uj~psQ)C_Yw^SLr`OP@f=s89786F|
r_=u>`wYfB%JGU$D1sautWPZR&CruOI@pB+S|q%SlST^vM;iP=WN!B7`T2=u)sg(Nu7#ALe;Owr3dLW4+NScIj!3MZ2rg(D<jJRZq66L=>(kG{
QP+h){$`bW--M~3;?1m8Yw287w@mSJ(|cNTweRw41+=ourXBl1PC<jW(Cr@X2E2o_46RwL5<K5949G^eZ&bVhYai6PNv$w`HO6ycWl_N$f#I%h
&hEg*ml+~q3LIld<#rs}?3629J4Uv*{Z^RnYNaF~p(7SKX3d1|Oj)8E+D-OmxlSY%OpZd`SA%Cfz&WY2OUfwu0?W;yb~F0~fKjXi`u5xdGyuT^
BJ)WLFv+O!zo6IhAq=ty6rY6V;|TIa_Z)Z6ND2nT2vHqH6i^nn&n5P@O`jku(9sx`bZrW+^)&461Y&oK&J}GvXC<x;Gm`Yl4kl<1gBtsCDl*!6
XfnpbHgS-eG#~H1vzSuIOWTY!urm!zC<XoV9-}Z>##n2@lH-Za5W$R>S9h1fdPC2^=A}d+hZAkt`4>Ymf3rpP92%bTuSvDZufE#Ojg)W^?H&i3
(2xY#`^2Amb-4A_rCGdBL%><7yo@qi_rAdZr5)4tX`2!+@ikAFD|~3F4&#chYI78o1$D+{U0=Mm9I||t`9Z87dL-mlT1oL^!9B?GqZ)pSho*p(
yrKxbCQtT)3qHDk8!;BGZWu)7#gtZ%X51>C@JKH%`9*OD1@?QSTkcO^-Tl>g8*&R;7Nz>}L}5t~X||d>W%nEW{q@af$)WONv34IlB=*L&%IX`b
<9XH6pC-L5_}-rSIq9D%EsMWElbz*PJJ^#QXR3-lBPvvW3nH0!zs~jHwif2CoA7ZBxi4Q^UNeYsFQ=z@49I`vR$OC?0xwu}h&5P?ik*S>al1Eq
YyZ|mpVpzLwTk*#fvkDPX9=_4_s;6RtZZ5q&w8=Bck4tNUUN*d*|u2D%f=05i5ACJIMeFIfn=d)kiQ9va43j4DgW4B4`l8zZ%3eAwh7fD&{D%x
lzdz1Ue9DS&N*_TT{0ol-Hhx&vr7=gYhX9g7o$EL=RTO{o4-7ti11QIJ45VfT$;-5JlG4n@(my(aC@KVB$w!Yc9MNV$N+K30Tm%&-;d4SLdcJ9
#)Myll5^J$o9+hnNw^Kc(fQfE@?bVNur%7};-9+cO3^WJNP5UNj_DH``YM(=mR?VSdV2JS5Wx9eaWFa^3hUBlCPtEVp-mic++>qQ*4>*CT$TeW
91qA&Bn1@6GV9D@#GpP_0kXVwG(SsDo9nh#BU$6C%W;zSZp%zR-D`Ho?gpX%ex*oaUJw9cL$2Q0OAoa7Lio84n~YaoBl7TleM2{J6|CzRIR-@z
p2_A5MoQMTuIu+!ZrRI)w;n$g{c)xkfD8Qhb#=@=4<A8-9;#)>v9EUchya*D7TQXcQ;U-x^tdj?7h1<Yco4kpqaq-vtr;tAVXxWOKnxc^&&a>W
?!ykm35~tMRTRd(41ZZ6%X0J)idwQY)QtDLc6f(1Q5xF!No+I+j1;TIOzHA5#hdzVm)Dre*kvH}{sgTZcyDrryH+{j3!LL}Z8P|*D@`35klL$3
_rq($;-f0psM!j5==9Dge4MN_d)h#9RPA=H>HamN2fu^cdjI$7vDft*ooXQOAq(91MC3Notf!8QcA{stnv<K?ot$*@QP{vS@g~QjS?#tzCm9+3
Q`j9(&ptLx)j(hk^Wlk8BAanRXyA;__pI(J=Y6Hr4O+&?h}J=u7Lv!tf~=lI7k96O@xG!zGHC*JbsLkFvZUGA{5KNPguXKgajxE1?V42g4A6C5
mwv2a4&iXVS*xgv)V-Tb4r+UWbsHoiP!k3T&;^dtt8S=n$-BDEdNHr2Ve;*?wsDHTE_5@E6>h9HERythx!J<*_jvix92u~gJR4w*-(Aak+_viA
)Xu8=vR2Ccgntynf;Eq<!TAhCoyOg7aLO?}r{r<P>-~?o@J7UfJ1>Q;U*B=3*^+U6A^-##V&dToA?AXxWAb#Ib}Ks0Un>JTVrk&dz)<QEOcIIq
C?(NN;icw_(9ys{K|#O-LQ0ejn3lP+Pl?(OJh)ZpL)UJR#qL3oyEFhj&>5)+u)C;&@Wh08M}9DMGhqFc5fE#_XjybCJ<+$sR~r^tM?cb;R(-6G
Sv-`QfBG=v<5KqLaypMs&M1ZpKwZz+*{|jja)WDP6XJt%0HAzE3Hht?GpuI%gQVAY0C_<j<HU#a=L`GRx;f}myN!v=yN~w2)jo@5*1uJeL(HLX
5Lq+YSGX;2%^VUf-g~QnD{cKtqAH}=u{E=DXUuhHdLjxxd)I~FjnsNCAe<;yqTVgM0##}G<(;n*%w3S)d&HfqUfJdu;4RmaBm<)}l(jw-<Njbn
kZ}r@G7l#22YQ72D(GCk#wL8H22BLoqjteAvgHJWcbtP?5H4DBr4LAz<~dh)DF-CgSU?l8%GhxPZnkq3jIta=_P_Um?bB>xuZ)E)0xorm;)&Vx
p%Iou_Na?6XF9GNy_bQE#qDMt)JrHNWN{d*;8<+5UzA67(T3&QxaBMM;wb0wKp=D11A*TKDdNCiZRgQT4hBp!gM&=}>rYEZdV&JHa{|&<u?5K_
aoD-|<qs3T!yf)BO3gUK%j+y!&HQYiBG1HjgrcHS7jkzS!prdKBdC=fU8+p(KRV>31<(&u!>ZHu%=}Z4h36&gMVhS5ulw`4mKXBZ<kPMEfTyVA
>&xb_Aq8ULr#>W5xHJ?+mw8ug8(RFOZToW(Z=_zHi*vw?_xMhP^j^DQN&VclnQKQ0g&zd(ws{v%L>gUICkYa33skmyJBqjZa}5-WYTtNtk7ogi
n`S!&s431rM<vfDGgX}~2bZ`{w=LrFaKxC8IG10(FG^VBI2GfDF1sy*QvyY8Z>*D4Nl58V8mM6o7`rf|ULM~c>=>M#zpD(ILRtJqS>B5cFhHP$
u{0-ladU-?D5A6EmSi?-3!N=+W2fOI04Cx@$ZWYganFvRelZU9hn!jPP7C`u9T}1rWY5lx_==_UDm}2eQIzLx56C?Mj@9A<n}q(Zh(F^?(m(nu
M;q~lGx%6ODhU>A1N5dyFHG;3`P#kDeeH%yiu{}p`#8R>IDRo-pS)C<yoX_9%d~Oyvdr}?-h5(m2)-8Ay&IgW9H9Am4YA9zi!UNZi&(MDNH+1b
D314G>!ic()zB$2)R%?Jx3JBTS&CU$Y5R_wrE`ROa&Sp%{aY~dB1-drFh@Pr_@JZO317cxuulv*-<wQBhap@)as4oQCO9={jTd|rY9R!tx~5O=
(uP)r$c?X1N8_{q4%qZhKnI>W92Oc`7)0Fkw;hs07@2rg!N=zQvy6{iX)N3fF?f}^3>o%2EhS`l1qBuccqC6mjx8tA;u$@JWr=s3NScI2%m$Xl
k`CKl4zW@x-{Iqm`aR~34y;6~4~@w}XMkzAr7rjB#AugQuVeEqTP*GZF?GCqDmw~Gzergw@F@32Clfx0>C?Oj0kBMBJUl2ojo~03jr%&$<oj`^
a^sIz8d1QcJ9GFL_N>|Ll$@dzVbYE{1L1iD=JArKI6TqcLq?{QI((DDBJ2fcw0^Oa1OzsKI+H~cgzot`aYcNlCp%IMLj|yu@sm@5GzJO~x}}Yv
BMlU9xz;tvmz?3X#>NDM2GKC-;|yz_Mzs&m81GmY>ew`sY+FDDA=aGvqJFz<U=5q4=kUyl62h$wWV7NGP$k>#nM3c`1?s>F5odL=cLy$pcP~^-
g22raaQtK=fCTikIF(M_zPF2V%d1BGbhxn&IpvU!SN|Xo?sxG(T-fGpH&rTWX+x^(@j>$olQPl7Jj}5hv&PmQUgqYtuG<Z!0p-$U0vPLtK*2VM
OK~)_gg|Li+2Uv3Yh}|iWzWo>v3bL(h#p305oyyigHY@ELA_`l6io<R(^=T<3x2T#B|SxHASaU0d;zv{E}`Arhyji4aCA~6w+^^9wJh4~ezUtX
VH=pf(JA$=6e6_Cqn^rL%QCLV;IU@G^5#Gl<J_fbiI_7lXsvtoP@x>DwmgArWzT>b&fPZ4+}IXnrFy|SDcpz~A0z0J7jq50*)v+HLb5T2m`Sv<
ea)^m@BFbyH_KYE?;C(L%rJ@7cQ33ht!zxyn8ag2!$7_td1ihN1K3UQlrDKAcj#gSjy*ZUN+>l%xIm^4uoDz}K-d#kuyp;N7=)AG8ef-6Iy><W
z$RwxO{ZKR+}QZ!@;a`1F<kKLoQE4{vx{51u|`x4&5Qglw^cZYZcXb(pUgD%jdFXM=G`XN7kj4zxGOJa#=4sK604eiz#$uz*%H3PEk}N6W+8D&
tT5=nBbH|7WCnyUa&abcGebwWkHx%bn57L5gskmaghH@juaXzoXJ}0^vtwE}tSK?#2*bt%E}R5&RlyR(PNLgEz~OA&>@gH&NjnqHfsi*}Y7BQD
Wx8F-PfiBaJw_dG?8(_L4&OK^V12>-zLl|Zx%%bhb5GCHU)_CH6ZXTy18CPvuOF6wZY5uM)FI4<pL^Hn_(|`R5&hmYeI{So=6p-7YvfoH&)w{*
(p1*~Z&jt}_kS>vHD6rgesvDgcsVKixLxtV*MR=OCp}xYcTSMe%ek+fJ$-xr+;YXW%M-glM73Ag->-(ood59CDS*!b{o4xM1-YjB>%6?J<Yj)(
z!x{ln?LC~@aleu<1+;3EFc|g-G`PKEEtTJn==`DC?F{rL)$kW1718Uv!6{Gvta%fs9+mC^}#A=5MPP}s?OO`JTIg|4B;Pzg?@Po5?fe;JGkxb
|G5a5S(G{!bl!dONW?L<gW|ay6{ZQ5+8WTA99E8-e{d`XN1bOV`l*a4cc<6fY&2FTC_d^X^eOYk1ycfwvy&4FlRT1S^tJH8C1Q+6r<6JeBFD|h
T(rq}^Mnt6x!XzOap36#{W2sI64W&pc-K*}A)IqAc$txKq4&PRQ17m29`X^pyykt+MemP_Rob<mZ2^ALQS@^JXx)Ka*~H%9--N%Pg>&3j25)uM
1H7y1_TH#b>T4U$g`rv1W-TDRkMkNcx-gn79A?bJIr-@JBw@X~Skh-)c>~cVu%|E{K$tEx)vnH<cgVK$wIYa!?+yTnL30z+vJvmjh@~Lrq<T4K
cOM<*GHalO5Ht=@yvSJ2V)0VJh`Eq3lCL!`*zup8K10pH!ZIM5j5<(B{1U&JRX{zI=L4JtP1kd~gD2asE}Fvc#lOl9jUi<FymjBMeo;qFeFS*_
(r2R{9DFxH@>`RORGd)edaa`EA<%%>=6XLK_)!?1Wcjo3toYr*zKO~;Ve$KfG*Wsu@Pn0Cb@bJjsn;AgLYLH;A#YvhBMqVNLAUFaeWn6%{axUR
fUL(|zg;)yg)am|wAJlT?|@28m!qZ*wFPwLLLN23O0&$0RQ+$X9#peOo6vG&2c7A4W{RLl*rpw67c5LOw`WhBgNf6;BY4tOpIT7pJO%#`>*X=?
RAY+um3AZP?AaP|--j3lws3Fv!`=<dJn-fx0b~7+jQq6?ZK@*iZTv;N-`e5gL}bno3-)*=AO1?)=X5T)j1fx~M9MCJ!ZJc_KpXjEQ(DrYLN~a1
Ilu>1%;~I687T1Yg5>N!R+ma@(^eV0aj)u=CjLgy`(E4;%MqT70W%0Y_U1xOoqtky&)a-QCGTayt4~!gP-BS0vo2e{^#v(a3B;8C>p52%s($#5
X&mszyWMj|R-e}C{Th;gWPE>}dZ4N7ec$5Kk2ec3<;C>-zd>kMuYK%M?vqlGme{`;YSe2>_l>5C_{qzLpF0(@syn2_no?C%Q$O#`Sf8q)t7W9`
m)1i^a3DdYyt!6_)@X}=Jj7fAPupF<em^y3Jq<8lZ9KVA-bb2bJ<EVC4P7d|g*t!BWwBe6`y#@4Pks5+9*&rw>cfA%Ed9?+-Y~W=5MeU&g#LT$
Q!8%s)=u<RwLt+Az22>ub8)l}YXhcQ&1#^<sUD{itr_lMb=hyIfz^g}e~D_8)A+iDKhq@D4|qYjT}JojzU7s@cRs-nc-?NsSu17G$zBLpE!u3!
QP1ozYC6U+CN>gHQ)|H+h$&`(V3qCPv$~lv+o}-=9FCE7g0&U2p(V*eC(zMqxY275kpa_8JK~A>1s|lR$byYLJeC`aT*td-=(zG*>(R2u-A`#B
H{%XkVx`wMzTdv`>&^9Uyby8^@cSE};gNp3|M!na!ahB@(|wD?+8kS&e>GS+;(tFYkyPwF?}9&@S8dF=8&?pM1~iWPZ*}3%x3)1^B!~_+4$7(C
qts|CZg(W%B=q{n2R46elE2o8YJFO^<N5dUUcdOzn@DIH$(3jy1ZyXH$NH-dJ@QZ0QI%nvHTPVg(92Pi4=#^3p8o#S^_!K2*TC5^!NAez@q(<%
1yXLp0$DDncPK*YJ$@M%&1fz!#tN2y8n86)sh~?WJ5pc5>zQA#co6z(83B^EP!=G5Kcd4ks@t|@+qC|=ULpFib#cwy#=rS$Tw+`PkA7aD?*0v>
oNMO=c2+N*?wRT3_HzWeOPgh*M_td_mxI?A-3K-LHrpuDei-OjTDK=7upWY@tS}W+lw8NL30C(6oh^N><2~4E+(2drjG_~{SYkQF!1YyfDJ-ZB
iTC1eq{9vm7bZ`S;G;v(=oE3<uCFyr5x$!0q`RpD{J}@DF_4J$U1K&*24_M;BIJ8M3N>;iRx8ELZL7^C9<-8gLZKJkRNF|GWCoV5L)-keVj=<{
k@l=`XpB#c!xI1}<FPO-F*w`<6g+B*;zUjy>O!gHuI4DF!#yq|$WE$nP4Yp8h<27naRli)$$_i}xs$Nwps8$}M@~$d|G_SECrP^k2{*1cyIE}E
rg^jHf(K39E<ebxS%7l*WP7uQhtGkZd{7{3X$E&|4*N2=0nw04rB%nzjN(Ls!E(#&PFMe<Lqq(5OZ=Kt*wg1f`pk`#Q*Tx?ZpX}3bbFDo9aV_a
<kW$a=CqOTC*pUF->WC(zaN~ZCydM&^c+iyWIJXTyOFJRI|}{&_f7QVA8?Y^#8#Q<L`|{PrR&BI=*6lgLS$=WjikJG`*}p~Bd5HW@S6EW&t#kv
K%OIm-lyz$1rzD$ACdwuP5e5zch~<h#_fmn?gD754N^Do;s+z_{eDob;xfd@6F-&)dhT(Q#u-~PQg8)pT!Y@1R@@E(RLx<@_pb}Q_cm0p!7!--
>IXHUF6~y?pSGd(uAMK3AKaDOu1}A@6s>Y<i5~4;%b=yF!S)xegP1*4Ut;ri+!o0-Z)ZNZS-NAgsy4TKb2sV1mK}}QcO@PtT|I_q;O}8LOQ^jr
xJB5-U#OqK_hDQ8C4`ubHBOpN93HyJ^+@wc<|xeRCPzkAtccFEnn=hv9-kLma`RMg)E0Wy&u{U^WW3Dt`jN#)h6oX_<$Xq5{Y$5AYo+CUgYX$`
NG^Q-vX4H&c%-s%$QAliQ^=b`SKOob(?&+2gfqUZBGN?RDR@qn3KZHICfR1xiJOn_)Js0*+~sFR-v~5*{5W@tom>7ydz>=xw6o`DH%Z_PSHjbs
BhH-~o@eR$Q0Cf`1L<+A3FUX9PsKf`dQ-g`fu5WizcKPT<#t?gL?kVocl!c(V4TB$WLTU(;lrr}E;|hs+iv}v_uCa_%WEA`tE#h5`wSAW?8U^o
LjFqJTn9rojs~J%-iO#n0IrsL8CtDTm_VrC%^i-P1z!7GuP5)^dthJT4QiT{MoDYnA8sbw+L+x-=@Lzg7ZykGJ4*0m2rtDjlCsgQ+feJ;jq)@{
E_}tb4~bjA#+e3a!~wa%zoQGdD_h!`8h3v`W5)DHE2B7&%vqs6eOH%BT^+Fo62QvcaIb~Yyto1m{gBcY;S;Yk)6j7#p{Yg35lb;)<nW#gfAp}D
=)!<AQS1+kb29=@e)o5*?P81zXDg(9$<ylyb<owlFq)BsI+kAG!ls{2<Dbe#?`ItO;2$`u778VK9JjfU(a3xBU`IEl2uVs!IQ~4{{v^BMl<eFo
KmUc(|7tm!pTQdR-D~vlVh1<Jh#a0|rPABJzH7Cy&t1sB@h!2KoQ}>Yt;=e@FujmEmOXX-UhT7@KaW+422+yOSDCpBBc@5KFoLSx^+LpUZc=yl
f)hcVCDozdsfK~1DlF>U^WLv6Tv!}M&;RnIf^qmqu<ozkAH9w1G-Agd98Lclv*(WX>uxr?t$N~5m%tw#{<GrdH&=8&UararE1QeFa9#FIZcwm)
(otiO_gOXn{Gq!SuC;r=9J=xD-<u<>$8Sd-&%6>Umz6_+%Xc0EWN+SfT3)V2yl{Me#vG~nWl^N@Aq|!W9m@a~5iPFEBC<sCX?bX}AZ#i`t@}J+
yXi9}<}MG@O;5i3*UHP8{})h80|YGq000O8001EXqQNna|NsC0|NsC01^^TQb2Tn*aCrd$5CA{{00000000dE00000005ip7wQ`j$;eQ~P_3Sl
TAW;@Zl$1ZlV+l>qoAIaUsO_*m=~X4l#&V(cT3DEP6dh=XCxM+0{I#y7CM?b3bhL41FrWTiq@Z^W?C&--fne$^;N6g=})Yt)Ja;+e#mA$M{}oD
=^0(CPmvd_PH)n(n!v<ko&T1_%4^p#tGNA_td6H&wrUQLu*y_AWF^dT*vj*`vemTq-&Ub{Kdk<BU$?r+{?2OgxieO$#m`t7RUff3R2Q(0Vdl5K
bcfs8i}$BhV*6gJt~_q5J|BH++qciHtTrlGMT<LG#ifc_-B$Q()wx8%D#?DW71zmERwgY{R*Ujjtfebttu}V^TC1q8w~9T=YXtyMO9KQg00008
0000X03B!EL;wH(|NsC0{{{dQ0Ae*RZg6=401yB`0RR910000G0RR910001+>=)`A5Xs0;#!#)El3JWxq;934Zj)xBuA`uymS0p-l$aNvUzCyx
5_e0?DNY577iT0EqyqUGCKfuHItsN4<O41nnH#o647IjuEBLJc2FTl;;Cf^GwZ~-dD#LW!umAV&y`sWno4D?nt>Z;e+me9Ydk>pj*zI1v-8SOL
ti9nkWb7`oNA2ZLOS2BBzH58TzjN<G&G^0Y8GH7+-I1~T=eK-sOT3U>)%m%5Tr!pI3N4n|maiAE`@nu_@B4|z_Ab<Tytikfi0xddi?&|N*Y2Gn
EWY>sa-Kbv-b}VyMvi-b8M)gOX2|X-cD-f0%RgoBgzL=v7Jk3Dhw-Su-iL~-Z4WQWwFLlBO9KQg000080000X04j<$=l}oz|NsC0{|NvT0CZ(@
bYU)TaCrd$5CB9000000000yL00000005ip7wQ`j$;eQ~P_3SlTAW;@Zl$1ZlV+l>qoAIaUsO_*m=~X4l#&V(cT3DEP6dh=XCxM+0{I#ymO7d`
3bhL41Fi{OC-(jp*V(7LKFW65wVu6i|5fj8J@<YO+v|mUe<pd_zDn4<_wnlQd#{Oauw_{oY3pM9%;v4^w7te1ezs~Kckk6-kz+e+bC&HkiTZs#
-L1AvYC5+0AFOQ`6-?c`&otCFA!F-a73El4Yq9>lOZ=Aa{psAf_o=9!?K*c$+Z}dswyM`w?-5*_viF%!fbEtKvU>%~uI<w3c(|AOwx;dI^{Z`-
??&6sn&+_ZB3Gx)gz0*=7ANM~e5f+CZO!Z2d-3UE+kQ2^eE?8P0|YGq000O8001EX>r@}%|NsC0|NsC03IG%Ub8lyCX<;sIaCrd$5CDV#00000
002e+00000005ip7wQ`j$;eQ~P_3SlTAW;@Zl$1ZlV+l>qoAIaUsO_*m=~X4l#&V(cT3DEP6dh=XCxM+0{I%6ItsN46alU)>~{MAP)h*<Edwn8
000O8001EX#cEtp^8x?>2m=5B1^@s60000000000fB^si004I|E^csnP)h*<Edwn8000O8001EX#EqmdssI20-~a#s1^@s60000000000fB`E5
0046^E^csnP)h*<Edwn8000O8001EXy7Ny=ssI20-~a#s1^@s60000000000fB_8z003ezE^csnP)h*<Edwn8000O8001EXy)Ksiav1;sfExe+
1^@s60000000000fC29W004I}E^csnP)h*<Edwn8000O8001EXGE?E6$^ZZW009611^@s60000000000fB~5v0046_E^csnP)h*<Edwn8000O8
001EXQTWCR%K!iX009611^@s60000000000fB~By003e!E^csnP)h*<Edwn8000O8001EXT;?VtVln^#fHnXC1^@s60000000000fB~K$004I~
E^csnP)h*<Edwn8000O8001EX5NWQN4gmlFKmh;%1^@s60000000000fB`sD0046`E^csnP)h*<Edwn8000O8001EX*fUrZ5CH%HKmh;%1^@s6
0000000000fB}9~003e#E^csnP)h*<Edwn8000O8001EXlOa6c6=VPafNTH&1^@s60000000000fC0u;004J0E^csnP)h*<Edwn8000O8001EX
vuy>EQUL$}fB^si1^@s60000000000fB_S_0046{E^csnP)h*<Edwn8000O8001EXf#{HPQvm<~fB^si1^@s60000000000fB~Jm003e$E^csn
P)h*<Edwn8000O8001EX!pe9{EyDl+fY<;41^@s60000000000fB`7I004J1E^csnP)h*<Edwn8000O8001EXS7bsg#{mEU00IC21^@s600000
00000fB}tw0RVF}E^csnP)h*<Edwn8000O8001EXp>HS^*#Q6m00IC21^@s60000000000fB}qx0RUn&E^csnP)h*<Edwn8000O8001EXfguDq
#UlU!fFu9_1^@s60000000000fB~I^0RVS3E^csnP)h*<Edwn8000O8001EXqQNna4FLcEKmh;%1^@s60000000000fB~AQ0RVF~E^csnP)h*<
Edwn8000O8001EX9cSJ{5CH%HKmh;%1^@s60000000000fC1mB0RUn(E^csnP)h*<Edwn8000O8001EXDvCDe6afGLL;(N*2><{90000000000
fB`3~0RVJmb97-YZg6=}O928c11$gm00;m803iVDR3G6+0001l0000A00000000000001h0d}kb0CR6=Y-wRGZg6=}O9ci10000K02BZh1ONc|
tN{Q300
"""

if __name__ == "__main__":
    sys.exit(main())
