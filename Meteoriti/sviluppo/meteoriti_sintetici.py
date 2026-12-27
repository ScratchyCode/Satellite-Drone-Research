"""Disegna meteoriti, e oggetti che possono essere scambiati per meteoriti, dentro foto di terreni reali."""
import math

import cv2
import numpy as np

FALSI = ["sasso_chiaro", "sasso_chiaro", "colorato", "buca", "ombra", "ombra", "foglia", "sfumato"]


def _rumore(r, lato, scala):
    n = max(2, int(math.ceil(lato / scala)) + 1)
    return cv2.resize(r.normal(size=(n, n)).astype(np.float32), (lato, lato), interpolation=cv2.INTER_CUBIC)


def _forma(r, lato, raggio, allungamento, asperita):
    """Altezza normalizzata (0-1) di un sasso stellato e irregolare; 0 fuori dal sasso."""
    yy, xx = np.mgrid[0:lato, 0:lato].astype(np.float32) - (lato - 1) / 2
    a = r.uniform(0, 2 * math.pi)
    u, v = xx * math.cos(a) + yy * math.sin(a), -xx * math.sin(a) + yy * math.cos(a)
    u, v = u / math.sqrt(allungamento), v * math.sqrt(allungamento)
    th = np.arctan2(v, u)
    bordo = np.ones_like(th)
    for k in range(2, 8):
        bordo += asperita / k * r.normal() * np.cos(k * th + r.uniform(0, 6.3))
    rho = np.hypot(u, v) / (raggio * np.maximum(bordo, 0.4))
    h = np.sqrt(np.maximum(1 - rho ** r.uniform(1.8, 3.2), 0))
    return h * (1 + 0.12 * _rumore(r, lato, raggio * 0.7)), rho


def sole_a_caso(r):
    """(azimut, altezza) del sole in radianti, o altezza None con il cielo coperto. A fine dicembre in pianura
    padana il sole non supera i 22 gradi: le ombre basse devono essere ben rappresentate."""
    azimut = r.uniform(0, 2 * math.pi)
    return azimut, None if r.random() < 0.3 else math.radians(r.uniform(9, 65) if r.random() < 0.5 else r.uniform(9, 25))


def disegna(im, x, y, diametro, r, tipo="meteorite", sole=None):
    """Modifica `im` (BGR uint8) sul posto. `diametro` è in pixel, `sole` come in sole_a_caso.
    False se non c'è spazio."""
    s = 1 if diametro > 40 else 2 if diametro > 20 else 4
    raggio = diametro / 2 * s
    m = int(diametro * 3 + 6)
    lato = 2 * m * s
    xi, yi = int(x) - m, int(y) - m
    if xi < 0 or yi < 0 or xi + 2 * m > im.shape[1] or yi + 2 * m > im.shape[0]:
        return False
    zona = im[yi:yi + 2 * m, xi:xi + 2 * m]
    base = cv2.resize(zona, (lato, lato), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    c = slice(lato // 4, 3 * lato // 4)
    terreno = float(np.median(base[c, c] @ np.array([0.114, 0.587, 0.299], np.float32)))
    azimut, alzo = sole or sole_a_caso(r)
    coperto = alzo is None
    alzo = math.pi / 2 if coperto else alzo
    luce = np.array([math.cos(azimut) * math.cos(alzo), math.sin(azimut) * math.cos(alzo), math.sin(alzo)], np.float32)

    allung = 1 + abs(r.normal(0, 0.35)) if tipo != "foglia" else r.uniform(1.6, 3.5)
    h, rho = _forma(r, lato, raggio, min(allung, 3.5), {"foglia": 0.45, "buca": 0.3, "ombra": 0.35}.get(tipo, 0.16))
    corpo = np.clip((1 - rho) * raggio / (0.7 * s) + 0.5, 0, 1)
    spessore = raggio * (r.uniform(0.6, 1.1) if r.random() < 0.7 else r.uniform(0.2, 0.6))   # a volte interrato
    gy, gx = np.gradient(cv2.GaussianBlur(h, (0, 0), max(0.5, raggio * 0.08)) * spessore)
    norma = np.sqrt(gx ** 2 + gy ** 2 + 1)
    lamb = np.clip((-gx * luce[0] - gy * luce[1] + luce[2]) / norma, 0, 1) / max(luce[2], 0.35)
    ambiente = r.uniform(0.75, 0.95) if coperto else r.uniform(0.3, 0.6)
    shading = ambiente + (1 - ambiente) * np.minimum(lamb, 1.8)

    # Il risultato è terreno * resta + aggiunta: dove l'oggetto non arriva il terreno rimane identico.
    resta = np.ones((lato, lato), np.float32)
    if tipo in ("meteorite", "sasso_chiaro", "colorato") and coperto:
        contatto = cv2.GaussianBlur(corpo.astype(np.float32), (0, 0), raggio * 0.35)
        resta -= r.uniform(0.1, 0.5) * contatto
    elif tipo in ("meteorite", "sasso_chiaro", "colorato") and r.random() < 0.9:
        # Ombra portata: la sagoma trascinata in direzione opposta al sole.
        lungo = spessore * r.uniform(0.5, 1.0) / math.tan(alzo)
        passi = max(2, int(lungo / max(1, raggio * 0.15)))
        ombra = np.zeros((lato, lato), np.float32)
        for i in range(1, passi + 1):
            q = i / passi
            A = np.array([[1 - 0.35 * q, 0, lato / 2 * 0.35 * q - luce[0] / math.cos(alzo) * lungo * q],
                          [0, 1 - 0.35 * q, lato / 2 * 0.35 * q - luce[1] / math.cos(alzo) * lungo * q]], np.float32)
            ombra = np.maximum(ombra, cv2.warpAffine(corpo.astype(np.float32), A, (lato, lato)))
        ombra = cv2.GaussianBlur(ombra, (0, 0), max(0.5, raggio * 0.07))
        resta -= r.uniform(0.35, 0.75) * ombra

    grana = 1 + r.uniform(0.02, 0.10) * _rumore(r, lato, max(1.5, raggio * 0.15)) + 0.05 * _rumore(r, lato, raggio * 0.5)
    if tipo == "meteorite":
        v = terreno * r.uniform(0.18, 0.55)
        tinta = np.array([1 - abs(r.normal(0, 0.10)), 1 - abs(r.normal(0, 0.04)), 1.0]) + r.normal(0, 0.02, 3)
        pelle = v * grana * shading
        if r.random() < 0.35:   # crosta lucida
            meta = np.clip((-gx * luce[0] - gy * luce[1] + 1 + luce[2]) / (norma * math.sqrt(2 + 2 * luce[2])), 0, 1)
            pelle = pelle + terreno * r.uniform(0.1, 0.5) * meta ** r.uniform(15, 50)
        colore = pelle[..., None] * tinta
        if r.random() < 0.15:   # crosta scheggiata: interno grigio chiaro
            sch = _rumore(r, lato, raggio * 0.8) > r.uniform(0.9, 1.6)
            colore = np.where(sch[..., None], (terreno * r.uniform(0.6, 1.0) * shading * grana)[..., None], colore)
    elif tipo == "sasso_chiaro":
        colore = (terreno * r.uniform(0.62, 1.5) * grana * shading)[..., None] * (1 + r.normal(0, 0.06, 3))
    elif tipo == "colorato":
        t = r.uniform(0.35, 1.0, 3)
        t[r.integers(3)] = 1.0
        t[r.integers(3)] *= r.uniform(0.2, 0.6)
        colore = (terreno * r.uniform(0.35, 0.9) * grana * shading)[..., None] * t
    elif tipo == "buca":        # la parete illuminata è quella lontana dal sole, il fondo è buio
        verso = np.clip((-gx * -luce[0] - gy * -luce[1]) / norma, -1, 1)
        colore = base * np.clip(0.55 - 0.5 * h + 0.6 * verso, 0.08, 1.2)[..., None]
        corpo = cv2.GaussianBlur(corpo.astype(np.float32), (0, 0), raggio * r.uniform(0.05, 0.25))
    elif tipo == "ombra":       # il terreno si vede ancora, solo più scuro
        colore = base * r.uniform(0.25, 0.6)
        corpo = cv2.GaussianBlur(corpo.astype(np.float32), (0, 0), raggio * r.uniform(0.03, 0.3))
    elif tipo == "foglia":
        colore = (terreno * r.uniform(0.3, 0.7) * grana)[..., None] * np.array([r.uniform(0.4, 0.8), r.uniform(0.6, 0.95), 1])
    else:                       # sfumato: macchia umida o muschio
        colore = base * r.uniform(0.3, 0.6)
        corpo = cv2.GaussianBlur(corpo.astype(np.float32), (0, 0), raggio * r.uniform(0.25, 0.5))
    corpo = corpo.astype(np.float32)
    if tipo in ("meteorite", "sasso_chiaro", "colorato") and r.random() < 0.3:   # fili d'erba davanti
        lum = base @ np.array([0.114, 0.587, 0.299], np.float32)
        corpo = corpo * (1 - 0.9 * (lum > np.percentile(lum[c, c], r.uniform(75, 95))))
    resta *= 1 - corpo
    if tipo in ("buca", "ombra", "sfumato"):   # cambiano solo la luminosità del terreno
        resta += corpo * (colore / np.maximum(base, 1)).mean(2)
        aggiunta = np.zeros_like(base)
    else:
        aggiunta = (colore * corpo[..., None]).astype(np.float32)
    sfoca = s * r.uniform(0.35, 0.8)
    resta, aggiunta = (cv2.resize(cv2.GaussianBlur(v, (0, 0), sfoca), (2 * m, 2 * m), interpolation=cv2.INTER_AREA)
                       for v in (resta, aggiunta))
    resta[resta > 0.99] = 1
    im[yi:yi + 2 * m, xi:xi + 2 * m] = np.clip(zona * resta[..., None] + aggiunta + 0.5, 0, 255).astype(np.uint8)
    return True


def degrada(im, r):
    """Mosso, rumore e compressione di un video vero."""
    if r.random() < 0.35:
        n = int(r.integers(2, 5))
        k = np.zeros((n, n), np.float32)
        if r.random() < 0.5:
            k[n // 2] = 1 / n
        else:
            k[:, n // 2] = 1 / n
        im = cv2.filter2D(im, -1, k)
    if r.random() < 0.5:
        im = cv2.GaussianBlur(im, (0, 0), r.uniform(0.3, 0.9))
    g = r.normal(0, r.uniform(0.5, 4), im.shape[:2] + (1,)) + r.normal(0, r.uniform(0, 1.5), im.shape)
    im = np.clip(im + g, 0, 255).astype(np.uint8)
    return cv2.imdecode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, int(r.integers(45, 96))])[1], 1)
