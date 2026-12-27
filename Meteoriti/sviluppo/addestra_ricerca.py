"""Addestra la rete di ricerca, che indica i punti del fotogramma in cui può esserci una pietra scura.

Uso: python addestra_ricerca.py ADDESTRAMENTO.npz USCITA.onnx EPOCHE PROVA1.npz [PROVA2.npz ...]
Gli esempi vengono da crea_zone.py. Uscita della rete, una cella ogni 4 pixel: presenza, scarto x e y dal centro
della cella, logaritmo del diametro in celle.
"""
import os
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cercameteoriti as c

PASSO = 4
torch.manual_seed(0)


def blocco(a, b, passo=1, lato=3, dil=1):
    m = dil * (lato // 2)
    return [nn.Conv2d(a, a, lato, passo, m, dil, a, bias=False), nn.BatchNorm2d(a), nn.ReLU(),
            nn.Conv2d(a, b, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU()]


class Ricerca(nn.Module):
    def __init__(self):
        super().__init__()
        self.inizio = nn.Sequential(nn.Conv2d(1, 16, 3, 2, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU(),
                                    *blocco(16, 48, 2))
        self.blocchi = nn.ModuleList(nn.Sequential(*blocco(48, 48, 1, 5, d)) for d in (1, 1, 2, 1, 3))
        self.fine = nn.Conv2d(48, 4, 1)
        with torch.no_grad():
            self.fine.bias[0] = -5.0

    def forward(self, x):
        x = self.inizio(x)
        for b in self.blocchi:
            x = x + b(x)
        return self.fine(x)


def bersagli(veri, lato):
    """Mappa di presenza (macchia intorno al centro) e regressione nelle celle vicine al centro."""
    n = lato // PASSO
    g = (torch.arange(n) + 0.5) * PASSO
    x, y, d = (veri[:, :, i, None, None] for i in range(3))
    dx, dy = x - g[None, None, None, :], y - g[None, None, :, None]
    dist2 = dx ** 2 + dy ** 2
    calore = torch.where(d > 0, torch.exp(-dist2 / (2 * (0.18 * d).clamp(min=2) ** 2)), torch.zeros(()))
    presenza, quale = calore.max(1)
    prendi = lambda v: torch.gather(v.expand_as(calore), 1, quale[:, None])[:, 0]
    reg = torch.stack([prendi(dx) / PASSO, prendi(dy) / PASSO, torch.log(prendi(d).clamp(min=1) / PASSO)], 1)
    centro = torch.zeros_like(presenza)
    b, k = torch.nonzero((veri[..., 2] > 0) & (veri[..., :2] >= 0).all(2) & (veri[..., :2] < lato).all(2), as_tuple=True)
    centro[b, (veri[b, k, 1] / PASSO).long(), (veri[b, k, 0] / PASSO).long()] = 1
    return presenza, centro, reg


def perdita(u, presenza, centro, reg):
    lp, ln = F.logsigmoid(u[:, 0]), F.logsigmoid(-u[:, 0])
    p = lp.exp()
    si = centro * (1 - p) ** 2 * lp
    no = (1 - centro) * (1 - presenza) ** 4 * p ** 2 * ln
    vicino = (presenza > 0.5).float()[:, None]
    r = (F.smooth_l1_loss(u[:, 1:], reg, reduction="none") * vicino).sum() / vicino.sum().clamp(min=1)
    return -(si + no).sum() / centro.sum().clamp(min=1) + r


def prepara(z, g=None):
    """Aumento dei dati e normalizzazione, uguale a quella del programma."""
    z = z.numpy()
    if g is not None:
        gamma, luce = g.uniform(0.7, 1.4, 2)
        z = np.clip(255 * (z / 255.0) ** gamma * luce, 0, 255).astype(np.uint8)
    return torch.from_numpy(np.stack([c.normalizza_ricerca(i) for i in z]))[:, None]


def gira(z, v, g):
    L = z.shape[-1]
    if g.random() < 0.5:
        z, v = z.transpose(1, 2), v[..., [1, 0, 2]]
    for k in (0, 1):
        if g.random() < 0.5:
            z = z.flip(2 - k)
            v = v.clone()
            v[..., k] = L - v[..., k]
    return z, v


def resa(rete, prova, fuori=(5, 20, 50)):
    """Meteoriti trovati (per fascia di diametro) ammettendo un dato numero di falsi per milione di pixel."""
    rete.eval()
    z, v = torch.from_numpy(prova["zone"]), prova["veri"]
    punti, falsi, diam, errori = [], [], [], []
    for i in range(0, len(z), 32):
        with torch.no_grad():
            u = rete(prepara(z[i:i + 32])).numpy()
        for k in range(len(u)):
            p = np.array(c.punti_ricerca(u[k], -4.0)).reshape(-1, 4)
            libero = np.ones(len(p), bool)
            for x, y, d in v[i + k]:
                if d > 0 and 8 < x < 248 and 8 < y < 248:
                    q = np.hypot(p[:, 0] - x, p[:, 1] - y)
                    j = int(q.argmin()) if len(q) else -1
                    ok = j >= 0 and q[j] < max(3, 0.5 * d)
                    punti.append(p[j, 3] if ok else -99)
                    diam.append(d)
                    if ok:
                        errori.append(p[j, 2] / d)
                    libero &= q > d
            falsi += list(p[libero, 3])
    punti, diam, falsi = np.array(punti), np.array(diam), np.sort(falsi)[::-1]
    mp = len(z) * z.shape[-1] ** 2 / 1e6
    righe = []
    for f in fuori:
        s = falsi[min(int(f * mp), len(falsi) - 1)]
        righe.append(f"{f}/Mpx (soglia {s:.1f}): " + " ".join(
            f"{100 * (punti[(diam >= a) & (diam < b)] >= s).mean():.0f}%" for a, b in ((6, 9), (9, 13), (13, 22))))
    return "; ".join(righe) + f"; diametro stimato/vero {np.median(errori):.2f} (+-{np.std(errori):.2f})"


if __name__ == "__main__":
    dati, uscita, epoche, prove = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4:]
    d = np.load(dati)
    Z, V = torch.from_numpy(d["zone"]), torch.from_numpy(d["veri"])
    prove = {os.path.basename(p): dict(np.load(p)) for p in prove}
    rete, B = Ricerca().to(memory_format=torch.channels_last), 16
    passi = len(Z) // B
    ott = torch.optim.AdamW(rete.parameters(), 3e-3, weight_decay=1e-2)
    ritmo = torch.optim.lr_scheduler.OneCycleLR(ott, 6e-3, epochs=epoche, steps_per_epoch=passi)
    g, t0 = np.random.default_rng(0), time.time()
    for ep in range(epoche):
        rete.train()
        ordine, tot = torch.from_numpy(g.permutation(len(Z))), 0.0
        for i in range(passi):
            k = ordine[i * B:(i + 1) * B]
            z, v = gira(Z[k], V[k], g)
            q = perdita(rete(prepara(z, g).to(memory_format=torch.channels_last)), *bersagli(v, z.shape[-1]))
            ott.zero_grad()
            q.backward()
            nn.utils.clip_grad_norm_(rete.parameters(), 5.0)
            ott.step()
            ritmo.step()
            tot += q.item()
        print(f"epoca {ep + 1} perdita {tot / passi:.3f} {time.time() - t0:.0f}s", flush=True)
        if ep % 3 == 2 or ep == epoche - 1:
            for nome, p in prove.items():
                print("  ", nome, resa(rete, p), flush=True)
            torch.save(rete.state_dict(), uscita + ".pt")
    rete.eval()
    torch.onnx.export(rete, torch.zeros(1, 1, 256, 256), uscita, input_names=["x"], output_names=["u"], dynamo=False,
                      dynamic_axes={"x": {2: "alto", 3: "largo"}, "u": {2: "alto", 3: "largo"}}, opset_version=13)
    print("rete:", os.path.getsize(uscita), "byte")
