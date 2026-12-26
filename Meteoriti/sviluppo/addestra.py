"""Addestra la rete e scrive i pesi compressi da incollare nel programma.

Uso: python addestra.py ADDESTRAMENTO.npz USCITA.npz EPOCHE PROVA1.npz [PROVA2.npz ...]
"""
import os
import sys
import time

import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cercameteoriti as c

CANALI = [(3, 24, 2), (24, 32, 1), (32, 48, 2), (48, 64, 1), (64, 96, 2)]
torch.manual_seed(0)


class Rete(nn.Module):
    def __init__(self):
        super().__init__()
        strati = []
        for a, b, passo in CANALI:
            strati += [nn.Conv2d(a, b, 3, passo, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU()]
        self.corpo = nn.Sequential(*strati)
        self.denso = nn.Linear(CANALI[-1][1] * 2, 48)
        self.testa = nn.Linear(48, 1)

    def impronta(self, x):
        z = self.corpo(x)
        return torch.relu(self.denso(torch.cat([z.mean((2, 3)), z.amax((2, 3))], 1)))

    def forward(self, x):
        return self.testa(nn.functional.dropout(self.impronta(x), 0.2, self.training)).squeeze(1)


def tensore(X):
    return torch.from_numpy(c.normalizza(X)).permute(0, 3, 1, 2)


def aumenta(X, g):
    """Rotazioni di 90 gradi, specchio, piccoli spostamenti, colore e luminosità."""
    X = torch.from_numpy(X).float()
    if torch.rand((), generator=g) < 0.5:
        X = X.transpose(1, 2)
    fl = [d for d in (1, 2) if torch.rand((), generator=g) < 0.5]
    X = X.flip(fl) if fl else X
    dx, dy = (int(v) for v in torch.randint(-3, 4, (2,), generator=g))
    X = torch.roll(X, (dx, dy), (1, 2))
    n = len(X)
    X = X * (1 + 0.08 * torch.randn(n, 1, 1, 3, generator=g))
    gamma = torch.exp(0.2 * torch.randn(n, 1, 1, 1, generator=g))
    X = 255 * (X.clamp(1, 255) / 255) ** gamma
    lum = (X * torch.tensor([0.114, 0.587, 0.299])).sum(3)
    med = lum.flatten(1).median(1).values.view(-1, 1, 1, 1)
    return (X / (med + 8)).clamp(max=3).sub(1).permute(0, 3, 1, 2)


def auc(s, y):
    o = np.argsort(s, kind="stable")
    r = np.empty(len(s))
    r[o] = np.arange(1, len(s) + 1)
    p = y.sum()
    return (r[y].sum() - p * (p + 1) / 2) / (p * (len(y) - p))


def valuta(rete, d):
    rete.eval()
    with torch.no_grad():
        s = torch.cat([rete(tensore(d["X"][i:i + 1024])) for i in range(0, len(d["X"]), 1024)]).numpy()
    y = d["tipo"] == "meteorite"
    soglia = np.quantile(s[y], 0.05)
    tipi = {t: round(float((s[d["tipo"] == t] >= soglia).mean()), 2) for t in np.unique(d["tipo"][~y])}
    return auc(s, y), float((s[~y] < soglia).mean()), tipi, s[y]


def esporta(rete, soglia, uscita):
    """Convoluzione e normalizzazione fuse in un solo strato, pesi a 8 bit per canale."""
    rete.eval()
    pesi = {}
    moduli = list(rete.corpo)
    for i in range(len(CANALI)):
        conv, bn = moduli[3 * i], moduli[3 * i + 1]
        s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        pesi[f"w{i}"] = (conv.weight * s.view(-1, 1, 1, 1)).detach().numpy()
        pesi[f"b{i}"] = (bn.bias - bn.running_mean * s).detach().numpy()
    pesi["w5"], pesi["b5"] = rete.denso.weight.detach().numpy(), rete.denso.bias.detach().numpy()
    fuori = {}
    for k, v in pesi.items():
        if k[0] == "w":
            scala = np.abs(v).reshape(len(v), -1).max(1) / 127 + 1e-12
            fuori[k] = np.round(v / scala.reshape(-1, *[1] * (v.ndim - 1))).astype(np.int8)
            fuori["s" + k[1:]] = scala.astype(np.float32)
        else:
            fuori[k] = v.astype(np.float32)
    fuori["testa"] = np.append(rete.testa.weight.detach().numpy()[0], rete.testa.bias.item()).astype(np.float32)
    fuori["soglia"] = np.float32(soglia)
    np.savez_compressed(uscita, **fuori)
    print("pesi:", os.path.getsize(uscita), "byte")


if __name__ == "__main__":
    dati, uscita, epoche, prove = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4:]
    d = dict(np.load(dati))
    y = torch.from_numpy((d["tipo"] == "meteorite").astype(np.float32))
    prove = {os.path.basename(p): dict(np.load(p)) for p in prove}
    rete = Rete()
    B = 256
    passi = len(y) // B
    ott = torch.optim.AdamW(rete.parameters(), 3e-3, weight_decay=1e-2)
    ritmo = torch.optim.lr_scheduler.OneCycleLR(ott, 4e-3, epochs=epoche, steps_per_epoch=passi)
    g = torch.Generator().manual_seed(0)
    peso = torch.tensor(float((len(y) - y.sum()) / y.sum()))
    t0 = time.time()
    for ep in range(epoche):
        rete.train()
        ordine = torch.randperm(len(y), generator=g)
        tot = 0.0
        for i in range(passi):
            k = ordine[i * B:(i + 1) * B]
            perdita = nn.functional.binary_cross_entropy_with_logits(rete(aumenta(d["X"][k.numpy()], g)), y[k],
                                                                     pos_weight=peso)
            ott.zero_grad()
            perdita.backward()
            ott.step()
            ritmo.step()
            tot += perdita.item()
        print(f"epoca {ep + 1} perdita {tot / passi:.3f} {time.time() - t0:.0f}s", flush=True)
    soglie = []
    for nome, p in prove.items():
        a, fuori, tipi, s = valuta(rete, p)
        soglie.append(np.quantile(s, 0.05))
        print(f"{nome}: AUC {a:.3f}; tenendo il 95% dei meteoriti scarta il {100 * fuori:.0f}% del resto; passano: {tipi}")

    torch.save(rete.state_dict(), uscita + ".pt")
    esporta(rete, float(np.mean(soglie)), uscita)
