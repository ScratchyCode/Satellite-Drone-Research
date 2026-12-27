"""Riaddestra la rete del punteggio aggiungendo esempi veri, e controlla se è davvero migliorata.

Uso: python riaddestra.py REALI.npz ADDESTRAMENTO.npz RETE.pt USCITA.npz EPOCHE PROVA1.npz [PROVA2.npz ...]
REALI.npz viene da importa_esempi.py. Un quarto dei video (o delle foto) resta fuori dall'addestramento: su quelli si
confrontano la rete attuale e quella nuova. I ritagli dello stesso video non finiscono mai in tutti e due i gruppi,
altrimenti la verifica direbbe solo che la rete ricorda le pietre già viste.
"""
import sys
import time

import numpy as np
import torch
from torch import nn

import addestra as a

QUOTA_REALI = 0.3     # parte di ogni gruppo di esempi che viene dai voli veri


def dividi(provenienza, seme=0):
    nomi = np.unique(provenienza)
    if len(nomi) < 4:
        sys.exit("Servono esempi da almeno 4 video o foto diversi, per poter controllare il risultato.")
    fuori = np.random.default_rng(seme).permutation(nomi)[:max(1, len(nomi) // 4)]
    return ~np.isin(provenienza, fuori)


def misura(rete, soglia, X, y):
    rete.eval()
    with torch.no_grad():
        s = torch.cat([rete(a.tensore(X[i:i + 1024])) for i in range(0, len(X), 1024)]).numpy()
    return {"AUC": round(float(a.auc(s, y)), 3), "meteoriti tenuti": round(float((s[y] >= soglia).mean()), 3),
            "falsi scartati": round(float((s[~y] < soglia).mean()), 3)}


if __name__ == "__main__":
    reali, dati, partenza, uscita, epoche, prove = *sys.argv[1:5], int(sys.argv[5]), sys.argv[6:]
    r, d = dict(np.load(reali)), dict(np.load(dati))
    yr, y = r["tipo"] == "meteorite", d["tipo"] == "meteorite"
    dentro = dividi(r["provenienza"])
    if not (yr[dentro].any() and yr[~dentro].any() and (~yr[~dentro]).any()):
        sys.exit("Troppo pochi esempi: servono meteoriti e falsi sia per addestrare sia per controllare.")
    prove = [dict(np.load(p)) for p in prove]

    def soglia_di(rete):
        return float(np.mean([np.quantile(a.valuta(rete, p)[3], 0.05) for p in prove]))

    rete = a.Rete()
    rete.load_state_dict(torch.load(partenza))
    prima = misura(rete, soglia_di(rete), r["X"][~dentro], yr[~dentro])
    g, caso, t0 = torch.Generator().manual_seed(0), np.random.default_rng(0), time.time()
    B, n = 256, int(256 * QUOTA_REALI)
    si, no = np.flatnonzero(yr & dentro), np.flatnonzero(~yr & dentro)
    passi = min(len(y) // B, 300)
    ott = torch.optim.AdamW(rete.parameters(), 3e-4, weight_decay=1e-2)
    ritmo = torch.optim.lr_scheduler.CosineAnnealingLR(ott, epoche * passi)
    peso = float((~y).sum() / y.sum())
    for ep in range(epoche):
        rete.train()
        tot = 0.0
        for _ in range(passi):
            k = caso.integers(len(y), size=B - n)
            v = np.concatenate([caso.choice(si, n // 2), caso.choice(no, n - n // 2)])
            X = np.concatenate([d["X"][k], r["X"][v]])
            t = np.concatenate([y[k], yr[v]])
            w = np.concatenate([np.where(y[k], peso, 1.0), np.ones(n) * (1 + peso) / 2])
            q = nn.functional.binary_cross_entropy_with_logits(rete(a.aumenta(X, g)), torch.from_numpy(t.astype(np.float32)),
                                                               weight=torch.from_numpy(w.astype(np.float32)))
            ott.zero_grad()
            q.backward()
            ott.step()
            ritmo.step()
            tot += q.item()
        print(f"epoca {ep + 1} perdita {tot / passi:.3f} {time.time() - t0:.0f}s", flush=True)
    soglia = soglia_di(rete)
    dopo = misura(rete, soglia, r["X"][~dentro], yr[~dentro])
    print("Esempi veri tenuti fuori:", int(yr[~dentro].sum()), "meteoriti e", int((~yr[~dentro]).sum()), "falsi")
    print("  rete attuale:", prima)
    print("  rete nuova:  ", dopo)
    if dopo["AUC"] <= prima["AUC"]:
        sys.exit("La rete nuova non è migliore: pesi non salvati.")
    torch.save(rete.state_dict(), uscita + ".pt")
    a.esporta(rete, soglia, uscita)
    print(f"Pesi salvati in {uscita}: per usarli, python inserisci_pesi.py {uscita}")
