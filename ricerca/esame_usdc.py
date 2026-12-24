"""Il modello con USDC sugli stessi giorni dell'esame, 1-23 dicembre 2026: python ricerca/esame_usdc.py npy ds

Dicembre non e' servito a sceglierlo: la scelta viene da settembre-novembre e dalla conferma su marzo-maggio.
Questo numero serve solo a confrontare gli orizzonti nella pagina sugli stessi giorni; non va usato per cambiarlo.
"""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from predittore.features import LOOKBACK
from predittore.modello import DIR, Modello
from predittore.usdc import USDC, compute
NPY, DS = sys.argv[1], sys.argv[2]
t = np.load(f"{DS}/t.npy"); start = int(np.load(f"{NPY}/start.npy"))
k = np.where((t >= pd.Timestamp("2026-12-01").timestamp()) & (t < pd.Timestamp("2026-12-24").timestamp()) & ((t + 1) % 60 == 0))[0]
t = t[k]; r = np.load(f"{DS}/y.npy")[k, 0].astype(float) * 1e4; X = np.load(f"{DS}/X.npy", mmap_mode="r")[k]
P = {s: np.load(f"{NPY}/{s}.npy", mmap_mode="r") for s in ("BTCUSDT", USDC)}; U = []
for j in np.array_split(np.arange(len(t)), 30):
    i = t[j] - start; lo = max(0, i[0] - LOOKBACK); U.append(compute(*(np.asarray(P[s][lo:i[-1] + 1]) for s in P), i - lo))
M = {"attuale": (Modello(), X), "con_usdc": (Modello(os.path.join(DIR, "usdc")), np.hstack([X, np.concatenate(U)]))}
S = {n: m.punteggio(x) for n, (m, x) in M.items()}; ok = {n: np.sign(s) == np.sign(r) for n, s in S.items()}
giorno, nz, rng = t // 86400, r != 0, np.random.default_rng(0)

def acc(n, mask):
    q = mask & nz; g = pd.DataFrame(dict(d=giorno[q], h=ok[n][q])).groupby("d").h.agg(["sum", "count"]).to_numpy()
    b = g[rng.integers(0, len(g), (2000, len(g)))].sum(1); b = b[:, 0] / b[:, 1]
    return dict(acc=float(ok[n][q].mean()), da=float(np.quantile(b, .025)), a=float(np.quantile(b, .975)), n=int(q.sum()))

R = {n: dict(periodo="1-23 dicembre 2026", tutte=acc(n, np.ones(len(t), bool)), alta=acc(n, abs(s) >= M[n][0].cfg["soglia_alta"]),
             bps=float((np.sign(s) * r).mean()), indipendenti=len(t)) for n, s in S.items()}
d = pd.Series((ok["con_usdc"].astype(float) - ok["attuale"])[nz]).groupby(giorno[nz]).mean()
R["differenza"] = dict(punti=float(d.mean() * 100), errore=float(d.std() / len(d) ** .5 * 100))
json.dump(R, open("risultati/esame_usdc.json", "w"), indent=1); print(json.dumps(R, indent=1))
f = os.path.join(DIR, "usdc", "config.json"); c = json.load(open(f)); base = json.load(open(os.path.join(DIR, "config.json")))
json.dump(c | dict(lenta=base["lenta"], prova=R["con_usdc"]), open(f, "w"), indent=1)
