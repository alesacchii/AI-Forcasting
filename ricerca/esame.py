"""Esame finale: dicembre 2026, mai usato per addestrare o scegliere. 100 euro virtuali."""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from predittore.modello import Modello
from predittore.portafoglio import Strategie
D = sys.argv[1]
t = np.load(f"{D}/t.npy"); r = np.load(f"{D}/y.npy")[:, 0].astype(float); X = np.load(f"{D}/X.npy", mmap_mode="r")
k = np.where((t >= pd.Timestamp("2026-12-01").timestamp()) & ((t + 1) % 60 == 0))[0]
t, r, X = t[k], r[k], X[k]
m = Modello(); s = m.punteggio(X); up = np.sign(r); ok = up != 0; hit = np.sign(s) == up
giorno = pd.to_datetime(t, unit="s").strftime("%Y-%m-%d").to_numpy()
rng = np.random.default_rng(0)

def acc(mask, r=r):
    """accuratezza + intervallo 95% ricampionando giorni interi (i minuti vicini non sono indipendenti)"""
    q = mask & ok; g = pd.DataFrame(dict(d=giorno[q], h=hit[q])).groupby("d").h.agg(["sum", "count"]).to_numpy()
    b = g[rng.integers(0, len(g), (2000, len(g)))].sum(1); b = b[:, 0] / b[:, 1]
    return dict(acc=float(hit[q].mean()), da=float(np.quantile(b, .025)), a=float(np.quantile(b, .975)), n=int(q.sum()))

tutti = np.ones(len(s), bool); alta = abs(s) >= m.cfg["soglia_alta"]
mom = np.sign(np.asarray(X[:, 7])); nz = ok & (mom != 0)
R = dict(periodo=[giorno[0], giorno[-1]], minuti=len(s), tutti=acc(tutti), alta=acc(alta),
         tutti_mosse_1bp=acc(abs(r) > 1e-4), alta_mosse_1bp=acc(alta & (abs(r) > 1e-4)),
         giorni_sopra_50=int((pd.Series(hit[ok]).groupby(giorno[ok]).mean() > .5).sum()), giorni=len(set(giorno)),
         confronto=dict(sempre_su=float((up[ok] > 0).mean()), segue_ultimo_minuto=float((mom[nz] == up[nz]).mean()),
                        inverte_ultimo_minuto=float((mom[nz] == -up[nz]).mean())),
         guadagno_lordo_bps=float((np.sign(s) * r).mean() * 1e4), guadagno_lordo_alta_bps=float((np.sign(s) * r)[alta].mean() * 1e4))
S = Strategie(m.cfg); curve = []
for i in range(len(s)):
    S.decidi(s[i], m.fiducia(s[i])[1], bool(alta[i])); S.minuto(np.expm1(r[i]))
    if i % 60 == 59 or i == len(s) - 1: curve.append([int(t[i])] + [round(p.valore, 4) for p in S.p.values()] + [round(100 * float(np.exp(r[:i + 1].sum())), 4)])
R["portafogli"] = {n: dict(finale=p.valore, ordini=p.ordini) for n, p in S.p.items()} | {"compra_e_tieni": dict(finale=curve[-1][-1], ordini=1)}
ord_ = S.p["senza_costi"].ordini
R["commissione_di_pareggio_bps_per_ordine"] = float((np.sign(s) * r).sum() * 1e4 / ord_)
# commissioni diverse, stessa regola "ogni minuto"
def con(c):
    v = 100.; p = 0
    for i in range(len(s)):
        q = 1 if s[i] > 0 else -1; v *= (1 - abs(q - p) * c / 1e4) * (1 + q * np.expm1(r[i])); p = q
    return v
R["finale_per_commissione_bps"] = {str(c): con(c) for c in (0, .1, .25, .5, 1, 2, 10)}
# uso alternativo: scegliere il momento di un ordine gia' deciso (attesa massima 30 min)
lp = np.concatenate([[0], np.cumsum(r)]); g = []
for a in range(0, len(s) - 31, 60):
    for lato in (1, -1):
        j = next((j for j in range(a, a + 30) if lato * s[j] > m.cfg["soglia_alta"]), a + 30)
        g.append((a, -lato * (lp[j] - lp[a]) * 1e4))
g = pd.DataFrame(g, columns=["a", "g"]).groupby("a").g.mean()
R["tempismo_ordini"] = dict(risparmio_bps=float(g.mean()), errore_std=float(g.std() / len(g) ** .5), ordini=2 * len(g))
os.makedirs("risultati", exist_ok=True)
json.dump(R, open("risultati/esame_dicembre.json", "w"), indent=1)
json.dump(dict(colonne=["t"] + list(S.p) + ["compra_e_tieni"], righe=curve), open("risultati/curva_dicembre.json", "w"))
print(json.dumps(R, indent=1))
