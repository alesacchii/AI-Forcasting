"""Take profit e stop loss a 15 e 60 minuti: python ricerca/soglie.py npy ds [scegli|conferma]

Regola: si entra nella direzione prevista e si esce al primo evento tra take profit (TP), stop loss (SL)
e tempo massimo. Le soglie sono multipli della volatilita' del momento, quindi si allargano se il mercato
e' agitato. TP eseguito al prezzo fissato; SL al prezzo di un secondo dopo il tocco (slittamento realistico).
"scegli" usa settembre-ottobre, "conferma" misura su novembre le sole scelte fatte. Dicembre non viene letto.
"""
import json, os, sys
import numpy as np
sys.argv = sys.argv + ["scegli"] * (4 - len(sys.argv)); COSA = sys.argv[3]; sys.argv[3] = "scegli"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import orizzonti as o
from joblib import Parallel, delayed

LIV = np.array([.5, .75, 1, 1.5, 2, 3])        # multipli della volatilita' attesa sull'orizzonte
NO = 9                                           # indice "nessuna soglia"
COSTO = 20.                                      # punti base per entrare e uscire (0,10% + 0,10%)
NOV = o.ts("2026-11-01"); SET = o.ts("2026-09-01")
LP = np.log(o.P)


def tocchi(h, i):
    """Secondo del primo tocco di ogni livello, sopra e sotto; h*60 + 1 se mai."""
    T = h * 60; a = o.t[i] - o.start + 1; su = np.empty((len(i), len(LIV)), np.int32); giu = su.copy()
    for c in range(0, len(i), 2000):
        k = a[c:c + 2000]; w = (LP[k[:, None] + np.arange(1, T + 1)] - LP[k][:, None]).astype(np.float32)
        s = (o.SIG[i[c:c + 2000]] * np.sqrt(T))[:, None]; M = np.maximum.accumulate(w, 1); m = np.minimum.accumulate(w, 1)
        for j, l in enumerate(LIV):
            su[c:c + 2000, j] = (M < l * s).sum(1) + 1; giu[c:c + 2000, j] = (m > -l * s).sum(1) + 1
    return su, giu


def prepara(h):
    i = np.where(o.t - o.start + 2 + h * 60 < len(o.P))[0]
    r = Parallel(4)(delayed(tocchi)(h, q) for q in np.array_split(i, 16))
    return i, np.concatenate([x[0] for x in r]), np.concatenate([x[1] for x in r])


def esito(h, i, su, giu, lato, tp, sl):
    """Guadagno lordo in punti base e durata in secondi; lato = +1/-1; tp/sl = indici di LIV, NO = nessuna."""
    T = h * 60; a = o.t[i] - o.start + 1; mai = np.full(len(i), T + 1); q = np.arange(len(i))
    pro, con = (np.where(lato > 0, su[:, tp], giu[:, tp]) if tp != NO else mai), (np.where(lato > 0, giu[:, sl], su[:, sl]) if sl != NO else mai)
    s = o.SIG[i] * np.sqrt(T); vince = (pro < con) & (pro <= T); perde = (con < pro) & (con <= T)
    fine = np.where(perde, con + 1, T); g = lato * (LP[a + fine] - LP[a])
    if tp != NO: g = np.where(vince, LIV[tp] * s, g)
    return g * 1e4, np.where(vince, pro, np.where(perde, con, T)), vince, perde


def previsioni(h):
    va, d, v = o.prova(h, [o.SCELTA[h]])[o.SCELTA[h]]; S = np.full(len(o.t), np.nan); S[va] = o.unisci(d, v)[0]
    return S


def riassunto(g, x):
    """media per operazione e intervallo 95% ricampionando giorni interi"""
    import pandas as pd
    d = pd.DataFrame(dict(d=x // 86400, g=g)).groupby("d").g.agg(["sum", "count"]).to_numpy(float)
    b = d[np.random.default_rng(0).integers(0, len(d), (1000, len(d)))].sum(1); b = b[:, 0] / b[:, 1]
    return g.mean(), np.quantile(b, .025), np.quantile(b, .975)


# ---- modello delle soglie: stima quanto rende entrare al rialzo e al ribasso CON quelle soglie
def modello_soglie(h, i, su, giu, tp, sl, da, a):
    """Addestra su tutto cio' che si chiude prima di `da`, prevede [da, a). Ritorna indici, guadagno atteso di su e giu' (bps)."""
    import lightgbm as lgb
    s = o.SIG[i] * np.sqrt(h * 60) * 1e4; tr = np.where(o.t[i] + h * 60 + 2 < da)[0]; va = np.where((o.t[i] >= da) & (o.t[i] < a))[0]
    par, giri = o.VARIANTI[o.SCELTA[h]]; P = []
    for lato in (1, -1):
        g = esito(h, i, su, giu, np.full(len(i), lato), tp, sl)[0] / s
        P.append(lgb.train({**par, "objective": "regression"}, lgb.Dataset(o.X[i[tr]], np.clip(g[tr], -4, 4)), giri).predict(o.X[i[va]]) * s[va])
    return va, P[0], P[1]


CASI = [(2, 2), (4, 2), (5, 2), (4, 4), (NO, 2), (NO, NO)]       # (TP, SL) come indici di LIV
nome = lambda c: f"TP {'nessuno' if c[0] == NO else LIV[c[0]]} / SL {'nessuno' if c[1] == NO else LIV[c[1]]}"


def valuta(h, i, su, giu, k, lato, forza, c):
    """k = posizioni in i; forza = guadagno atteso (o sicurezza x volatilita'): serve a tenere solo le occasioni migliori."""
    g, d, _, _ = esito(h, i[k], su[k], giu[k], lato, *c); x = o.t[i[k]]; r = np.argsort(-forza); out = {}
    for f in (1, .1, .01):
        z = r[:int(len(r) * f)]; m = riassunto(g[z], x[z])
        out[f"{f:.0%}"] = dict(lordo=float(m[0]), da=float(m[1]), a=float(m[2]), netto=float(m[0] - COSTO), oscillazione=float(g[z].std()),
                               peggiore=float(np.quantile(g[z], .01)), minuti=float(d[z].mean() / 60), n=len(z))
    # 100 euro: un'operazione a ogni scadenza dell'orologio, sempre chiusa entro la scadenza dopo
    q = (x + 1) % (h * 60) == 0
    out["100_euro"] = {str(cc): float(100 * np.prod(np.maximum(0, 1 + (g[q] - 2 * cc) / 1e4))) for cc in (0, 1, 2, 10)}
    return out


def confronta(h, da, a, casi):
    i, su, giu = prepara(h); S = previsioni(h)[i]; out = {}
    k = np.where((o.t[i] >= da) & (o.t[i] < a) & np.isfinite(S))[0]; vol = o.SIG[i[k]]
    mesi = [m for m in (SET, o.ts("2026-10-01"), NOV, o.FINE) if da <= m <= a]
    J = [(c, x, y) for c in casi for x, y in zip(mesi[:-1], mesi[1:])]
    R = Parallel(4)(delayed(modello_soglie)(h, i, su, giu, *c, x, y) for c, x, y in J)
    for c in casi:
        out["direzione, " + nome(c)] = valuta(h, i, su, giu, k, np.sign(S[k]), abs(S[k]) * vol, c)
        va, u, d = (np.concatenate([r[j] for r, q in zip(R, J) if q[0] == c]) for j in range(3))
        out["modello soglie, " + nome(c)] = valuta(h, i, su, giu, va, np.where(u > d, 1, -1), np.maximum(u, d), c)
    return out


def stampa(h, r):
    for n, v in r.items():
        print(f"{h:>2}m {n:<40}" + " | ".join(f"{f}: {v[f]['lordo']:+.2f} [{v[f]['da']:+.2f} {v[f]['a']:+.2f}]" for f in ("100%", "10%", "1%"))
              + f" | sd {v['100%']['oscillazione']:.1f} peggiore 1% {v['100%']['peggiore']:.0f} | 100 euro a 0/0,01/0,02/0,10%: " + " ".join(f"{e:.1f}" for e in v["100_euro"].values()), flush=True)


# Scelte fatte su settembre-ottobre: solo SL a 1 (stesso guadagno, meno rischio) e TP/SL a 2 (il migliore a 15 minuti
# per il modello delle soglie)
SCELTE = {h: [(NO, 2), (4, 4)] for h in o.MINUTI}

if __name__ == "__main__":
    tutto = {}
    for h in o.MINUTI:
        tutto[h] = confronta(h, SET, NOV, CASI) if COSA == "scegli" else confronta(h, NOV, o.FINE, SCELTE[h] + [(NO, NO)])
        stampa(h, tutto[h])
    json.dump(tutto, open(f"risultati/soglie_{COSA}.json", "w"), indent=1)
