"""Modelli a 15 e 60 minuti: python ricerca/orizzonti.py npy ds [scegli|addestra|esame]

"scegli" e "addestra" usano SOLO giugno-novembre 2026 e non leggono dicembre.
"esame" misura una volta sola, su dicembre, i modelli gia' salvati: il risultato non va usato per cambiarli.
Prova "a scorrimento": per giudicare settembre si addestra fino ad agosto, per ottobre fino a
settembre, per novembre fino a ottobre. Cosi' ogni previsione giudicata riguarda dati mai visti.
"""
import json, os, sys
import numpy as np, pandas as pd, lightgbm as lgb
from joblib import Parallel, delayed
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from predittore.modello import DIR, Modello
from predittore.orizzonti import MINUTI
from predittore.portafoglio import RegoleLunghe

NPY, DS, COSA = sys.argv[1], sys.argv[2], (sys.argv + ["scegli"])[3]
ts = lambda s: int(pd.Timestamp(s).timestamp())
FINE = ts("2026-12-24" if COSA == "esame" else "2026-12-01")
MESI = ["2026-09-01", "2026-10-01", "2026-11-01", "2026-12-01"]
B = dict(learning_rate=.04, num_leaves=31, min_data_in_leaf=1500, max_bin=63, feature_fraction=.3,
         bagging_fraction=.5, bagging_freq=1, lambda_l2=10, num_threads=1, verbose=-1, seed=7)
VARIANTI = {"come 1 minuto": (B, 200), "corto": (B, 60),
            "foglie piccole": ({**B, "num_leaves": 6, "min_data_in_leaf": 4000, "learning_rate": .03}, 150),
            "molto corto": ({**B, "num_leaves": 6, "min_data_in_leaf": 4000, "learning_rate": .03}, 50)}

t = np.load(f"{DS}/t.npy"); start = int(np.load(f"{NPY}/start.npy"))
P = np.load(f"{NPY}/BTCUSDT.npy", mmap_mode="r")[:FINE - start, 0].astype(float)
riga = np.where(((t + 1) % 60 == 0) & (t < FINE))[0]     # una previsione al minuto, come dal vivo
t = t[riga]; X = np.load(f"{DS}/X.npy", mmap_mode="r")[riga]
SIG = np.exp(X[:, 20])                                    # volatilita' di BTC al secondo, ultima mezz'ora


def bersaglio(minuti):
    """Rendimento in punti base tra e+1 e e+1+minuti; NaN se la scadenza cade oltre novembre."""
    a = t - start + 1; b = a + minuti * 60; r = np.full(len(t), np.nan); k = b < len(P)
    r[k] = (P[b[k]] / P[a[k]] - 1) * 1e4
    return r


def modello(tipo, minuti, r, fine, par, giri):
    a = np.where((t + minuti * 60 + 1 < fine) & np.isfinite(r))[0]   # nessuna scadenza dentro il periodo giudicato
    if tipo == "direzione": a = a[r[a] != 0]; Y, o = r[a] > 0, "binary"
    else: Y, o = np.clip(r[a] / (SIG[a] * np.sqrt(minuti * 60) * 1e4), -4, 4), "regression"
    return lgb.train({**par, "objective": o}, lgb.Dataset(X[a], Y), giri)


def lineare(minuti, r, fine, va):
    a = np.where((t + minuti * 60 + 1 < fine) & np.isfinite(r))[0]
    sc = StandardScaler().fit(X[a]); f = lambda i: np.clip(sc.transform(X[i]), -5, 5)
    Y = np.clip(r[a] / (SIG[a] * np.sqrt(minuti * 60) * 1e4), -4, 4)
    p = Ridge(3e4).fit(f(a), Y).predict(f(va)); return p, p


def un_mese(minuti, nome, j):
    r = bersaglio(minuti); da, a = ts(MESI[j]), ts(MESI[j + 1])
    va = np.where((t >= da) & (t < a) & np.isfinite(r))[0]
    if nome == "lineare": d, v = lineare(minuti, r, da, va)
    else:
        q = VARIANTI[nome]
        d = modello("direzione", minuti, r, da, *q).predict(X[va]) - .5
        v = modello("ampiezza", minuti, r, da, *q).predict(X[va])
    return va, d, v


def prova(minuti, nomi):
    J = [(n, j) for n in nomi for j in range(3)]
    R = Parallel(4)(delayed(un_mese)(minuti, *q) for q in J)
    return {n: [np.concatenate([R[i][c] for i, q in enumerate(J) if q[0] == n]) for c in range(3)] for n in nomi}


def intervallo(ok, giorno):
    """95% ricampionando giorni interi: le previsioni vicine non sono indipendenti."""
    g = pd.DataFrame(dict(d=giorno, h=ok)).groupby("d").h.agg(["sum", "count"]).to_numpy(float)
    b = g[np.random.default_rng(0).integers(0, len(g), (2000, len(g)))].sum(1); b = b[:, 0] / b[:, 1]
    return float(np.quantile(b, .025)), float(np.quantile(b, .975))


def vantaggio(ok, su, giorno):
    """Punti in piu' rispetto a dire sempre la direzione risultata piu' frequente (confronto severo: si conosce solo dopo)."""
    base = su if su.mean() > .5 else ~su; g = pd.DataFrame(dict(d=giorno, h=ok * 1. - base)).groupby("d").h.agg(["sum", "count"]).to_numpy(float)
    b = g[np.random.default_rng(0).integers(0, len(g), (2000, len(g)))].sum(1); b = b[:, 0] / b[:, 1]
    return dict(punti=float(ok.mean() - base.mean()), da=float(np.quantile(b, .025)), a=float(np.quantile(b, .975)))


def giudica(minuti, va, s, soglia, cal=None):
    r = bersaglio(minuti)[va]; q = r != 0; ok = np.sign(s) == np.sign(r); g = t[va] // 86400; A = abs(s) >= soglia
    mese = pd.to_datetime(t[va], unit="s").strftime("%Y-%m").to_numpy()
    acc = lambda k: dict(zip(("acc", "da", "a", "n"), (float(ok[k].mean()), *intervallo(ok[k], g[k]), int(k.sum()))))
    out = dict(tutte=acc(q), alta=acc(q & A), indipendenti=len(va) // minuti,
               bps=float((np.sign(s) * r).mean()), bps_alta=float((np.sign(s) * r)[A].mean()),
               mossa_tipica_bps=float(np.median(abs(r))), sempre_su=float((r[q] > 0).mean()), detto_su=float((s > 0).mean()),
               vantaggio=vantaggio(ok[q], r[q] > 0, g[q]),
               mesi={m: float(ok[q & (mese == m)].mean()) for m in sorted(set(mese))})
    R = RegoleLunghe(); p = P[t[va] - start + 1]; bps = np.zeros(len(s))
    for c in cal or []: bps[abs(s) >= c["da"]] = c["bps"]
    for i in np.where((t[va] + 1) % (minuti * 60) == 0)[0]: R.scadenza(p[i], s[i] > 0, bool(A[i]), bps[i])
    out["portafogli"] = {k: dict(finale=v, ordini=o) for k, v, o in zip(R.NOMI, R.valori(p[-1]), R.ordini().values())}
    return out


def unisci(d, v):
    sd, sv = float(d.std()), float(v.std()); s = d / sd + v / sv; ss = float(s.std())
    return s / ss, sd, sv, ss


def scegli():
    for h in MINUTI:
        for n, (va, d, v) in prova(h, list(VARIANTI) + ["lineare"]).items():
            s = unisci(d, v)[0]; g = giudica(h, va, s, np.quantile(abs(s), .9))
            print(f"{h:>2}m {n:<15} giuste {g['tutte']['acc']:.2%} [{g['tutte']['da']:.2%} {g['tutte']['a']:.2%}] "
                  f"sicure {g['alta']['acc']:.2%} [{g['alta']['da']:.2%} {g['alta']['a']:.2%}] bps {g['bps']:.2f}/{g['bps_alta']:.2f} "
                  f"mesi {' '.join(f'{x:.1%}' for x in g['mesi'].values())} senza costi {g['portafogli']['senza_costi']['finale']:.1f}", flush=True)
        print(f"    mossa tipica {g['mossa_tipica_bps']:.1f} bps, sempre su {g['sempre_su']:.2%}")


# "corto" e "foglie piccole": i migliori nella prova a scorrimento, ma le differenze tra varianti sono minime
SCELTA = {15: "corto", 60: "foglie piccole"}


def addestra():
    tutto = {}
    for h in MINUTI:
        va, d, v = prova(h, [SCELTA[h]])[SCELTA[h]]
        s, sd, sv, ss = unisci(d, v); r = bersaglio(h)[va]
        e = np.quantile(abs(s), [0, .25, .5, .75, .9, 1]); e[0] = 0; e[-1] = 1e9; cal = []
        for a, b in zip(e[:-1], e[1:]):
            k = (abs(s) >= a) & (abs(s) < b); q = k & (r != 0)
            cal.append(dict(da=float(a), acc=float((np.sign(s[q]) == np.sign(r[q])).mean()), bps=float((np.sign(s[k]) * r[k]).mean())))
        g = giudica(h, va, s, e[4], cal); tutto[h] = g
        c = f"{DIR}/{h}"; os.makedirs(c, exist_ok=True); par, giri = VARIANTI[SCELTA[h]]
        for k in ("direzione", "ampiezza"): modello(k, h, bersaglio(h), FINE, {**par, "num_threads": 4}, giri).save_model(f"{c}/{k}.txt")
        json.dump(dict(mercato="BTCUSDT", minuti=h, addestrato="2026-06-01 / 2026-11-30", variante=SCELTA[h], sd=sd, sv=sv, ss=ss,
                       soglia_alta=float(e[4]), taratura=cal),
                  open(f"{c}/config.json", "w"), indent=1)
    json.dump(tutto, open("risultati/prova_orizzonti.json", "w"), indent=1); print(json.dumps(tutto, indent=1))


def esame():
    out = {}
    for h in MINUTI:
        m = Modello(f"{DIR}/{h}"); va = np.where((t >= ts("2026-12-01")) & np.isfinite(bersaglio(h)))[0]
        g = out[h] = giudica(h, va, m.punteggio(X[va]), m.cfg["soglia_alta"], m.cfg["taratura"])
        m.cfg["prova"] = dict(periodo="1-23 dicembre 2026", **{k: g[k] for k in ("tutte", "alta", "bps", "indipendenti")})
        json.dump(m.cfg, open(f"{DIR}/{h}/config.json", "w"), indent=1)      # solo per mostrarlo nella pagina
    json.dump(out, open("risultati/esame_orizzonti.json", "w"), indent=1); print(json.dumps(out, indent=1))


if __name__ == "__main__": dict(scegli=scegli, addestra=addestra, esame=esame)[COSA]()
