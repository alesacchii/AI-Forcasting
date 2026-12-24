"""Modello a 1 minuto con in piu' i prezzi BTC/USDC: python ricerca/usdc.py npy ds [scegli|addestra]

Usa SOLO giugno-novembre 2026: dicembre non viene letto.
"scegli": prova a scorrimento (per giudicare settembre si addestra fino ad agosto, e cosi' via), con e
senza USDC, anche separata per calma del mercato. "addestra": salva il modello in modello/usdc/.
"""
import json, os, sys
import numpy as np, pandas as pd, lightgbm as lgb
from joblib import Parallel, delayed
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from predittore.confronto import STATI, stato_mercato, volatilita
from predittore.features import LOOKBACK
from predittore.usdc import USDC, compute

NPY, DS, COSA = sys.argv[1], sys.argv[2], (sys.argv + ["scegli"])[3]
ts = lambda s: int(pd.Timestamp(s).timestamp())
MESI, FINE = ["2026-09-01", "2026-10-01", "2026-11-01", "2026-12-01"], ts("2026-12-01")
B = dict(learning_rate=.04, num_leaves=31, min_data_in_leaf=1500, max_bin=63, feature_fraction=.3,
         bagging_fraction=.5, bagging_freq=1, lambda_l2=10, num_threads=1, verbose=-1, seed=7)   # come addestra.py
GIRI = 200

t = np.load(f"{DS}/t.npy"); n = int((t < FINE - 120).sum()); t = t[:n]
r = np.load(f"{DS}/y.npy", mmap_mode="r")[:n, 0] * 1e4
start = int(np.load(f"{NPY}/start.npy"))


def aggiunti():
    a, b = (np.load(f"{NPY}/{s}.npy", mmap_mode="r") for s in ("BTCUSDT", USDC)); out = []
    for k in np.array_split(np.arange(n), 200):
        i = t[k] - start; lo = i[0] - LOOKBACK
        out.append(compute(np.asarray(a[lo:i[-1] + 1]), np.asarray(b[lo:i[-1] + 1]), i - lo))
    return np.concatenate(out)


X = np.concatenate([np.load(f"{DS}/X.npy", mmap_mode="r")[:n], aggiunti()], 1)
sig = np.exp(X[:, 20]) * np.sqrt(60) * 1e4


def fit(tipo, colonne, fine):
    a = np.where(t < fine - 120)[0]
    if tipo == "direzione": a = a[r[a] != 0]; Y, o = r[a] > 0, "binary"
    else: Y, o = np.clip(r[a] / sig[a], -4, 4), "regression"
    return lgb.train({**B, "objective": o}, lgb.Dataset(X[a, :colonne], Y), GIRI)


def fuori(tipo, colonne, j):
    va = np.where((t >= ts(MESI[j])) & (t < ts(MESI[j + 1]) - 120))[0]
    return va, fit(tipo, colonne, ts(MESI[j])).predict(X[va, :colonne])


def unisci(d, v):
    d = d - .5; sd, sv = float(d.std()), float(v.std()); s = d / sd + v / sv
    return s / s.std(), sd, sv, float(s.std())


def errore(d, g):
    m = pd.Series(d).groupby(g).mean(); return float(m.std() / len(m) ** .5)


if COSA == "scegli":
    J = [(k, c, j) for c in (173, X.shape[1]) for j in range(3) for k in ("direzione", "ampiezza")]
    P = dict(zip(J, Parallel(4)(delayed(fuori)(*q) for q in J))); S = {}
    for c, nome in ((173, "attuale"), (X.shape[1], "con_usdc")):
        S[nome] = np.concatenate([unisci(P["direzione", c, j][1], P["ampiezza", c, j][1])[0] for j in range(3)])
    va = np.concatenate([P["direzione", 173, j][0] for j in range(3)])
    k = (t[va] + 1) % 60 == 0; va = va[k]; S = {q: s[k] for q, s in S.items()}   # una volta al minuto, come dal vivo
    R, G = r[va], t[va] // 86400; nz = R != 0; ok = {q: np.sign(s) == np.sign(R) for q, s in S.items()}
    stato = np.array([stato_mercato(v) for v in volatilita(X[va])])
    def riga(m):
        q = m & nz; d = (ok["con_usdc"][q].astype(float) - ok["attuale"][q])
        return dict(quota=float(m.mean()), n=int(q.sum()), **{a: float(ok[a][q].mean()) for a in S},
                    bps={a: float((np.sign(S[a]) * R)[m].mean()) for a in S}, differenza=float(d.mean()), errore=errore(d, G[q]))
    tutti = np.ones(len(va), bool)
    out = dict(periodo="settembre-novembre 2026, a scorrimento", tutti=riga(tutti), stati={s: riga(stato == s) for s in STATI},
               mesi={m[:7]: riga((t[va] >= ts(m)) & (t[va] < ts(f))) for m, f in zip(MESI, MESI[1:])},
               novembre_dal_16=riga(t[va] >= ts("2026-11-16")))
    json.dump(out, open("risultati/prova_usdc.json", "w"), indent=1); print(json.dumps(out, indent=1))
else:
    J = [(k, f) for f in (ts(MESI[2]), FINE) for k in ("direzione", "ampiezza")]
    M = dict(zip(J, Parallel(4)(delayed(lambda k, f: fit(k, X.shape[1], f).model_to_string())(*q) for q in J)))
    va = np.where(t >= ts(MESI[2]))[0]; p = lambda k: lgb.Booster(model_str=M[k, ts(MESI[2])]).predict(X[va])
    s, sd, sv, ss = unisci(p("direzione"), p("ampiezza")); e = np.quantile(abs(s), [0, .25, .5, .75, .9, .97]); cal = []
    for a, b in zip(e, [*e[1:], np.inf]):
        k = (abs(s) >= a) & (abs(s) < b); q = k & (r[va] != 0)
        cal.append(dict(da=float(a), acc=float((np.sign(s[q]) == np.sign(r[va][q])).mean()), bps=float((np.sign(s[k]) * r[va][k]).mean())))
    os.makedirs("modello/usdc", exist_ok=True)
    for k in ("direzione", "ampiezza"): open(f"modello/usdc/{k}.txt", "w").write(M[k, FINE])
    json.dump(dict(mercato="BTCUSDT", addestrato="2026-06-01 / 2026-11-30", sd=sd, sv=sv, ss=ss, soglia_alta=float(e[4]), taratura=cal),
              open("modello/usdc/config.json", "w"), indent=1)
