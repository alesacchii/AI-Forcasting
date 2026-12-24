"""Addestra il modello finale su giugno-novembre e lo salva in modello/.
Taratura della fiducia: previsioni di novembre fatte da un modello che novembre non l'aveva visto."""
import json, sys
import numpy as np, pandas as pd, lightgbm as lgb
from joblib import Parallel, delayed
D, OUT = sys.argv[1], "modello"
t = np.load(f"{D}/t.npy"); r = np.load(f"{D}/y.npy")[:, 0] * 1e4; X = np.load(f"{D}/X.npy", mmap_mode="r")
ts = lambda s: pd.Timestamp(s).timestamp()
sig = np.exp(X[:, 20]) * np.sqrt(60) * 1e4
B = dict(learning_rate=.04, num_leaves=31, min_data_in_leaf=1500, max_bin=63, feature_fraction=.3,
         bagging_fraction=.5, bagging_freq=1, lambda_l2=10, num_threads=2, verbose=-1, seed=7)
ROUNDS = 200

def fit(kind, end):
    a = np.where(t < ts(end) - 120)[0]
    if kind == "direzione":
        a = a[r[a] != 0]; Y, o = r[a] > 0, "binary"
    else:
        Y, o = np.clip(r[a] / sig[a], -4, 4), "regression"
    return lgb.train({**B, "objective": o}, lgb.Dataset(X[a], Y), ROUNDS).model_to_string()

J = [(k, e) for e in ("2026-11-01", "2026-12-01") for k in ("direzione", "ampiezza")]
M = dict(zip(J, Parallel(2)(delayed(fit)(*j) for j in J)))
nov = np.where((t >= ts("2026-11-01")) & (t < ts("2026-12-01") - 120))[0]
pr = lambda k: lgb.Booster(model_str=M[k, "2026-11-01"]).predict(X[nov])
d, v = pr("direzione") - .5, pr("ampiezza")
sd, sv = float(d.std()), float(v.std())
s = d / sd + v / sv; ss = float(s.std()); s = s / ss
edges = np.quantile(abs(s), [0, .25, .5, .75, .9, .97, 1]); edges[-1] = 1e9
cal = []
for a, b in zip(edges[:-1], edges[1:]):
    k = (abs(s) >= a) & (abs(s) < b); q = k & (r[nov] != 0)
    cal.append(dict(da=float(a), acc=float((np.sign(s[q]) == np.sign(r[nov][q])).mean()), bps=float((np.sign(s[k]) * r[nov][k]).mean())))
for k in ("direzione", "ampiezza"): open(f"{OUT}/{k}.txt", "w").write(M[k, "2026-12-01"])
json.dump(dict(mercato="BTCUSDT", addestrato="2026-06-01 / 2026-11-30", sd=sd, sv=sv, ss=ss, soglia_alta=float(edges[4]), taratura=cal,
               lenta=dict(emivita_min=120, soglia=1.0)), open(f"{OUT}/config.json", "w"), indent=1)
print(open(f"{OUT}/config.json").read())
