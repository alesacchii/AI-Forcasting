"""Varianti del modello BTC, giudicate su novembre. Dicembre non viene letto."""
import sys, time
import numpy as np, pandas as pd, lightgbm as lgb
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
D = sys.argv[1]
t = np.load(f"{D}/t.npy"); r = np.load(f"{D}/y.npy")[:, 0] * 1e4; X = np.load(f"{D}/X.npy", mmap_mode="r")
ts = lambda s: pd.Timestamp(s).timestamp()
tr = np.where(t < ts("2026-10-01") - 120)[0]; tr2 = np.where(t < ts("2026-11-01") - 120)[0]
va = np.where((t >= ts("2026-11-01")) & (t < ts("2026-12-01") - 120) & ((t + 1) % 60 == 0))[0]
sig = np.exp(np.load(f"{D}/X.npy", mmap_mode="r")[:, 20]) * np.sqrt(60) * 1e4   # btc_vol1800, bps al minuto
B = dict(learning_rate=.04, num_leaves=31, min_data_in_leaf=1500, max_bin=63, feature_fraction=.3, bagging_fraction=.5, bagging_freq=1, lambda_l2=10, num_threads=2, verbose=-1)
V = {
 "dir base":        (tr,  dict(objective="binary"), 200, "dir"),
 "dir +ottobre":    (tr2, dict(objective="binary"), 200, "dir"),
 "dir foglie piccole": (tr2, dict(objective="binary", num_leaves=8), 400, "dir"),
 "dir pesata |r|":  (tr2, dict(objective="binary"), 200, "pes"),
 "valore norm":     (tr2, dict(objective="regression"), 200, "norm"),
 "valore bps":      (tr2, dict(objective="huber", alpha=20), 200, "bps"),
}
def go(n):
    a, q, k, kind = V[n]; c = time.time()
    if kind in ("dir", "pes"):
        a = a[r[a] != 0]; Y = r[a] > 0; w = np.minimum(abs(r[a]) / sig[a], 4) if kind == "pes" else None
    else:
        Y = np.clip(r[a] / sig[a], -4, 4) if kind == "norm" else r[a]; w = None
    m = lgb.train({**B, **q}, lgb.Dataset(X[a], Y, weight=w), k)
    p = m.predict(X[va]); p = p - .5 if kind in ("dir", "pes") else p
    return n, p, time.time() - c
if __name__ == "__main__":
    out = Parallel(2)(delayed(go)(n) for n in V)
    P = {n: p for n, p, _ in out}
    z = lambda p: p / p.std()
    P["media dir+norm"] = z(P["dir +ottobre"]) + z(P["valore norm"])
    np.savez("/tmp/btc_nov.npz", **P)
    rv = r[va]; nz = rv != 0
    print("sigma bps/min: mediana", np.median(sig[va]).round(1))
    for n, p in P.items():
        row = [n.ljust(20), f"auc {roc_auc_score(rv[nz]>0,p[nz]):.4f} acc {(np.sign(p[nz])==np.sign(rv[nz])).mean():.4f} bps {(np.sign(p)*rv).mean():.3f}"]
        for lab, s in (("conf", abs(p)), ("conf*vol", abs(p) if n == "valore bps" else abs(p) * sig[va])):
            o = np.argsort(-s); row.append(lab + " bps@1%/.2%/.05%: " + "/".join(f"{(np.sign(p)*rv)[o[:int(len(o)*f)]].mean():.2f}" for f in (.01, .002, .0005)))
        print(" | ".join(row))
    # tetto teorico: quanto spesso il minuto si muove piu' dei costi?
    for c in (2, 4, 10, 20): print(f"minuti con |mossa| > {c} bps: {(abs(rv)>c).mean():.2%}")
