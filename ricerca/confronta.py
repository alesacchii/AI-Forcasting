"""Scelta di mercato e modello SOLO su ottobre/novembre. Dicembre non viene letto."""
import sys, time
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.linear_model import SGDClassifier, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from joblib import Parallel, delayed
D = sys.argv[1]
SY = ["BTC", "ETH", "SOL", "XRP", "DOGE", "BNB"]
t, y = np.load(f"{D}/t.npy"), np.load(f"{D}/y.npy")
X = np.load(f"{D}/X.npy", mmap_mode="r")
ts = lambda s: pd.Timestamp(s).timestamp()
tr = np.where(t < ts("2026-10-01") - 120)[0]
es = np.where((t >= ts("2026-10-01")) & (t < ts("2026-11-01") - 120))[0]
va = np.where((t >= ts("2026-11-01")) & (t < ts("2026-12-01") - 120))[0]
va = va[(t[va] + 1) % 60 == 0]                      # valutazione: una volta al minuto

def go(k, name):
    c = time.time(); r = y[:, k]
    a = tr[r[tr] != 0]; e = es[r[es] != 0]
    if name == "logistica":
        a = a[::3]; sc = StandardScaler().fit(np.clip(X[a], -10, 1e4))
        f = lambda i: np.clip(sc.transform(np.clip(X[i], -10, 1e4)), -5, 5)
        m = LogisticRegression(C=1e-3, max_iter=60).fit(f(a), r[a] > 0)
        p = m.predict_proba(f(va))[:, 1]
    else:
        q = dict(objective="binary", learning_rate=.05, num_leaves=31, min_data_in_leaf=1000, max_bin=63,
                 feature_fraction=.3, bagging_fraction=.5, bagging_freq=1, lambda_l2=10, num_threads=2, verbose=-1, seed=1)
        ds = lgb.Dataset(X[a], r[a] > 0)
        m = lgb.train(q, ds, 400, [lgb.Dataset(X[e], r[e] > 0, reference=ds)], callbacks=[lgb.early_stopping(40, verbose=False)])
        p = m.predict(X[va])
    rv = r[va]; nz = rv != 0; s = np.sign(p - .5)
    conf = abs(p - .5); o = np.argsort(-conf)
    out = dict(coin=SY[k], modello=name, auc=roc_auc_score(rv[nz] > 0, p[nz]), acc=(s[nz] == np.sign(rv[nz])).mean(), bps=(s * rv).mean() * 1e4)
    for f in (.1, .01, .002):
        z = o[:int(len(o) * f)]; n0 = rv[z] != 0
        out[f"acc_top{f:.1%}"] = (s[z][n0] == np.sign(rv[z][n0])).mean(); out[f"bps_top{f:.1%}"] = (s[z] * rv[z]).mean() * 1e4
    out["sec"] = time.time() - c
    return out

if __name__ == "__main__":
    J = [(k, n) for n in ("lgbm", "logistica") for k in range(6)]
    R = pd.DataFrame(Parallel(2)(delayed(go)(*j) for j in J))
    print(R.round(3).to_string())
