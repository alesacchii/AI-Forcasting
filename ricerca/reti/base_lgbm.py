"""Il modello attuale (due LightGBM: direzione + ampiezza), riaddestrato sulle stesse date degli altri."""
import numpy as np, lightgbm as lgb
import comune as c
B = dict(learning_rate=.04, num_leaves=31, min_data_in_leaf=1500, max_bin=63, feature_fraction=.3,
         bagging_fraction=.5, bagging_freq=1, lambda_l2=10, num_threads=4, verbose=-1, seed=7)
X, s, a = c.X(), c.sigma(), c.ADD
d = a[c.Y[a] != 0]
m1 = lgb.train({**B, "objective": "binary"}, lgb.Dataset(np.asarray(X[d]), c.Y[d] > 0), 200)
m2 = lgb.train({**B, "objective": "regression"}, lgb.Dataset(np.asarray(X[a]), np.clip(c.Y[a] / s[a], -4, 4)), 200)
V = np.asarray(X[c.VE]); p1, p2 = m1.predict(V) - .5, m2.predict(V)
v = np.isin(c.VE, c.VAL)
p = p1 / p1[v].std() + p2 / p2[v].std()
c.salva("lgbm", p)
print("ottobre", c.misura(p[v], c.VAL)); print("novembre", c.misura(p[~v], c.ESAME))
