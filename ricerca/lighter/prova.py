"""Allena e giudica le tre regole: python ricerca/lighter/prova.py CARTELLA DA A FINE USCITA   (giorni contati dall'inizio dei dati)

Allena su [DA, A) e giudica su [A, FINE). Con FINE = A allena soltanto. Scrive i modelli in USCITA/.
Prova finale: dati da agosto 2025, giorni 1 92 153. Modello del programma: dati da giugno 2026, giorni 92 182 182.
"""
import os, sys
import numpy as np, lightgbm as lgb
R, (DA, A, FINE), OUT = sys.argv[1], map(int, sys.argv[2:5]), sys.argv[5]; os.makedirs(OUT, exist_ok=True)
ORIZZONTI, PESI, IDX = (15, 60, 300, 900), (2, 1, .5, .25), np.arange(4, 86400, 5)
BASE = dict(objective="regression", max_bin=63, feature_fraction=.3, bagging_fraction=.5, bagging_freq=1, num_threads=4, verbose=-1, seed=7)
VARIANTI = dict(a=(3, dict(learning_rate=.04, num_leaves=31, min_data_in_leaf=1500, lambda_l2=10)),
                b=(2, dict(learning_rate=.03, num_leaves=15, min_data_in_leaf=6000, lambda_l2=100)))
REGOLE = dict(minuto=(12, 1.25), cinque=(1, 1.25), quarto=(180, .5))      # ogni quanti passi da 5 s, soglia
ce = lambda d: os.path.exists(f"{R}/x/{d}.npy")


def blocco(d, passo):
    k = np.arange(d % passo, len(IDX), passo); p = np.concatenate([np.load(f"{R}/p/{d}.npy")] + [np.load(f"{R}/p/{d + 1}.npy")[:1000]] * ce(d + 1))
    m = np.log((p[:, 2] + p[:, 3]) / 2); i = IDX[k]
    return np.load(f"{R}/x/{d}.npy", mmap_mode="r")[k], np.stack([m[np.minimum(i + h, len(m) - 1)] - m[i] for h in ORIZZONTI], 1)


prova, S = [d for d in range(A, FINE) if ce(d)], 0
for v, (passo, par) in VARIANTI.items():
    B = [blocco(d, passo) for d in range(DA, A) if ce(d) and ce(d + 1)]
    X, Y = (np.concatenate([q[j] for q in B]) for j in (0, 1)); del B
    sig, par = np.exp(X[:, 20]), BASE | par; dati = lgb.Dataset(X, np.zeros(len(X)), params=par, free_raw_data=False).construct()
    for j, (h, w) in enumerate(zip(ORIZZONTI, PESI)):
        dati.set_label(np.clip(Y[:, j] / (sig * h ** .5), -4, 4)); m = lgb.train(par, dati, 200); m.save_model(f"{OUT}/{v}_{h}.txt")
        G = [np.load(f"{R}/x/{d}.npy") for d in prova]
        if prova: S = S + np.concatenate([m.predict(x) * np.exp(x[:, 20]) for x in G]) * h ** .5 * 1e4 * w / 2
if prova:
    W = np.concatenate([np.log(np.load(f"{R}/p/{d}.npy")[IDX, 2:4]) * 1e4 for d in prova]); n = len(IDX)
    for nome, (ogni, soglia) in REGOLE.items():
        pos, g = 0, np.zeros(len(prova))
        for i in range(ogni - 1, len(S), ogni):
            q = 0 if i % n == n - 1 else 1 if S[i] > soglia else -1 if S[i] < -soglia else pos
            if q != pos: g[i // n] -= (q - pos) * W[i, 0 if q > pos else 1]; pos = q      # si compra al prezzo di chi vende
        print(f"{nome}: 100 euro -> {100 * np.exp(g.sum() / 1e4):.1f}, al giorno {g.mean():+.1f} +- {g.std() / len(g) ** .5:.1f} punti base")
