"""Indicatori ogni 5 secondi e prezzi eseguibili: python ricerca/lighter/indicatori.py CARTELLA

CARTELLA contiene npy/ (ricerca/prepara_dati.py) e lt/ (scarica.py). Scrive x/ (indicatori) e p/ (prezzi), un file al giorno.
"""
import datetime as D, os, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from predittore import lighter, usdc
from predittore.features import LOOKBACK, SYMBOLS, compute
R = sys.argv[1]; START = int(np.load(f"{R}/npy/start.npy"))


def lt(d):
    f = f"{R}/lt/{D.date(1970, 1, 1) + D.timedelta(START // 86400 + d)}.npy"
    return np.load(f)[:, :12] if os.path.exists(f) else np.full((86400, 12), np.nan)


def giorno(d):
    L = np.concatenate([lt(d - 1)[-LOOKBACK:], lt(d), lt(d + 1)[:1000]])
    if np.isnan(L[:, 4]).mean() > .2: return print("salto", d)
    P, V, lo = pd.DataFrame(L[:, 4:]).ffill().bfill().to_numpy(), np.nan_to_num(L[:, :4]), d * 86400 - LOOKBACK
    M = np.stack([(P[:, 0] + P[:, 1]) / 2, V[:, 0], V[:, 2], V[:, 1], V[:, 3]], 1)
    A = {s: np.load(f"{R}/npy/{s}.npy", mmap_mode="r")[lo:(d + 1) * 86400].astype(float) for s in SYMBOLS + [usdc.USDC]}
    i, b = np.arange(4, 86400, 5) + LOOKBACK, A["BTCUSDT"]; M = M[:len(b)]
    X = [compute(A, i, i + lo + START), usdc.compute(b, A[usdc.USDC], i), lighter.compute(b, M, (P[i, 0] - P[i, 1]) / M[i, 0] * 1e4, i)]
    np.save(f"{R}/x/{d}.npy", np.hstack(X)); np.save(f"{R}/p/{d}.npy", P[LOOKBACK:LOOKBACK + 86400])


if __name__ == "__main__":
    for q in ("x", "p"): os.makedirs(f"{R}/{q}", exist_ok=True)
    with Pool(4) as p: list(p.imap_unordered(giorno, range(1, len(np.load(f"{R}/npy/BTCUSDT.npy", mmap_mode="r")) // 86400)))
