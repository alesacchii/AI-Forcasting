"""Indicatori + bersagli su una griglia di `STEP` secondi."""
import os, sys
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from predittore.features import SYMBOLS, LOOKBACK, compute

SRC, OUT, STEP = sys.argv[1], sys.argv[2], 20
LATENCY, HORIZON = 1, 60
START = int(np.load(f"{SRC}/start.npy"))


def run(day):
    a = day * 86400
    lo = max(0, a - LOOKBACK)
    D = {s: np.load(f"{SRC}/{s}.npy", mmap_mode="r") for s in SYMBOLS}
    n = len(D["BTCUSDT"])
    hi = min(n, a + 86400 + 61)
    data = {s: np.asarray(D[s][lo:hi]) for s in SYMBOLS}
    # decisione alla CHIUSURA del secondo i: i+1 multiplo di STEP
    i = np.arange(a + STEP - 1, a + 86400, STEP)
    i = i[(i >= LOOKBACK) & (i + LATENCY + HORIZON < n)]
    X = compute(data, i - lo, i + START)
    y = np.stack([np.log(D[s][i + LATENCY + HORIZON, 0] / D[s][i + LATENCY, 0]) for s in SYMBOLS], 1)
    return i, X, y


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    days = len(np.load(f"{SRC}/BTCUSDT.npy", mmap_mode="r")) // 86400
    with Pool(4) as p: r = p.map(run, range(days), chunksize=4)
    np.save(f"{OUT}/t.npy", np.concatenate([q[0] for q in r]) + START)
    np.save(f"{OUT}/X.npy", np.concatenate([q[1] for q in r]))
    np.save(f"{OUT}/y.npy", np.concatenate([q[2] for q in r]).astype(np.float32))
    print(np.load(f"{OUT}/X.npy", mmap_mode="r").shape)
