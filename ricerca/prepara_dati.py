"""Trasforma gli zip 1s di Binance in matrici .npy continue (secondi mancanti riempiti)."""
import glob, os, sys, zipfile
from multiprocessing import Pool
import numpy as np, pandas as pd

RAW, OUT = sys.argv[1], sys.argv[2]
START = int(pd.Timestamp(sys.argv[3] if len(sys.argv) > 3 else "2026-06-01").timestamp())
END = int(pd.Timestamp(sys.argv[4] if len(sys.argv) > 4 else "2026-12-24").timestamp())


def run(sym):
    m = np.zeros((END - START, 5), dtype=np.float64); m[:, 0] = np.nan
    for f in sorted(glob.glob(f"{RAW}/{sym}-1s-*.zip")):
        with zipfile.ZipFile(f) as z:
            d = pd.read_csv(z.open(z.namelist()[0]), header=None, usecols=[0, 4, 5, 7, 8, 9]).to_numpy(float)
        t = d[:, 0]
        t = (t / np.where(t > 1e14, 1e6, 1e3)).astype(np.int64) - START
        k = (t >= 0) & (t < len(m))
        m[t[k]] = d[k][:, [1, 2, 4, 5, 3]]
    miss = np.isnan(m[:, 0])
    m[:, 0] = pd.Series(m[:, 0]).ffill().bfill()
    np.save(f"{OUT}/{sym}.npy", m)
    return sym, int(miss.sum()), m[0], m[-1]


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    np.save(f"{OUT}/start.npy", START)
    syms = sorted({os.path.basename(f).split("-")[0] for f in glob.glob(f"{RAW}/*.zip")})
    with Pool(3) as p:
        for r in p.imap_unordered(run, syms): print(*r)
