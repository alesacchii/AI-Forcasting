"""Scambi pubblici di Lighter -> una riga al secondo: python ricerca/lighter/scarica.py CARTELLA 2026-06-01 2026-12-01

Legge solo le colonne utili dei file giornalieri (circa 200 MB l'uno) e scrive CARTELLA/lt/GIORNO.npy.
Colonne: volume, volume di chi compra, scambi, controvalore; poi coppie acquisto/vendita dell'ultimo prezzo a fine
secondo, dell'ultimo e del prossimo dopo 0,6 s, del prossimo dopo 1,5 s.
"""
import datetime as D, io, os, sys, urllib.request
from multiprocessing import Pool
import numpy as np, pyarrow.compute as pc, pyarrow.parquet as pq

URL = "https://aws-public-blockchain.s3.amazonaws.com/v1.1/lighter/core/mainnet/trades/date={}/trades.parquet"
COLONNE = ["id", "market_id", "price", "size", "is_maker_ask", "transaction_time", "timestamp", "trade_type"]


class Remoto(io.RawIOBase):
    """File remoto letto a pezzi."""
    def __init__(self, u):
        self.u, self.p = u, 0
        with urllib.request.urlopen(urllib.request.Request(u, method="HEAD"), timeout=60) as r: self.n = int(r.headers["Content-Length"])
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.p
    def seek(self, o, da=0): self.p = o + (0, self.p, self.n)[da]; return self.p
    def read(self, n=-1):
        n = self.n - self.p if n < 0 else n
        if not n: return b""
        q = urllib.request.Request(self.u, headers={"Range": f"bytes={self.p}-{self.p + n - 1}"})
        with urllib.request.urlopen(q, timeout=120) as r: d = r.read()
        self.p += len(d); return d


def giorno(d):
    f = f"{sys.argv[1]}/lt/{d}.npy"
    if os.path.exists(f): return
    p, o = pq.ParquetFile(Remoto(URL.format(d)), pre_buffer=False), []
    for g in range(p.metadata.num_row_groups):
        t = p.read_row_group(g, columns=COLONNE, use_threads=False)
        t = t.filter(pc.and_(pc.equal(t["market_id"], 1), pc.equal(t["trade_type"], "trade")))      # 1 = BTC
        o.append(np.stack([t[c].to_numpy(zero_copy_only=False).astype(float) for c in ("transaction_time", "price", "size", "is_maker_ask", "id", "timestamp")], 1))
    a = np.concatenate(o); z = a[:, 0] < 1e15; a[z, 0] = a[z, 5] * 1e3        # nel 2025 manca l'ora al microsecondo
    a = a[np.lexsort((a[:, 4], a[:, 0]))]; N = 86400
    t = a[:, 0] / 1e6 - D.datetime(d.year, d.month, d.day, tzinfo=D.timezone.utc).timestamp()
    px, q, b, s = a[:, 1] / 10, a[:, 2] / 1e5, a[:, 3] == 1, np.clip(t.astype(int), 0, N - 1)
    R = np.full((N, 12), np.nan); e = np.arange(1, N + 1.)
    for k, w in enumerate((q, q * b, None, q * px)): R[:, k] = np.bincount(s, w, N)
    for j, m in enumerate((b, ~b)):
        tt, pp = t[m], px[m]
        def ultimo(x): i = np.searchsorted(tt, x, "right"); return np.where(i > 0, pp[np.maximum(i - 1, 0)], np.nan)
        def prossimo(x): i = np.searchsorted(tt, x); return np.where(i < len(tt), pp[np.minimum(i, len(tt) - 1)], np.nan)
        R[:, 4 + j], R[:, 6 + j], R[:, 8 + j], R[:, 10 + j] = ultimo(e), ultimo(e + .6), prossimo(e + .6), prossimo(e + 1.5)
    np.save(f, R); print(d, len(a), flush=True)


if __name__ == "__main__":
    os.makedirs(f"{sys.argv[1]}/lt", exist_ok=True); da, a = map(D.date.fromisoformat, sys.argv[2:4])
    with Pool(4) as p: list(p.imap_unordered(giorno, [da + D.timedelta(k) for k in range((a - da).days)]))
