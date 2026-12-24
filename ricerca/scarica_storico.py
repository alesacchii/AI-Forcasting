"""Scarica lo storico pubblico di Binance: python ricerca/scarica_storico.py CARTELLA (circa 2 GB)."""
import os, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
B = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision/data/spot"
S = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "BNBUSDT", "BTCUSDC"]
os.makedirs(sys.argv[1], exist_ok=True)
U = [f"{B}/monthly/klines/{s}/1s/{s}-1s-2026-{m:02d}.zip" for s in S for m in range(6, 12)]
U += [f"{B}/daily/klines/{s}/1s/{s}-1s-2026-12-{d:02d}.zip" for s in S for d in range(1, 24)]


def giu(u):
    f = os.path.join(sys.argv[1], u.rsplit("/", 1)[1])
    if not os.path.exists(f):
        urllib.request.urlretrieve(u, f + ".parte"); os.replace(f + ".parte", f)


with ThreadPoolExecutor(6) as p: list(p.map(giu, U))
