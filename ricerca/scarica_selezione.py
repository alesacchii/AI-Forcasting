"""Archivi per la verifica di 1m-v3. Eseguire come modulo dalla radice."""
import hashlib
import shutil
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from predittore.features import SYMBOLS
from predittore.usdc import USDC

BASE = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision/data/spot"
PERIODI = {
    "conferma": [f"2025-{m:02}" for m in range(9, 13)] + ["2026-01", "2026-02"],
    "primavera": ["2026-03", "2026-04", "2026-05"],
    "dic": [f"2026-12-{d:02}" for d in range(1, 24)],
}


def impronta(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def scarica(lavoro):
    cartella, periodo, simbolo = lavoro
    file = Path("dati_ricerca") / cartella / "raw" / f"{simbolo}-1s-{periodo}.zip"
    file.parent.mkdir(exist_ok=True, parents=True)
    tipo = "monthly" if len(periodo) == 7 else "daily"
    url = f"{BASE}/{tipo}/klines/{simbolo}/1s/{file.name}"
    with urllib.request.urlopen(url + ".CHECKSUM", timeout=60) as f:
        attesa = f.read().split()[0].decode("ascii")
    if file.exists() and impronta(file) == attesa:
        return
    tmp = file.with_suffix(".parte")
    with urllib.request.urlopen(url, timeout=120) as f, tmp.open("wb") as out:
        shutil.copyfileobj(f, out)
    if impronta(tmp) != attesa:
        raise ValueError(f"Impronta errata per {file}")
    tmp.replace(file)
    print(file, flush=True)


if __name__ == "__main__":
    lavori = [(c, p, s) for c, periodi in PERIODI.items() for p in periodi for s in SYMBOLS + [USDC]]
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(scarica, lavori))
