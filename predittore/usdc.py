"""Indicatori aggiuntivi dal secondo mercato di Bitcoin (BTC/USDC), usati solo dal modello in prova.

Stesso formato e stessa regola di features.py: all'istante i si usano solo le righe <= i.
"""
import numpy as np
from .features import CLOSE, VOL, TAKER, _csum

USDC = "BTCUSDC"
SCARTO_W, RET_W, OFI_W = (60, 600, 3000), (2, 5, 15, 60), (5, 30, 300)


def nomi():
    return [f"usdc_scarto{w}" for w in SCARTO_W] + [f"usdc_ret{w}" for w in RET_W] + [f"usdc_ofi{w}" for w in OFI_W] + ["usdc_volume10_600"]


def compute(usdt, usdc, idx):
    """usdt, usdc: matrici [secondi, 5] allineate; idx: istanti (>= LOOKBACK-1)."""
    idx = np.asarray(idx, dtype=np.int64); eps = 1e-9
    a, b = (np.log(m[:, CLOSE].astype(np.float64)) for m in (usdt, usdc))
    roll = lambda c, w: c[idx + 1] - c[idx + 1 - w]
    sig = np.sqrt(np.maximum(roll(_csum(np.diff(a, prepend=a[0]) ** 2), 1800), 0) / 1800) + 1e-6
    g = b - a; cg, cv, cb = _csum(g), _csum(usdc[:, VOL]), _csum(usdc[:, TAKER])
    # quanto il prezzo in USDC si e' staccato dalla sua distanza abituale da quello in USDT
    cols = [(g[idx] - roll(cg, w) / w) / sig for w in SCARTO_W]
    cols += [(b[idx] - b[idx - w]) / (sig * np.sqrt(w)) for w in RET_W]
    for w in OFI_W:
        v = roll(cv, w); cols.append(np.where(v > eps, (2 * roll(cb, w) - v) / np.maximum(v, eps), 0))
    cols.append(np.log((roll(cv, 10) + eps) / (roll(cv, 600) + eps)))
    return np.nan_to_num(np.clip(np.column_stack(cols), -1e4, 1e4)).astype(np.float32)
