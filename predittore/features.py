"""Calcolo degli indicatori. Lo STESSO codice gira in addestramento e dal vivo.

Input: per ogni moneta una matrice [secondi, 5] con colonne
close, volume, trades, taker_buy, quote_volume (una riga = 1 secondo).
Un indicatore all'istante i usa solo le righe <= i: mai il futuro.
"""
import numpy as np

SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "BNBUSDT"]
CLOSE, VOL, TRADES, TAKER, QUOTE = range(5)
LOOKBACK = 3601  # secondi di storia necessari per un calcolo
RET_W = (1, 2, 3, 5, 10, 20, 30, 60, 120, 300, 900, 3600)
OFI_W = (2, 5, 15, 30, 60, 300)


def feature_names():
    out = []
    for s in SYMBOLS:
        s = s[:-4].lower()
        out += [f"{s}_ret{w}" for w in RET_W] + [f"{s}_ofi{w}" for w in OFI_W]
        out += [f"{s}_vol60_1800", f"{s}_vol300_1800", f"{s}_vol1800",
                f"{s}_volume10_300", f"{s}_volume60_1800", f"{s}_trades10_300",
                f"{s}_vwap60", f"{s}_vwap300", f"{s}_pos60", f"{s}_pos300"]
    return out + ["mkt_ret5", "mkt_ret60", "sec_in_5min", "sec_in_hour", "hour"]


def _csum(x):
    return np.concatenate([[0.0], np.cumsum(x, dtype=np.float64)])


def _range_pos(lp, idx, w, chunk=100_000):
    out = np.empty(len(idx))
    win = np.lib.stride_tricks.sliding_window_view(lp, w)
    for a in range(0, len(idx), chunk):
        ii = idx[a:a + chunk]
        v = win[ii - w + 1]
        lo, hi = v.min(1), v.max(1)
        out[a:a + chunk] = np.where(hi > lo, (lp[ii] - lo) / np.maximum(hi - lo, 1e-12), .5)
    return out


def compute(data, idx, epoch):
    """data: {simbolo: matrice}; idx: istanti (>= LOOKBACK-1); epoch: secondi unix di idx."""
    idx = np.asarray(idx, dtype=np.int64)
    if len(idx) and idx.min() < LOOKBACK - 1:
        raise ValueError("storia insufficiente")
    cols, r5, r60 = [], [], []
    eps = 1e-9
    for s in SYMBOLS:
        d = data[s]
        lp = np.log(d[:, CLOSE].astype(np.float64))
        dl = np.diff(lp, prepend=lp[0])
        c2, cv, cb = _csum(dl * dl), _csum(d[:, VOL]), _csum(d[:, TAKER])
        ct, cq = _csum(d[:, TRADES]), _csum(d[:, QUOTE])
        roll = lambda c, w: c[idx + 1] - c[idx + 1 - w]
        sig = np.sqrt(np.maximum(roll(c2, 1800), 0) / 1800) + 1e-6  # volatilita' per secondo
        ret = {w: (lp[idx] - lp[idx - w]) / (sig * np.sqrt(w)) for w in RET_W}
        cols += [ret[w] for w in RET_W]
        r5.append(ret[5]); r60.append(ret[60])
        for w in OFI_W:
            v = roll(cv, w)
            cols.append(np.where(v > eps, (2 * roll(cb, w) - v) / np.maximum(v, eps), 0))
        for w in (60, 300):
            cols.append(np.sqrt(np.maximum(roll(c2, w), 0) / w) / sig)
        cols.append(np.log(sig))
        ratio = lambda c, a, b: np.log((roll(c, a) / a + eps) / (roll(c, b) / b + eps))
        cols += [ratio(cv, 10, 300), ratio(cv, 60, 1800), ratio(ct, 10, 300)]
        for w in (60, 300):
            v = roll(cv, w)
            vw = np.where(v > eps, roll(cq, w) / np.maximum(v, eps), np.exp(lp[idx]))
            cols.append((lp[idx] - np.log(vw)) / (sig * np.sqrt(w)))
        cols += [_range_pos(lp, idx, 60), _range_pos(lp, idx, 300)]
    e = np.asarray(epoch, dtype=np.int64) + 1
    cols += [np.mean(r5, 0), np.mean(r60, 0), e % 300, e % 3600, (e // 3600) % 24]
    return np.nan_to_num(np.clip(np.column_stack(cols), -1e4, 1e4)).astype(np.float32)
