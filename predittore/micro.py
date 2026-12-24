"""Indicatori di brevissimo periodo per il classificatore direzionale a 60 s."""
import numpy as np

from . import usdc
from .features import CLOSE, VOL, TAKER, TRADES, LOOKBACK, _csum


def pressione(dati, idx):
    """Pressione degli scambi e persistenza del prezzo su un singolo mercato BTC."""
    p = dati[:, CLOSE]
    v = dati[:, VOL]
    flusso = 2 * dati[:, TAKER] - v
    delta = np.diff(p, prepend=p[0])
    # Un centesimo puo' essere solo il passaggio da denaro a lettera.
    movimento = np.abs(delta) > .015
    t = np.arange(len(p))
    ultimo = np.maximum.accumulate(np.where(movimento, t, -1))[idx]
    inizio = np.maximum(ultimo, idx - 120)
    vol, netto, scambi = map(_csum, (v, flusso, dati[:, TRADES]))
    fermo = vol[idx + 1] - vol[inizio + 1]
    colonne = [
        idx - inizio, np.where(ultimo > idx - 120, np.sign(delta[inizio]), 0),
        np.log1p(fermo), (netto[idx + 1] - netto[inizio + 1]) / (fermo + 1e-8),
        np.log1p(scambi[idx + 1] - scambi[inizio + 1]),
    ]
    for serie in (movimento, np.sign(delta) * movimento, np.sign(flusso),
                  np.sign(flusso) * np.sqrt(abs(flusso)), dati[:, TRADES]):
        somma = _csum(serie)
        for w in (3, 10, 30, 120):
            colonne.append(somma[idx + 1] - somma[idx + 1 - w])
    return np.column_stack(colonne).astype(np.float32)


def indicatori(x, btc, secondo, idx):
    idx = np.asarray(idx, dtype=np.int64)
    if idx.min() < LOOKBACK - 1:
        raise ValueError("storia insufficiente")
    return np.hstack([x, usdc.compute(btc, secondo, idx),
                      pressione(btc, idx), pressione(secondo, idx)])
