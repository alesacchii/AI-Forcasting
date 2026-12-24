"""Regole uguali per tutti i modelli del confronto.

Addestramento: giugno-settembre 2026. Scelta delle varianti: ottobre. Esame: novembre.
Dicembre e' gia' stato usato come esame finale del progetto e qui non viene mai letto.
Ogni modello salva un punteggio per minuto (>0 = salita); le misure sono poi identiche per tutti.
"""
import os
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

RADICE = os.environ.get("AIF_DATI") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "dati_ricerca")
MONETE = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "BNBUSDT"]
LATENZA, ORIZZONTE = 1, 60
ts = lambda s: int(pd.Timestamp(s).timestamp())
INIZIO, OTT, NOV, FINE = ts("2026-06-01"), ts("2026-10-01"), ts("2026-11-01"), ts("2026-12-01")

_t = np.load(f"{RADICE}/ds/t.npy")
assert _t.max() < FINE, "i dati di dicembre non devono entrare nel confronto"
Y = np.load(f"{RADICE}/ds/y.npy")[:, 0].astype(np.float64) * 1e4          # punti base
T = _t
ADD = np.where(T < OTT - 120)[0]                                         # addestramento (ogni 20 s)
MIN = lambda a, b: np.where((T >= a) & (T < b - 120) & ((T + 1) % 60 == 0))[0]
VAL, ESAME = MIN(OTT, NOV), MIN(NOV, FINE)                               # una previsione al minuto
VE = np.concatenate([VAL, ESAME])


def X():
    return np.load(f"{RADICE}/ds/X.npy", mmap_mode="r")


def sigma():
    """volatilita' tipica di un minuto, in punti base (nota al momento della previsione)"""
    return np.exp(np.asarray(X()[:, 20], np.float64)) * np.sqrt(60) * 1e4


def salva(nome, p, idx=VE):
    os.makedirs(f"{RADICE}/pred", exist_ok=True)
    assert len(p) == len(idx) and np.isfinite(p).all()
    np.savez(f"{RADICE}/pred/{nome}.npz", idx=idx, p=np.asarray(p, np.float64))


def misura(p, idx, quota=.02):
    r = Y[idx]; nz = r != 0; giusto = np.sign(p) == np.sign(r)
    o = np.argsort(-abs(p))[:int(len(p) * quota)]; k = np.zeros(len(p), bool); k[o] = True
    return dict(auc=roc_auc_score(r[nz] > 0, p[nz]), acc=giusto[nz].mean(), acc_sicure=giusto[nz & k].mean(),
                bps=(np.sign(p) * r).mean(), bps_sicure=(np.sign(p) * r)[k].mean())


def finestre(serie, pos, lung, passo=1):
    """per ogni istante di pos gli ultimi `lung` valori (uno ogni `passo` secondi): mai oltre pos"""
    return serie[pos[:, None] + np.arange(-(lung - 1) * passo, 1, passo)]


def sottoinsieme(idx, ogni, seme=0):
    """un minuto ogni `ogni`, con partenze sparse per non cadere sempre sugli stessi minuti dell'ora"""
    return idx if ogni <= 1 else np.sort(np.random.default_rng(seme).choice(idx, len(idx) // ogni, replace=False))
