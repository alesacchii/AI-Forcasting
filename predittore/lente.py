"""Altre due regole lente, accanto alla tendenza (tendenza.py) e con gli stessi conti: 100 euro virtuali a testa. Nessun ordine reale.

  t2  "solo tendenza": come t1 ma guarda anche 90 e 120 giorni e non supera mai 2 volte il capitale
  a1  la regola di Astra: tutto al rialzo su Bitcoin se sta sopra la media degli ultimi 120 giorni, tutto al ribasso se sta sotto
Regole fissate il 24/12/2026: non vanno ritoccate guardando i risultati dal vivo (risultati/prova_lente.json).
"""
import json, os
from functools import partial
import numpy as np
from . import tendenza as t

LUNGHI, MASSIMO, MEDIA = (7, 14, 28, 56, 90, 120), 2, 120
PROVA = os.path.join(os.path.dirname(t.PROVA), "prova_lente.json")


def pesi_lunga(C):
    T, W = t.pesi(C, LUNGHI, MASSIMO)
    return T, W * min(1, MASSIMO / max(np.abs(W).sum(), 1e-9))


def pesi_media(C):
    C = np.asarray(C, float)
    if len(C) < MEDIA: raise ValueError("storia troppo corta")
    T = np.zeros(C.shape[1]); T[0] = np.sign(C[-1, 0] / C[-MEDIA:, 0].mean() - 1)      # la prima moneta e' Bitcoin
    return T, T.copy()


REGOLE = {"t2": (pesi_lunga, max(LUNGHI) + t.VOL_TOTALE + 2), "a1": (pesi_media, MEDIA)}      # regola: funzione dei pesi, giorni di storia


def crea(cartella=None, **k):
    return [t.Tendenza(cartella, nome="lenta_" + n, regola=n, pesi=p, servono=g, **k) for n, (p, g) in REGOLE.items()]


def stato(regole):
    prova = {}
    if regole and os.path.exists(PROVA):
        with open(PROVA) as h: prova = json.load(h)
    return [x.stato() | dict(prova=prova.get(x.regola)) for x in regole]
