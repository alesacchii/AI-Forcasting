"""Semaforo del mercato e confronto dal vivo tra il modello attuale e quello in prova con BTC/USDC.

Il modello in prova prevede gli stessi minuti di quello attuale ma non muove il portafoglio.
Ogni minuto verificato diventa una riga di confronto.csv; i conteggi si ricostruiscono da li' all'avvio.
"""
import csv, json, os
import numpy as np
from .features import feature_names
from .modello import DIR, Modello
from .usdc import compute

STATI = ("calmo", "normale", "agitato")
CALMO, AGITATO = 2.0, 5.0         # movimento tipico di BTC in un minuto, in punti base (ultima mezz'ora)
VOL = feature_names().index("btc_vol1800")
COLONNE = ["e", "volatilita", "stato", "s_attuale", "s_usdc", "mossa_bps", "attuale", "usdc"]
PROVA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "risultati", "prova_usdc.json")


def volatilita(X): return np.exp(X[:, VOL].astype(float)) * 60 ** .5 * 1e4


def stato_mercato(v): return "calmo" if v < CALMO else "agitato" if v >= AGITATO else "normale"


class Confronto:
    def __init__(self, cartella=None, modello=None):
        self.m = modello or Modello(os.path.join(DIR, "usdc"))
        self.file = os.path.join(cartella, "confronto.csv") if cartella else None
        self.conta = {s: dict(attuale=[0, 0], usdc=[0, 0]) for s in STATI}
        self.attuale, self.aperte = None, {}
        self.prova = json.load(open(PROVA))["stati"]
        if self.file and os.path.exists(self.file):
            with open(self.file, newline="") as h:
                for v in csv.DictReader(h):
                    if v["stato"] in self.conta and v["usdc"] in ("0", "1"): self._conta(v["stato"], int(v["attuale"]), int(v["usdc"]))

    def _conta(self, stato, a, u):
        for k, ok in (("attuale", a), ("usdc", u)):
            self.conta[stato][k][0] += ok; self.conta[stato][k][1] += 1

    def prevedi(self, e, s, X, usdt, usdc):
        """usdc: matrice allineata a usdt, o None se quel mercato non ha dati: allora si salta solo il confronto."""
        v = float(volatilita(X)[0]); self.attuale = dict(e=e, volatilita=v, stato=stato_mercato(v), s_attuale=s)
        if usdc is None: return
        self.attuale["s_usdc"] = float(self.m.punteggio(np.hstack([X, compute(usdt, usdc, [len(usdt) - 1])]))[0])
        self.aperte[e] = self.attuale

    def verifica(self, v):
        """v: previsione del modello attuale appena verificata dal motore."""
        n = self.aperte.pop(v["e"], None)
        self.aperte = {e: q for e, q in self.aperte.items() if e > v["e"]}
        if n is None or v["esito"] not in ("giusta", "sbagliata"): return
        su = v["mossa_bps"] > 0
        n = dict(n, mossa_bps=v["mossa_bps"], attuale=int(su == v["su"]), usdc=int(su == (n["s_usdc"] > 0)))
        self._conta(n["stato"], n["attuale"], n["usdc"])
        if self.file:
            nuovo = not os.path.exists(self.file)
            with open(self.file, "a", newline="") as h:
                w = csv.DictWriter(h, COLONNE)
                if nuovo: w.writeheader()
                w.writerow(n)

    def stato(self):
        n = self.attuale
        return dict(stato=n and n["stato"], volatilita=n and n["volatilita"], su_usdc=n["s_usdc"] > 0 if n and "s_usdc" in n else None,
                    conta=self.conta, prova={s: {k: q[k] for k in ("attuale", "con_usdc", "quota")} for s, q in self.prova.items()})
