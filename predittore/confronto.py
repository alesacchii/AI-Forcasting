"""Semaforo del mercato e scelta tra i due modelli a 1 minuto: con e senza i prezzi BTC/USDC.

Guida quello con USDC. Quello senza prevede gli stessi minuti per confronto, e subentra solo se il mercato
BTC/USDC non ha dati. Nei file e nei conteggi "attuale" indica quello senza USDC, il primo del programma.
Ogni minuto verificato diventa una riga di confronto.csv; i conteggi si ricostruiscono da li' all'avvio.
"""
import csv, json, os
import numpy as np
from .features import feature_names
from .modello import DIR, Modello
from .usdc import compute
from .versioni import aggiungi_colonne

STATI = ("calmo", "normale", "agitato")
CALMO, AGITATO = 2.0, 5.0         # movimento tipico di BTC in un minuto, in punti base (ultima mezz'ora)
VOL = feature_names().index("btc_vol1800")
COLONNE = ["e", "volatilita", "stato", "s_attuale", "s_usdc", "mossa_bps", "attuale", "usdc", "modello_attuale", "modello_usdc"]
PROVA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "risultati", "prova_usdc.json")


def volatilita(X): return np.exp(X[:, VOL].astype(float)) * 60 ** .5 * 1e4


def stato_mercato(v): return "calmo" if v < CALMO else "agitato" if v >= AGITATO else "normale"


class Confronto:
    def __init__(self, cartella=None):
        self.m, self.senza = Modello(os.path.join(DIR, "usdc")), Modello()
        self.file = os.path.join(cartella, "confronto.csv") if cartella else None
        self.conta = {s: dict(attuale=[0, 0], usdc=[0, 0]) for s in STATI}
        self.attuale, self.aperte = None, {}
        self.prova = json.load(open(PROVA))["stati"]
        # le righe senza versione sono nate quando esistevano solo questi due modelli
        aggiungi_colonne(self.file, COLONNE[-2:], lambda q: dict(modello_attuale="1m-v1", modello_usdc="1m-v2"))
        if self.file and os.path.exists(self.file):
            with open(self.file, newline="") as h:
                for v in csv.DictReader(h):
                    if v["stato"] in self.conta and v["usdc"] in ("0", "1"): self._conta(v["stato"], int(v["attuale"]), int(v["usdc"]))

    def _conta(self, stato, a, u):
        for k, ok in (("attuale", a), ("usdc", u)):
            self.conta[stato][k][0] += ok; self.conta[stato][k][1] += 1

    def a_confronto(self, guida):
        """Il modello che non ha guidato, con la colonna del suo punteggio."""
        return (self.senza, "s_attuale") if guida == self.m.id else (self.m, "s_usdc")

    def prevedi(self, e, X, usdt, usdc):
        """Restituisce (modello che guida, punteggio). usdc: matrice allineata a usdt, o None se mancano i dati."""
        s = float(self.senza.punteggio(X)[0]); v = float(volatilita(X)[0]); self.attuale = dict(e=e, volatilita=v, stato=stato_mercato(v), s_attuale=s)
        if usdc is None: return self.senza, s
        self.attuale["s_usdc"] = float(self.m.punteggio(np.hstack([X, compute(usdt, usdc, [len(usdt) - 1])]))[0])
        self.aperte[e] = self.attuale
        return self.m, self.attuale["s_usdc"]

    def punteggio(self, X, usdt, usdc):
        """Solo il punteggio di chi guida, senza toccare semaforo e conteggi: serve ai ricontrolli durante il minuto."""
        if usdc is None: return float(self.senza.punteggio(X)[0])
        return float(self.m.punteggio(np.hstack([X, compute(usdt, usdc, [len(usdt) - 1])]))[0])

    def verifica(self, v):
        """v: previsione appena verificata dal motore. Restituisce la riga del confronto, se vale."""
        n = self.aperte.pop(v["e"], None)
        self.aperte = {e: q for e, q in self.aperte.items() if e > v["e"]}
        if n is None or v["esito"] not in ("giusta", "sbagliata"): return
        su = v["mossa_bps"] > 0
        n = dict(n, mossa_bps=v["mossa_bps"], attuale=int(su == (n["s_attuale"] > 0)), usdc=int(su == (n["s_usdc"] > 0)),
                 modello_attuale=self.senza.id, modello_usdc=self.m.id)
        self._conta(n["stato"], n["attuale"], n["usdc"])
        if self.file:
            nuovo = not os.path.exists(self.file)
            with open(self.file, "a", newline="") as h:
                w = csv.DictWriter(h, COLONNE)
                if nuovo: w.writeheader()
                w.writerow(n)
        return n

    def stato(self):
        n = self.attuale
        return dict(stato=n and n["stato"], volatilita=n and n["volatilita"], riserva=bool(n) and "s_usdc" not in n,
                    conta=self.conta, prova={s: {k: q[k] for k in ("attuale", "con_usdc", "quota")} for s, q in self.prova.items()})
