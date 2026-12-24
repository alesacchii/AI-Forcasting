"""Carica il modello e trasforma gli indicatori in una previsione leggibile."""
import json, os
import numpy as np, lightgbm as lgb

DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "modello")


def carica(percorso):
    """Legge il modello normalizzando i fine riga: git su Windows li cambia e LightGBM non li accetta."""
    with open(percorso, encoding="utf-8") as f: return lgb.Booster(model_str=f.read())


class Modello:
    def __init__(self, cartella=DIR):
        self.cfg = json.load(open(os.path.join(cartella, "config.json")))
        self.d = carica(os.path.join(cartella, "direzione.txt"))
        self.v = carica(os.path.join(cartella, "ampiezza.txt"))

    def punteggio(self, X):
        """>0 = salita, <0 = discesa; piu' e' lontano da zero, piu' e' sicuro."""
        c = self.cfg
        return ((self.d.predict(X) - .5) / c["sd"] + self.v.predict(X) / c["sv"]) / c["ss"]

    def fiducia(self, s):
        """(probabilita' storica di indovinare, guadagno medio atteso in punti base)."""
        k = [q for q in self.cfg["taratura"] if abs(s) >= q["da"]] or self.cfg["taratura"][:1]
        return k[-1]["acc"], k[-1]["bps"]
