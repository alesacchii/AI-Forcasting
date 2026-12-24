"""Previsioni selettive a 60 secondi. Nessun ordine, conti separati dal portafoglio."""
import csv
import json
from pathlib import Path

from .confronto import volatilita
from .micro import indicatori
from .modello import DIR, carica
from .versioni import versione

STOP, TAKE = 1., 1.5
COSTO_BPS = 20.  # 0,10% per lato, sul nozionale iniziale
REGOLE = "s1"
CAMPI = ("modello", "regole", "e", "p_su", "segnale", "vol", "ingresso", "stop", "take",
         "motivo", "secondi", "uscita", "lordo_bps", "prezzo_60", "direzione_bps", "esito")


def seleziona(p, soglia):
    """+1, 0, -1. Valido anche per gli array della prova storica."""
    return (p >= .5 + soglia) * 1 - (p <= .5 - soglia) * 1


def livelli(ingresso, lato, vol):
    passo = ingresso * lato * vol / 1e4
    return ingresso - STOP * passo, ingresso + TAKE * passo


def verifica(prezzo, lato, stop, take):
    if lato * (prezzo - stop) <= 0:
        return "stop"
    if lato * (prezzo - take) >= 0:
        return "take"


class Selezione:
    def __init__(self, cartella=None):
        src = Path(DIR) / "selezione"
        cfg = json.loads((src / "config.json").read_text())
        self.id = versione(src, cfg)
        self.soglia = cfg["soglia_alta"]
        self.modello = carica(str(src / "direzione.txt"))
        self.file = Path(cartella) / "selezione.csv" if cartella else None
        self.attesa = self.aperta = self.ultima = None
        self.conta = dict(minuti=0, segnali=0, pari=0, scartate=0, tutte=[0, 0],
                          scelte=[0, 0], stop=0, take=0, scadenza=0, lordo=0., scadenza_bps=0.)
        self.prestazioni = None

    def rileggi(self):
        if self.file and self.file.exists():
            with self.file.open(newline="") as f:
                for v in csv.DictReader(f):
                    if v.get("modello") == self.id and v.get("regole") == REGOLE and v.get("esito"):
                        self._conta(v)

    def _conta(self, v):
        c = self.conta
        if v["esito"] == "scartata":
            c["scartate"] += 1
            return
        c["minuti"] += 1
        scelta = v["segnale"] in ("sale", "scende")
        if scelta:
            c["segnali"] += 1
            c[v["motivo"]] += 1
            c["lordo"] += float(v["lordo_bps"])
            c["scadenza_bps"] += float(v["direzione_bps"])
        if v["esito"] == "pari":
            c["pari"] += int(scelta)
            return
        if self.prestazioni:
            p = float(v["p_su"]) - .5
            mossa = float(v["direzione_bps"]) * (1 if p > 0 else -1)
            self.prestazioni.aggiungi(self.id, int(v["e"]), p, mossa, scelta)
        for nome in (("tutte", "scelte") if scelta else ("tutte",)):
            c[nome][0] += int(v["esito"] == "giusta")
            c[nome][1] += 1

    def _salva(self, v, esito):
        v["esito"] = esito
        self._conta(v)
        if self.file:
            nuovo = not self.file.exists()
            with self.file.open("a", newline="") as f:
                w = csv.DictWriter(f, CAMPI)
                if nuovo:
                    w.writeheader()
                w.writerow(v)
        if v["segnale"] in ("sale", "scende"):
            self.ultima = v

    def interrompi(self):
        for v in (self.aperta, self.attesa):
            if v:
                self._salva(v, "scartata")
        self.aperta = self.attesa = None

    def prevedi(self, e, x, btc, usdc, tardi):
        if tardi or usdc is None:
            self._salva(dict(e=e, modello=self.id, regole=REGOLE, segnale="assente"), "scartata")
            return
        z = indicatori(x, btc, usdc, [len(btc) - 1])
        self.segnale(e, float(self.modello.predict(z, num_threads=1)[0]), float(volatilita(x)[0]))

    def segnale(self, e, p, vol):
        azione = {1: "sale", -1: "scende", 0: "attendi"}[seleziona(p, self.soglia)]
        self.attesa = dict(e=e, modello=self.id, regole=REGOLE, p_su=p, vol=vol, segnale=azione)

    def prezzo(self, sec, prezzo):
        # Alla frontiera del minuto coesistono la vecchia verifica e il nuovo ingresso.
        if self.aperta:
            if sec <= self.ultimo:
                return
            if sec != self.ultimo + 1:
                self._salva(self.aperta, "scartata")
                self.aperta = None
            else:
                self._aggiorna(sec, prezzo)
        if self.attesa and sec > self.attesa["e"]:
            v, self.attesa = self.attesa, None
            if sec != v["e"] + 1:
                self._salva(v, "scartata")
                return
            v["ingresso"] = prezzo
            if v["segnale"] != "attendi":
                v["stop"], v["take"] = livelli(prezzo, 1 if v["p_su"] > .5 else -1, v["vol"])
            self.aperta = v
        self.ultimo = sec

    def _aggiorna(self, sec, prezzo):
        v = self.aperta
        eta = sec - v["e"] - 1
        lato = 1 if v["p_su"] > .5 else -1
        bps = lato * (prezzo / v["ingresso"] - 1) * 1e4
        if "stop" in v and "uscita" not in v:
            # Una soglia osservata alla chiusura del secondo si esegue al successivo.
            if "motivo" in v or eta == 60:
                v.setdefault("motivo", "scadenza")
                v.update(secondi=eta, uscita=prezzo, lordo_bps=bps)
            else:
                motivo = verifica(prezzo, lato, v["stop"], v["take"])
                if motivo:
                    v["motivo"] = motivo
        if eta == 60:
            v.update(prezzo_60=prezzo, direzione_bps=bps)
            self._salva(v, "pari" if bps == 0 else "giusta" if bps > 0 else "sbagliata")
            self.aperta = None

    def stato(self):
        return dict(modello=self.id, soglia=.5 + self.soglia, costo=COSTO_BPS, conta=self.conta,
                    attuale=self.attesa or self.aperta, ultima=self.ultima)
