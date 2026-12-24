"""Ricontrolla ogni 5 secondi le previsioni a 1 minuto: continua, chiudi o lascia correre. Solo simulazione.

Rifa' la stessa previsione con i dati piu' recenti. Quattro regole sugli stessi minuti:
  aspetta  chiude sempre dopo 60 secondi (la regola di oggi)
  chiudi   chiude prima se la previsione si e' girata con forza (oltre GIRATA)
  corre    dopo il minuto resta dentro finche' la previsione non si gira, al massimo MASSIMO secondi
  forte    una posizione sola: entra con un segnale oltre ENTRA, esce con un segnale contrario oltre ESCI
Come per l'ingresso, si esegue al prezzo di un secondo dopo la decisione. Le prime tre contano un'operazione
al minuto (due ordini); per "forte" un'operazione sono due ordini qualsiasi.
Le soglie vengono da aprile-maggio 2026, confermate su giugno-agosto: risultati/prova_ricontrollo.json.
"""
import csv, json, os
from .versioni import aggiungi_colonne

PASSO, MINUTO, MASSIMO, BUCO = 5, 60, 600, 15      # secondi
GIRATA, ENTRA, ESCI = .5, 1.5, 1.0                  # forza del segnale, come il punteggio del modello
REGOLE = ("aspetta", "chiudi", "corre")
COLONNE = ["e", "su"] + [f"{r}_{k}" for r in REGOLE for k in ("bps", "sec")] + ["modello", "regole"]
VERSIONE = "r1"      # da cambiare insieme alle soglie: i risultati di regole diverse non si mescolano
PROVA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "risultati", "prova_ricontrollo.json")


class Ricontrollo:
    def __init__(self, cartella=None):
        self.file, self.memoria = (os.path.join(cartella, n) if cartella else None for n in ("ricontrollo.csv", "ricontrollo.json"))
        self.somma, self.n = {r: 0.0 for r in REGOLE}, 0
        self.forte = dict(bps=0.0, ordini=0)
        self.aperte, self.pos, self.segnato = [], 0, None      # segnato: ultimo prezzo a cui e' aggiornata "forte"
        self.ultimo, self.attesa = None, None                   # ultimo controllo; decisione che aspetta il prezzo
        self.prova = json.load(open(PROVA))["conferma"]["centesimi_su_100_euro"]
        aggiungi_colonne(self.file, COLONNE[-2:], lambda q: dict(modello="1m-v2", regole="r1"))
        if self.file and os.path.exists(self.file):
            with open(self.file, newline="") as h:
                for v in csv.DictReader(h):
                    if v["regole"] != VERSIONE: continue
                    try: b = {r: float(v[f"{r}_bps"]) for r in REGOLE}
                    except (TypeError, ValueError): continue    # riga troncata da uno spegnimento
                    self._conta(b)
        if self.memoria and os.path.exists(self.memoria): self.forte = json.load(open(self.memoria))

    def _conta(self, b):
        self.n += 1
        for r in REGOLE: self.somma[r] += b[r]

    def segnale(self, e, s, nuovo=False, modello=None):
        """Punteggio con i dati fino al secondo e. nuovo: e' lo scoccare del minuto, si apre un'operazione."""
        if self.ultimo is not None and e - self.ultimo > BUCO: self._interrompi()
        self.ultimo, self.attesa = e, (e, s, nuovo, modello)

    def esegui(self, prezzo):
        """prezzo(secondo): da chiamare quando il secondo dopo la decisione e' chiuso."""
        (e, s, nuovo, modello), self.attesa = self.attesa, None; p = prezzo(e + 1)
        for o in self.aperte:
            eta, contro = e - o["e"], -s if o["su"] else s
            if eta >= MINUTO:
                fine = prezzo(o["e"] + MINUTO + 1)
                self._chiudi(o, "aspetta", fine, MINUTO); self._chiudi(o, "chiudi", fine, MINUTO)
                if contro > 0 or eta >= MASSIMO: self._chiudi(o, "corre", p, eta)
            elif contro > GIRATA: self._chiudi(o, "chiudi", p, eta)
        for o in [o for o in self.aperte if "corre_bps" in o]: self._finita(o)
        if nuovo: self.aperte.append(dict(e=e, su=s > 0, prezzo=p, modello=modello, regole=VERSIONE))
        if self.segnato: self.forte["bps"] += self.pos * (p / self.segnato - 1) * 1e4
        self.segnato = p
        pos = 1 if s > ENTRA else -1 if s < -ENTRA else 0 if self.pos * s < -ESCI else self.pos
        self.forte["ordini"] += abs(pos - self.pos); self.pos = pos
        if nuovo and self.memoria:
            with open(self.memoria + ".tmp", "w") as h: json.dump(self.forte, h)
            os.replace(self.memoria + ".tmp", self.memoria)

    def _chiudi(self, o, regola, p, eta):
        if f"{regola}_bps" in o: return
        o[f"{regola}_bps"] = (1 if o["su"] else -1) * (p / o["prezzo"] - 1) * 1e4; o[f"{regola}_sec"] = eta

    def _finita(self, o):
        self.aperte.remove(o); self._conta({r: o[f"{r}_bps"] for r in REGOLE})
        if self.file:
            nuovo = not os.path.exists(self.file)
            with open(self.file, "a", newline="") as h:
                w = csv.DictWriter(h, COLONNE, extrasaction="ignore")
                if nuovo: w.writeheader()
                w.writerow(dict(o, su=int(o["su"])))

    def _interrompi(self):
        """Buco nei dati: le operazioni aperte non sono giudicabili, "forte" chiude all'ultimo prezzo noto."""
        self.forte["ordini"] += abs(self.pos); self.aperte, self.pos, self.segnato, self.attesa = [], 0, None, None

    def stato(self):
        o = self.aperte[-1] if self.aperte else None; k = self.forte["ordini"]
        vivo = {r: dict(cent=self.somma[r] / self.n if self.n else None, n=self.n) for r in REGOLE}
        vivo["forte"] = dict(cent=2 * self.forte["bps"] / k if k else None, n=k // 2)
        return dict(regole=VERSIONE, vivo=vivo, prova=self.prova, posizione=self.pos,
                    adesso=o and dict(e=o["e"], su=o["su"], eta=self.ultimo - o["e"], chiusa=o.get("chiudi_sec")))
