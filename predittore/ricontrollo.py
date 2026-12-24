"""Ricontrolla ogni 5 secondi le previsioni a 1 minuto: continua, chiudi o lascia correre. Solo simulazione.

Rifa' la stessa previsione con i dati piu' recenti. Cinque regole sugli stessi minuti:
  aspetta  chiude sempre dopo 60 secondi (la regola di oggi)
  chiudi   chiude prima se la previsione si e' girata con forza (oltre GIRATA)
  corre    dopo il minuto resta dentro finche' la previsione non si gira, al massimo MASSIMO secondi
  forte    una posizione sola: entra con un segnale oltre ENTRA, esce con un segnale contrario oltre ESCI
  protetta come "forte", ma chiude anche se la perdita supera STOP volte il movimento tipico di un minuto
Come per l'ingresso, si esegue al prezzo di un secondo dopo la decisione. Le prime tre contano un'operazione
al minuto (due ordini). "forte" e "protetta" contano un'operazione quando si chiude; quella aperta sta a parte.
I conti sono separati per modello: cambiando modello si riparte da quelli del nuovo, senza mescolarli.
Le soglie vengono da aprile-maggio 2026, confermate su giugno-agosto: risultati/prova_ricontrollo.json.
"""
import csv, json, os
from .versioni import aggiungi_colonne

PASSO, MINUTO, MASSIMO, BUCO = 5, 60, 600, 15      # secondi
GIRATA, ENTRA, ESCI = .5, 1.5, 1.0                  # forza del segnale, come il punteggio del modello
STOP = 5
REGOLE = ("aspetta", "chiudi", "corre")
CONTINUE = ("forte", "protetta")                    # una posizione alla volta, senza scadenza
COLONNE = ["e", "su"] + [f"{r}_{k}" for r in REGOLE for k in ("bps", "sec")] + ["modello", "regole"]
VERSIONE = "r1"      # da cambiare insieme alle soglie: i risultati di regole diverse non si mescolano
PROVA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "risultati", "prova_ricontrollo.json")


class Posizione:
    """Una posizione sola: +1 comprato, 0 fuori, -1 al ribasso. stop: perdita massima, in volte la volatilita' all'ingresso."""
    def __init__(self, stop=None): self.stop, self.pos, self.bloccato = stop, 0, 0

    def guadagno(self, p): return self.pos * (p / self.prezzo - 1) * 1e4 if self.pos else 0.0

    def decidi(self, e, s, adesso, p, vol):
        """adesso: prezzo alla decisione; p: prezzo a cui si esegue. Restituisce il guadagno dell'operazione chiusa, o None."""
        pos = self.pos
        if self.stop and pos and self.guadagno(adesso) < -self.stop * self.vol: self.bloccato, pos = pos, 0
        if self.bloccato * s < ENTRA: self.bloccato = 0         # dopo uno stop, dallo stesso lato si rientra solo
        n = 1 if s > ENTRA else -1 if s < -ENTRA else 0 if pos * s < -ESCI else pos
        if self.bloccato and n == self.bloccato: n = 0          # quando il segnale forte finisce e poi ne arriva un altro
        if n == self.pos: return None
        chiusa = self.guadagno(p) if self.pos else None
        self.pos = n
        if n: self.e, self.prezzo, self.vol = e, p, vol
        return chiusa

    def chiudi(self, p):
        g = self.guadagno(p) if self.pos else None; self.pos = self.bloccato = 0
        return g


class Ricontrollo:
    def __init__(self, cartella=None):
        self.file, self.memoria = (os.path.join(cartella, n) if cartella else None for n in ("ricontrollo.csv", "ricontrollo.json"))
        self.conti, self.modello = {}, None                     # conti per modello; modello che sta guidando
        self.aperte, self.segnato = [], None                   # segnato: ultimo prezzo visto
        self.P = dict(forte=Posizione(), protetta=Posizione(STOP))
        self.altre = {}                                         # "forte" con regole di altre versioni: si conserva
        self.ultimo, self.attesa = None, None                   # ultimo controllo; decisione che aspetta il prezzo
        self.prova = json.load(open(PROVA))["conferma"]["centesimi_su_100_euro"]
        aggiungi_colonne(self.file, COLONNE[-2:], lambda q: dict(modello="1m-v2", regole="r1"))
        if self.file and os.path.exists(self.file):
            with open(self.file, newline="") as h:
                for v in csv.DictReader(h):
                    if v["regole"] != VERSIONE: continue
                    try: b = {r: float(v[f"{r}_bps"]) for r in REGOLE}
                    except (TypeError, ValueError): continue    # riga troncata da uno spegnimento
                    self.modello = v["modello"]; self._conta(self.modello, b)
        if self.memoria and os.path.exists(self.memoria):
            with open(self.memoria) as h: d = json.load(h)
            if "ordini" in d: d = {"1m-v2": {"r1": d}}          # file nato prima della separazione per modello
            self.altre = {m: {v: q for v, q in k.items() if v != VERSIONE} for m, k in d.items()}
            for m, k in d.items():
                if VERSIONE not in k: continue
                q = dict(k[VERSIONE]); self._di(m)["protetta"] = q.pop("protetta", dict(bps=0.0, ordini=0))
                q["ordini"] += q["ordini"] % 2; self._di(m)["forte"] = q      # prima si salvava anche l'ingresso da solo

    def _di(self, modello):
        return self.conti.setdefault(modello, dict(n=0, somma={r: 0.0 for r in REGOLE}, **{k: dict(bps=0.0, ordini=0) for k in CONTINUE}))

    n = property(lambda self: self._di(self.modello)["n"])
    somma = property(lambda self: self._di(self.modello)["somma"])
    pos = property(lambda self: self.P["forte"].pos)

    def _chiusa(self, regola, g):
        """Un'operazione chiusa: due ordini e il suo guadagno, sul conto del modello che sta guidando."""
        if g is None: return
        c = self._di(self.modello)[regola]; c["bps"] += g; c["ordini"] += 2

    def _conta(self, modello, b):
        c = self._di(modello); c["n"] += 1
        for r in REGOLE: c["somma"][r] += b[r]

    def _cambia(self, modello, p):
        """Guida un altro modello: "forte" e "protetta" chiudono sul conto del vecchio e ripartono da zero sul nuovo."""
        if self.modello is not None:
            for k, q in self.P.items(): self._chiusa(k, q.chiudi(p))
        elif None in self.conti:                                # controlli fatti prima del primo minuto: sono suoi
            prima, c = self.conti.pop(None), self._di(modello)
            for r in CONTINUE:
                for k in prima[r]: c[r][k] += prima[r][k]
        self.modello = modello

    def segnale(self, e, s, nuovo=False, modello=None, vol=float("inf")):
        """Punteggio con i dati fino al secondo e. nuovo: e' lo scoccare del minuto, si apre un'operazione.
        vol: movimento tipico di un minuto, in punti base."""
        if self.ultimo is not None and e - self.ultimo > BUCO: self._interrompi()
        self.ultimo, self.attesa = e, (e, s, nuovo, modello, vol)

    def esegui(self, prezzo):
        """prezzo(secondo): da chiamare quando il secondo dopo la decisione e' chiuso."""
        (e, s, nuovo, modello, vol), self.attesa = self.attesa, None; p = prezzo(e + 1)
        if nuovo and modello != self.modello: self._cambia(modello, p)
        for o in self.aperte:
            eta, contro = e - o["e"], -s if o["su"] else s
            if eta >= MINUTO:
                fine = prezzo(o["e"] + MINUTO + 1)
                self._chiudi(o, "aspetta", fine, MINUTO); self._chiudi(o, "chiudi", fine, MINUTO)
                if contro > 0 or eta >= MASSIMO: self._chiudi(o, "corre", p, eta)
            elif contro > GIRATA: self._chiudi(o, "chiudi", p, eta)
        for o in [o for o in self.aperte if "corre_bps" in o]: self._finita(o)
        if nuovo: self.aperte.append(dict(e=e, su=s > 0, prezzo=p, modello=modello, regole=VERSIONE))
        self.segnato = p
        for k, q in self.P.items(): self._chiusa(k, q.decidi(e, s, prezzo(e), p, vol))
        if nuovo and self.memoria:
            self._di(self.modello); d = {m: dict(self.altre.get(m, {})) for m in {**self.altre, **self.conti}}
            for m, c in self.conti.items(): d[m][VERSIONE] = dict(c["forte"], protetta=dict(c["protetta"]))
            q = d[self.modello][VERSIONE]                       # se il programma si ferma, l'aperta vale chiusa a questo prezzo
            for k, o in ((q, self.P["forte"]), (q["protetta"], self.P["protetta"])):
                if o.pos: k["bps"] += o.guadagno(p); k["ordini"] += 2
            with open(self.memoria + ".tmp", "w") as h: json.dump(d, h)
            os.replace(self.memoria + ".tmp", self.memoria)

    def _chiudi(self, o, regola, p, eta):
        if f"{regola}_bps" in o: return
        o[f"{regola}_bps"] = (1 if o["su"] else -1) * (p / o["prezzo"] - 1) * 1e4; o[f"{regola}_sec"] = eta

    def _finita(self, o):
        self.aperte.remove(o); self._conta(o["modello"], {r: o[f"{r}_bps"] for r in REGOLE})
        if self.file:
            nuovo = not os.path.exists(self.file)
            with open(self.file, "a", newline="") as h:
                w = csv.DictWriter(h, COLONNE, extrasaction="ignore")
                if nuovo: w.writeheader()
                w.writerow(dict(o, su=int(o["su"])))

    def _interrompi(self):
        """Buco nei dati: le operazioni aperte non sono giudicabili, "forte" e "protetta" chiudono all'ultimo prezzo noto."""
        for k, q in self.P.items(): self._chiusa(k, q.chiudi(self.segnato))
        self.aperte, self.segnato, self.attesa = [], None, None

    def stato(self):
        o = self.aperte[-1] if self.aperte else None; c = self._di(self.modello)
        vivo = {r: dict(cent=self.somma[r] / self.n if self.n else None, n=self.n) for r in REGOLE}
        for k, q in self.P.items():
            n = c[k]["ordini"] // 2
            vivo[k] = dict(cent=c[k]["bps"] / n if n else None, n=n, aperta=dict(su=q.pos > 0, e=q.e, cent=q.guadagno(self.segnato)) if q.pos else None)
        return dict(regole=VERSIONE, modello=self.modello, vivo=vivo, prova=self.prova,
                    adesso=o and dict(e=o["e"], su=o["su"], eta=self.ultimo - o["e"], chiusa=o.get("chiudi_sec")))
