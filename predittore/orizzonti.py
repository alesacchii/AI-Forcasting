"""Previsioni piu' lunghe (15 e 60 minuti), in parallelo a quella a 1 minuto.

Ogni minuto si prevede dove sara' il prezzo tra `minuti` minuti; a scadenza la previsione viene
verificata. Le previsioni quindi si sovrappongono: 15 di fila a 15 minuti raccontano quasi la
stessa storia, percio' si riporta anche quante sono davvero indipendenti.
Il portafoglio invece decide solo a ogni scadenza dell'orologio (:00 :15 :30 :45, oppure :00).
Tempi come per 1 minuto: ingresso un secondo dopo la previsione, uscita `minuti` dopo l'ingresso.
"""
import csv, json, os
from .modello import DIR, Modello
from .portafoglio import RegoleLunghe
from .versioni import aggiungi_colonne

MINUTI = (15, 60)


class Orizzonte:
    def __init__(self, minuti, modello, cartella=None):
        self.min, self.sec, self.m, self.dir = minuti, minuti * 60, modello, cartella
        self.S = RegoleLunghe()
        self.attesa = None        # aspetta il prezzo di ingresso
        self.aperte = []          # aspettano la scadenza, dalla piu' vecchia
        self.storia, self.curva = [], []
        self.conta = dict(tutte=[0, 0], alta=[0, 0], pari=0, scartate=0)
        self.prestazioni = None   # conti per versione, condivisi con il motore
        if cartella: self._riprendi()

    def prevedi(self, X, e, tardi):
        s = float(self.m.punteggio(X)[0]); acc, bps = self.m.fiducia(s)
        self.attesa = dict(e=e, s=s, su=s > 0, fiducia=acc, bps=bps, alta=abs(s) >= self.m.cfg["soglia_alta"], tardi=tardi, modello=self.m.id)

    def ingresso(self, prezzo_a):
        """prezzo_a(sec) -> prezzo di chiusura di quel secondo, o None se quel dato manca."""
        n, self.attesa = self.attesa, None
        if n is None: return
        p = prezzo_a(n["e"] + 1); chiuse = []
        while self.aperte and self.aperte[0]["e"] + self.sec <= n["e"]:
            v = self.aperte.pop(0); u = prezzo_a(v["e"] + self.sec + 1)
            if u is None: v["esito"] = "scartata"; self.conta["scartate"] += 1
            else:
                r = u / v["prezzo"] - 1; v["uscita"], v["mossa_bps"] = u, r * 1e4
                if r == 0: v["esito"] = "pari"; self.conta["pari"] += 1
                else:
                    ok = (r > 0) == v["su"]; v["esito"] = "giusta" if ok else "sbagliata"
                    for k in ["tutte"] + ["alta"] * v["alta"]:
                        self.conta[k][0] += ok; self.conta[k][1] += 1
                    if self.prestazioni: self.prestazioni.aggiungi(v["modello"], v["e"], v["s"], v["mossa_bps"], v["alta"])
            chiuse.append(v)
        self.storia = (self.storia + chiuse)[-1440:]
        if n["tardi"] or p is None: self.conta["scartate"] += 1
        else:
            n["prezzo"] = p; self.aperte.append(n)
            if (n["e"] + 1) % self.sec == 0: self.S.scadenza(p, n["su"], n["alta"], n["bps"])
        if p is not None: self.curva = (self.curva + [[n["e"] + 1] + self.S.valori(p)])[-10080:]
        if self.dir: self._salva(chiuse)

    # ---- memoria su disco
    def _file(self, nome): return os.path.join(self.dir, nome)

    def _salva(self, chiuse):
        if chiuse:
            f = self._file(f"previsioni_{self.min}.csv"); nuovo = not os.path.exists(f)
            with open(f, "a", newline="") as h:
                w = csv.DictWriter(h, ["e", "su", "s", "fiducia", "bps", "alta", "tardi", "prezzo", "uscita", "mossa_bps", "esito", "modello"])
                if nuovo: w.writeheader()
                w.writerows(chiuse)
        d = dict(aperte=self.aperte, storia=self.storia[-300:], curva=self.curva, conta=self.conta, p=self.S.salva())
        f = self._file(f"stato_{self.min}.json")
        with open(f + ".tmp", "w") as h: json.dump(d, h)
        os.replace(f + ".tmp", f)

    def _riprendi(self):
        prima = f"{self.min}m-v1"     # l'unica versione esistita prima che si segnasse
        aggiungi_colonne(self._file(f"previsioni_{self.min}.csv"), ["modello"], lambda q: dict(modello=prima))
        f = self._file(f"stato_{self.min}.json")
        if not os.path.exists(f): return
        d = json.load(open(f))
        self.aperte, self.storia, self.curva, self.conta = d["aperte"], d["storia"], d["curva"], d["conta"]
        for v in self.aperte + self.storia: v.setdefault("modello", prima)
        self.S.riprendi(d["p"])   # si riparte senza posizioni; le previsioni aperte restano verificabili

    def stato(self):
        passo = max(1, self.min // 12)      # sul grafico: una previsione ogni 5 minuti per i 60
        return dict(minuti=self.min, attuale=self.attesa or (self.aperte[-1] if self.aperte else None),
                    storia=self.storia[-15:],
                    segni=[{k: v.get(k) for k in ("e", "su", "prezzo", "esito", "alta")} for v in self.storia[-180:] + self.aperte
                           if "prezzo" in v and (v["e"] + 1) // 60 % passo == 0],
                    conta=self.conta, prova=self.m.cfg.get("prova"), nomi=self.S.NOMI, ordini=self.S.ordini(),
                    curva=self.curva[::max(1, len(self.curva) // 600)] + self.curva[-1:])


def carica(cartella=None):
    return [Orizzonte(k, Modello(os.path.join(DIR, str(k))), cartella) for k in MINUTI]
