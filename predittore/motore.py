"""Motore dal vivo: riceve una riga al secondo per moneta, prevede allo scoccare del minuto.

Tempi (gli stessi della simulazione), con e = secondo che chiude il minuto (:59):
  e      chiuso -> previsione
  e + 1  chiuso -> prezzo di ingresso (un secondo di ritardo realistico)
  e + 61 chiuso -> prezzo di uscita, la previsione viene verificata
Una previsione non pronta prima che arrivi il secondo e+1 e' "in ritardo" e non conta.
Tutto si basa sull'ora della borsa, quindi un orologio del PC sbagliato non crea errori.
"""
import csv, json, os, time
import numpy as np
from . import lente
from .confronto import volatilita
from .features import SYMBOLS, LOOKBACK, compute
from .portafoglio import Strategie
from .ricontrollo import PASSO
from .usdc import USDC
from .versioni import Prestazioni, aggiungi_colonne

RIF = "BTCUSDT"
STORIA_RIF = 3 * 3600 + 120   # secondi di prezzo tenuti per il grafico a 60 minuti


class Motore:
    def __init__(self, modello, cartella=None, orizzonti=(), confronto=None, rapido=None, ricontrollo=None, lighter=None, selezione=None, tendenza=None, lente=()):
        self.m, self.dir, self.orizzonti = modello, cartella, orizzonti   # orizzonti: 15 e 60 minuti
        self.confronto, self.rapido = confronto, rapido   # semaforo e modelli con/senza USDC; prova di ingresso immediato
        self.ricontrollo, self.passo = ricontrollo, 0     # controlli ogni 5 secondi; ultimo gia' fatto
        self.selezione = selezione
        self.lente = lente                                # le regole lente di paragone, stesso discorso
        self.tendenza = tendenza                          # una decisione al giorno, con prezzi suoi: il motore la mostra soltanto
        self.lighter = lighter                            # regole su un'altra borsa, mai necessarie al resto; ogni 5 s solo con ricontrollo
        if confronto: self.m = confronto.m                # guida il modello con USDC
        self.nome = "usdc" if confronto else "base"
        self.righe = {s: {} for s in SYMBOLS + [USDC]}
        self.ultimo = {s: 0 for s in SYMBOLS + [USDC]}
        self.pronto = False
        self.fatto = 0            # ultimo minuto gia' previsto
        self.attesa = None        # previsione che aspetta il prezzo di ingresso
        self.aperta = None        # previsione che aspetta la verifica
        self.S = Strategie(self.m.cfg)
        self.storia, self.curva, self.prezzo0 = [], [], None
        self.conta = dict(tutte=[0, 0], alta=[0, 0], pari=0, scartate=0)
        if cartella:
            os.makedirs(cartella, exist_ok=True); self._versioni_mancanti(); self._riprendi()
        self._prestazioni()

    # ---- versioni dei modelli
    def _file(self, nome): return os.path.join(self.dir, nome) if self.dir else None

    def _versioni_mancanti(self):
        """Previsioni salvate prima delle versioni: ha guidato USDC solo se il punteggio e' il suo in confronto.csv."""
        usdc = {}
        if os.path.exists(self._file("confronto.csv")):
            with open(self._file("confronto.csv"), newline="") as h: usdc = {q["e"]: q["s_usdc"] for q in csv.DictReader(h)}
        self._chi = lambda q: "1m-v2" if str(q["s"]) == usdc.get(str(q["e"])) else "1m-v1"
        f = self._file("previsioni.csv")
        if os.path.exists(f):
            with open(f, newline="") as h: ordine = sorted({*next(csv.reader(h), []), "modello"})
            aggiungi_colonne(f, ["modello"], lambda q: dict(modello=self._chi(q)), ordine)

    def _prestazioni(self):
        c = self.confronto
        self.prestazioni = p = Prestazioni([self.m.id] + [o.m.id for o in self.orizzonti], ([c.senza.id] if c else []) + ([self.lighter.m.id] if self.lighter else []))
        if self.selezione:
            p.a_confronto.append(self.selezione.id)
            self.selezione.prestazioni = p
            self.selezione.rileggi()
        for o in self.orizzonti: o.prestazioni = p
        if self.lighter: self.lighter.prestazioni = p
        if not self.dir: return
        p.rileggi(self._file("previsioni.csv")); guida = {}
        if os.path.exists(self._file("previsioni.csv")):
            with open(self._file("previsioni.csv"), newline="") as h: guida = {q["e"]: q["modello"] for q in csv.DictReader(h)}
        p.rileggi(self._file("confronto.csv"), (("modello_attuale", "s_attuale"), ("modello_usdc", "s_usdc")), lambda q, m: guida.get(q["e"]) == m)
        for o in self.orizzonti: p.rileggi(self._file(f"previsioni_{o.min}.csv"))
        if self.lighter: p.rileggi(self.lighter.file_prev)

    # ---- dati in arrivo
    def ricevi(self, sym, sec, riga):
        self.righe[sym][sec] = riga
        self.ultimo[sym] = max(self.ultimo[sym], sec)
        if not self.pronto: return
        b = self.ultimo[RIF]
        if sym == RIF and self.selezione:
            self.selezione.prezzo(sec, float(riga[0]))
        if sym == RIF and self.attesa and b > self.attesa["e"]: self._ingresso()
        c = self.ricontrollo
        if sym == RIF and c and c.attesa and b > c.attesa[0]: c.esegui(self._prezzo)
        tutte = min(v for v in self.ultimo.values() if v); e = (tutte + 1) // 60 * 60 - 1
        if e > self.fatto: self._prevedi(e)
        self._ricontrolla(tutte)

    def forza(self):
        """Chiamata se una moneta tarda: usa il suo ultimo prezzo noto."""
        e = (self.ultimo[RIF] + 1) // 60 * 60 - 1
        if self.pronto and e > self.fatto: self._prevedi(e)
        if self.pronto: self._ricontrolla(self.ultimo[RIF])

    def avvia(self):
        if self.selezione: self.selezione.interrompi()
        self.pronto = True
        self.fatto = (self.ultimo[RIF] + 1) // 60 * 60 - 1   # si parte dal prossimo minuto
        self.passo = (self.ultimo[RIF] + 1) // PASSO * PASSO - 1

    def _matrice(self, sym, e):
        R = self.righe[sym]; a = e - LOOKBACK + 1
        prima = [k for k in R if k <= a]
        if not prima: raise ValueError(f"storia insufficiente per {sym}")
        c = R[max(prima)][0]
        out = np.zeros((LOOKBACK, 5))
        for j in range(LOOKBACK):
            r = R.get(a + j)
            if r is not None: out[j] = r; c = r[0]
            else: out[j, 0] = c
        return out

    def _prevedi(self, e):
        self.fatto = e; t0 = time.perf_counter()
        try:
            M = {s: self._matrice(s, e) for s in SYMBOLS}; X = compute(M, [LOOKBACK - 1], [e])
        except ValueError:
            self.conta["scartate"] += 1; return
        usdc = self._usdc(e) if self.confronto or self.selezione or self.lighter else None
        m, s = self.confronto.prevedi(e, X, M[RIF], usdc) if self.confronto else (self.m, float(self.m.punteggio(X)[0]))
        acc, bps = m.fiducia(s)
        tardi = self.ultimo[RIF] > e
        if self.selezione:
            completa = all(e in self.righe[s] for s in SYMBOLS + [USDC])
            self.selezione.prevedi(e, X, M[RIF], usdc if completa else None, tardi)
        self.attesa = dict(e=e, s=s, su=s > 0, fiducia=acc, bps=bps, alta=abs(s) >= m.cfg["soglia_alta"],
                           tardi=tardi, modello=m.id, calcolo_ms=round((time.perf_counter() - t0) * 1e3, 1))
        for o in self.orizzonti: o.prevedi(X, e, tardi)
        if self.ricontrollo and not tardi: self.ricontrollo.segnale(e, s, nuovo=True, modello=m.id, vol=float(volatilita(X)[0]))
        if tardi: self._ingresso()
        if self.lighter: self.lighter.controlla(e, X, M[RIF], usdc)
        for nome, R in self.righe.items():
            for k in [k for k in R if k < e - (STORIA_RIF if nome == RIF else LOOKBACK + 120)]: del R[k]

    def _ricontrolla(self, sec):
        """Ogni 5 secondi rifa' la previsione a 1 minuto. Allo scoccare del minuto l'ha gia' fatta _prevedi."""
        e = (sec + 1) // PASSO * PASSO - 1
        if not self.ricontrollo or e <= self.passo: return
        self.passo = e
        if self.ultimo[RIF] > e or (e + 1) % 60 == 0: return      # in ritardo: si decide al prossimo controllo
        try: M = {s: self._matrice(s, e) for s in SYMBOLS}; X = compute(M, [LOOKBACK - 1], [e])
        except ValueError: return
        if self.lighter: self.lighter.controlla(e, X, M[RIF], self._usdc(e))
        s = self.confronto.punteggio(X, M[RIF], self._usdc(e)) if self.confronto else float(self.m.punteggio(X)[0])
        self.ricontrollo.segnale(e, s, vol=float(volatilita(X)[0]))

    def _usdc(self, e):
        if self.ultimo[USDC] < e - 30: return None      # mercato fermo o assente: guida il modello senza USDC
        try: return self._matrice(USDC, e)
        except ValueError: return None

    def _prezzo(self, sec):
        R = self.righe[RIF]
        while sec not in R: sec -= 1
        return float(R[sec][0])

    def _prezzo_o_niente(self, sec):
        """Per le scadenze lunghe: tollera pochi secondi mancanti, non un buco di connessione."""
        return next((float(self.righe[RIF][k][0]) for k in range(sec, sec - 6, -1) if k in self.righe[RIF]), None)

    def _ingresso(self):
        n, self.attesa = self.attesa, None
        p = self._prezzo(n["e"] + 1); n["prezzo"] = p
        v = self.aperta
        if v:
            r = p / v["prezzo"] - 1
            self.S.minuto(r)
            contigua = n["e"] - v["e"] == 60
            v["uscita"], v["mossa_bps"] = p, r * 1e4
            if v["tardi"] or not contigua: v["esito"] = "scartata"; self.conta["scartate"] += 1
            elif r == 0: v["esito"] = "pari"; self.conta["pari"] += 1
            else:
                ok = (r > 0) == v["su"]; v["esito"] = "giusta" if ok else "sbagliata"
                for k in ["tutte"] + ["alta"] * v["alta"]:
                    self.conta[k][0] += ok; self.conta[k][1] += 1
            self.storia = (self.storia + [v])[-1440:]
            valida = v["esito"] in ("giusta", "sbagliata")
            if valida: self.prestazioni.aggiungi(v["modello"], v["e"], v["s"], v["mossa_bps"], v["alta"])
            q = self.confronto.verifica(v) if self.confronto else None
            if q:
                m, k = self.confronto.a_confronto(v["modello"])
                self.prestazioni.aggiungi(m.id, v["e"], q[k], v["mossa_bps"], abs(q[k]) >= m.cfg["soglia_alta"])
            if self.rapido: self.rapido.verifica(v)
        if self.prezzo0 is None: self.prezzo0 = p
        self.S.decidi(n["s"], n["bps"], n["alta"])
        self.curva = (self.curva + [[n["e"] + 1] + [q.valore for q in self.S.p.values()] + [100 * p / self.prezzo0]])[-10080:]
        self.aperta = n
        if self.dir: self._salva(v)
        for o in self.orizzonti: o.ingresso(self._prezzo_o_niente)

    # ---- memoria su disco
    def _salva(self, v):
        if v:
            f = os.path.join(self.dir, "previsioni.csv"); nuovo = not os.path.exists(f)
            with open(f, "a", newline="") as h:
                w = csv.DictWriter(h, sorted(v));
                if nuovo: w.writeheader()
                w.writerow(v)
        d = dict(modello=self.nome, storia=self.storia[-300:], curva=self.curva, conta=self.conta, prezzo0=self.prezzo0,
                 ema=self.S.ema, var=self.S.var, p={k: [q.valore, q.ordini] for k, q in self.S.p.items()})
        f = os.path.join(self.dir, "stato.json")
        with open(f + ".tmp", "w") as h: json.dump(d, h)
        os.replace(f + ".tmp", f)

    def _riprendi(self):
        f = os.path.join(self.dir, "stato.json")
        if not os.path.exists(f): return
        d = json.load(open(f))
        self.storia, self.curva, self.conta, self.prezzo0 = d["storia"], d["curva"], d["conta"], d["prezzo0"]
        for v in self.storia: v.setdefault("modello", self._chi(v))
        if d.get("modello", "base") != self.nome:       # la precisione dal vivo riparte: riguarda il modello che guida
            self.conta = dict(tutte=[0, 0], alta=[0, 0], pari=0, scartate=0)
        self.S.ema, self.S.var = d["ema"], d["var"]
        nuove = [i for i, k in enumerate(self.S.p) if k not in d["p"]]      # regole nate dopo: 100 euro e grafico piatto fino a qui
        for r in self.curva:
            for i in nuove: r.insert(i + 1, 100.0)
        for k, (v, o) in d["p"].items(): self.S.p[k].valore, self.S.p[k].ordini = v, o  # si riparte senza posizioni

    def stato(self):
        R = self.righe[RIF]; b = self.ultimo[RIF]
        return dict(ora=b, pronto=self.pronto, prezzo=R[b][0] if b in R else None,
                    prezzi=[[k, R[k][0]] for k in range(b - 1800, b + 1, 5) if k in R],
                    prezzi_lunghi=[[k, R[k][0]] for k in range(b - 10800, b + 1, 20) if k in R],
                    lunghi=[o.stato() for o in self.orizzonti], prova=self.m.cfg.get("prova"),
                    calma=self.confronto.stato() if self.confronto else None,
                    rapido=self.rapido.stato() if self.rapido else None,
                    modelli=self.prestazioni.stato(),
                    selezione=self.selezione.stato() if self.selezione else None,
                    ricontrollo=self.ricontrollo.stato() if self.ricontrollo else None,
                    lighter=self.lighter.stato() if self.lighter else None,
                    tendenza=self.tendenza.stato() if self.tendenza else None, lente=lente.stato(self.lente),
                    attuale=self.attesa or self.aperta, storia=self.storia[-60:], conta=self.conta,
                    nomi=dict(self.S.NOMI, compra_e_tieni="Compra Bitcoin e tieni"),
                    ordini={k: q.ordini for k, q in self.S.p.items()},
                    curva=self.curva[::max(1, len(self.curva) // 600)] + self.curva[-1:])
