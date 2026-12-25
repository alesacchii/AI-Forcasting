"""Tendenza giornaliera su Bitcoin ed Ethereum: 100 euro virtuali, una decisione al giorno. Nessun ordine reale.

Se una moneta sale da settimane la compra, se scende scommette sul ribasso, con meno soldi quando il mercato e' agitato.
Alla chiusura del giorno (mezzanotte UTC):
  tendenza      media dei segni dei rendimenti a 7, 14, 28 e 56 giorni, da -1 a +1
  peso          tendenza / volatilita' annua a 30 giorni / 2 monete
  portafoglio   tutto moltiplicato perche' la volatilita' annua prevista sia il 20%, al massimo per 3
Gli ordini sotto i 10 non si fanno, perche' le borse li rifiutano: con 100 euro conta.
Costi: 0,08% per ordine e, dal vivo, gli interessi orari dei contratti (funding) pubblicati da Lighter.
Regola fissata il 24/12/2026: non va ritoccata guardando i risultati dal vivo (risultati/prova_tendenza.json).
Se il programma e' spento a mezzanotte la posizione resta com'e' e la decisione si prende alla riaccensione, al prezzo di quel
momento: e' quello che succederebbe con soldi veri. L'ora e' quella della borsa, non del PC.
"""
import asyncio, csv, json, os, urllib.request
import numpy as np

MONETE = {"BTCUSDT": 1, "ETHUSDT": 0}                # simbolo su Binance: numero del mercato su Lighter
VERSIONE = "t1"      # da cambiare insieme alla regola: i risultati di regole diverse non si mescolano
GIORNI, VOL, VOL_TOTALE, OBIETTIVO, MASSIMO, COSTO, MINIMO = (7, 14, 28, 56), 30, 60, .20, 3, 8e-4, 10
SERVONO, OGNI = max(GIORNI) + VOL_TOTALE + 2, 60     # giorni di storia; secondi tra due letture del prezzo
GIORNO, ORA = 86400, 3600
CANDELE = "https://data-api.binance.vision/api/v3/klines?symbol={}&interval=1d&limit={}"
INTERESSI = "https://mainnet.zklighter.elliot.ai/api/v1/fundings?market_id={}&resolution=1h&start_timestamp={}&end_timestamp={}&count_back=0"
COLONNE = ["ora", "giorno", "ritardo_ore", "valore", "costo", "interessi"] + [f"{c}_{s}" for s in MONETE for c in ("tendenza", "peso", "euro", "prezzo")] + ["regola"]
PROVA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "risultati", "prova_tendenza.json")


def pesi(C, giorni=GIORNI, massimo=MASSIMO):
    """C: chiusure [giorni, monete], l'ultima e' il giorno appena finito. Restituisce tendenze e pesi (1 = tutto il capitale) da tenere il giorno dopo."""
    C = np.asarray(C, float)
    if len(C) < max(giorni) + VOL_TOTALE + 2: raise ValueError("storia troppo corta")
    R, n = C[1:] / C[:-1] - 1, VOL_TOTALE + 1
    T = np.stack([np.mean([np.sign(C[i] / C[i - k] - 1) for k in giorni], 0) for i in range(len(C) - n, len(C))])
    V = np.stack([R[i - VOL:i].std(0, ddof=1) for i in range(len(C) - n, len(C))]) * 365 ** .5
    W = T / np.maximum(V, 1e-9) / C.shape[1]
    v = (W[:-1] * R[-VOL_TOTALE:]).sum(1).std(ddof=1) * 365 ** .5      # quanto avrebbe oscillato la regola negli ultimi 60 giorni
    return T[-1], W[-1] * min(massimo, OBIETTIVO / max(v, 1e-9))


class Conto:
    """Capitale e contratti posseduti. Gli interessi si pagano sui contratti, non sul valore iniziale."""
    def __init__(self, valore=100.0, n=len(MONETE)):
        self.valore, self.unita, self.prezzi = valore, np.zeros(n), None

    def adesso(self, prezzi):
        return self.valore if self.prezzi is None else self.valore + float(self.unita @ (np.asarray(prezzi, float) - self.prezzi))

    def porta(self, pesi_, prezzi):
        """Porta le posizioni ai pesi richiesti, saltando gli ordini troppo piccoli, e restituisce il costo."""
        p = np.asarray(prezzi, float); self.valore = max(0.0, self.adesso(p)); u = np.asarray(pesi_) * self.valore / p
        u = np.where(np.abs(u - self.unita) * p >= MINIMO, u, self.unita)
        costo = float(np.abs(u - self.unita) @ p) * COSTO
        self.valore, self.unita, self.prezzi = max(0.0, self.valore - costo), u, p
        return costo


def _leggi(u):
    with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=15) as r: return json.load(r)


def candele(giorni):
    """Giorno in corso, chiusure dei giorni finiti {giorno: [prezzi]} e prezzi di adesso."""
    Q = [_leggi(CANDELE.format(s, giorni + 1)) for s in MONETE]
    oggi = min(q[-1][0] for q in Q) // 1000 // GIORNO; D = [{k[0] // 1000 // GIORNO: float(k[4]) for k in q} for q in Q]
    return oggi, {g: [d[g] for d in D] for g in D[0] if g < oggi and all(g in d for d in D)}, [float(q[-1][4]) for q in Q]


def interessi(da, a):
    """Per ogni ora in (da, a]: dollari pagati da un contratto al rialzo, uno per moneta. Negativi se li incassa."""
    D = []
    for m in MONETE.values():
        d = {}
        for x in range(da, a, 500 * ORA):
            for f in _leggi(INTERESSI.format(m, x, min(a, x + 500 * ORA)))["fundings"]:
                d[int(f["timestamp"])] = abs(float(f["value"])) * (1 if f["direction"] == "long" else -1)
        D.append(d)
    return {t: [d[t] for d in D] for t in D[0] if da < t <= a and all(t in d for d in D)}


class Tendenza:
    def __init__(self, cartella=None, con_interessi=True, candele=candele, interessi=interessi, nome="tendenza", regola=VERSIONE, pesi=pesi, servono=SERVONO):
        self.regola, self.pesi, self.servono = regola, pesi, servono      # le altre regole lente (lente.py) cambiano solo questi e il nome dei file
        self.f, self.csv = (os.path.join(cartella, nome + e) if cartella else None for e in (".json", ".csv"))
        self.candele, self.interessi = candele, interessi if con_interessi else None
        self.c, self.giorno, self.inizio, self.prezzi, self.tendenza, self.errore = Conto(), None, None, None, None, None
        self.tratti, self.pagati, self.pagato_fino = [], 0.0, None      # tratti: [da quando, contratti], per gli interessi arrivati tardi
        self.righe = []
        if self.f and os.path.exists(self.f):
            with open(self.f) as h: d = json.load(h)
            if d["regola"] == self.regola:
                self.c.valore, self.c.unita, self.c.prezzi = d["valore"], np.array(d["unita"]), np.array(d["prezzi"])
                for k in ("giorno", "inizio", "tendenza", "tratti", "pagati", "pagato_fino", "righe"): setattr(self, k, d[k])

    def passo(self, ora):
        """Una lettura: aggiorna il valore e, se e' finito un giorno, decide. ora: secondi unix."""
        oggi, _, p = self.candele(1); self.prezzi = p
        ora = max(oggi * GIORNO, min(int(ora), (oggi + 1) * GIORNO - 1))      # il giorno lo dice la borsa, l'ora del PC serve solo dentro il giorno
        if self.giorno is not None and self.giorno >= oggi - 1: return
        oggi, C, p = self.candele(self.servono); G = range(oggi - self.servono, oggi)
        if any(g not in C for g in G): raise ValueError("mancano giorni nella storia dei prezzi")
        T, W = self.pesi([C[g] for g in G]); prima = self.pagati
        self._paga(ora); costo = self.c.porta(W, p)
        self.prezzi, self.tendenza, self.giorno = p, [float(x) for x in T], oggi - 1
        if self.inizio is None: self.inizio, self.pagato_fino = dict(ora=ora, prezzi=p), ora // ORA * ORA
        self.tratti.append([ora, self.c.unita.tolist()])
        r = dict(ora=ora, giorno=oggi - 1, ritardo_ore=round((ora - oggi * GIORNO) / ORA, 2), valore=self.c.valore, costo=costo, interessi=self.pagati - prima, regola=self.regola)
        for i, s in enumerate(MONETE): r |= {f"tendenza_{s}": self.tendenza[i], f"peso_{s}": float(W[i]), f"euro_{s}": float(self.c.unita[i] * p[i]), f"prezzo_{s}": p[i]}
        self.righe = (self.righe + [r])[-30:]; self._salva(r)

    def _paga(self, ora):
        """Interessi delle ore passate, sui contratti posseduti in quel momento. Se Lighter non risponde si pagano la volta dopo."""
        a = ora // ORA * ORA
        if not self.interessi or not self.tratti or a <= self.pagato_fino: return
        try: F = self.interessi(self.pagato_fino, a)
        except (OSError, ValueError, KeyError): return
        for t in sorted(F):
            u = next((u for da, u in reversed(self.tratti) if da < t), None)
            if u is None: continue
            x = float(np.dot(u, F[t])); self.c.valore -= x; self.pagati += x
        if F:
            self.pagato_fino = max(F); k = max((i for i, (da, _) in enumerate(self.tratti) if da < self.pagato_fino + ORA), default=0); self.tratti = self.tratti[k:]

    def _salva(self, r):
        if not self.f: return
        d = dict(regola=self.regola, valore=self.c.valore, unita=self.c.unita.tolist(), prezzi=self.c.prezzi.tolist())
        d |= {k: getattr(self, k) for k in ("giorno", "inizio", "tendenza", "tratti", "pagati", "pagato_fino", "righe")}
        with open(self.f + ".tmp", "w") as h: json.dump(d, h)
        os.replace(self.f + ".tmp", self.f); nuovo = not os.path.exists(self.csv)
        with open(self.csv, "a", newline="") as h:
            w = csv.DictWriter(h, COLONNE)
            if nuovo: w.writeheader()
            w.writerow(r)

    async def segui(self, orologio):
        """Non finisce mai. Un errore qui non ferma il resto: si riprova al minuto dopo."""
        while True:
            try: await asyncio.to_thread(self.passo, orologio()); self.errore = None
            except asyncio.CancelledError: raise
            except Exception as err: self.errore = f"{type(err).__name__}: {err}"
            await asyncio.sleep(OGNI)

    def stato(self):
        p, prova = self.prezzi, None
        if os.path.exists(PROVA):
            with open(PROVA) as h: prova = json.load(h)
        d = dict(regola=self.regola, errore=self.errore, prova=prova, righe=self.righe[-7:], inizio=self.inizio and self.inizio["ora"])
        if self.inizio is None or p is None: return d
        return d | dict(valore=self.c.adesso(p), interessi=self.pagati, conta_interessi=bool(self.interessi), prossima=(self.giorno + 2) * GIORNO,
                        tieni=100 * float(np.mean([a / b for a, b in zip(p, self.inizio["prezzi"])])),
                        monete=[dict(nome=s[:3], euro=float(u * x), tendenza=t) for s, u, x, t in zip(MONETE, self.c.unita, p, self.tendenza)])
