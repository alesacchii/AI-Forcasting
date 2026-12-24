"""Tre regole con soldi virtuali sui prezzi dal vivo di Lighter, una borsa senza commissioni. Nessun ordine reale.

Un modello a parte (modello/lighter) stima ogni 5 secondi quanto si muovera' il prezzo su Lighter, in punti base.
Le regole comprano o vendono solo se il movimento atteso supera la soglia, e tengono la posizione finche' il segnale
non si gira; a mezzanotte UTC chiudono, come nella prova. Le soglie sono state fissate PRIMA della prova finale:
non vanno ritoccate guardando i risultati dal vivo (risultati/prova_lighter.json).
Prezzo eseguito: l'ultimo acquisto (o vendita) di altri 0,6 secondi dopo la decisione, quindi con la differenza tra
prezzo di acquisto e di vendita. Se la decisione arriva tardi si usa un prezzo piu' tardi, mai uno piu' vecchio.
Servono 60 minuti di scambi prima di iniziare. Se Lighter non risponde, il resto del programma continua.
"""
import asyncio, csv, json, os, time
from collections import deque
import numpy as np
from . import usdc
from .features import CLOSE, LOOKBACK, SYMBOLS, _csum
from .modello import DIR, carica
from .versioni import versione

WS = "wss://mainnet.zklighter.elliot.ai/stream?readonly=true"      # dati pubblici, senza conto
MERCATO = 1                                                         # BTC
RITARDO, RITARDO_ORDINE, BUCO, MINUTO = .6, .3, 60, 60              # secondi; Lighter trattiene gli ordini 0,3 s
VERSIONE = "l1"      # da cambiare insieme a REGOLE: i risultati di regole diverse non si mescolano
REGOLE = {"minuto": (60, 1.25), "cinque": (5, 1.25), "quarto": (900, .5)}      # ogni quanti secondi, soglia in punti base
OPERAZIONI = ["entrata", "uscita", "regola", "su", "prezzo_entrata", "prezzo_uscita", "bps", "valore", "modello", "regole"]
PREVISIONI = ["e", "s", "mossa_bps", "modello"]
PROVA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "risultati", "prova_lighter.json")
MEDIE, FLUSSI = (60, 600, 3000), (2, 10, 60)


def compute(btc, lighter, spread, idx):
    """Indicatori di Lighter. btc, lighter: matrici [secondi, 5] allineate; spread: in punti base, uno per istante."""
    idx = np.asarray(idx, dtype=np.int64)
    g = (np.log(btc[:, CLOSE]) - np.log(lighter[:, CLOSE])) * 1e4; cg = _csum(g)
    cols = [g[idx] - (cg[idx + 1] - cg[idx + 1 - w]) / w for w in MEDIE] + [np.asarray(spread, float)]
    v, b = _csum(lighter[:, 1]), _csum(lighter[:, 3])
    for w in FLUSSI:
        q = v[idx + 1] - v[idx + 1 - w]
        cols.append(np.where(q > 0, (2 * (b[idx + 1] - b[idx + 1 - w]) - q) / np.maximum(q, 1e-9), 0))
    return np.hstack([usdc.compute(btc, lighter, idx), np.nan_to_num(np.column_stack(cols)).astype(np.float32)])


class ModelloLighter:
    def __init__(self, cartella=os.path.join(DIR, "lighter")):
        self.cfg = json.load(open(os.path.join(cartella, "config.json")))
        self.alberi = [(carica(os.path.join(cartella, n)), h, p) for n, h, p in self.cfg["parti"]]
        self.id = versione(cartella, self.cfg)

    def punteggio(self, X):
        """Movimento atteso in punti base: somma pesata delle stime a 15, 60, 300 e 900 secondi."""
        sig = np.exp(X[:, SYMBOLS.index("BTCUSDT") * 28 + 20].astype(float)) * 1e4; q = 1 if len(X) == 1 else 0
        return sum(p * h ** .5 * m.predict(X, num_threads=q) for m, h, p in self.alberi) * sig


class Lighter:
    def __init__(self, cartella=None, modello=None):
        self.m = modello or ModelloLighter()
        self.file, self.file_prev = (os.path.join(cartella, n) if cartella else None for n in ("lighter.csv", "lighter_previsioni.csv"))
        self.sec, self.scambi, self.ora, self.inizio = {}, deque(), 0.0, None      # ora: ultimo scambio, secondi unix
        self.visto = 0                                   # numero dell'ultimo scambio letto
        self.ask = self.bid = None                       # ultimo prezzo a cui altri hanno comprato e venduto
        self.attese, self.previsione, self.prestazioni = [], None, None
        self.conti = {r: dict(valore=100.0, pos=0, prezzo=None, entrata=None, chiuse=0, positive=0) for r in REGOLE}
        self.collegato, self.ultimo, self.guasto = False, None, None
        with open(PROVA) as f: self.prova = json.load(f)["regole"]
        if self.file and os.path.exists(self.file):
            with open(self.file, newline="") as h:
                for q in csv.DictReader(h):
                    if (q["regole"], q["modello"]) != (VERSIONE, self.m.id) or q["regola"] not in self.conti: continue
                    try: v, b = float(q["valore"]), float(q["bps"])
                    except (TypeError, ValueError): continue            # riga troncata da uno spegnimento
                    c = self.conti[q["regola"]]; c["valore"] = v; c["chiuse"] += 1; c["positive"] += b > 0

    # ---- scambi in arrivo
    def scambio(self, t, prezzo, quantita, acquisto):
        """t: secondi unix con decimali. acquisto: ha fretta chi compra, quindi paga il prezzo di chi vende."""
        if t < self.ora - 5: return                                      # vecchio, rimandato alla riconnessione
        if self.inizio is None or t - self.ora > BUCO: self._ricomincia(t)
        self.ora = max(self.ora, t)
        if acquisto: self.ask = prezzo
        else: self.bid = prezzo
        if self.ask is None or self.bid is None: return
        self.scambi.append((t, self.ask, self.bid)); s = int(t)
        q = self.sec.get(s) or [0, 0, 0, 0, 0, 0]
        self.sec[s] = [self.ask, self.bid, q[2] + quantita, q[3] + 1, q[4] + quantita * acquisto, q[5] + quantita * prezzo]
        while self.scambi and self.scambi[0][0] < self.ora - 30: self.scambi.popleft()

    def _ricomincia(self, t):
        """Primo avvio o buco lungo: le operazioni aperte si chiudono all'ultimo prezzo noto e la storia riparte."""
        if self.ask and self.bid:
            for r in REGOLE: self._porta(r, 0, self.ask, self.bid, int(self.ora))
        self.sec.clear(); self.scambi.clear(); self.inizio, self.ask, self.bid, self.attese, self.previsione = t, None, None, [], None

    def _matrice(self, e):
        a = e - LOOKBACK + 1
        if self.inizio is None or self.inizio > a - 1 or self.ora < e - 15: return None
        k = [s for s in self.sec if s <= a]
        if not k: return None
        q = self.sec[max(k)]; out = np.zeros((LOOKBACK, 5))
        for j in range(LOOKBACK):
            r = self.sec.get(a + j)
            if r: q = r; out[j, 1:] = r[2:]
            out[j, 0] = (q[0] + q[1]) / 2
        for s in [s for s in self.sec if s < a - 120]: del self.sec[s]
        return out, (q[0] - q[1]) / out[-1, 0] * 1e4

    # ---- decisioni
    def controlla(self, e, X, btc, usdc_):
        """Chiamata dal motore ogni 5 secondi con gli indicatori gia' calcolati. Un errore qui non deve fermare il resto."""
        try: self._esegui(); self._decidi(e, X, btc, usdc_); self.guasto = None
        except Exception as err: self.guasto = f"{type(err).__name__}: {err}"

    def _decidi(self, e, X, btc, usdc_):
        q = self._matrice(e) if usdc_ is not None else None
        if q is None: return
        i = [LOOKBACK - 1]
        s = float(self.m.punteggio(np.hstack([X, usdc.compute(btc, usdc_, i), compute(btc, q[0], [q[1]], i)]))[0])
        self.ultimo = (e, s); chiusura = (e + 1) % 86400 == 0; ordini = {}
        for r, (ogni, soglia) in REGOLE.items():
            if (e + 1) % ogni == 0: ordini[r] = 0 if chiusura else 1 if s > soglia else -1 if s < -soglia else None
        self.attese.append((max(e + 1 + RITARDO, self.ora + RITARDO_ORDINE), e, s, ordini))

    def _esegui(self):
        """Esegue le decisioni il cui istante e' passato, al prezzo valido in quell'istante."""
        while self.attese and self.ora >= self.attese[0][0]:
            t, e, s, ordini = self.attese.pop(0)
            q = next((x for x in reversed(self.scambi) if x[0] <= t), None)
            if q is None: continue                                       # nessun prezzo di quel momento: non si opera
            for r, pos in ordini.items():
                if pos is not None: self._porta(r, pos, q[1], q[2], e)
            if (e + 1) % MINUTO == 0: self._verifica(e, s, (q[1] + q[2]) / 2)

    def _porta(self, r, pos, ask, bid, e):
        c = self.conti[r]
        if pos == c["pos"]: return
        if c["pos"]:
            p = bid if c["pos"] > 0 else ask; g = c["pos"] * np.log(p / c["prezzo"])
            c["valore"] *= float(np.exp(g)); c["chiuse"] += 1; c["positive"] += bool(g > 0)
            self._scrivi(self.file, OPERAZIONI, dict(entrata=c["entrata"], uscita=e, regola=r, su=int(c["pos"] > 0), prezzo_entrata=c["prezzo"],
                         prezzo_uscita=p, bps=float(g * 1e4), valore=c["valore"], modello=self.m.id, regole=VERSIONE))
        c["pos"], c["prezzo"], c["entrata"] = pos, (ask if pos > 0 else bid) if pos else None, e if pos else None

    def _verifica(self, e, s, prezzo):
        """Direzione a un minuto, come per gli altri modelli: serve alla tabella delle versioni."""
        v, self.previsione = self.previsione, (e, s, prezzo)
        if not v or e - v[0] != MINUTO or prezzo == v[2]: return
        mossa = (prezzo / v[2] - 1) * 1e4
        if self.prestazioni: self.prestazioni.aggiungi(self.m.id, v[0], v[1], mossa, abs(v[1]) >= self.m.cfg["soglia_alta"])
        self._scrivi(self.file_prev, PREVISIONI, dict(e=v[0], s=v[1], mossa_bps=mossa, modello=self.m.id))

    @staticmethod
    def _scrivi(file, colonne, riga):
        if not file: return
        nuovo = not os.path.exists(file)
        with open(file, "a", newline="") as h:
            w = csv.DictWriter(h, colonne)
            if nuovo: w.writeheader()
            w.writerow(riga)

    # ---- collegamento
    def messaggio(self, d):
        if d.get("type") not in ("update/trade", "subscribed/trade"): return
        for x in sorted(d.get("trades") or [], key=lambda x: x["trade_id"]):
            if x["trade_id"] <= self.visto: continue                     # rimandato alla riconnessione
            self.visto = x["trade_id"]
            if x.get("type", "trade") == "trade": self.scambio(x["timestamp"] / 1e3, float(x["price"]), float(x["size"]), bool(x["is_maker_ask"]))

    async def ascolta(self, indirizzo=WS):
        """Non finisce mai: se il collegamento cade riprova, con pause sempre piu' lunghe fino a 5 minuti."""
        import websockets
        pausa = 5
        while True:
            try:
                async with websockets.connect(indirizzo, ping_interval=20, open_timeout=15) as ws:
                    await ws.send(json.dumps(dict(type="subscribe", channel=f"trade/{MERCATO}"))); prima = time.time()
                    while True:
                        d = json.loads(await asyncio.wait_for(ws.recv(), 60))
                        if d.get("type") == "ping": await ws.send('{"type":"pong"}'); continue
                        self.messaggio(d); self.collegato = True
                        if time.time() - prima > 60: pausa = 5
            except asyncio.CancelledError: raise
            except Exception as err:
                if self.collegato or pausa == 5: print(f"Lighter non raggiungibile ({type(err).__name__}). Riprovo, il resto continua.", flush=True)
                self.collegato = False; await asyncio.sleep(pausa); pausa = min(300, pausa * 2)

    def stato(self):
        """Valori di adesso: le posizioni aperte contano al prezzo a cui si chiuderebbero."""
        vivo = {}
        for r, c in self.conti.items():
            v = c["valore"]
            if c["pos"]: v *= float(np.exp(c["pos"] * np.log((self.bid if c["pos"] > 0 else self.ask) / c["prezzo"])))
            vivo[r] = dict(valore=v, pos=c["pos"], chiuse=c["chiuse"], positive=c["positive"])
        manca = None if self.inizio is None else max(0, int(LOOKBACK + 1 - (self.ora - self.inizio)))
        return dict(regole=VERSIONE, modello=self.m.id, collegato=self.collegato, manca=manca, guasto=self.guasto, vivo=vivo, prova=self.prova,
                    atteso=self.ultimo and self.ultimo[1])
