"""Misura dal vivo quanto conta la velocita': stesso minuto, stessa previsione, ingresso senza il secondo di attesa.

Appena la previsione e' pronta si chiede alla borsa il miglior prezzo del momento: la risposta arriva dopo un
giro di rete, circa come succederebbe a un ordine. Una richiesta al minuto; il portafoglio non cambia.
"""
import csv, http.client, json, os, time, urllib.request
from urllib.parse import urlsplit

SITO, VIA = "data-api.binance.vision", "/api/v3/ticker/bookTicker?symbol=BTCUSDT"
COLONNE = ["e", "su", "ritardo_ms", "prezzo", "uscita", "mossa_bps", "rapido", "normale"]


class Borsa:
    """Collegamento aperto qualche secondo prima, cosi' la richiesta costa un solo giro di rete."""
    def __init__(self): self.c = None

    def prepara(self):
        self.chiudi(); proxy = urllib.request.getproxies().get("https")
        if proxy:
            p = urlsplit(proxy); c = http.client.HTTPSConnection(p.hostname, p.port, timeout=3); c.set_tunnel(SITO)
        else: c = http.client.HTTPSConnection(SITO, timeout=3)
        try: c.connect(); self.c = c
        except (OSError, http.client.HTTPException): c.close()

    def chiudi(self):
        if self.c: self.c.close(); self.c = None

    def prezzo(self):
        if self.c is None: self.prepara()
        if self.c is None: raise OSError("borsa non raggiungibile")
        try:
            self.c.request("GET", VIA); q = json.loads(self.c.getresponse().read())
            return (float(q["bidPrice"]) + float(q["askPrice"])) / 2
        finally: self.chiudi()


class Rapido:
    def __init__(self, cartella=None, borsa=None):
        self.borsa, self.verificata = borsa or Borsa(), None
        self.file = os.path.join(cartella, "rapido.csv") if cartella else None
        self.prezzi, self.conta, self.ritardi = {}, dict(rapido=0, normale=0, n=0), []
        if self.file and os.path.exists(self.file):
            with open(self.file, newline="") as h:
                for v in csv.DictReader(h):
                    if v["rapido"] in ("0", "1") and v["normale"] in ("0", "1"): self._conta(int(v["rapido"]), int(v["normale"]), float(v["ritardo_ms"]))

    def _conta(self, r, n, ms):
        self.conta["rapido"] += r; self.conta["normale"] += n; self.conta["n"] += 1
        self.ritardi = (self.ritardi + [ms])[-1440:]

    def misura(self, e, t0):
        """t0: time.perf_counter() di quando e' arrivato l'ultimo dato usato dalla previsione."""
        try: p = self.borsa.prezzo()
        except (OSError, http.client.HTTPException, ValueError, KeyError): return      # si perde solo questa misura
        self.prezzi[e] = (p, (time.perf_counter() - t0) * 1e3)

    def verifica(self, v):
        """v: previsione appena verificata dal motore. Si conta al giro dopo, quando i prezzi rapidi sono di sicuro arrivati."""
        v, self.verificata = self.verificata, v
        if v is None: return
        a, b = self.prezzi.get(v["e"]), self.prezzi.get(v["e"] + 60)
        for e in [e for e in list(self.prezzi) if e <= v["e"]]: del self.prezzi[e]
        if a is None or b is None or v["esito"] not in ("giusta", "sbagliata") or a[0] == b[0]: return
        n = dict(e=v["e"], su=int(v["su"]), ritardo_ms=round(a[1], 1), prezzo=a[0], uscita=b[0], mossa_bps=(b[0] / a[0] - 1) * 1e4,
                 rapido=int((b[0] > a[0]) == v["su"]), normale=int(v["esito"] == "giusta"))
        self._conta(n["rapido"], n["normale"], n["ritardo_ms"])
        if self.file:
            nuovo = not os.path.exists(self.file)
            with open(self.file, "a", newline="") as h:
                w = csv.DictWriter(h, COLONNE)
                if nuovo: w.writeheader()
                w.writerow(n)

    def stato(self):
        q = sorted(self.ritardi); return dict(self.conta, ritardo_ms=q[len(q) // 2] if q else None)
