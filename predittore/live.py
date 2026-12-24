"""Avvio: python -m predittore.live   poi apri http://localhost:8000

Dati pubblici e gratuiti di Binance e Lighter (nessun account, nessuna chiave). Nessun ordine reale.
"""
import argparse, asyncio, json, os, threading, time, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from .confronto import Confronto
from .features import SYMBOLS, LOOKBACK
from .lente import crea as crea_lente
from .libro import FLUSSI, Libro
from .lighter import Lighter
from .modello import Modello
from .motore import Motore, RIF
from .orizzonti import carica
from .rapido import Rapido
from .ricontrollo import PASSO, Ricontrollo
from .selezione import Selezione
from .tendenza import Tendenza
from .usdc import USDC

MERCATI = SYMBOLS + [USDC]
REST = "https://data-api.binance.vision/api/v3/klines"
WS = "wss://data-stream.binance.vision/stream?streams=" + "/".join([s.lower() + "@kline_1s" for s in MERCATI] + FLUSSI)
QUI = os.path.dirname(os.path.abspath(__file__))


def scarica(sym, da, a):
    """Candele da 1 secondo gia' chiuse, tra da e a (secondi unix)."""
    out = []
    while da <= a:
        u = f"{REST}?symbol={sym}&interval=1s&startTime={da * 1000}&endTime={a * 1000}&limit=1000"
        with urllib.request.urlopen(u, timeout=15) as r: q = json.load(r)
        if not q: break
        out += [(k[0] // 1000, (float(k[4]), float(k[5]), float(k[8]), float(k[9]), float(k[7]))) for k in q]
        da = out[-1][0] + 1
    return out


async def ascolta(m, libro):
    import websockets
    lighter = asyncio.create_task(m.lighter.ascolta()) if m.lighter else None      # per conto suo: se cade, qui non cambia nulla
    tendenza = asyncio.create_task(m.tendenza.segui(time.time)) if m.tendenza else None
    lente = [asyncio.create_task(x.segui(time.time)) for x in m.lente]
    pausa = 1
    while True:
        try:
            async with websockets.connect(WS, ping_interval=20, open_timeout=15) as ws:
                m.pronto = False
                compito, coda = None, []
                async for msg in ws:
                    d = json.loads(msg)
                    if d["stream"] in FLUSSI: libro.ricevi(d["stream"], d["data"]); continue
                    k = d["data"]["k"]
                    if not k["x"]: continue
                    x = (k["s"], k["t"] // 1000, (float(k["c"]), float(k["v"]), float(k["n"]), float(k["V"]), float(k["q"])))
                    if m.pronto:
                        t0, prima = time.perf_counter(), m.fatto
                        m.ricevi(*x)
                        if m.fatto != prima and m.attesa:
                            asyncio.get_running_loop().run_in_executor(None, m.rapido.misura, m.fatto, t0)
                        if x[0] == RIF and x[1] % 60 == 55: asyncio.get_running_loop().run_in_executor(None, m.rapido.borsa.prepara)
                        if x[0] == RIF and (x[1] + 1) % PASSO == 0:
                            asyncio.get_running_loop().call_later(.6, m.forza)
                        continue
                    coda.append(x)
                    if compito is None:                       # riempie la storia mentre i dati scorrono
                        a = x[1]; compito = asyncio.gather(*[asyncio.to_thread(scarica, s, a - LOOKBACK - 90, a) for s in MERCATI])
                    elif compito.done():
                        for s, righe in zip(MERCATI, compito.result()):
                            for sec, r in righe: m.ricevi(s, sec, r)
                        for c in coda: m.ricevi(*c)
                        m.avvia(); pausa = 1
                        print("Collegato. Prima previsione allo scoccare del prossimo minuto.", flush=True)
        except (OSError, asyncio.TimeoutError, websockets.WebSocketException, ValueError) as err:
            m.pronto = False
            print(f"Connessione persa ({type(err).__name__}: {err}). Riprovo tra {pausa}s.", flush=True)
            await asyncio.sleep(pausa); pausa = min(60, pausa * 2)


def servi(m, porta):
    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.split("?")[0] == "/stato.json":
                for _ in range(5):
                    try: b = json.dumps(m.stato()).encode(); break
                    except RuntimeError: time.sleep(.01)      # dati aggiornati durante la lettura
                else: self.send_error(503); return
                t = "application/json"
            elif self.path == "/":
                b = open(os.path.join(QUI, "dashboard.html"), "rb").read(); t = "text/html; charset=utf-8"
            else: self.send_error(404); return
            self.send_response(200); self.send_header("Content-Type", t); self.send_header("Content-Length", str(len(b)))
            self.end_headers(); self.wfile.write(b)

        def log_message(self, *a): pass
    h = ThreadingHTTPServer(("127.0.0.1", porta), H)
    threading.Thread(target=h.serve_forever, daemon=True).start()
    return h


def main():
    a = argparse.ArgumentParser(); a.add_argument("--senza-lighter", action="store_true", help="non collegarsi a Lighter"); a.add_argument("--porta", type=int, default=8000)
    a.add_argument("--dati", default=os.path.join(QUI, "..", "dati_live")); a = a.parse_args()
    m = Motore(Modello(), a.dati, carica(a.dati), Confronto(a.dati), Rapido(a.dati), Ricontrollo(a.dati),
               None if a.senza_lighter else Lighter(a.dati), selezione=Selezione(a.dati),
               tendenza=Tendenza(a.dati, con_interessi=not a.senza_lighter),
               lente=crea_lente(a.dati, con_interessi=not a.senza_lighter)); servi(m, a.porta)
    print(f"Dashboard: http://localhost:{a.porta}   (Ctrl+C per fermare)", flush=True)
    libro = Libro(a.dati)
    try: asyncio.run(ascolta(m, libro))
    except KeyboardInterrupt: print("Fermato. I risultati restano in dati_live/.")
    finally: libro.scrivi()


if __name__ == "__main__": main()
