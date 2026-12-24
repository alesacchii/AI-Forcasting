"""Registra in modo leggero il libro ordini (chi e' in fila per comprare o vendere), per studiarlo in seguito.

Una riga al secondo per mercato, solo i totali utili, scritta su disco una volta al minuto e compressa.
Ogni avvio e ogni giorno aprono un file nuovo: se il PC si spegne di colpo si perde al massimo l'ultimo minuto.
Se il disco da' errore la registrazione si ferma, le previsioni no.
"""
import gzip, os, time

MERCATI = ("BTCUSDT", "BTCUSDC")
FLUSSI = [f"{s.lower()}@depth20" for s in MERCATI]      # 20 livelli per lato, un aggiornamento al secondo
LIVELLI = (1, 5, 20)
COLONNE = ["ora_ms", "mercato", "compra", "vende"] + [f"{lato}{k}" for k in LIVELLI for lato in ("q_compra", "q_vende")]


class Libro:
    def __init__(self, cartella, ogni=60):
        self.dir, self.ogni, self.righe, self.file, self.giorno = os.path.join(cartella, "libro"), ogni, [], None, None
        self.scritto, self.attivo = time.time(), True

    def ricevi(self, flusso, d, ora=None):
        if not self.attivo or not d["bids"] or not d["asks"]: return
        ora = ora or time.time()
        q = [sum(float(x[1]) for x in d[lato][:k]) for k in LIVELLI for lato in ("bids", "asks")]
        riga = [int(ora * 1000), flusso.split("@")[0].upper(), d["bids"][0][0], d["asks"][0][0]] + [f"{v:.8g}" for v in q]
        giorno = time.strftime("%Y-%m-%d", time.gmtime(ora))
        if giorno != self.giorno: self.scrivi(); self.giorno, self.file = giorno, None
        self.righe.append(",".join(map(str, riga)))
        if ora - self.scritto >= self.ogni: self.scrivi(ora)

    def scrivi(self, ora=None):
        self.scritto = ora or time.time()
        if not self.righe or not self.attivo: return
        try:
            testo = "\n".join(self.righe) + "\n"
            if self.file is None:
                os.makedirs(self.dir, exist_ok=True)
                self.file = os.path.join(self.dir, f"{self.giorno}_{time.strftime('%H%M%S', time.gmtime())}.csv.gz")
                testo = ",".join(COLONNE) + "\n" + testo
            with gzip.open(self.file, "at", encoding="utf-8") as h: h.write(testo)
        except OSError as err:
            self.attivo = False; print(f"Registrazione del libro ordini fermata: {err}", flush=True)
        self.righe = []
