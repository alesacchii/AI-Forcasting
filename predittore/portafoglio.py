"""Portafoglio virtuale. Nessun ordine reale."""


class Portafoglio:
    """posizione: +1 comprato, 0 fuori, -1 venduto allo scoperto (ipotetico)."""

    def __init__(self, capitale=100.0, costo_bps=10.0):
        self.valore, self.costo, self.pos, self.ordini = capitale, costo_bps / 1e4, 0, 0

    def imposta(self, pos):
        d = abs(pos - self.pos)
        if d:
            self.valore *= max(0.0, 1 - d * self.costo); self.ordini += d
        self.pos = pos

    def minuto(self, rendimento):
        self.valore *= 1 + self.pos * rendimento


class Strategie:
    """Le regole confrontate, identiche in simulazione e dal vivo. "attendi" opera solo con un segnale forte, altrimenti resta fuori."""
    NOMI = {"senza_costi": "Ogni minuto, commissioni zero (teorico)",
            "con_costi": "Ogni minuto, commissioni 0,10%",
            "attendi_senza_costi": "Attende se il segnale è debole, commissioni zero (teorico)",
            "attendi": "Attende se il segnale è debole, commissioni 0,10%",
            "lenta": "Lenta: segnale medio di 2 ore, commissioni 0,10%",
            "prudente": "Prudente: opera solo se il guadagno atteso supera i costi"}

    def __init__(self, cfg, costo_bps=10.0):
        self.p = {k: Portafoglio(costo_bps=0 if k.endswith("senza_costi") else costo_bps) for k in self.NOMI}
        self.cfg, self.costo = cfg["lenta"], costo_bps
        self.ema, self.var = 0.0, 0.0
        self.alpha = 1 - .5 ** (1 / self.cfg["emivita_min"])
        # deviazione della media mobile: stimata online partendo dal valore teorico
        self.var = self.alpha / 2

    def decidi(self, s, bps_atteso, alta=False):
        v = 1 if s > 0 else -1
        self.p["senza_costi"].imposta(v); self.p["con_costi"].imposta(v)
        for k in ("attendi_senza_costi", "attendi"): self.p[k].imposta(v if alta else 0)
        self.ema += self.alpha * (s - self.ema)
        z = self.ema / self.var ** .5
        self.var += self.alpha / 10 * (self.ema ** 2 - self.var)
        q = self.p["lenta"]
        if abs(z) > self.cfg["soglia"]: q.imposta(1 if z > 0 else -1)
        q = self.p["prudente"]
        q.imposta(v if bps_atteso > 2 * self.costo else 0)

    def minuto(self, rendimento):
        for q in self.p.values(): q.minuto(rendimento)


class RegoleLunghe:
    """Regole per 15 e 60 minuti: decidono solo alla scadenza e tengono la posizione fino alla successiva."""
    NOMI = {"senza_costi": "A ogni scadenza, commissioni zero (teorico)",
            "con_costi": "A ogni scadenza, commissioni 0,10%",
            "sicure": "Attende se il segnale è debole, commissioni 0,10%",
            "prudente": "Prudente: opera solo se il guadagno atteso supera i costi",
            "compra_e_tieni": "Compra Bitcoin e tieni"}

    def __init__(self, costo_bps=10.0):
        self.p = {k: Portafoglio(costo_bps=0 if k in ("senza_costi", "compra_e_tieni") else costo_bps) for k in self.NOMI}
        self.costo, self.ultimo = costo_bps, None      # ultimo: prezzo a cui sono aggiornati i valori
        self.ora = [q.valore for q in self.p.values()]

    def scadenza(self, prezzo, su, alta, bps_atteso):
        if self.ultimo:
            for q in self.p.values(): q.minuto(prezzo / self.ultimo - 1)
        self.ultimo = prezzo; v = 1 if su else -1
        self.p["senza_costi"].imposta(v); self.p["con_costi"].imposta(v)
        self.p["sicure"].imposta(v if alta else 0)
        self.p["prudente"].imposta(v if bps_atteso > 2 * self.costo else 0)
        self.p["compra_e_tieni"].imposta(1)

    def valori(self, prezzo):
        """Valore di ogni regola se si chiudesse adesso."""
        r = prezzo / self.ultimo - 1 if self.ultimo else 0
        self.ora = [q.valore * (1 + q.pos * r) for q in self.p.values()]
        return self.ora

    def ordini(self): return {k: q.ordini for k, q in self.p.items()}

    def salva(self):
        return {k: [v, q.ordini] for (k, q), v in zip(self.p.items(), self.ora)}

    def riprendi(self, d):
        for k, (v, o) in d.items(): self.p[k].valore, self.p[k].ordini = v, o
