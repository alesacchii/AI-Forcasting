"""Versioni dei modelli: chi ha fatto ogni previsione e come si e' comportato.

modello/registro.json descrive ogni versione: addestramento, impronta dei file e risultati nelle prove. L'impronta
si ricalcola a ogni avvio, quindi un modello cambiato senza registrarlo appare come "non registrato".
Elenco delle versioni:  python -m predittore.versioni
Nuova versione:         python -m predittore.versioni registra 1m-v3 modello/usdc "cosa cambia"
"""
import csv, hashlib, json, os, sys, time

DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "modello")
REGISTRO = os.path.join(DIR, "registro.json")
TARATURA = ("sd", "sv", "ss", "soglia_alta")      # numeri della configurazione che cambiano le previsioni


def impronta(cartella, cfg):
    h = hashlib.sha256()
    for n in cfg.get("file", ("direzione.txt", "ampiezza.txt")):
        with open(os.path.join(cartella, n), "rb") as f: h.update(f.read().replace(b"\r\n", b"\n"))
    h.update(json.dumps([cfg[k] for k in cfg.get("taratura_di", TARATURA)]).encode())
    return h.hexdigest()[:12]


def registro():
    with open(REGISTRO, encoding="utf-8") as f: return json.load(f)


def versione(cartella, cfg):
    i = impronta(cartella, cfg)
    return next((v for v, q in registro().items() if q["impronta"] == i), f"non registrato {i[:6]}")


def aggiungi_colonne(file, colonne, riempi, ordine=None):
    """Aggiorna un CSV nato prima delle versioni: riempi(riga) -> valori nuovi. Se il file e' gia' a posto non fa nulla."""
    if not file or not os.path.exists(file): return
    with open(file, newline="") as h:
        r = csv.DictReader(h); vecchie = r.fieldnames or []
        if not vecchie or all(c in vecchie for c in colonne): return
        righe = [dict(q, **riempi(q)) for q in r]
    nomi = ordine or vecchie + [c for c in colonne if c not in vecchie]
    with open(file + ".tmp", "w", newline="") as h:
        w = csv.DictWriter(h, nomi, extrasaction="ignore"); w.writeheader(); w.writerows(righe)
    os.replace(file + ".tmp", file)


class Prestazioni:
    """Conti dal vivo per versione. Ogni minuto conta una volta per ciascun modello che lo ha previsto."""
    def __init__(self, in_uso, a_confronto=()):
        self.registro, self.in_uso, self.a_confronto, self.conta = registro(), list(in_uso), list(a_confronto), {}

    def aggiungi(self, modello, e, s, mossa_bps, alta):
        """Previsione verificata con prezzo mosso: s = punteggio (positivo = sale)."""
        c = self.conta.setdefault(modello, dict(n=0, giuste=0, n_alta=0, giuste_alta=0, somma_bps=0.0, da=e, a=e))
        ok = (s > 0) == (mossa_bps > 0)
        c["n"] += 1; c["giuste"] += ok; c["n_alta"] += alta; c["giuste_alta"] += ok and alta
        c["somma_bps"] += mossa_bps if s > 0 else -mossa_bps; c["da"], c["a"] = min(c["da"], e), max(c["a"], e)

    def rileggi(self, file, colonne=(("modello", "s"),), salta=lambda riga, modello: False):
        """Ricostruisce i conti da un CSV. colonne: coppie (colonna della versione, colonna del punteggio)."""
        if not file or not os.path.exists(file): return
        with open(file, newline="") as h:
            for q in csv.DictReader(h):
                if q.get("esito", "giusta") not in ("giusta", "sbagliata"): continue
                for m, s in colonne:
                    try:
                        if not q[m] or salta(q, q[m]): continue
                        p, mossa = float(q[s]), float(q["mossa_bps"])
                        alta = q["alta"] == "True" if "alta" in q else abs(p) >= self.registro.get(q[m], {}).get("soglia_alta", float("inf"))
                        self.aggiungi(q[m], int(q["e"]), p, mossa, alta)
                    except (KeyError, TypeError, ValueError): continue      # riga troncata da uno spegnimento

    def stato(self):
        nomi = list(self.registro) + [m for m in {**self.conta, **dict.fromkeys(self.in_uso + self.a_confronto)} if m not in self.registro]
        campi = ("nome", "minuti", "data", "addestrato", "indicatori", "prove")
        return [dict({k: self.registro.get(m, {}).get(k) for k in campi}, id=m, vivo=self.conta.get(m),
                     ruolo="in uso" if m in self.in_uso else "a confronto" if m in self.a_confronto else "non attivo") for m in nomi]


def registra(nuovo, cartella, nome):
    r = registro()
    if nuovo in r: raise SystemExit(f"{nuovo} esiste gia': una versione non si riscrive, scegli un nome nuovo.")
    with open(os.path.join(cartella, "config.json")) as f: cfg = json.load(f)
    i = impronta(cartella, cfg); uguale = [v for v, q in r.items() if q["impronta"] == i]
    if uguale: raise SystemExit(f"Questi file sono gia' registrati come {uguale[0]}.")
    with open(os.path.join(cartella, cfg.get("file", ["direzione.txt"])[0])) as f: ind = next(int(x.split("=")[1]) + 1 for x in f if x.startswith("max_feature_idx="))
    r[nuovo] = dict(nome=nome, minuti=cfg.get("minuti", 1), data=time.strftime("%Y-%m-%d"), impronta=i, addestrato=cfg["addestrato"],
                    indicatori=ind, soglia_alta=cfg["soglia_alta"], prove=[])
    with open(REGISTRO + ".tmp", "w", encoding="utf-8") as f: json.dump(r, f, indent=1, ensure_ascii=False)
    os.replace(REGISTRO + ".tmp", REGISTRO)
    print(f"Registrato {nuovo} ({i}). Aggiungi i risultati in \"prove\" dentro modello/registro.json.")


if __name__ == "__main__":
    if sys.argv[1:2] == ["registra"] and len(sys.argv) == 5: registra(*sys.argv[2:])
    else:
        for v, q in registro().items():
            print(f"{v}  {q['nome']}  (addestrato {q['addestrato']}, impronta {q['impronta']})")
            for p in q["prove"]: print(f"    {p['periodo']}: {p['giuste'] * 100:.1f}% giuste" + (f", {p['bps'] / 100:+.4f}% a previsione" if "bps" in p else ""))
