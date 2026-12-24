"""Prova delle regole lente su Bitcoin ed Ethereum: python ricerca/tendenza.py

Usa la stessa funzione e lo stesso conto del programma dal vivo. Prezzi giornalieri spot di Binance, interessi (funding) dei
perpetui Binance, una decisione a mezzanotte UTC eseguita al prezzo di chiusura. Scrive
risultati/prova_tendenza.json e risultati/prova_lente.json.
"""
import csv, datetime as D, io, json, os, sys, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from predittore import lente, tendenza as t
FUNDING = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision/data/futures/um/monthly/fundingRate/{0}/{0}-fundingRate-{1}.zip"
PRIMO, FINE = D.date(2020, 6, 1), D.date(2026, 11, 30)
PERIODI = {"sviluppo": ("2021-01-01", "2023-12-31"), "conferma": ("2024-01-01", "2026-11-30")}
g = lambda d: (d - D.date(1970, 1, 1)).days
A, B = g(PRIMO), g(FINE)


def prezzi(s):
    o, da = {}, A
    while da <= B:
        for k in t._leggi(t.CANDELE.format(s, 1000) + f"&startTime={da * 86400000}"): o[k[0] // 86400000] = float(k[4])
        da = max(o) + 1
    return [o[k] for k in range(A, B + 1)]


def funding(s):
    """Tasso pagato da chi e' al rialzo durante ogni giorno. Quello di mezzanotte spetta al giorno appena finito."""
    mesi = [f"{y}-{m:02d}" for y in range(2020, 2027) for m in range(1, 13) if PRIMO <= D.date(y, m, 1) <= FINE]; o = np.zeros(B - A + 1)
    def mese(m):
        with urllib.request.urlopen(FUNDING.format(s, m), timeout=60) as r: z = zipfile.ZipFile(io.BytesIO(r.read()))
        return [q for q in csv.reader(io.TextIOWrapper(z.open(z.namelist()[0]))) if q[0].isdigit()]
    with ThreadPoolExecutor(8) as p:
        for q in (q for m in p.map(mese, mesi) for q in m):
            k = (int(q[0]) - 3_600_000) // 86400000 - A
            if 0 <= k < len(o): o[k] += float(q[2])
    return o


def simula(C, F, da, a, pesi=t.pesi, servono=t.SERVONO):
    """Valore di 100 euro alla fine di ogni giorno tra da e a (indici compresi). Si entra alla chiusura del giorno prima."""
    c, E, costi = t.Conto(), [], 0.0
    for i in range(da - 1, a):
        costi += c.porta(pesi(C[i + 1 - servono:i + 1])[1], C[i]); c.valore = c.adesso(C[i + 1]); c.prezzi = C[i + 1]
        c.valore -= float(c.unita @ (C[i] * F[i + 1])); E.append(c.valore)
    return np.array(E), costi


def prova(C, F, **regola):
    out = {}
    for nome, (da, a) in PERIODI.items():
        i, j = (g(D.date.fromisoformat(x)) - A for x in (da, a)); E, costi = simula(C, F, i, j, **regola); x = np.r_[100, E]; r = x[1:] / x[:-1] - 1
        tieni = 100 * (C[i:j + 1] / C[i - 1]).mean(1); y = np.r_[100, tieni]; anni, k = len(E) / 365, 0
        per_anno = {}
        for anno in range(int(da[:4]), int(a[:4]) + 1):
            f = g(min(D.date(anno, 12, 31), D.date.fromisoformat(a))) - A - i + 1; per_anno[anno] = round(100 * (x[f] / x[k] - 1), 1); k = f
        out[nome] = dict(da=da, a=a, valore=round(x[-1], 1), anno=round(100 * ((x[-1] / 100) ** (1 / anni) - 1), 1), calo=round(100 * (x / np.maximum.accumulate(x) - 1).min(), 1),
                         rendimento_su_rischio=round(r.mean() / r.std() * 365 ** .5, 2), costi=round(costi, 1), per_anno=per_anno,
                         compra_e_tieni=dict(valore=round(y[-1], 1), calo=round(100 * (y / np.maximum.accumulate(y) - 1).min(), 1)))
    return out


if __name__ == "__main__":
    C, F = (np.column_stack([f(s) for s in t.MONETE]) for f in (prezzi, funding)); out = prova(C, F); print(t.VERSIONE, out)
    d = dict(cosa="100 euro virtuali, tendenza su Bitcoin ed Ethereum, costi 0,08% per ordine e interessi compresi", regola=t.VERSIONE,
             limiti="La versione a due monete e' stata scelta dopo aver visto questi anni: e' un po' favorita. Un guadagno futuro non e' dimostrato.", periodi=out)
    with open(t.PROVA, "w") as h: json.dump(d, h, indent=1)
    d = {}
    for nome, (pesi, servono) in lente.REGOLE.items(): d[nome] = dict(regola=nome, periodi=prova(C, F, pesi=pesi, servono=servono)); print(nome, d[nome])
    with open(lente.PROVA, "w") as h: json.dump(d, h, indent=1)
