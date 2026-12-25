"""Tendenza giornaliera: regola, conti, interessi, computer spento, ripresa da disco."""
import asyncio, csv, json
import numpy as np, pytest
from predittore import tendenza as t
from predittore.motore import Motore
from predittore.modello import Modello

G0 = 20_000


@pytest.fixture
def storia():
    g = np.random.default_rng(5)
    return np.exp(np.cumsum(g.normal(0, .03, (200, 2)), 0)) * [50_000, 2_000]


class Borsa:
    """Finge Binance: `oggi` e' il giorno in corso, il suo prezzo e' quello di adesso."""
    def __init__(self, C): self.C, self.oggi, self.fuori = C, 150, None
    def __call__(self, giorni):
        i = self.oggi
        return G0 + i, {G0 + k: self.C[k].tolist() for k in range(i - giorni, i)}, (self.C[i] if self.fuori is None else self.fuori).tolist()


def ora(borsa, h=0): return (G0 + borsa.oggi) * t.GIORNO + h * 3600


def test_pesi_contro_calcolo_diretto(storia):
    def grezzo(i):
        T = np.mean([np.sign(storia[i] - storia[i - k]) for k in t.GIORNI], 0); r = storia[i - 29:i + 1] / storia[i - 30:i] - 1
        return T, T / (r.std(0, ddof=1) * 365 ** .5) / 2
    T, w = grezzo(199); mosse = [float(grezzo(i - 1)[1] @ (storia[i] / storia[i - 1] - 1)) for i in range(140, 200)]
    atteso = w * min(3, .2 / (np.std(mosse, ddof=1) * 365 ** .5)); a, b = t.pesi(storia)
    assert np.allclose(a, T) and np.allclose(b, atteso)
    assert np.allclose(b, t.pesi(storia[-t.SERVONO:])[1])      # la storia scaricata dal vivo basta
    with pytest.raises(ValueError): t.pesi(storia[-t.SERVONO + 1:])


def test_conto():
    c = t.Conto(100.0); assert c.porta([1, -.5], [100, 10]) == pytest.approx(150 * t.COSTO)
    v = c.valore; assert c.adesso([110, 10]) == pytest.approx(v + 10) and c.adesso([100, 12]) == pytest.approx(v - 10)
    assert c.porta(c.unita * [100, 10] / c.valore, [100, 10]) == pytest.approx(0)      # stessa posizione, nessun ordine


def test_ordini_troppo_piccoli():
    c = t.Conto(100.0); assert c.porta([.09, -.5], [100, 10]) == pytest.approx(50 * t.COSTO) and c.unita.tolist() == [0, -5]
    u = c.unita.copy(); assert c.porta([.05, -.45], [100, 10]) == 0 and np.allclose(c.unita, u)


def test_una_decisione_al_giorno_e_ripresa(storia, tmp_path):
    b = Borsa(storia); F = lambda da, a: {}
    x = t.Tendenza(str(tmp_path), candele=b, interessi=F)
    x.passo(ora(b, 5)); x.passo(ora(b, 6)); assert len(x.righe) == 1 and x.righe[0]["ritardo_ore"] == 5
    u = x.c.unita.copy(); b.oggi += 1; x = t.Tendenza(str(tmp_path), candele=b, interessi=F); assert np.allclose(x.c.unita, u)
    x.passo(ora(b)); c = t.Conto(); c.porta(t.pesi(storia[:150])[1], storia[150]); c.porta(t.pesi(storia[:151])[1], storia[151])
    assert x.c.valore == pytest.approx(c.valore) and np.allclose(x.c.unita, c.unita)
    with open(tmp_path / "tendenza.csv", newline="") as h: assert [int(q["giorno"]) for q in csv.DictReader(h)] == [G0 + 149, G0 + 150]


def test_computer_spento_la_posizione_resta(storia):
    b = Borsa(storia); x = t.Tendenza(candele=b, interessi=lambda da, a: {}); x.passo(ora(b)); c = t.Conto(); c.porta(t.pesi(storia[:150])[1], storia[150])
    b.oggi += 4; b.fuori = storia[154] * 1.01; x.passo(ora(b, 9))
    assert len(x.righe) == 2; c.porta(t.pesi(storia[:154])[1], storia[154] * 1.01); assert x.c.valore == pytest.approx(c.valore)


def test_interessi_in_ritardo_sui_contratti_giusti(storia):
    b = Borsa(storia); guasto = [True]
    def F(da, a):
        if guasto[0]: raise OSError
        return {q: [2.0, .1] for q in range(da + 3600, a + 1, 3600)}
    x = t.Tendenza(candele=b, interessi=F); x.passo(ora(b)); u1 = x.c.unita.copy()
    b.oggi += 1; x.passo(ora(b)); u2 = x.c.unita.copy(); assert x.pagati == 0 and np.abs(u1).sum() > 0
    guasto[0] = False; b.oggi += 1; x.passo(ora(b))
    assert x.pagati == pytest.approx(24 * float((u1 + u2) @ [2, .1])) and len(x.tratti) == 2


def test_errori_non_cambiano_il_conto(storia, tmp_path):
    b = Borsa(storia); x = t.Tendenza(str(tmp_path), candele=b, interessi=lambda da, a: {}); x.passo(ora(b)); u = x.c.unita.copy()
    storia_rotta = lambda giorni: (G0 + 151, {}, storia[151].tolist()); x.candele = storia_rotta
    async def giro():
        c = asyncio.create_task(x.segui(lambda: ora(b))); await asyncio.sleep(.3); c.cancel()
    asyncio.run(giro()); assert "mancano giorni" in x.errore and np.allclose(x.c.unita, u) and len(x.righe) == 1


def test_stato_nella_pagina(storia):
    b = Borsa(storia); x = t.Tendenza(candele=b, interessi=lambda da, a: {}); m = Motore(Modello(), tendenza=x)
    assert "valore" not in json.loads(json.dumps(m.stato()))["tendenza"]
    x.passo(ora(b)); s = json.loads(json.dumps(m.stato()))["tendenza"]
    assert s["valore"] == pytest.approx(x.c.valore) and s["tieni"] == 100 and s["prossima"] == (G0 + 151) * t.GIORNO
    assert Motore(Modello()).stato()["tendenza"] is None


def test_regola_congelata():
    assert (t.VERSIONE, t.GIORNI, t.VOL, t.VOL_TOTALE, t.OBIETTIVO, t.MASSIMO, t.COSTO, t.MINIMO) == ("t1", (7, 14, 28, 56), 30, 60, .2, 3, 8e-4, 10)
