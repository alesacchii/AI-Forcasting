"""Regole lente di paragone: pesi, conti separati, pagina."""
import json
import numpy as np, pytest
from predittore import lente, tendenza as t
from predittore.modello import Modello
from predittore.motore import Motore
from test_tendenza import Borsa, G0, ora


@pytest.fixture
def storia():
    g = np.random.default_rng(8)
    return np.exp(np.cumsum(g.normal(0, .03, (260, 2)), 0)) * [50_000, 2_000]


def borsa(storia, oggi=200):
    b = Borsa(storia); b.oggi = oggi; return b


def test_lunga_contro_calcolo_diretto(storia):
    def grezzo(i):
        T = np.mean([np.sign(storia[i] - storia[i - k]) for k in (7, 14, 28, 56, 90, 120)], 0); r = storia[i - 29:i + 1] / storia[i - 30:i] - 1
        return T, T / (r.std(0, ddof=1) * 365 ** .5) / 2
    T, w = grezzo(259); mosse = [float(grezzo(i - 1)[1] @ (storia[i] / storia[i - 1] - 1)) for i in range(200, 260)]
    w = w * min(2, .2 / (np.std(mosse, ddof=1) * 365 ** .5)); w = w * min(1, 2 / np.abs(w).sum()); f, n = lente.REGOLE["t2"]
    a, b = f(storia[-n:]); assert np.allclose(a, T) and np.allclose(b, w)
    with pytest.raises(ValueError): f(storia[-n + 1:])


def test_lunga_mai_oltre_due_volte_il_capitale():
    g = np.random.default_rng(1); C = np.exp(np.cumsum(.002 + g.normal(0, .001, (182, 2)), 0))      # quasi senza scosse: la leva vorrebbe salire
    assert np.abs(t.pesi(C)[1]).sum() > 2 and np.abs(lente.pesi_lunga(C)[1]).sum() == pytest.approx(2)


def test_media_di_astra():
    C = np.full((120, 2), 100.0); C[-1] = 130; assert lente.pesi_media(C)[1].tolist() == [1, 0]
    C[-1] = 70; assert lente.pesi_media(C)[1].tolist() == [-1, 0]
    with pytest.raises(ValueError): lente.pesi_media(C[1:])


def test_conti_separati_e_ripresa(storia, tmp_path):
    b = borsa(storia); k = dict(candele=b, interessi=lambda da, a: {}); t1 = t.Tendenza(str(tmp_path), **k); L = lente.crea(str(tmp_path), **k)
    for x in [t1] + L: x.passo(ora(b))
    assert {f.name for f in tmp_path.iterdir()} == {n + e for n in ("tendenza", "lenta_t2", "lenta_a1") for e in (".json", ".csv")}
    for x, y in zip(L, lente.crea(str(tmp_path), **k)): assert y.regola == x.regola and np.allclose(x.c.unita, y.c.unita) and y.giorno == x.giorno
    a1 = L[1].c; assert abs(a1.unita[0]) * storia[200, 0] == pytest.approx(100) and a1.unita[1] == 0


def test_stato_nella_pagina(storia):
    b = borsa(storia); L = lente.crea(candele=b, interessi=lambda da, a: {}); m = Motore(Modello(), lente=L); L[0].passo(ora(b))
    s = json.loads(json.dumps(m.stato()))["lente"]
    assert [x["regola"] for x in s] == ["t2", "a1"] and s[0]["valore"] == pytest.approx(L[0].c.valore) and "valore" not in s[1]
    assert all(set(x["prova"]["periodi"]) == {"sviluppo", "conferma"} for x in s) and Motore(Modello()).stato()["lente"] == []


def test_regole_congelate():
    assert (lente.LUNGHI, lente.MASSIMO, lente.MEDIA, {k: g for k, (_, g) in lente.REGOLE.items()}) == ((7, 14, 28, 56, 90, 120), 2, 120, {"t2": 182, "a1": 120})
