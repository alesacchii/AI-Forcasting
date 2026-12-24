import csv
import json

import numpy as np
import pytest

from predittore.features import LOOKBACK, SYMBOLS, compute
from predittore.micro import indicatori
from predittore.modello import Modello
from predittore.motore import Motore
from predittore.selezione import Selezione, seleziona
from predittore.usdc import USDC


def test_soglie_simmetriche():
    p = np.array([.38, .39, .391, .5, .609, .61, .7])
    assert seleziona(p, .11).tolist() == [-1, -1, 0, 0, 0, 1, 1]


@pytest.mark.parametrize("p,lato", [(.63, 1), (.37, -1)])
@pytest.mark.parametrize("motivo,verso", [("stop", -1), ("take", 1)])
def test_uscita_indipendente_dalla_direzione(tmp_path, p, lato, motivo, verso):
    s = Selezione(tmp_path)
    s.segnale(59, p, 10)
    s.prezzo(60, 100)
    assert s.aperta["stop"] == pytest.approx(100 - lato * .1)
    assert s.aperta["take"] == pytest.approx(100 + lato * .15)
    s.prezzo(61, s.aperta[motivo])
    assert "uscita" not in s.aperta
    s.prezzo(62, 100 + lato * verso * .2)
    for i in range(63, 120):
        s.prezzo(i, 100)
    s.segnale(119, .55, 10)
    s.prezzo(120, 100 - lato * verso * .05)
    assert s.ultima["esito"] == ("giusta" if motivo == "stop" else "sbagliata")
    assert s.ultima["secondi"] == 2
    assert s.conta[motivo] == 1
    assert s.conta["lordo"] == pytest.approx(verso * 20)
    assert s.aperta["segnale"] == "attendi"
    for i in range(121, 181):
        s.prezzo(i, 101)
    assert s.conta["minuti"] == 2 and s.conta["segnali"] == 1
    assert s.conta["tutte"][1] == 2 and s.conta["scelte"][1] == 1
    altro = Selezione(tmp_path)
    altro.rileggi()
    assert altro.conta == s.conta


def test_pareggio_e_buchi():
    s = Selezione()
    s.segnale(59, .7, 5)
    for i in range(60, 121):
        s.prezzo(i, 100)
    assert s.conta["scadenza"] == s.conta["pari"] == 1
    assert s.conta["scelte"] == [0, 0]
    s.segnale(179, .3, 5)
    s.prezzo(181, 100)  # manca ingresso
    s.segnale(239, .3, 5)
    s.prezzo(240, 100)
    s.prezzo(242, 101)  # manca un secondo nella posizione
    s.prevedi(299, None, None, None, False)
    s.prevedi(359, None, None, None, True)
    s.segnale(419, .2, 5)
    s.interrompi()
    assert s.conta["scartate"] == 5 and s.conta["segnali"] == 1


def test_motore_e_batch(tmp_path):
    base = 1_796_083_200
    rng = np.random.default_rng(42)
    n = LOOKBACK + 300
    d = {}
    for sym in SYMBOLS + [USDC]:
        p = 50_000 + rng.normal(size=n).cumsum()
        v = rng.random(n)
        d[sym] = np.column_stack([p, v, rng.integers(1, 10, n), v * rng.random(n), v * p])
    s = Selezione(tmp_path)
    assert s.id == "1m-v3"
    m = Motore(Modello(), str(tmp_path), selezione=s)
    for i in range(n):
        if i == LOOKBACK:
            m.avvia()
        for sym, a in d.items():
            m.ricevi(sym, base + i, a[i])
    with s.file.open(newline="") as f:
        righe = list(csv.DictReader(f))
    assert len(righe) == 4
    idx = np.array([int(r["e"]) - base for r in righe])
    x = compute(d, idx, base + idx)
    z = indicatori(x, d["BTCUSDT"], d[USDC], idx)
    assert z.shape == (4, 234)
    assert np.allclose(s.modello.predict(z), [float(r["p_su"]) for r in righe])
    for a in d.values():
        a[idx[0] + 1:] *= 2
    assert np.array_equal(indicatori(x[:1], d["BTCUSDT"], d[USDC], idx[:1]), z[:1])
    r = Motore(Modello(), str(tmp_path), selezione=Selezione(tmp_path))
    assert r.selezione.conta == s.conta
    assert r.prestazioni.conta[s.id] == m.prestazioni.conta[s.id]
    json.dumps(r.stato(), allow_nan=False)
