"""Prove su dati sintetici: niente sguardi al futuro, dal vivo == simulazione, contabilita' corretta."""
import os, shutil
import numpy as np, pytest
from predittore.features import SYMBOLS, LOOKBACK, compute, feature_names
from predittore.modello import DIR, Modello
from predittore.motore import Motore
from predittore.portafoglio import Portafoglio

T0 = 1_796_083_200


@pytest.fixture(scope="module")
def dati():
    g = np.random.default_rng(3); D = {}
    for j, s in enumerate(SYMBOLS):
        n = LOOKBACK + 900; v = g.exponential(2, n)
        p = 100 * (j + 1) * np.exp(np.cumsum(g.normal(0, 1e-4, n)))
        D[s] = np.column_stack([p, v, g.integers(1, 50, n), v * g.random(n), v * p])
    return D


def test_nomi(dati): assert compute(dati, [LOOKBACK], [T0]).shape == (1, len(feature_names()))


def test_nessuno_sguardo_al_futuro(dati):
    i = LOOKBACK + 100; a = compute(dati, [i], [T0])
    D = {s: d.copy() for s, d in dati.items()}
    for d in D.values(): d[i + 1:] *= 3
    assert np.array_equal(a, compute(D, [i], [T0]))


def test_modello_con_fine_riga_windows(dati, tmp_path):
    shutil.copytree(DIR, tmp_path / "m")
    for n in ("direzione.txt", "ampiezza.txt"):
        b = open(os.path.join(DIR, n), "rb").read().replace(b"\r\n", b"\n")
        (tmp_path / "m" / n).write_bytes(b.replace(b"\n", b"\r\n"))
    X = compute(dati, [LOOKBACK], [T0])
    assert np.array_equal(Modello(str(tmp_path / "m")).punteggio(X), Modello().punteggio(X))


def test_vivo_uguale_a_simulazione(dati, tmp_path):
    mod = Modello(); m = Motore(mod, str(tmp_path)); n = len(dati["BTCUSDT"])
    for k in range(n):
        if k == LOOKBACK + 5: m.avvia()
        for s in SYMBOLS: m.ricevi(s, T0 + k, tuple(dati[s][k]))
    assert len(m.storia) >= 12
    for v in m.storia:
        i = v["e"] - T0
        assert (v["e"] + 1) % 60 == 0 and not v["tardi"]
        assert v["s"] == pytest.approx(float(mod.punteggio(compute(dati, [i], [v["e"]]))[0]), abs=1e-3)
        p = dati["BTCUSDT"][:, 0]
        assert v["mossa_bps"] == pytest.approx((p[i + 61] / p[i + 1] - 1) * 1e4)
        assert v["esito"] == ("giusta" if (p[i + 61] > p[i + 1]) == v["su"] else "sbagliata")
    r = Motore(mod, str(tmp_path))
    assert r.conta == m.conta and r.S.p["con_costi"].valore == m.S.p["con_costi"].valore


def test_moneta_in_ritardo(dati):
    m = Motore(Modello())
    for k in range(LOOKBACK + 200):
        if k == LOOKBACK + 5: m.avvia()
        for s in SYMBOLS:
            if s != "BNBUSDT" or k < LOOKBACK + 10: m.ricevi(s, T0 + k, tuple(dati[s][k]))
        if (T0 + k + 1) % 60 == 0: m.forza()
    assert len(m.storia) >= 2 and not any(v["tardi"] for v in m.storia)


def test_portafoglio():
    p = Portafoglio(costo_bps=10); p.imposta(1); p.minuto(.01); p.imposta(-1); p.minuto(-.01)
    assert p.valore == pytest.approx(100 * .999 * 1.01 * .998 * 1.01) and p.ordini == 3
