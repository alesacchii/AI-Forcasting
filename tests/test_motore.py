"""Prove su dati sintetici: niente sguardi al futuro, dal vivo == simulazione, contabilita' corretta."""
import csv, gzip, os, shutil
import numpy as np, pytest
from predittore import usdc
from predittore.confronto import Confronto, stato_mercato
from predittore.features import SYMBOLS, LOOKBACK, compute, feature_names
from predittore.libro import Libro
from predittore.modello import DIR, Modello
from predittore.motore import Motore
from predittore.orizzonti import carica
from predittore.portafoglio import Portafoglio, RegoleLunghe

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


@pytest.fixture(scope="module")
def dati_lunghi():
    g = np.random.default_rng(5); n = LOOKBACK + 3 * 3600; D = {}
    for j, s in enumerate(SYMBOLS):
        v = g.exponential(2, n); p = 100 * (j + 1) * np.exp(np.cumsum(g.normal(0, 1e-4, n)))
        D[s] = np.column_stack([p, v, g.integers(1, 50, n), v * g.random(n), v * p])
    return D


def test_15_e_60_in_parallelo(dati_lunghi, tmp_path):
    """Verifiche esatte alla scadenza, 1 minuto invariato, ripartenza e buco di connessione gestiti."""
    D, mod = dati_lunghi, Modello(); n = len(D["BTCUSDT"]); p = D["BTCUSDT"][:, 0]
    m = Motore(mod, str(tmp_path / "a"), carica(str(tmp_path / "a"))); solo = Motore(mod)
    for k in range(n):
        for q in (m, solo):
            if k == LOOKBACK + 5: q.avvia()
            for s in SYMBOLS: q.ricevi(s, T0 + k, tuple(D[s][k]))
    assert m.conta == solo.conta and [v["s"] for v in m.storia] == [v["s"] for v in solo.storia]
    for o in m.orizzonti:
        assert len(o.storia) + len(o.aperte) == len(m.storia) + 1 and len(o.aperte) == o.min and not o.conta["scartate"]
        for v in o.storia:
            i = v["e"] - T0; r = p[i + 1 + o.sec] / p[i + 1] - 1
            X = compute({s: D[s][i - LOOKBACK + 1:i + 1] for s in SYMBOLS}, [LOOKBACK - 1], [v["e"]])
            assert v["s"] == pytest.approx(float(o.m.punteggio(X)[0]), abs=1e-3)
            assert v["mossa_bps"] == pytest.approx(r * 1e4) and v["esito"] == ("giusta" if (r > 0) == v["su"] else "sbagliata")
        assert sum(o.conta["tutte"][1:]) == len(o.storia)
    for a, b in zip(m.orizzonti, carica(str(tmp_path / "a"))):
        assert b.aperte == a.aperte and b.conta == a.conta
        assert [q.valore for q in b.S.p.values()] == pytest.approx(a.S.ora)
        # riavvio: se il prezzo alla scadenza c'e' la previsione vale, altrimenti e' scartata
        e = a.aperte[-1]["e"] + 60 * a.min; primo = a.aperte[0]
        b.prevedi(X, e, False); b.ingresso(lambda sec: None if sec == primo["e"] + a.sec + 1 else 50.0)
        assert b.conta["scartate"] == 1 and b.conta["tutte"][1] == a.conta["tutte"][1] + a.min - 1


def test_regole_lunghe():
    r = RegoleLunghe(costo_bps=10); r.scadenza(100, True, False, 0); r.scadenza(101, False, True, 0)
    v = dict(zip(r.NOMI, r.valori(99.99)))
    assert v["senza_costi"] == pytest.approx(101 * 1.01) and v["con_costi"] == pytest.approx(100 * .999 * 1.01 * .998 * 1.01)
    assert v["sicure"] == pytest.approx(100 * .999 * 1.01) and v["prudente"] == 100 and v["compra_e_tieni"] == pytest.approx(99.99)


def _usdc(D):
    g = np.random.default_rng(9); m = D["BTCUSDT"].copy()
    m[:, 0] *= np.exp(g.normal(0, 5e-5, len(m))); return m


def test_usdc_senza_futuro(dati):
    u = _usdc(dati); i = LOOKBACK + 100; a = usdc.compute(dati["BTCUSDT"], u, [i])
    assert a.shape == (1, len(usdc.nomi()))
    b, w = dati["BTCUSDT"].copy(), u.copy(); b[i + 1:] *= 3; w[i + 1:] *= 3
    assert np.array_equal(a, usdc.compute(b, w, [i]))


def test_confronto_non_cambia_il_modello_attuale(dati, tmp_path):
    """Previsioni attuali identiche con e senza confronto; conteggi, file e ripartenza coerenti."""
    u, d = _usdc(dati), str(tmp_path); m = Motore(Modello(), d, confronto=Confronto(d)); solo = Motore(Modello())
    for k in range(len(u)):
        for q in (m, solo):
            if k == LOOKBACK + 5: q.avvia()
            for s in SYMBOLS: q.ricevi(s, T0 + k, tuple(dati[s][k]))
        m.ricevi(usdc.USDC, T0 + k, tuple(u[k]))
    assert m.storia and [v["s"] for v in m.storia] == [v["s"] for v in solo.storia]
    righe = list(csv.DictReader(open(tmp_path / "confronto.csv")))
    assert len(righe) == len(m.storia)
    for r, v in zip(righe, m.storia):
        i = v["e"] - T0; X = compute({s: dati[s][i - LOOKBACK + 1:i + 1] for s in SYMBOLS}, [LOOKBACK - 1], [v["e"]])
        U = usdc.compute(dati["BTCUSDT"][i - LOOKBACK + 1:i + 1], u[i - LOOKBACK + 1:i + 1], [LOOKBACK - 1])
        s = float(m.confronto.m.punteggio(np.hstack([X, U]))[0])
        assert float(r["s_usdc"]) == pytest.approx(s, abs=1e-3)
        assert int(r["usdc"]) == int((v["mossa_bps"] > 0) == (s > 0)) and int(r["attuale"]) == int(v["esito"] == "giusta")
    assert Confronto(d).conta == m.confronto.conta


def test_senza_usdc_si_prevede_lo_stesso(dati, tmp_path):
    m = Motore(Modello(), confronto=Confronto())
    for k in range(LOOKBACK + 200):
        if k == LOOKBACK + 5: m.avvia()
        for s in SYMBOLS: m.ricevi(s, T0 + k, tuple(dati[s][k]))
    assert len(m.storia) >= 2 and m.stato()["calma"]["stato"] and not any(q["usdc"][1] for q in m.confronto.conta.values())


def test_semaforo(): assert [stato_mercato(v) for v in (1.9, 2, 4.9, 5)] == ["calmo", "normale", "normale", "agitato"]


def test_libro(tmp_path):
    b = Libro(str(tmp_path)); d = dict(bids=[[str(100 - i), "2"] for i in range(20)], asks=[[str(101 + i), "1"] for i in range(20)])
    for k in range(125): b.ricevi("btcusdt@depth20", d, ora=T0 + 86400 - 60 + k)     # a cavallo della mezzanotte
    b.scrivi(); f = sorted((tmp_path / "libro").iterdir()); assert len(f) == 2
    R = [r for q in f for r in csv.DictReader(gzip.open(q, "rt"))]
    assert len(R) == 125 and (R[0]["compra"], R[0]["vende"], R[0]["q_compra5"], R[0]["q_vende20"]) == ("100", "101", "10", "20")
