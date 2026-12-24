"""Prove su dati sintetici: niente sguardi al futuro, dal vivo == simulazione, contabilita' corretta."""
import asyncio, csv, gzip, json, os, shutil, time
import numpy as np, pytest
from predittore import usdc
from predittore.confronto import Confronto, stato_mercato
from predittore.features import SYMBOLS, LOOKBACK, compute, feature_names
from predittore.libro import Libro
from predittore.lighter import REGOLE, Lighter, ModelloLighter, compute as lighter_compute
from predittore.modello import DIR, Modello
from predittore.motore import Motore
from predittore.orizzonti import carica
from predittore.rapido import Rapido
from predittore.ricontrollo import Ricontrollo
from predittore.portafoglio import Portafoglio, RegoleLunghe, Strategie
from predittore.versioni import registro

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
        f = tmp_path / "a" / f"previsioni_{a.min}.csv"; righe = f.read_bytes().splitlines(); k = m.prestazioni.conta[f"{a.min}m-v1"]
        assert [k["giuste"], k["n"]] == a.conta["tutte"] and [k["giuste_alta"], k["n_alta"]] == a.conta["alta"]
        f.write_bytes(b"\r\n".join(r.rsplit(b",", 1)[0] for r in righe) + b"\r\n")      # come prima delle versioni
        assert Motore(mod, str(tmp_path / "a"), carica(str(tmp_path / "a"))).prestazioni.conta[f"{a.min}m-v1"] == pytest.approx(k)
        assert f.read_bytes().splitlines() == righe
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


class Finta:
    p = None

    def prezzo(self):
        if self.p is None: raise OSError
        return self.p


def test_guida_usdc_e_confronto(dati, tmp_path):
    """Guida il modello con USDC, l'altro e' identico a quando girava da solo; file, conteggi e ripartenza coerenti."""
    u, d = _usdc(dati), str(tmp_path); solo = Motore(Modello()); m = Motore(Modello(), d, confronto=Confronto(d), rapido=Rapido(d, Finta()))
    for k in range(len(u)):
        for q in (m, solo):
            if k == LOOKBACK + 5: q.avvia()
            for s in SYMBOLS: q.ricevi(s, T0 + k, tuple(dati[s][k]))
        m.ricevi(usdc.USDC, T0 + k, tuple(u[k]))
        if m.attesa: m.rapido.borsa.p = dati["BTCUSDT"][k, 0]; m.rapido.misura(m.attesa["e"], time.perf_counter())   # ingresso immediato
    righe, p = list(csv.DictReader(open(tmp_path / "confronto.csv"))), dati["BTCUSDT"][:, 0]
    assert m.storia and len(righe) == len(m.storia) == len(solo.storia)
    for r, v, w in zip(righe, m.storia, solo.storia):
        i = v["e"] - T0; X = compute({s: dati[s][i - LOOKBACK + 1:i + 1] for s in SYMBOLS}, [LOOKBACK - 1], [v["e"]])
        U = usdc.compute(dati["BTCUSDT"][i - LOOKBACK + 1:i + 1], u[i - LOOKBACK + 1:i + 1], [LOOKBACK - 1])
        assert v["s"] == pytest.approx(float(Modello(os.path.join(DIR, "usdc")).punteggio(np.hstack([X, U]))[0]), abs=1e-3)
        assert float(r["s_attuale"]) == pytest.approx(w["s"])
        assert int(r["usdc"]) == int(v["esito"] == "giusta") and int(r["attuale"]) == int(w["esito"] == "giusta")
    assert Confronto(d).conta == m.confronto.conta
    R = list(csv.DictReader(open(tmp_path / "rapido.csv")))
    assert len(R) == len(m.storia) - 1 and Rapido(d).conta == m.rapido.conta
    for r in R:
        i = int(r["e"]) - T0; assert int(r["rapido"]) == int((p[i + 60] > p[i]) == (r["su"] == "1"))
    r = Motore(Modello(), d, confronto=Confronto(d)); assert r.conta == m.conta          # stesso modello: si continua
    assert Motore(Modello(), d).conta["tutte"] == [0, 0]                                   # modello diverso: si riparte


def test_rapido_senza_rete():
    r = Rapido(borsa=Finta())
    for e in (59, 119, 179): r.misura(e, 0); r.verifica(dict(e=e, su=True, esito="giusta"))
    assert r.stato()["n"] == 0


def test_senza_usdc_si_prevede_lo_stesso(dati, tmp_path):
    m = Motore(Modello(), confronto=Confronto())
    for k in range(LOOKBACK + 200):
        if k == LOOKBACK + 5: m.avvia()
        for s in SYMBOLS: m.ricevi(s, T0 + k, tuple(dati[s][k]))
    assert [v["s"] for v in m.storia] == [float(m.confronto.senza.punteggio(compute({s: dati[s][v["e"] - T0 - LOOKBACK + 1:v["e"] - T0 + 1] for s in SYMBOLS}, [LOOKBACK - 1], [v["e"]]))[0]) for v in m.storia]
    assert len(m.storia) >= 2 and m.stato()["calma"]["riserva"] and not any(q["usdc"][1] for q in m.confronto.conta.values())


def test_semaforo(): assert [stato_mercato(v) for v in (1.9, 2, 4.9, 5)] == ["calmo", "normale", "normale", "agitato"]


def test_libro(tmp_path):
    b = Libro(str(tmp_path)); d = dict(bids=[[str(100 - i), "2"] for i in range(20)], asks=[[str(101 + i), "1"] for i in range(20)])
    for k in range(125): b.ricevi("btcusdt@depth20", d, ora=T0 + 86400 - 60 + k)     # a cavallo della mezzanotte
    b.scrivi(); f = sorted((tmp_path / "libro").iterdir()); assert len(f) == 2
    R = [r for q in f for r in csv.DictReader(gzip.open(q, "rt"))]
    assert len(R) == 125 and (R[0]["compra"], R[0]["vende"], R[0]["q_compra5"], R[0]["q_vende20"]) == ("100", "101", "10", "20")


def test_ricontrollo_vivo_uguale_a_simulazione(dati, tmp_path):
    """Le quattro regole dal vivo danno gli stessi conti di una simulazione scritta a parte; previsioni invariate."""
    u, d, p = _usdc(dati), str(tmp_path), dati["BTCUSDT"][:, 0]; c = Ricontrollo(d); S, V = {}, {}; vero = c.segnale
    c.segnale = lambda e, s, nuovo=False, modello=None, vol=0: (S.__setitem__(e - T0, 5 * s), V.__setitem__(e - T0, vol / 20), vero(e, 5 * s, nuovo, modello, vol / 20))   # amplificato: servono anche segnali forti e stop
    m, solo = Motore(Modello(), confronto=Confronto(), ricontrollo=c), Motore(Modello(), confronto=Confronto())
    for k in range(len(u)):
        for q in (m, solo):
            if k == LOOKBACK + 5: q.avvia()
            for s in SYMBOLS: q.ricevi(s, T0 + k, tuple(dati[s][k]))
            q.ricevi(usdc.USDC, T0 + k, tuple(u[k]))
    assert [v["s"] for v in m.storia] == [v["s"] for v in solo.storia] and m.conta == solo.conta
    T = sorted(S); assert T == list(range(T[0], len(u), 5)) and (T0 + T[0] + 1) % 5 == 0
    i = next(k for k in T if (T0 + k + 1) % 60); U = [LOOKBACK - 1]; a = slice(i - LOOKBACK + 1, i + 1)
    X = np.hstack([compute({s: dati[s][a] for s in SYMBOLS}, U, [T0 + i]), usdc.compute(dati["BTCUSDT"][a], u[a], U)])
    assert S[i] / 5 == pytest.approx(float(Modello(os.path.join(DIR, "usdc")).punteggio(X)[0]), abs=1e-3)
    righe = list(csv.DictReader(open(tmp_path / "ricontrollo.csv"))); assert len(righe) >= 5
    for r in righe:
        e = int(r["e"]) - T0; v = 1 if S[e] > 0 else -1; g = lambda k: v * (p[k + 1] / p[e + 1] - 1) * 1e4
        chiudi = next((k for k in range(e + 5, e + 60, 5) if v * S[k] < -.5), e + 60)
        corre = next(k for k in range(e + 60, e + 601, 5) if v * S[k] < 0 or k == e + 600)
        for nome, k in (("aspetta", e + 60), ("chiudi", chiudi), ("corre", corre)):
            assert int(r[f"{nome}_sec"]) == k - e and float(r[f"{nome}_bps"]) == pytest.approx(g(k), abs=1e-6)
    pos = bps = ordini = 0; E = [k for k in T if k + 1 < len(p)]
    for k, dopo in zip(E, E[1:] + [None]):
        n = np.sign(S[k]) if abs(S[k]) > 1.5 else 0 if pos * S[k] < -1 else pos; ordini += abs(n - pos); pos = n
        if dopo: bps += pos * (p[dopo + 1] / p[k + 1] - 1) * 1e4
    f, q = c.conti["1m-v2"]["forte"], c.P["forte"]; assert f["ordini"] + abs(q.pos) == ordini > 2
    assert f["bps"] / 1e4 + q.guadagno(p[E[-1] + 1]) / 1e4 == pytest.approx(bps / 1e4, abs=1e-6)      # somma di passi contro prezzo finale
    chiuse, su, blocco, stop = [], 0, 0, 0                                       # "protetta"
    for k in E:
        x, prima = S[k], su
        if su and su * (p[k] / p[i0 + 1] - 1) * 1e4 < -5 * V[i0]: blocco, su, stop = su, 0, stop + 1
        if blocco * x < 1.5: blocco = 0
        n = np.sign(x) if abs(x) > 1.5 else 0 if su * x < -1 else su
        if blocco and n == blocco: n = 0
        if prima and n != prima: chiuse.append(prima * (p[k + 1] / p[i0 + 1] - 1) * 1e4)
        if n and n != prima: i0 = k
        su = n
    g = c.conti["1m-v2"]["protetta"]; assert stop and g["ordini"] == 2 * len(chiuse) and g["bps"] == pytest.approx(sum(chiuse))
    r = Ricontrollo(d); assert r.n == c.n and r.somma == pytest.approx(c.somma)


def test_ricontrollo_conti_separati_per_modello(tmp_path):
    """Due modelli nella stessa cartella non mescolano i conti, nemmeno dopo un riavvio; il vecchio ricontrollo.json resta valido."""
    d = str(tmp_path); json.dump(dict(bps=7.0, ordini=4), open(tmp_path / "ricontrollo.json", "w"))
    c = Ricontrollo(d); prezzo = lambda k: 100 + k / 100
    def minuti(c, modello, da, a, s):
        for e in range(da * 60 - 1, a * 60 - 1, 5): c.segnale(e, s, (e + 1) % 60 == 0, modello if (e + 1) % 60 == 0 else None); c.esegui(prezzo)
    minuti(c, "1m-v2", 1, 5, 2.0); vecchi = c.n; assert vecchi == 0 and len(c.aperte) == 4      # "corre" e' ancora dentro
    minuti(c, "1m-v3", 5, 7, -2.0)
    assert {m: q["n"] for m, q in c.conti.items()} == {"1m-v2": 4, "1m-v3": 0}
    assert c.conti["1m-v2"]["forte"]["ordini"] == 4 + 2 and c.conti["1m-v2"]["forte"]["bps"] > 7     # apre e chiude sul suo conto
    assert c.conti["1m-v3"]["forte"]["ordini"] == 0 and c.stato()["vivo"]["forte"]["aperta"]["cent"] < 0
    minuti(c, "1m-v3", 7, 8, 2.0); r = Ricontrollo(d)
    assert r.modello == "1m-v3" and {m: q["n"] for m, q in r.conti.items()} == {m: q["n"] for m, q in c.conti.items()} == {"1m-v2": 4, "1m-v3": 2}
    assert r.conti["1m-v2"]["somma"] == pytest.approx(c.conti["1m-v2"]["somma"]) and r.conti["1m-v2"]["forte"] == c.conti["1m-v2"]["forte"]
    assert r.conti["1m-v3"]["protetta"]["ordini"] == c.conti["1m-v3"]["protetta"]["ordini"] + 2       # l'aperta vale chiusa all'ultimo minuto


def test_ricontrollo_buco_nei_dati():
    c = Ricontrollo(); c.segnale(59, 2, True); c.esegui(lambda k: 100.0); assert c.pos == 1 and len(c.aperte) == 1
    c.segnale(64, -.4); c.esegui(lambda k: 101.0); v = c.stato()["vivo"]["forte"]; assert v["n"] == 0 and v["cent"] is None and v["aperta"]["cent"] == pytest.approx(100) and "chiudi_bps" not in c.aperte[0]
    c.segnale(69, -.6); c.esegui(lambda k: 101.0); assert c.aperte[0]["chiudi_sec"] == 10 and c.stato()["adesso"]["chiusa"] == 10
    c.segnale(200, 0); assert not c.aperte and c.pos == 0 and c.stato()["vivo"]["forte"] == dict(cent=pytest.approx(100), n=1, aperta=None) and c.n == 0


def test_modelli_registrati():
    """Se fallisce, un modello e' cambiato: va registrato con un nome nuovo (python -m predittore.versioni registra ...)."""
    assert [Modello(os.path.join(DIR, c)).id for c in ("", "usdc", "15", "60")] == ["1m-v1", "1m-v2", "15m-v1", "60m-v1"]
    assert ModelloLighter().id == "lighter-v1"
    assert all(q["prove"] for q in registro().values())


def test_versioni_su_dati_vecchi_e_nuovi(dati, tmp_path):
    """Ogni riga porta il modello che l'ha prodotta; i file nati prima si completano e i conti si ricostruiscono uguali."""
    u, d = _usdc(dati), str(tmp_path); crea = lambda: Motore(Modello(), d, carica(d), Confronto(d), ricontrollo=Ricontrollo(d)); m = crea()
    def corri(m, da, a, senza_usdc=()):
        for k in range(da, a):
            for s in SYMBOLS: m.ricevi(s, T0 + k, tuple(dati[s][k]))
            if k not in senza_usdc: m.ricevi(usdc.USDC, T0 + k, tuple(u[k]))
            if (T0 + k + 1) % 60 == 0: m.forza()
            if k == LOOKBACK + 5: m.avvia()
    corri(m, 0, len(u), range(LOOKBACK + 400, LOOKBACK + 600))       # USDC sparisce per un po': guida il primo modello
    leggi = lambda f: list(csv.DictReader(open(tmp_path / f, newline="")))
    P, C = leggi("previsioni.csv"), leggi("confronto.csv"); assert {r["modello"] for r in P} == {"1m-v1", "1m-v2"}
    vivo = lambda m: {q["id"]: q["vivo"] for q in m.stato()["modelli"]}
    def uguali(a, b):
        assert a.keys() == b.keys()
        for k in a: assert a[k] == (b[k] and pytest.approx(b[k])), k
    v = vivo(m); mosse = {r["e"]: r for r in P if r["esito"] in ("giusta", "sbagliata")}
    for i, col in (("1m-v1", "s_attuale"), ("1m-v2", "s_usdc")):
        S = {r["e"]: r["s"] for r in P if r["modello"] == i and r["e"] in mosse} | {r["e"]: r[col] for r in C}
        assert v[i]["n"] == len(S) and v[i]["giuste"] == sum((float(s) > 0) == (float(mosse[e]["mossa_bps"]) > 0) for e, s in S.items())
    uguali(vivo(crea()), v)
    for f in tmp_path.glob("*.csv"):                                     # torna al formato di prima delle versioni
        R = leggi(f.name); nomi = [c for c in R[0] if not c.startswith("modello") and c != "regole"]
        with open(f, "w", newline="") as h: w = csv.DictWriter(h, nomi, extrasaction="ignore"); w.writeheader(); w.writerows(R)
    r = crea(); uguali(vivo(r), v); assert leggi("previsioni.csv") == P and leggi("confronto.csv") == C


class SegnaleFinto:
    """Al posto del modello di Lighter: un segnale noto, abbastanza forte da far muovere tutte le regole."""
    id, cfg = "lighter-v1", dict(soglia_alta=1.25)

    def __init__(self): self.dati = []

    def punteggio(self, X):
        self.dati.append(X[0].copy()); return np.array([3 * np.sin(len(self.dati) / 9)])


def _scambi(D, seme=4):
    """Scambi casuali su Lighter: (secondi unix, prezzo, quantita', ha fretta chi compra)."""
    g = np.random.default_rng(seme); p = D["BTCUSDT"][:, 0]; k = np.sort(g.integers(0, len(p) * 1000, 6 * len(p))) / 1000; su = g.random(len(k)) < .5
    return [(T0 + t, round(p[int(t)] * (1 + (3e-5 if a else -3e-5)), 6), float(q), bool(a)) for t, q, a in zip(k, g.exponential(.1, len(k)), su)]


def test_lighter_uguale_a_simulazione(dati, tmp_path):
    """Le tre regole danno gli stessi euro di una simulazione scritta a parte; il resto del programma non cambia."""
    u, d, F, tutti = _usdc(dati), str(tmp_path), SegnaleFinto(), _scambi(dati); L = Lighter(d, F); S = {}; vero = L._decidi
    def spia(e, *a):
        vero(e, *a)
        if L.ultimo and L.ultimo[0] == e: S[e] = L.ultimo[1]
    L._decidi = spia
    m, solo = Motore(Modello(), confronto=Confronto(), ricontrollo=Ricontrollo(), lighter=L), Motore(Modello(), confronto=Confronto(), ricontrollo=Ricontrollo()); j = 0
    for k in range(len(u)):
        while j < len(tutti) and tutti[j][0] < T0 + k + 1: L.scambio(*tutti[j]); j += 1
        for q in (m, solo):
            if k == LOOKBACK + 5: q.avvia()
            for s in SYMBOLS: q.ricevi(s, T0 + k, tuple(dati[s][k]))
            q.ricevi(usdc.USDC, T0 + k, tuple(u[k]))
    assert L.guasto is None and [v["s"] for v in m.storia] == [v["s"] for v in solo.storia] and m.ricontrollo.stato() == solo.ricontrollo.stato()
    assert len(S) > 50 and all((e + 1) % 5 == 0 for e in S)
    def prezzo(t, acquisto): return next(x[1] for x in reversed(tutti) if x[0] <= t and x[3] == acquisto)
    for r, (ogni, soglia) in REGOLE.items():
        pos, v, entrata = 0, 100.0, None
        for e in [e for e in S if (e + 1) % ogni == 0 and e + 1.6 <= L.attese[0][0] - 1e-6]:
            n = 1 if S[e] > soglia else -1 if S[e] < -soglia else pos
            if n == pos: continue
            if pos: v *= np.exp(pos * np.log(prezzo(e + 1.6, pos < 0) / entrata))
            pos, entrata = n, prezzo(e + 1.6, n > 0)
        assert L.conti[r]["pos"] == pos and L.conti[r]["valore"] == pytest.approx(v, rel=1e-9)
    assert L.conti["cinque"]["chiuse"] >= 2
    e = max(S); i = e - T0; X = F.dati[-1]                 # indicatori: ricalcolati a parte, con le sole righe fino a e
    M = np.zeros((i + 1, 5)); ab = {}
    for t, p, q, a in tutti:
        k = int(t) - T0
        if k > i: break
        ab[a] = p; M[k, 1:] += (q, 1, q * a, q * p)
        if len(ab) == 2: M[k, 0] = sum(ab.values()) / 2
    for k in range(1, i + 1): M[k, 0] = M[k, 0] or M[k - 1, 0]
    assert X[184:] == pytest.approx(lighter_compute(dati["BTCUSDT"][:i + 1], M, [(ab[True] - ab[False]) / M[i, 0] * 1e4], [i])[0], rel=1e-3, abs=1e-3)
    r = Lighter(d, F); assert {k: c["chiuse"] for k, c in r.conti.items()} == {k: c["chiuse"] for k, c in L.conti.items()}
    F.id = "lighter-v9"; assert not any(c["chiuse"] for c in Lighter(d, F).conti.values())      # modello nuovo, conti nuovi
    P = Motore(Modello(), d, lighter=r).prestazioni; assert P.conta["lighter-v1"] == pytest.approx(m.prestazioni.conta["lighter-v1"])


def test_lighter_assente_o_guasto_non_ferma_il_resto(dati):
    u = _usdc(dati); rotto = Lighter(modello=SegnaleFinto()); rotto._decidi = lambda *a: 1 / 0
    M = [Motore(Modello(), confronto=Confronto(), ricontrollo=Ricontrollo(), lighter=x) for x in (None, Lighter(modello=SegnaleFinto()), rotto)]
    for k in range(LOOKBACK + 200):
        for m in M:
            if k == LOOKBACK + 5: m.avvia()
            for s in SYMBOLS: m.ricevi(s, T0 + k, tuple(dati[s][k]))
            m.ricevi(usdc.USDC, T0 + k, tuple(u[k]))
    a, b, c = ([v["s"] for v in m.storia] for m in M); assert len(a) >= 2 and a == b == c
    assert "ZeroDivisionError" in M[2].stato()["lighter"]["guasto"] and M[1].stato()["lighter"]["manca"] is None
    async def senza_rete():
        t = asyncio.create_task(rotto.ascolta("ws://127.0.0.1:9")); await asyncio.sleep(.5); assert not t.done() and not rotto.collegato; t.cancel()
    asyncio.run(senza_rete())


def test_lighter_buco_e_mezzanotte():
    L = Lighter(modello=SegnaleFinto()); L.scambio(T0 + .1, 100.0, 1, True); L.scambio(T0 + .2, 99.0, 1, False)
    L._porta("minuto", 1, 100.0, 99.0, T0); assert L.stato()["vivo"]["minuto"]["valore"] == pytest.approx(99)      # si chiuderebbe a 99
    L.scambio(T0 + 200, 150.0, 1, True); c = L.conti["minuto"]                                                      # buco: chiude all'ultimo prezzo noto
    assert c["pos"] == 0 and c["valore"] == pytest.approx(99) and L.inizio == T0 + 200 and L.bid is None
    m = T0 // 86400 * 86400 + 86400 - 1; L._matrice = lambda e: (np.ones((LOOKBACK, 5)), 1.0); L.m.punteggio = lambda X: np.array([9.0])
    L._decidi(m, np.zeros((1, 173)), np.ones((LOOKBACK, 5)), np.ones((LOOKBACK, 5))); assert set(L.attese[-1][3].values()) == {0}


def test_lighter_messaggi():
    x = lambda n, t, p, a, tipo="trade": dict(trade_id=n, timestamp=T0 * 1000 + t, price=p, size="0.5", is_maker_ask=a, type=tipo)
    L = Lighter(modello=SegnaleFinto()); d = dict(type="update/trade", trades=[x(2, 300, "99.0", False), x(1, 200, "100.0", True)], liquidation_trades=[x(3, 400, "50", False, "liquidation")])
    L.messaggio(dict(type="connected")); L.messaggio(d); L.messaggio(d)           # il secondo invio e' un doppione
    assert (L.ask, L.bid) == (100, 99) and L.sec[T0][2:] == [.5, 1, 0, 49.5]


def test_attendi():
    """Con un segnale debole resta fuori e non paga; con uno forte opera. Chi aveva gia' uno stato salvato non perde il grafico."""
    s = Strategie(dict(lenta=dict(emivita_min=120, soglia=1.0)))
    s.decidi(.2, 0, False); s.minuto(.01)
    assert s.p["attendi"].valore == 100 and s.p["attendi"].ordini == 0
    s.decidi(-2, 0, True); s.minuto(-.01); s.decidi(.1, 0, False); s.minuto(.05)
    assert s.p["attendi"].valore == pytest.approx(100 * .999 * 1.01 * .999) and s.p["attendi_senza_costi"].valore == pytest.approx(101)


def test_stato_salvato_prima_di_attendi(tmp_path):
    vecchie = ("senza_costi", "con_costi", "lenta", "prudente")
    json.dump(dict(modello="base", storia=[], curva=[[T0, 1.0, 2.0, 3.0, 4.0, 5.0]], conta=dict(tutte=[0, 0], alta=[0, 0], pari=0, scartate=0), prezzo0=1.0,
                   ema=0.0, var=1.0, p={k: [i + 1.0, 7] for i, k in enumerate(vecchie)}), open(tmp_path / "stato.json", "w"))
    m = Motore(Modello(), str(tmp_path)); r = dict(zip([*m.S.NOMI, "compra_e_tieni"], m.curva[0][1:]))
    assert r == dict(senza_costi=1, con_costi=2, attendi_senza_costi=100, attendi=100, lenta=3, prudente=4, compra_e_tieni=5)
    assert m.S.p["lenta"].valore == 3 and m.S.p["attendi"].valore == 100
