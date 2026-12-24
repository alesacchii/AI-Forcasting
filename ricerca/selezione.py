"""Prove riproducibili del filtro a 1 minuto. Eseguire come modulo dalla radice."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np

from predittore.confronto import volatilita
from predittore.modello import carica
from predittore.selezione import COSTO_BPS, STOP, TAKE, livelli, seleziona, verifica
from predittore.features import SYMBOLS, LOOKBACK, compute
from predittore.micro import indicatori
from predittore.usdc import USDC


def timestamp(data):
    return int(datetime.fromisoformat(data).replace(tzinfo=timezone.utc).timestamp())


def prepara(src, dest, fine, passo=20):
    """Griglia a :19, :39 e :59 per il fit, solo :59 per la misura."""
    src, dest = Path(src), Path(dest)
    start = int(np.load(src / "start.npy"))
    dati = {s: np.load(src / (s + ".npy"), mmap_mode="r") for s in SYMBOLS + [USDC]}
    n = timestamp(fine) - start
    if n <= LOOKBACK or any(len(a) < n for a in dati.values()):
        raise ValueError("periodo non coperto dai dati")
    p = dati["BTCUSDT"][:, 0]
    t = np.arange(passo - 1, n - 61, passo)
    t = t[t >= LOOKBACK]
    dest.mkdir(exist_ok=True, parents=True)
    np.save(dest / "t.npy", t + start)
    np.save(dest / "r.npy", (p[t + 61] / p[t + 1] - 1) * 1e4)
    for k in range(0, len(t), 86400 // passo):
        i = t[k:k + 86400 // passo]
        lo = i[0] - LOOKBACK
        d = {s: a[lo:i[-1] + 1] for s, a in dati.items()}
        x = compute(d, i - lo, start + i)
        z = indicatori(x, d["BTCUSDT"], d[USDC], i - lo)
        if k == 0:
            out = np.lib.format.open_memmap(dest / "x.npy", mode="w+", dtype="f4",
                                            shape=(len(t), z.shape[1]))
        out[k:k + len(i)] = z


def dati(cartella):
    return tuple(np.load(Path(cartella) / (s + ".npy"), mmap_mode="r") for s in ("t", "x", "r"))


def fit(cartella, fine, colonne=None):
    t, x, r = dati(cartella)
    # L'ultimo bersaglio deve essere gia' noto prima del confine temporale.
    k = (t + 61 < timestamp(fine)) & (r != 0)
    param = dict(objective="binary", learning_rate=.04, num_leaves=31, min_data_in_leaf=1500,
                 max_bin=63, feature_fraction=.4, bagging_fraction=.65, bagging_freq=1,
                 lambda_l2=10, num_threads=4, verbose=-1, seed=7, force_col_wise=True, deterministic=True)
    return lgb.train(param, lgb.Dataset(x[k, :colonne], r[k] > 0), 240)


def addestra(cartella, fine, destinazione):
    modello = fit(cartella, fine)
    destinazione = Path(destinazione)
    destinazione.mkdir(exist_ok=True, parents=True)
    modello.save_model(str(destinazione / "direzione.txt"))
    t, _, _ = dati(cartella)
    da = datetime.fromtimestamp(int(t[0]), timezone.utc).date()
    a = datetime.fromtimestamp(timestamp(fine) - 1, timezone.utc).date()
    cfg = dict(mercato="BTCUSDT", addestrato=f"{da} / {a}", soglia_alta=.11,
               file=["direzione.txt"], taratura_di=["soglia_alta"])
    (destinazione / "config.json").write_text(json.dumps(cfg, indent=1) + "\n")


def intervallo(giorni, ok, validi):
    """Bootstrap di giorni interi, incluse le giornate senza segnali."""
    g = giorni - giorni.min()
    giuste = np.bincount(g, weights=ok & validi)
    n = np.bincount(g, weights=validi)
    ind = np.random.default_rng(42).integers(len(n), size=(10000, len(n)))
    den = n[ind].sum(1)
    if not den.any():
        return None
    return np.quantile(giuste[ind].sum(1)[den > 0] / den[den > 0], [.025, .975]).tolist()


def misura(cartella, modello, da, fine):
    cartella, modello = Path(cartella), Path(modello)
    cfg = json.loads((modello / "config.json").read_text())
    if cfg["addestrato"].split(" / ")[1] >= da:
        raise ValueError("periodo di prova sovrapposto all'addestramento")
    t, x, r = dati(cartella / "ds")
    k = (t >= timestamp(da)) & (t + 61 < timestamp(fine)) & ((t + 1) % 60 == 0)
    t, x, r = t[k], x[k], r[k]
    p = carica(str(modello / "direzione.txt")).predict(x, num_threads=4)
    lato = np.where(p > .5, 1, -1)
    scelti = seleziona(p, cfg["soglia_alta"]) != 0
    vol = volatilita(x)
    prezzi = np.load(cartella / "npy/BTCUSDT.npy", mmap_mode="r")[:, 0]
    i = t + 1 - int(np.load(cartella / "npy/start.npy"))
    if not np.allclose((prezzi[i + 60] / prezzi[i] - 1) * 1e4, r):
        raise ValueError("prezzi disallineati")
    risultati = []
    motivi = dict(stop=0, take=0, scadenza=0)
    for j in np.flatnonzero(scelti):
        a = i[j]
        stop, take = livelli(prezzi[a], lato[j], vol[j])
        for sec in range(1, 60):
            motivo = verifica(prezzi[a + sec], lato[j], stop, take)
            if motivo:
                break
        motivi[motivo or "scadenza"] += 1
        risultati.append(lato[j] * (prezzi[a + sec + 1] / prezzi[a] - 1) * 1e4)

    esatti = lato * r > 0
    def precisione(mask):
        validi = mask & (r != 0)
        return dict(n=int(validi.sum()), giuste=int(esatti[validi].sum()),
                    pari=int((mask & (r == 0)).sum()),
                    precisione=float(esatti[validi].mean()) if validi.any() else None,
                    ic95_giorni=intervallo(t // 86400, esatti, validi))

    def rendimento(bps):
        if not len(bps):
            return None
        return dict(media_bps=float(np.mean(bps)), netto_bps=float(np.mean(bps) - COSTO_BPS),
                    percentile_1_bps=float(np.percentile(bps, 1)), peggior_bps=float(np.min(bps)))

    return dict(da=da, fine_esclusa=fine, addestrato=cfg["addestrato"],
                minuti=len(t), segnali=int(scelti.sum()), copertura=float(scelti.mean()),
                giorni_con_segnali=len(np.unique(t[scelti] // 86400)),
                tutti=precisione(np.ones(len(t), bool)), selezionati=precisione(scelti),
                sale=precisione(scelti & (lato == 1)), scende=precisione(scelti & (lato == -1)),
                tutti_bps=float(np.mean(lato * r)), a_scadenza=rendimento((lato * r)[scelti]),
                con_soglie=rendimento(risultati), uscite=motivi)


def rapporto(radice):
    inverno = radice / "conferma"
    vecchio = inverno / "modello"
    attuale = Path("modello/selezione")
    soglie = {json.loads((m / "config.json").read_text())["soglia_alta"] for m in (vecchio, attuale)}
    if len(soglie) != 1:
        raise ValueError("soglie diverse nelle prove")
    periodi = dict(gennaio_febbraio=misura(inverno, vecchio, "2026-01-01", "2026-03-01"),
                   marzo_maggio=misura(radice / "primavera", vecchio, "2026-03-01", "2026-06-01"),
                   dicembre=misura(radice / "dic", attuale, "2026-12-01", "2026-12-24"))
    totale = {k: sum(q[k] for q in periodi.values()) for k in ("minuti", "segnali")}
    totale["copertura"] = totale["segnali"] / totale["minuti"]
    for gruppo in ("tutti", "selezionati"):
        a = {k: sum(q[gruppo][k] for q in periodi.values()) for k in ("n", "pari", "giuste")}
        a["precisione"] = a["giuste"] / a["n"] if a["n"] else None
        totale[gruppo] = a
    out = dict(soglia=.5 + soglie.pop(), stop=STOP, take=TAKE, costo_bps=COSTO_BPS,
               totale=totale, **periodi)
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    azioni = cli.add_subparsers(dest="azione", required=True)
    a = azioni.add_parser("prepara")
    a.add_argument("src")
    a.add_argument("dest")
    a.add_argument("fine")
    a.add_argument("--passo", type=int, default=20, choices=[20, 60])
    a = azioni.add_parser("addestra")
    a.add_argument("cartella")
    a.add_argument("fine")
    a.add_argument("destinazione")
    a = azioni.add_parser("rapporto")
    a.add_argument("radice", type=Path)
    arg = vars(cli.parse_args())
    {"prepara": prepara, "addestra": addestra, "rapporto": rapporto}[arg.pop("azione")](**arg)
