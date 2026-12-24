"""Tabella finale: tutti i modelli contro LightGBM, sugli stessi minuti. Le combinazioni sono decise su ottobre."""
import glob, json, os, re
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
import comune as c


def leggi():
    G = {}
    for f in sorted(glob.glob(f"{c.RADICE}/pred/*.npz")):
        n = os.path.basename(f)[:-4]; d = np.load(f); s = pd.Series(d["p"], d["idx"])
        G.setdefault(re.sub(r"_\d+$", "", n), []).append(s / s[s.index < c.ESAME.min()].std())
    return {n: sum(v) / len(v) for n, v in G.items()}                     # media dei semi


def differenza(p, q, idx, volte=1000):
    """accuratezza di p meno quella di q, intervallo 95% ricampionando giorni interi"""
    r = c.Y[idx]; k = r != 0; d = ((np.sign(p) == np.sign(r)).astype(float) - (np.sign(q) == np.sign(r)))[k]
    g = pd.DataFrame(dict(g=c.T[idx][k] // 86400, d=d)).groupby("g").d.agg(["sum", "count"]).to_numpy()
    b = g[np.random.default_rng(0).integers(0, len(g), (volte, len(g)))].sum(1); b = b[:, 0] / b[:, 1]
    return d.mean(), np.quantile(b, .025), np.quantile(b, .975)


def portafoglio(p, idx, costo_bps):
    """100 euro, sempre dentro nella direzione prevista; la commissione si paga a ogni cambio di lato"""
    s = np.sign(p); g = np.log1p(s * np.expm1(c.Y[idx] / 1e4)); cambi = np.abs(np.diff(s, prepend=0))
    return 100 * float(np.exp(g.sum() + np.log1p(-cambi * costo_bps / 1e4).sum()))


if __name__ == "__main__":
    M = leggi(); base = M["lgbm"]
    # combinazioni: pesi imparati su ottobre, solo tra modelli che coprono tutti i minuti
    pieni = [n for n in M if len(M[n]) == len(c.VE)]; Z = np.stack([M[n].loc[c.VE] for n in pieni], 1); v = np.isin(c.VE, c.VAL); r = c.Y[c.VE]
    if len(pieni) > 1:
        lr = LogisticRegression(C=1e-3).fit(Z[v & (r != 0)], r[v & (r != 0)] > 0); print("pesi della combinazione:", dict(zip(pieni, lr.coef_[0].round(3))))
        M["TUTTI_INSIEME (pesi)"] = pd.Series(Z @ lr.coef_[0], c.VE); M["TUTTI_INSIEME (media)"] = pd.Series(Z.mean(1), c.VE)
    R = []; sg = pd.Series(c.sigma()[c.VE], c.VE); calmo = float(sg.loc[c.VAL].median())   # confine calmo/agitato fissato su ottobre
    for n, s in M.items():
        for mese, I in (("ottobre", c.VAL), ("novembre", c.ESAME)):
            i = s.index[np.isin(s.index, I)].to_numpy()
            if len(i) == 0: continue
            p = s.loc[i].to_numpy(); q = base.loc[i].to_numpy(); d = differenza(p, q, i); m = c.misura(p, i); k = sg.loc[i].to_numpy() <= calmo; a = lambda k: c.misura(p[k], i[k])['acc'] if k.sum() > 200 else np.nan
            R.append(dict(mese=mese, modello=n, minuti=len(i), **m, acc_calmo=a(k), acc_agitato=a(~k), quota_calmo=k.mean(), lgbm_stessi_minuti=c.misura(q, i)["acc"], diff=d[0], diff_da=d[1], diff_a=d[2],
                          euro_senza_costi=portafoglio(p, i, 0) if len(i) == len(I) else None, euro_con_010=portafoglio(p, i, 10) if len(i) == len(I) else None))
    R = pd.DataFrame(R).sort_values(["mese", "auc"], ascending=False); R.to_csv(f"{c.RADICE}/confronto.csv", index=False, float_format="%.5f")
    pd.set_option("display.width", 250, "display.max_columns", 30); print(R.round(4).to_string(index=False))
