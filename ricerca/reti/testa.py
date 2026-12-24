"""Rete piccola addestrata sui nostri dati a partire dalle impronte di Chronos-3.
python testa.py SEME   -> salva "chronos3_impronte" (solo impronte) e "chronos3_impronte_piu_indicatori" """
import sys
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import comune as c
G = "cuda" if torch.cuda.is_available() else "cpu"


def allena(nome, X, idx, seme, epoche=8, B=1024):
    torch.manual_seed(seme); na = int((idx < c.VE.min()).sum())
    mu, sd = X[:na].mean(0), X[:na].std(0) + 1e-4; X = torch.from_numpy(np.clip((X - mu) / sd, -5, 5)).to(G)
    y = torch.from_numpy(np.clip(c.Y[idx] / c.sigma()[idx], -4, 4).astype(np.float32)).to(G)
    m = nn.Sequential(nn.Dropout(.2), nn.Linear(X.shape[1], 192), nn.LayerNorm(192), nn.SiLU(), nn.Dropout(.4), nn.Linear(192, 2)).to(G)
    op = torch.optim.AdamW(m.parameters(), 5e-4, weight_decay=.1); v = np.isin(c.VE, c.VAL); best = (0,)
    sch = torch.optim.lr_scheduler.OneCycleLR(op, 5e-4, total_steps=epoche * max(1, na // B), pct_start=.15)
    for e in range(epoche):
        m.train()
        for i in torch.randperm(int(na), device=G)[:max(1, na // B) * B].split(B)[:max(1, na // B)]:
            o = m(X[i]); w = (y[i] != 0).float()
            loss = (F.binary_cross_entropy_with_logits(o[:, 0], (y[i] > 0).float(), reduction="none") * w).mean() + .3 * F.mse_loss(o[:, 1], y[i])
            op.zero_grad(); loss.backward(); op.step(); sch.step()
        m.eval()
        with torch.no_grad(): o = torch.cat([m(z) for z in X[int(na):].split(8192)]).float().cpu().numpy()
        p = o[:, 0] / o[v, 0].std() + o[:, 1] / o[v, 1].std(); a = c.misura(p[v], c.VAL)["auc"]
        print(f"{nome} seme {seme} epoca {e + 1} ottobre auc {a:.4f}", flush=True)
        if a > best[0]: best = (a, p)
    c.salva(f"{nome}_{seme}", best[1])


if __name__ == "__main__":
    d = np.load(f"{c.RADICE}/impronte.npz"); idx = d["idx"]; E = d["e"].astype(np.float32); s = int(sys.argv[1])
    allena("chronos3_impronte", E, idx, s)
    allena("chronos3_impronte_piu_indicatori", np.concatenate([E, np.clip(np.asarray(c.X()[idx]), -1e3, 1e3)], 1), idx, s)
