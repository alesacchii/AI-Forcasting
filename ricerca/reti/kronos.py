"""Kronos-base: foundation model nato per le candele finanziarie (45 borse, pesi pubblicati nel 2025, quindi
prima di ottobre 2026). python kronos.py CARTELLA_DEL_REPO_KRONOS
Riceve 512 candele da 1 minuto e campiona la successiva; la previsione e' la media dei campioni."""
import sys, time
import numpy as np, pandas as pd, torch
sys.path.insert(0, sys.argv[1])
from model import Kronos, KronosTokenizer
import comune as c
G = "cuda" if torch.cuda.is_available() else "cpu"; L, CODA, CAMPIONI = 512, 64, 32


def candele():
    d = np.load(f"{c.RADICE}/npy/BTCUSDT.npy", mmap_mode="r"); d = np.asarray(d[:len(d) // 60 * 60]).reshape(-1, 60, 5); p = d[..., 0]
    return np.stack([p[:, 0], p.max(1), p.min(1), p[:, -1], d[..., 1].sum(1), d[..., 4].sum(1)], 1)


@torch.no_grad()
def prevedi(tok, mod, K, S, idx, B):
    out = []
    for a in range(0, len(idx), B):
        k = (c.T[idx[a:a + B]] + 1 - c.INIZIO) // 60 - 1                      # ultima candela gia' chiusa
        j = k[:, None] + np.arange(-L + 1, 1); x = K[j]; mu, sd = x.mean(1, keepdims=True), x.std(1, keepdims=True) + 1e-5
        x = torch.from_numpy(np.clip((x - mu) / sd, -5, 5).astype(np.float32)).to(G); n = len(k)
        with torch.autocast(G, torch.float16, enabled=G == "cuda"):
            t1, t2 = tok.encode(x, half=True); l1, h = mod.decode_s1(t1, t2, torch.from_numpy(S[j]).to(G))
            s1 = torch.multinomial(l1[:, -1].float().softmax(-1), CAMPIONI, replacement=True)
            s2 = torch.stack([torch.multinomial(mod.decode_s2(h, s1[:, [q]])[:, -1].float().softmax(-1), 1)[:, 0] for q in range(CAMPIONI)], 1)
            coda = lambda t, s: torch.cat([t[:, -CODA:, None].expand(-1, -1, CAMPIONI), s[:, None]], 1).transpose(1, 2).reshape(n * CAMPIONI, -1)
            z = tok.decode([coda(t1, s1), coda(t2, s2)], half=True)[..., 3].float().view(n, CAMPIONI, -1)
        z = z.cpu().numpy() * sd[:, :, 3] [:, :, None] + mu[:, :, 3][:, :, None]; ult = K[k, 3]
        # due letture: rispetto al prezzo vero, o rispetto all'ultima candela come la ricostruisce il modello
        out.append(np.stack([z[:, :, -1].mean(1) / ult - 1, z[:, :, -1].mean(1) / z[:, :, -2].mean(1) - 1], 1) * 1e4)
    return np.concatenate(out) / c.sigma()[idx][:, None]


def main(minuti=12., B=64):
    tok = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base").to(G).eval(); mod = Kronos.from_pretrained("NeoQuasar/Kronos-base").to(G).eval()
    K = candele(); g = pd.to_datetime(c.INIZIO + 60 * np.arange(len(K)), unit="s")
    S = np.stack([g.minute, g.hour, g.weekday, g.day, g.month], 1).astype(np.float32); torch.manual_seed(0)
    prevedi(tok, mod, K, S, c.VAL[:4], B); t = time.time(); prevedi(tok, mod, K, S, c.VAL[:2 * B], B); v = 2 * B / (time.time() - t); R = []
    for i in (c.VAL, c.ESAME):
        k = c.sottoinsieme(i, int(np.ceil(len(i) / (v * minuti * 60))), 3); print(f"  {len(k)} previsioni su {len(i)}", flush=True); R.append((k, prevedi(tok, mod, K, S, k, B)))
    voti = [c.misura(R[0][1][:, q], R[0][0])["auc"] for q in (0, 1)]; print("Kronos, ottobre auc", np.round(voti, 4)); q = int(np.argmax(voti))
    c.salva("kronos_base", np.concatenate([r[1][:, q] for r in R]), np.concatenate([r[0] for r in R]))


if __name__ == "__main__": main()
