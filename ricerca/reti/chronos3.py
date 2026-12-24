"""Chronos-3 (Amazon, dicembre 2026), primo in GIFT-Eval tra i modelli con pesi aperti.
I suoi dati di addestramento si fermano a gennaio 2025: ottobre e novembre 2026 non puo' averli visti.

python chronos3.py zero       previsioni "cosi' com'e'": varianti scelte su ottobre con il modello small,
                              la migliore ripetuta con il modello large su ottobre e novembre
python chronos3.py impronte   descrizione appresa della serie, da dare a una rete addestrata sui nostri dati
"""
import sys, time
import numpy as np, torch
from chronos import Chronos3Pipeline
import comune as c
G = "cuda" if torch.cuda.is_available() else "cpu"
P = lambda m: np.log(np.load(f"{c.RADICE}/npy/{m}.npy", mmap_mode="r")[:, 0])
ALTRI = c.MONETE[1:]
# nome: (monete, secondi per passo, passi di storia, passi in avanti)
VARIANTI = {"1s_solo_btc": (["BTCUSDT"], 1, 2048, 61), "1s_sei_monete": (c.MONETE, 1, 1024, 61), "1min_solo_btc": (["BTCUSDT"], 60, 1024, 1)}
_serie = {}


def carica(taglia):
    return Chronos3Pipeline.from_pretrained(f"amazon/chronos-3-{taglia}", device_map=G)


def contesto(idx, monete, passo, lung):
    """prezzi in punti base rispetto all'ultimo: [previsioni, monete, tempo]"""
    pos = c.T[idx] - c.INIZIO; out = []
    for m in monete:
        if m not in _serie: _serie[m] = P(m)
        w = c.finestre(_serie[m], pos, lung, passo); out.append((w - w[:, -1:]) * 1e4 + .0123)   # lo scarto evita lo zero esatto, che Chronos tratta a parte
    return np.stack(out, 1).astype(np.float32)


def prevedi(pipe, idx, v, righe):
    """cross_learning=False e' essenziale: altrimenti le previsioni dello stesso lotto si scambiano
    informazioni e quelle vecchie vedrebbero i prezzi di quelle nuove, cioe' il futuro."""
    mon, passo, lung, avanti = v; out = []; B = max(1, righe // len(mon))
    for a in range(0, len(idx), B):
        q = pipe.predict(contesto(idx[a:a + B], mon, passo, lung), prediction_length=avanti, batch_size=righe, cross_learning=False,
                         context_upsampling=False, clip_nonnegative=False, snap_integers=False)
        q = torch.stack([z[0] for z in q]).numpy()                      # [previsioni, quantili, tempo]
        base = q[:, :, 0] if avanti > 1 else .0123                       # si entra un secondo dopo la previsione
        mossa = q[:, :, -1] - base
        out.append(np.stack([mossa[:, mossa.shape[1] // 2], mossa.mean(1)], 1))
    return np.concatenate(out) / c.sigma()[idx][:, None]


def a_tempo(pipe, idx, v, righe, minuti, seme):
    """misura la velocita' e sceglie quante previsioni stanno nel tempo dato"""
    prova = idx[:max(1, 2 * righe // len(v[0]))]; prevedi(pipe, prova[:4], v, righe); t = time.time(); prevedi(pipe, prova, v, righe)
    n = len(prova) / (time.time() - t) * minuti * 60; k = c.sottoinsieme(idx, int(np.ceil(len(idx) / n)), seme)
    print(f"  {len(k)} previsioni su {len(idx)}", flush=True); return k, prevedi(pipe, k, v, righe)


def zero(minuti=6., taglia="large"):
    pipe = carica("small"); voti = {}
    for n, v in VARIANTI.items():
        k, p = a_tempo(pipe, c.VAL, v, 128, minuti, 1)
        for j, l in enumerate(("mediana", "media")):
            m = c.misura(p[:, j], k); voti[n, j] = m["auc"]; print(f"small {n} {l}: ottobre auc {m['auc']:.4f} acc {m['acc']:.4f}", flush=True)
    n, j = max(voti, key=voti.get); print("scelta su ottobre:", n, ("mediana", "media")[j])
    del pipe; torch.cuda.empty_cache(); pipe = carica(taglia)
    a = [a_tempo(pipe, i, VARIANTI[n], 32, minuti * 3, 2) for i in (c.VAL, c.ESAME)]
    c.salva(f"chronos3_{taglia}", np.concatenate([x[1][:, j] for x in a]), np.concatenate([x[0] for x in a]))


def impronte(taglia="small", ogni=3, B=128):
    """per ogni minuto: riassunto interno di Chronos-3 sugli ultimi 1024 secondi di BTC e ETH"""
    pipe = carica(taglia); a = c.ADD[(c.T[c.ADD] + 1) % (20 * ogni) == 0]; idx = np.concatenate([a, c.VE]); out = []; t = time.time()
    for i in range(0, len(idx), B):
        e, _ = pipe.embed(contesto(idx[i:i + B], c.MONETE[:2], 1, 1024), batch_size=2 * B)
        out.append(torch.stack([z[:, -1].reshape(-1) for z in e]).half().numpy())
        if i // B % 200 == 0: print(f"  impronte {i}/{len(idx)} ({time.time() - t:.0f}s)", flush=True)
    np.savez(f"{c.RADICE}/impronte.npz", idx=idx, e=np.concatenate(out))


if __name__ == "__main__": {"zero": zero, "impronte": impronte}[sys.argv[1]]()
