# AI-Forcasting

Ogni minuto il programma prevede se **Bitcoin (BTC/USDT)** sarà più alto o più basso 60 secondi dopo, e verifica la previsione dal vivo. Usa solo dati gratuiti e **soldi virtuali**: non invia ordini.

## Avvio (Windows)

Doppio clic su `avvia.bat`: si apre `http://localhost:8000`. Python non va installato a mano: se ne occupa [uv](https://docs.astral.sh/uv/), e se uv manca `avvia.bat` propone di installarlo.
Su altri sistemi, con uv installato: `uv run --locked --no-dev python -m predittore.live`.

I risultati si accumulano in `dati_live/previsioni.csv` e ripartono da dove erano rimasti.

## Risultati dell'esame (1-23 dicembre 2026, mai visto dal modello)

| Domanda | Risposta |
|---|---|
| Quante previsioni sono giuste? | 51,2% su 33.081 (intervallo 95%: 50,7-51,6%) |
| E quando è molto sicuro? | 57,8% su 580 (54,2-60,7%) |
| Guadagno medio per previsione, prima dei costi | 0,19 punti base (0,0019%) |
| Commissione massima per andare in pari | 0,002% per ordine |

100 € virtuali dopo 23 giorni:

| Regola | Valore finale |
|---|---|
| Ogni minuto, senza commissioni (teorico) | 181,62 € |
| Ogni minuto, commissioni 0,10% | 0,00 € |
| Lenta (segnale medio di 2 ore), commissioni 0,10% | 119,75 €, ma con pochissime operazioni |
| Prudente (opera solo se il guadagno atteso supera i costi) | 100,00 €, non opera mai |
| Compra Bitcoin e tieni | 79,04 € |

**In parole semplici:** il segnale esiste ma è molto più piccolo delle commissioni. La regola lenta ha guadagnato in un mese in cui Bitcoin è sceso del 21%: stare sempre al ribasso avrebbe reso 119,91 €, quindi non è una prova di abilità. Provata anche l'idea di usare il segnale per scegliere il momento di un acquisto già deciso: nessun vantaggio misurabile (-0,18 ± 0,47 punti base).

## Come funziona

1. Riceve ogni secondo prezzo, volumi e acquisti/vendite di 6 criptovalute (BTC, ETH, SOL, XRP, DOGE, BNB): spesso una si muove un attimo prima delle altre.
2. Ne ricava 173 indicatori, normalizzati sulla volatilità del momento.
3. Due modelli LightGBM votano insieme: uno stima la direzione, l'altro l'ampiezza.
4. Il prezzo di ingresso è quello di un secondo **dopo** la previsione, come succederebbe davvero.

## Limiti da conoscere

- "Allo scoperto" (guadagnare quando il prezzo scende) è simulato senza i costi del prestito.
- Differenza tra prezzo di acquisto e di vendita non inclusa: su BTC/USDT è minima.
- I 23 giorni di esame sono pochi per giudicare la regola lenta.
- L'esame di dicembre è stato usato una volta. Ogni modifica futura va giudicata su dati nuovi, per esempio quelli raccolti dal vivo.

## Librerie e sicurezza

- `uv.lock` fissa versione e impronta di ogni libreria: un file diverso da quello atteso viene rifiutato.
- Le versioni uscite da meno di 7 giorni sono ignorate e si installano solo pacchetti già pronti, senza eseguire script.
- Aggiungere una libreria: `uv add nome` (per la sola ricerca: `uv add --group ricerca nome`).
- Aggiornarle tutte: `uv lock --upgrade`, poi `uv run python -m pytest`.

## Rifare tutto da zero

```
uv sync --locked --group ricerca
uv run --group ricerca python ricerca/scarica_storico.py raw
uv run --group ricerca python ricerca/prepara_dati.py raw npy
uv run --group ricerca python ricerca/costruisci_dataset.py npy ds
uv run --group ricerca python ricerca/confronta.py ds      # scelta del mercato, su novembre
uv run --group ricerca python ricerca/migliora_btc.py ds   # scelta del modello, su novembre
uv run --group ricerca python ricerca/addestra.py ds
uv run --group ricerca python ricerca/esame.py ds
uv run --group ricerca python -m pytest
```

## Confronto con reti neurali e foundation model

In `ricerca/reti`: LightGBM contro reti neurali, Chronos-3 e Kronos, sugli stessi minuti (studio giugno-settembre, scelta ottobre, esame novembre). Serve una GPU: `confronto_colab.ipynb` gira su Google Colab.
