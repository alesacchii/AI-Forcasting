# Riprodurre la verifica della selezione a 1 minuto

Dalla radice del progetto usa `uv sync --locked --group ricerca` e attiva l'ambiente con `.venv\Scripts\Activate.ps1` su Windows. Su altri sistemi usa `source .venv/bin/activate`. I comandi seguenti usano quel Python.

Gli archivi sono le [candele spot Binance](https://github.com/binance/binance-public-data) a un secondo per BTCUSDT, ETHUSDT, SOLUSDT, XRPUSDT, DOGEUSDT, BNBUSDT e BTCUSDC. Il programma di preparazione originale riempie i secondi assenti. Verifica che indichi zero mancanti per ogni mercato prima di procedere, come nelle prove pubblicate qui.

## Ripetere le tre misure

Il download scrive solo in `dati_ricerca` e verifica i file con i checksum pubblicati da Binance. Se parti dalla copia locale, gli array sono già disponibili e puoi eseguire direttamente l'ultimo comando.

```sh
python -m ricerca.scarica_selezione
python ricerca/prepara_dati.py dati_ricerca/conferma/raw dati_ricerca/conferma/npy 2025-09-01 2026-03-01
python ricerca/prepara_dati.py dati_ricerca/primavera/raw dati_ricerca/primavera/npy 2026-03-01 2026-06-01
python ricerca/prepara_dati.py dati_ricerca/dic/raw dati_ricerca/dic/npy 2026-12-01 2026-12-24
python -m ricerca.selezione prepara dati_ricerca/conferma/npy dati_ricerca/conferma/ds 2026-03-01
python -m ricerca.selezione prepara dati_ricerca/primavera/npy dati_ricerca/primavera/ds 2026-06-01 --passo 60
python -m ricerca.selezione prepara dati_ricerca/dic/npy dati_ricerca/dic/ds 2026-12-24 --passo 60
python -m ricerca.selezione addestra dati_ricerca/conferma/ds 2026-01-01 dati_ricerca/conferma/modello
python -m ricerca.selezione rapporto dati_ricerca
```

La fine di ogni intervallo è esclusa, in UTC. L'addestramento usa la griglia a 20 secondi e scarta le etichette a prezzo invariato o che sconfinano nel periodo di prova. La misura usa soltanto il secondo finale di ogni minuto. Il classificatore restituisce un punteggio per la salita. La soglia nel file di configurazione è la distanza minima da 0,5.

## Ricostruire anche il classificatore distribuito

Per dicembre il rapporto usa direttamente `modello/selezione`. I comandi seguenti creano una copia dei pesi da confrontare senza sovrascriverli.

```sh
python ricerca/scarica_storico.py dati_ricerca/raw
python ricerca/prepara_dati.py dati_ricerca/raw dati_ricerca/npy 2026-06-01 2026-12-01
python -m ricerca.selezione prepara dati_ricerca/npy dati_ricerca/studio 2026-12-01
python -m ricerca.selezione addestra dati_ricerca/studio 2026-12-01 dati_ricerca/replica
```

Per confrontare i modelli in sviluppo, usa `fit("dati_ricerca/studio", "2026-10-01", colonne=184)` e la stessa funzione senza limitare le colonne. Ogni modello riceve solo le colonne su cui è stato addestrato. Non riutilizzare i risultati di controllo per scegliere altre soglie e poi presentarli come verifica indipendente.
