# AI-Forcasting

Ogni minuto il programma prevede se **Bitcoin (BTC/USDT)** sarà più alto o più basso tra **1, 15 e 60 minuti**, e verifica ogni previsione dal vivo. I tre orizzonti girano insieme: nella pagina si clicca su uno per vederne grafici e portafoglio. Usa solo dati gratuiti e **soldi virtuali**: non invia ordini.

## Avvio (Windows)

Doppio clic su `avvia.bat`: si apre `http://localhost:8000`. Python non va installato a mano: se ne occupa [uv](https://docs.astral.sh/uv/), e se uv manca `avvia.bat` propone di installarlo.
Su altri sistemi, con uv installato: `uv run --locked --no-dev python -m predittore.live`.

I risultati si accumulano in `dati_live/` (`previsioni.csv`, `previsioni_15.csv`, `previsioni_60.csv`, `confronto.csv`, `rapido.csv`, `ricontrollo.csv`) e ripartono da dove erano rimasti.

## Segnali selezionati a 1 minuto (modello `1m-v3`)

Nella pagina scegli **1 minuto** e guarda **Segnali selezionati**. La scheda in alto usa il modello `1m-v2`, che guida i portafogli e a sua volta dice **Attendi** quando il segnale è debole (vedi "Su, giù o attendi"). I due modelli possono non essere d'accordo. Il nuovo `1m-v3` ha conti propri in `dati_live/selezione.csv`. Non invia ordini.

Il nuovo LightGBM stima direttamente la direzione su 234 indicatori. Ai 184 precedenti aggiunge la pressione degli scambi, il tempo trascorso dall'ultimo movimento di oltre un centesimo e i volumi scambiati nel frattempo su BTC/USDT e BTC/USDC. Se il punteggio di salita è almeno 0,61 indica **Sale**, se è al massimo 0,39 indica **Scende**, altrimenti **Attendi**. Il punteggio è una soglia di selezione, non una garanzia di precisione.

### Cosa ha ottenuto sui dati storici

| Periodo 2026 | Segnali / minuti | Copertura | Pari | Direzioni giuste | Precisione (intervallo 95%) | Tutti i minuti |
|---|---:|---:|---:|---:|---:|---:|
| Gennaio–febbraio | 5.057 / 84.958 | 5,95% | 676 | 2.964 / 4.381 | 67,7% (65,2–69,4%) | 53,4% |
| Marzo–maggio | 11.372 / 132.418 | 8,59% | 782 | 6.569 / 10.590 | 62,0% (60,9–63,1%) | 53,7% |
| 1–23 dicembre | 49 / 33.058 | 0,15% | 0 | 30 / 49 | 61,2% (44,4–73,5%) | 51,7% |
| Totale | 16.478 / 250.434 | 6,58% | 1.458 | 9.563 / 15.020 | **63,7%** | **53,3%** |

La precisione esclude i pareggi come nel resto del progetto. Sul totale dei segnali emessi, compresi quelli a prezzo fermo, il 58,0% è finito nella direzione indicata. Gli intervalli ricampionano giornate intere 10.000 volte. La copertura comprende anche i pareggi.

- Sviluppo su ottobre–novembre 2026 con addestramento giugno–settembre. La soglia è stata fissata prima delle tre prove. Nella seconda metà di novembre, con la stessa soglia, i nuovi indicatori hanno portato i segnali valutabili da 182 a 260 e la precisione dal 64,3% al 62,7%.
- Gennaio–maggio è una verifica retrospettiva della ricetta, applicata con pesi addestrati su settembre–dicembre 2025. Marzo–maggio è un controllo supplementare. La scelta della ricetta è successiva nel calendario a questi mesi.
- Solo dicembre usa esattamente il modello distribuito, addestrato su giugno–novembre 2026. Quel mese era già stato esaminato in altre prove del progetto. I segnali sono comparsi in 16 giorni su 23, con 4 rialzi corretti su 9 e 26 ribassi su 40. Il campione è troppo piccolo per concludere che il 60% regga dal vivo.
- Ogni blocco di dati richiede un'ora iniziale di storia. Il modello osserva fino al secondo `:59`, entra alla chiusura del secondo seguente e misura la direzione 60 secondi dopo l'ingresso. Dal vivo vengono scartati i ritardi, i mercati assenti alla decisione e le interruzioni dei prezzi BTC durante il minuto.

### Confronto con il modello attuale, a parità di operazioni

Verifica separata su gennaio-giugno 2024: stessa ricetta di `1m-v3`, addestrata ogni mese sui mesi precedenti da ottobre 2023, con la soglia già fissata a 0,61. A ogni mese il modello attuale fa lo stesso numero di operazioni (16.074 in tutto, pareggi esclusi):

| | `1m-v2` | `1m-v3` | Differenza (intervallo 95%) |
|---|---|---|---|
| Giuste | 65,5% | 66,7% | +1,2 punti (da +0,6 a +1,8) |
| Guadagno medio lordo | 0,0097% | 0,0097% | 0 (da -0,0008% a +0,0009%) |

`1m-v3` sceglie quindi un po' meglio la direzione, ma non guadagna di più: per questo resta a confronto e non guida i portafogli. Numeri in `risultati/prova_attendi.json`.

### Stop loss e take profit virtuali

La distanza di riferimento è il prezzo d'ingresso moltiplicato per la volatilità stimata sui rendimenti al secondo dell'ultima mezz'ora, riportata a 60 secondi. I livelli rimangono fissi. Per un rialzo lo **stop** è una distanza sotto l'ingresso e il **take profit** una distanza e mezza sopra. Per un ribasso si invertono. Con ingresso a 50.000 USDT e movimento tipico dello 0,04%, i livelli per un rialzo sono 49.980 e 50.030 USDT.

Si controllano le chiusure al secondo. La prima soglia raggiunta fa uscire al prezzo del secondo successivo, al più tardi al secondo 60. Il prezzo eseguito può oltrepassare lo stop. Le uscite anticipate non cambiano la verifica della direzione a 60 secondi.

| Media per segnale in punti base | A scadenza, lordo | Con soglie, lordo | Con soglie, netto | Peggior caso lordo prima → dopo |
|---|---:|---:|---:|---:|
| Gennaio–febbraio | +0,63 | +0,59 | −19,41 | −22,30 → −12,68 |
| Marzo–maggio | +0,59 | +0,56 | −19,44 | −52,90 → −13,55 |
| 1–23 dicembre | −0,10 | +1,43 | −18,57 | −43,11 → −8,98 |

Un punto base vale lo 0,01%. I costi ipotizzati sono 10 punti base per lato sul capitale iniziale, senza spread o prestito. **La media netta è negativa in tutti e tre i periodi.** Le soglie hanno limitato la perdita peggiore nelle prove e ridotto leggermente la media lorda nei primi due periodi.

Dettagli in [risultati/selezione.json](risultati/selezione.json). Per ripetere la misura con i dati già pronti, esegui `uv run --locked --group ricerca python -m ricerca.selezione rapporto dati_ricerca`. Per ricostruire i dati e i pesi di controllo da zero, vedi [le istruzioni di ricerca](ricerca/SELEZIONE.md).

## Risultati a 1 minuto (esame 1-23 dicembre 2026, mai visto dal modello)

Numeri del primo modello, senza USDC. Quello che guida ora è descritto in "Mercato calmo o agitato".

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

## Risultati a 15 e 60 minuti (stesso esame, 1-23 dicembre 2026)

| | 1 minuto | 15 minuti | 60 minuti |
|---|---|---|---|
| Previsioni giuste (intervallo 95%) | 51,2% (50,7-51,6%) | 51,8% (50,5-53,3%) | 49,3% (46,9-51,7%) |
| Quando è molto sicuro | 57,8% (54,2-60,7%) | 54,0% (50,4-57,8%) | 59,6% (51,1-67,5%) |
| Guadagno medio per previsione, prima dei costi | 0,002% | 0,004% | -0,048% |
| Movimento tipico del prezzo | - | 0,19% | 0,40% |
| 100 € a ogni scadenza, senza commissioni | 181,62 € | 95,67 € | 88,50 € |
| 100 € a ogni scadenza, commissioni 0,10% | 0,00 € | 26,22 € | 56,46 € |

**In parole semplici:** nessuno dei due è profittevole. A 15 minuti c'è un piccolo segnale: 52,2% anche su settembre-novembre, con modelli che non avevano visto quei mesi. Ma a dicembre ha detto "scende" il 78% delle volte in un mese di ribasso, e il vantaggio su chi dice sempre "scende" (+0,5 punti, da -0,9 a +1,8) non è dimostrato. A 60 minuti non ha battuto il caso; il 59,6% "molto sicuro" viene da pochi episodi e in settembre-novembre era solo 51,9%.

Le previsioni si rinnovano ogni minuto, quindi si sovrappongono: 60 previsioni a 60 minuti valgono circa come una sola indipendente. La pagina mostra entrambi i conteggi. Dettagli in `risultati/prova_orizzonti.json` e `risultati/esame_orizzonti.json`.

## Su, giù o attendi

Quando il segnale è debole il programma dice **Attendi** e non opera. Opera solo se il segnale supera la soglia di ciascun modello (il 10% più forte nei mesi di taratura). La previsione debole si registra lo stesso, così si vede se attendere è stato giusto. Due portafogli nuovi, con e senza commissioni, seguono questa regola a 1 minuto; a 15 e 60 minuti c'era già.

Prova su gennaio-giugno 2024, mesi mai usati prima, con la stessa ricetta addestrata sui mesi precedenti e la soglia presa dal mese prima:

| 1 minuto | Opera sempre | Attende, opera nel 13% dei minuti |
|---|---|---|
| Giuste | 53,7% | 61,5% |
| Guadagno medio per operazione, prima dei costi | 0,0034% | 0,0077% |
| Ordini in sei mesi | 239.556 | 54.804 |
| 100 € con commissioni 0,10% | 0 € | 0 € |

**In parole semplici:** attendere alza davvero la precisione e taglia gli ordini del 77%, ma entrare e uscire costa 0,20%, circa 26 volte il guadagno medio. Anche operando solo nell'1-2% dei minuti si arriva al 67,5% di giuste e a 0,009%: i minuti più prevedibili sono anche quelli in cui il prezzo si muove poco. A 15 e 60 minuti la precisione sale (52,1% -> 55,9% e 52,0% -> 54,9%) ma nessuna soglia copre lo 0,20%.

Su Lighter, senza commissioni e con i prezzi veri di maggio-luglio 2025, operare a ogni minuto porta 100 € a 50 €; operare solo con il segnale forte a 104 € (intervallo 95%: 94-115). Su settembre-novembre 2026 gli stessi conti danno 23 € e 85 €. Attendere quindi riduce molto le perdite, ma un guadagno non è dimostrato.

**Un modello addestrato apposta con tre risposte non serve:** a parità di operazioni, a 1 minuto è un po' meno preciso della soglia sul modello attuale (-0,9 punti, da -1,7 a -0,2, operando nel 5% dei minuti) e guadagna uguale. A 15 minuti è un po' più preciso nel 2024 ma non su maggio-luglio 2025, e non guadagna di più. Numeri in `risultati/prova_attendi.json`.

## Mercato calmo o agitato (1 minuto)

La precisione dipende soprattutto dalla calma del mercato. La pagina mostra un semaforo, basato su quanto si muove di solito Bitcoin in un minuto (ultima mezz'ora):

| Mercato | Movimento tipico | Minuti | Giuste, senza USDC | Giuste, con USDC |
|---|---|---|---|---|
| Calmo | meno di 0,02% | 22% | 58,4% | 59,2% |
| Normale | 0,02-0,05% | 56% | 53,9% | 54,1% |
| Agitato | 0,05% o più | 22% | 52,1% | 51,9% |

Prova su settembre-novembre 2026, sempre con modelli che non avevano visto il mese giudicato. Dal 16 novembre i minuti calmi sono quasi spariti, quindi il semaforo va confermato dal vivo. Anche nei minuti calmi il guadagno medio (circa 0,003%) resta molto sotto le commissioni.

**Modello "con USDC":** guarda anche il prezzo di Bitcoin in USDC, perché BTC/USDT a volte resta un attimo indietro e poi lo rincorre. Guida le previsioni a 1 minuto e il portafoglio; quello senza USDC resta a confronto in `dati_live/confronto.csv` (colonna `attuale`) e subentra se mancano i dati in USDC.

| Giuste a 1 minuto | Senza USDC | Con USDC | Differenza |
|---|---|---|---|
| Marzo-maggio 2026, conferma su mesi mai usati | 53,3% | 53,9% | +0,6 ± 0,15 |
| Settembre-novembre 2026 | 54,3% | 54,6% | +0,2 ± 0,1 |
| 1-23 dicembre 2026 | 51,2% | 51,5% | +0,3 ± 0,2 |

**Prova di velocità:** la simulazione entra un secondo dopo la previsione. Sui dati storici entrare subito varrebbe 0,6-0,7 punti in più. Una volta al minuto il programma chiede alla borsa il prezzo appena la previsione è pronta, e la pagina confronta i due casi sugli stessi minuti (`dati_live/rapido.csv`).

**Libro ordini:** una riga al secondo per BTC/USDT e BTC/USDC (prezzi migliori e quantità in attesa) in `dati_live/libro/`, compressa e scritta una volta al minuto. Serve a capire, dopo qualche settimana, se aiuta davvero a 60 secondi. Per eliminarla basta cancellare la cartella.

Provati senza un vantaggio che giustifichi la complicazione: futures Binance (+0,2 punti), Coinbase, profondità dei futures, orario, flussi di denaro, più storia. I numeri della tabella sono in `risultati/prova_usdc.json`.

## Versioni dei modelli

Ogni previsione salvata in `dati_live/` porta la versione del modello che l'ha prodotta (colonna `modello`), e la pagina mostra le prestazioni di ognuno, in prova e dal vivo. I file nati prima delle versioni si completano da soli al primo avvio.

| Versione | Orizzonte | Cosa usa | Addestrato su | Giuste, set-nov 2026 | Giuste, 1-23 dic 2026 | Ruolo |
|---|---|---|---|---|---|---|
| `1m-v1` | 1 minuto | 173 indicatori | giu-nov 2026 | 54,3% | 51,2% | a confronto |
| `1m-v2` | 1 minuto | 173 + 11 dal mercato BTC/USDC | giu-nov 2026 | 54,6% | 51,5% | in uso |
| `1m-v3` | 1 minuto | 234 indicatori, direzione e filtro | giu-nov 2026 | – | 51,7% su tutti, 61,2% sui segnali | a confronto |
| `15m-v1` | 15 minuti | 173 indicatori | giu-nov 2026 | 52,2% | 51,8% | in uso |
| `60m-v1` | 60 minuti | 173 indicatori | giu-nov 2026 | 51,8% | 49,3% | in uso |

Nelle prove di settembre-novembre la stessa ricetta è stata riaddestrata ogni volta solo sui mesi precedenti. Tutte le prove, con periodo e dati di addestramento, sono in `modello/registro.json`.

Il programma riconosce la versione dall'impronta dei file: un modello cambiato senza registrarlo appare come "non registrato". Dopo un nuovo addestramento:

```
uv run python -m predittore.versioni                                              # elenco delle versioni
uv run python -m predittore.versioni registra 1m-v4 modello/usdc "cosa cambia"    # poi aggiungi le prove nel registro
```

Anche le regole del ricontrollo hanno una versione (`r1`): se le soglie cambiano, i risultati non si mescolano.

## Ricontrollare durante il minuto

Ogni 5 secondi il programma rifà la previsione a 1 minuto con i dati più recenti e la pagina confronta cinque regole, senza ordini reali e senza cambiare i portafogli esistenti. Soglie scelte su aprile-maggio 2026 e misurate una volta sola su giugno-agosto, mesi mai usati prima per giudicare:

| Regola | Guadagno medio per operazione su 100 €, senza commissioni |
|---|---|
| Aspetta sempre 60 secondi (oggi) | 0,29 centesimi |
| Chiudi prima se la previsione si gira | 0,56 centesimi |
| Dopo il minuto, lascia correre finché la previsione regge | 0,64 centesimi |
| Tieni la posizione, cambiala solo con un segnale forte | 1,31 centesimi |
| Come sopra, ma chiudi se perde troppo (stop loss) | 1,32 centesimi |

**In parole semplici:** ricontrollare raddoppia il guadagno medio, perché si esce prima dalle previsioni che si sono girate. Ma entrare e uscire allo 0,10% costa 20 centesimi, quindi nessuna regola è profittevole con commissioni normali. L'ultima va in pari se un ordine costa meno di circa 0,007%. La velocità conta: con 5 secondi di ritardo il guadagno di "chiudi prima" quasi si dimezza (0,30). 

**Proteggere il guadagno:** per la regola del segnale forte sono stati provati stop loss, take profit, uno stop che segue il guadagno e un tempo massimo (scelta su aprile-maggio 2026, conferma su gennaio-marzo 2025, mesi mai usati). Nessuno aumenta il guadagno medio e il take profit lo riduce. Lo stop loss, a 5 volte il movimento tipico di un minuto, limita però la perdita peggiore: da 3,2 a 1,9 € su 100 € in gennaio-marzo 2025, da 4,9 a 0,9 € in giugno-agosto 2026. Per questo gira a confronto. La pagina mostra l'operazione aperta a parte: la media conta solo quelle chiuse.

Un secondo modello addestrato apposta per dire "continua" o "chiudi" aggiunge solo 0,03 centesimi, quindi si riusa quello che c'è già.

Ogni ricontrollo richiede circa 20 millesimi di secondo di un solo core, senza scheda video. I risultati dal vivo sono in `dati_live/ricontrollo.csv` e `ricontrollo.json`, quelli della prova in `risultati/prova_ricontrollo.json`.

## Take profit e stop loss a 15 e 60 minuti

Provate 49 combinazioni per orizzonte, con soglie che si allargano quando il mercato è agitato e uscita comunque alla scadenza. Scelte su settembre-ottobre, conferma su novembre (dicembre non usato). Qui le previsioni di direzione, con stop loss alla distanza che il prezzo percorre di solito entro la scadenza:

| Novembre 2026 | 15 min, solo scadenza | 15 min, stop loss | 60 min, solo scadenza | 60 min, stop loss |
|---|---|---|---|---|
| Guadagno medio per operazione, prima dei costi | 0,004% | 0,006% | 0,010% | 0,008% |
| Perdita nell'1% dei casi peggiori, almeno | 0,91% | 0,57% | 1,79% | 1,07% |
| 100 € senza commissioni | 106,4 € | 107,0 € | 111,4 € | 104,0 € |
| 100 € con commissioni 0,10% | 0,3 € | 0,3 € | 26,5 € | 24,7 € |

**In parole semplici:** lo stop loss taglia di circa il 40% le perdite peggiori, ma non crea guadagno: le differenze di guadagno medio rientrano nel caso. Il take profit stretto peggiora, perché ferma le poche operazioni che vanno molto bene. Un modello addestrato direttamente sull'esito con le soglie non fa meglio. Entrare e uscire costa 0,20%, almeno 20 volte il guadagno medio. Qui ogni operazione si chiude sempre alla scadenza, quindi paga più commissioni dei portafogli della pagina. Dettagli in `risultati/soglie_*.json`.

## Le stesse previsioni su una borsa senza commissioni (Lighter)

[Lighter](https://lighter.xyz) è una borsa decentralizzata che non fa pagare commissioni sul conto base: resta la differenza tra prezzo di acquisto e di vendita, circa 0,003% per ordine. La pagina fa girare tre regole con 100 € virtuali ciascuna, sui prezzi dal vivo di Lighter. Un modello a parte (`lighter-v1`) stima di quanto si muoverà il prezzo: si opera solo se il movimento atteso è abbastanza grande, e si tiene la posizione finché il segnale non si gira.

| 100 € virtuali, differenza tra acquisto e vendita compresa | Set-ott 2026, usati per scegliere | Nov-dic 2025, mai usati prima | Nov 2026, secondo controllo |
|---|---|---|---|
| Decide ogni minuto (regola principale) | 147 € | 109 € | 107 € |
| Decide ogni 5 secondi | 126 € | 159 € | 89 € |
| Decide ogni 15 minuti | 132 € | 139 € | 91 € |

**In parole semplici:** il guadagno non è dimostrato. La regola principale nella prova finale rende 0,15% al giorno con un'incertezza di ±0,38%, quindi può essere fortuna. Le regole girano dal vivo proprio per capirlo, e non vanno ritoccate guardando i risultati: servono molti mesi.

- Ogni modello delle prove è allenato sui tre mesi prima del periodo giudicato; `lighter-v1` usa la stessa ricetta su settembre-novembre 2026, quindi nessuna prova riguarda proprio i suoi file.
- Novembre 2026 è un po' favorito: era già servito a scegliere gli indicatori su Binance.
- Il prezzo eseguito è quello di 0,6 secondi dopo la decisione. Non sono contati gli interessi periodici (funding) dei contratti di Lighter.
- A ogni avvio serve un'ora di scambi prima di iniziare. Se Lighter non risponde, il resto del programma continua. Per spegnere questa parte: `python -m predittore.live --senza-lighter`.
- Operazioni in `dati_live/lighter.csv`, previsioni al minuto in `dati_live/lighter_previsioni.csv`, numeri in `risultati/prova_lighter.json`.

## Strategia lenta: tendenza giornaliera su Bitcoin ed Ethereum

Accanto alle previsioni al minuto gira una strategia che decide **una volta al giorno**, con 100 € virtuali suoi. Se una moneta sale da settimane la compra, se scende scommette sul ribasso, e usa meno soldi quando il mercato è agitato. Non usa i modelli al minuto e non li cambia.

| 100 € virtuali, costi 0,08% per ordine e interessi compresi | 2021-2023 | 2024 - novembre 2026 |
|---|---|---|
| Tendenza su Bitcoin ed Ethereum | 226 € | 192 € |
| Calo massimo della tendenza | -21% | -25% |
| Comprare metà e metà e tenere | 228 € | 107 € |
| Calo massimo comprando e tenendo | -77% | -59% |

**In parole semplici:** nella prova ha reso circa il 25% all'anno dal 2024, ma il guadagno futuro non è dimostrato. La versione con due sole monete è stata scelta dopo aver visto questi anni, quindi è un po' favorita, e quasi tutto il guadagno dal 2024 viene dal 2026 (+59%, contro +15% nel 2024 e +5% nel 2025).

- La regola è fissata (`t1`) e non va ritoccata guardando i risultati dal vivo. È descritta in `predittore/tendenza.py`.
- Decide a mezzanotte UTC, cioè all'1 di notte in Italia (alle 2 con l'ora legale). Se il programma è spento la posizione resta com'è e la decisione si prende alla riaccensione, al prezzo di quel momento, come accadrebbe con soldi veri.
- L'esposizione totale può superare i 100 €: nella prova la leva è arrivata a 2,87. Gli interessi dal vivo sono quelli pubblicati da Lighter; con `--senza-lighter` non si contano.
- Gli ordini sotto i 10 € non si fanno, perché le borse li rifiutano: con 100 € capita spesso, e a volte la strategia resta fuori anche se una tendenza c'è.
- Decisioni in `dati_live/tendenza.csv`, numeri in `risultati/prova_tendenza.json`, da rifare con `uv run --group ricerca python ricerca/tendenza.py`.

### Due regole lente di paragone

Accanto a `t1` girano altre due regole, ciascuna con 100 € virtuali suoi e gli stessi costi. Una tabella nella pagina le mette a confronto.

| 100 € virtuali (calo massimo) | 2021-2023 | 2024 - novembre 2026 |
|---|---|---|
| `t1` tendenza, da 7 a 56 giorni | 226 € (-21%) | 192 € (-25%) |
| `t2` solo tendenza, da 7 a 120 giorni, al massimo 2 volte il capitale | 222 € (-20%) | 214 € (-16%) |
| `a1` regola di Astra: Bitcoin sopra o sotto la media di 120 giorni | 329 € (-38%) | 165 € (-41%) |

- `t1` e `t2` si somigliano molto: la differenza tra le due può essere fortuna. Con altri periodi al posto di 7-120 giorni `t2` rende circa la metà.
- Regole in `predittore/lente.py`, fissate il 24/12/2026 e da non ritoccare. Decisioni in `dati_live/lenta_t2.csv` e `dati_live/lenta_a1.csv`, numeri in `risultati/prova_lente.json`.

## Come funziona

1. Riceve ogni secondo prezzo, volumi e acquisti/vendite di 6 criptovalute (BTC, ETH, SOL, XRP, DOGE, BNB): spesso una si muove un attimo prima delle altre.
2. Ne ricava 173 indicatori, normalizzati sulla volatilità del momento.
3. Due modelli LightGBM votano insieme: uno stima la direzione, l'altro l'ampiezza.
4. Gli stessi indicatori alimentano altre due coppie di modelli, per 15 e 60 minuti. I loro portafogli decidono solo allo scoccare del quarto d'ora o dell'ora.
5. Il prezzo di ingresso è quello di un secondo **dopo** la previsione, come succederebbe davvero.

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
uv run --group ricerca python ricerca/usdc.py npy ds scegli          # modello con USDC, senza dicembre
uv run --group ricerca python ricerca/usdc.py npy ds addestra
uv run --group ricerca python ricerca/esame_usdc.py npy ds
uv run --group ricerca python ricerca/orizzonti.py npy ds scegli     # 15 e 60 minuti, senza dicembre
uv run --group ricerca python ricerca/orizzonti.py npy ds addestra
uv run --group ricerca python ricerca/orizzonti.py npy ds esame
uv run --group ricerca python ricerca/soglie.py npy ds scegli        # take profit e stop loss, senza dicembre
uv run --group ricerca python ricerca/soglie.py npy ds conferma
uv run --group ricerca python ricerca/lighter/scarica.py CARTELLA 2025-08-01 2026-01-01        # Lighter: servono anche i dati Binance degli stessi mesi in CARTELLA/npy
uv run --group ricerca python ricerca/lighter/indicatori.py CARTELLA
uv run --group ricerca python ricerca/lighter/prova.py CARTELLA 1 92 153 USCITA
uv run --group ricerca python -m pytest
```

## Confronto con reti neurali e foundation model

In `ricerca/reti`: LightGBM contro reti neurali, Chronos-3 e Kronos, sugli stessi minuti (studio giugno-settembre, scelta ottobre, esame novembre). Serve una GPU: `confronto_colab.ipynb` gira su Google Colab.

| Novembre 2026 | Giuste | Differenza da LightGBM (intervallo 95%) |
|---|---|---|
| LightGBM senza USDC | 53,0% | |
| Rete semplice (mlp) | 53,0% | 0,0 (da -0,4 a +0,3) |
| Tutti insieme, media | 52,9% | -0,1 (da -0,5 a +0,2) |
| Rete ibrida | 52,8% | -0,2 (da -0,5 a +0,1) |
| Chronos-3 small + indicatori | 52,6% | -0,3 (da -0,8 a +0,1) |
| GRU | 52,5% | -0,5 (da -0,9 a -0,1) |
| TCN | 52,4% | -0,5 (da -1,0 a 0,0) |
| Chronos-3 large, da solo (un minuto su 7) | 51,7% | -0,7 (da -2,4 a +1,1) |
| Kronos, da solo (un minuto su 2) | 50,5% | -2,2 (da -3,5 a -0,8) |

Nessuno supera LightGBM, che resta il modello scelto. Novembre era già servito a impostare LightGBM, quindi il confronto lo favorisce un poco. Nessun modello qui usa i prezzi in USDC. Con la commissione dello 0,10% i 100 € vanno a zero con tutti i modelli misurabili. Tabella completa: `risultati/confronto_modelli.csv`.
