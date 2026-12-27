# Metodo

Che cosa fa `cercameteoriti.py`, con quali dati sono state addestrate le reti, quanto trova e quanto è possibile fidarsi. Serve a chi vuole rivedere o ripetere un'analisi.

## In breve

- Il programma indica dove guardare. Non riconosce i meteoriti: solo l'analisi del campione può farlo.
- Le misure qui sotto vengono da **simulazioni**: meteoriti disegnati dentro foto di terreni reali. Su un volo vero l'efficacia va misurata ogni volta con le pietre di prova del [protocollo](PROTOCOLLO.md).
- Un risultato negativo ha valore solo insieme a due numeri: l'area esaminata e l'efficacia misurata su quel terreno.

## Passaggi

1. **Scala.** I millimetri per pixel vengono dalla quota e dalla focale: `quota × 34,6 / 24 × 1000 / larghezza`. Se il GPS è preciso e in disaccordo con la quota per più del 25-33%, vale il GPS.
2. **Scelta dei fotogrammi.** Se ne leggono 5 al secondo; si esaminano quelli in cui l'inquadratura si è spostata di almeno il 10%. I fotogrammi mossi si scartano.
3. **Ricerca.** Due metodi indipendenti, i cui risultati si sommano:
   - *rete di ricerca*: rete convoluzionale di 20.000 pesi che dà, per ogni cella di 4 × 4 pixel, la presenza di una pietra scura, il centro e il diametro. Lavora sulla luminosità divisa per quella del terreno intorno, a più scale;
   - *contrasto locale*: oggetti più scuri della mediana del terreno di almeno 2,3 volte la sua variabilità, compatti e con il bordo netto. È una regola fissa, che non dipende dagli esempi di addestramento.
4. **Conferma.** Il movimento del terreno fra i fotogrammi (flusso ottico, poi omografia) dice dove ogni oggetto deve ricomparire. Resta chi si ritrova in almeno 3 fotogrammi e nel 40% di quelli in cui dovrebbe vedersi.
5. **Punteggio.** Una seconda rete, di 114.000 pesi, guarda fino a 6 ritagli a colori di ogni oggetto, larghi 4 volte il suo diametro. La media diventa un punteggio da 0 a 100. **Non è una probabilità**: 50 è la soglia superata dal 95% dei meteoriti disegnati su terreni mai visti.
6. **Posizione.** Il mosaico dei fotogrammi si appoggia sul percorso GPS. L'errore è quello del GPS del drone.
7. **Area esaminata.** È il terreno visto in almeno 3 fotogrammi esaminati, cioè quello in cui un candidato era possibile. Le zone viste meno volte risultano scoperte nella mappa.

## Che cosa registra ogni analisi

`analisi_DATA.json` contiene: versione e impronta SHA-256 del programma e delle reti, versioni delle librerie, tutti i parametri, impronta di ogni video, quota, velocità, strisciata e scala di ogni volo (5°, 50° e 95° percentile), fotogrammi letti, scartati ed esaminati, quanti oggetti sono rimasti a ogni passaggio, area ed elenco completo dei candidati.

La stessa versione sugli stessi video dà gli stessi risultati: lo verifica una delle prove automatiche.

## Efficacia sul campo

`--valuta` confronta le pietre di prova posate con quelle ritrovate nel report e dà la frazione trovata con l'intervallo di confidenza al 95% (Wilson), divisa per dimensione e per terreno, più il numero di altri candidati per ettaro.

Con *e* l'efficacia e *q* la probabilità che la pietra fosse nell'area esaminata e scoperta, non trovarla riduce la probabilità che sia lì a `q(1−e) / (1−q·e)`. Per esempio, con q = 20% ed e = 80%, scende al 5%.

## Addestramento

Nessuna raccolta pubblica contiene abbastanza meteoriti ripresi dall'alto alla scala giusta. Gli esempi sono quindi disegnati (`meteoriti_sintetici.py`) dentro foto di terreni veri e poi degradati con mosso, rumore e compressione:

- meteoriti: forma irregolare e smussata, crosta scura opaca o lucida, a volte scheggiata, a volte interrata o coperta da fili d'erba;
- oggetti ingannevoli: sassi chiari, oggetti colorati, buche, ombre, foglie, macchie umide;
- luce: per il 30% cielo coperto, per il 35% sole fra 9 e 25 gradi, per il resto fino a 65.

Contano come falsi anche gli oggetti scuri già presenti nelle foto.

| Insieme | Immagini | Uso |
|---|---|---|
| Open Images: fango, suolo, ghiaia, prati, stoppie, paglia, brina, terreni arati e secchi | 2.441 | addestramento |
| OpenDroneMap (aukerman, bellus, copr), CWFID | 300 | addestramento |
| Open Images, immagini diverse | 251 (120 per la rete del punteggio) e 110 | verifica |
| Fly High or Fly Low? (prato da 5 a 15 m di quota) | 13 | verifica |
| OpenDroneMap pacifica (sabbia ed erba secca) | 12 | verifica |

Gli elenchi completi sono in `sviluppo/elenchi/`. Le immagini di prato e sabbia sono poche e vengono riusate più volte, con pietre diverse. Le immagini di verifica non entrano mai nell'addestramento. La soglia che corrisponde al punteggio 50 è però scelta su di loro.

## Misure

### Voli simulati

Quattro voli di 20-26 secondi, in 2.7K a 5 m di quota e 2 m/s, su foto di prato e di sabbia con erba secca. In ognuno 34 o 43 meteoriti disegnati fra 100 e 700 g e circa metà oggetti ingannevoli. "Sole basso" è a 18 gradi sull'orizzonte. Fra parentesi l'intervallo di confidenza al 95%.

| Volo | Trovati dalla 1.0.0 | Trovati dalla 2.0.0 | Trovati fra i primi 500 per ettaro |
|---|---|---|---|
| Prato, sole basso | 13 su 34 | 28 su 34 (66-92%) | 8 su 34 (12-40%) |
| Prato, cielo coperto | 11 su 34 | 24 su 34 (54-83%) | 19 su 34 (39-71%) |
| Sabbia, sole basso | 36 su 43 | 41 su 43 (85-99%) | 40 su 43 (81-98%) |
| Sabbia, cielo coperto | 40 su 43 | 42 su 43 (88-100%) | 42 su 43 (88-100%) |

L'ultima colonna è quella che conta in pratica. Il programma segnala anche molti oggetti che non c'entrano, e 500 foto per ettaro sono già circa mezz'ora di controllo a vista. Gli altri candidati, per ettaro:

| Punteggio minimo | Prato | Sabbia |
|---|---|---|
| 50 | circa 19.000 | circa 3.400 |
| 80 | circa 2.800 | circa 700 |

Sul terreno nudo la ricerca è quindi praticabile; sul prato, con un controllo a vista ragionevole, si trovano meno della metà delle pietre.

### Quanto conta la dimensione

Percentuale di meteoriti trovati in un solo fotogramma, con punteggio di almeno 50, secondo il diametro in pixel (media di quattro condizioni di luce):

| Terreno | 8 px | 10 px | 12 px | 15 px | 18 px | 22 px |
|---|---|---|---|---|---|---|
| Prato | 19% | 34% | 50% | 72% | 82% | 82% |
| Sabbia con erba secca | 93% | 95% | 99% | 99% | 99% | 98% |
| Campi arati, fango secco, paglia, brina | 90% | 88% | 90% | 94% | 95% | 95% |

Da qui le quote consigliate da `--piano`: almeno 12 pixel su terreno nudo e almeno 18 su prato. Una pietra da 100 g, di circa 3,9 cm, misura 12 pixel a 6 m e 18 pixel a 4 m.

### Tempi

I quattro voli, 92 secondi di video, richiedono 88 secondi con 4 processori virtuali. In pratica l'analisi dura circa quanto il volo, meno su un computer veloce.

## Confronto con la ricerca australiana

Il lavoro di riferimento è [Anderson e altri, 2022](https://arxiv.org/abs/2203.01466), che ha portato al ritrovamento di un meteorite di 70 g.

| | Anderson e altri | Mavic Mini a 5 m con questo programma |
|---|---|---|
| Dettaglio | 1,8 mm per pixel | 2,65 mm per pixel |
| Camera | 44 megapixel, su DJI M300 | video da 4 megapixel |
| Terreno | pianura arida e chiara | campi, prati, stoppie |
| Area | 5,1 km² in circa 3 giorni | circa 0,01-0,02 km² per batteria |
| Esempi di addestramento | meteoriti veri fotografati sul posto, ogni giorno e con ogni luce | disegnati; quelli veri da raccogliere con il volo di taratura |
| Candidati | 56.384 dalla rete, 259 dopo il controllo a vista, 38 rivisti dal drone, 4 cercati a piedi | da misurare; nelle simulazioni da 700 a 2.800 per ettaro con punteggio da 80 |

La differenza che conta di più, a parità di terreno, sono gli esempi veri raccolti sul posto. Il programma è fatto per arrivarci: ogni analisi salva i ritagli (`esempi_DATA.npz`) e il report i giudizi.

## Limiti noti

- Una pietra coperta da erba, stoppie, acqua, fango o neve non si vede.
- Sassi scuri, zolle bagnate, buche ed escrementi possono avere un punteggio alto quanto un meteorite.
- I meteoriti con molta crosta staccata, o chiari, sono poco rappresentati.
- Prato e sabbia di verifica vengono da un solo luogo ciascuno: altri terreni possono dare risultati diversi, anche fuori dagli intervalli indicati.
- I meteoriti di prova sono disegnati dallo stesso programma usato per l'addestramento: le misure sono ottimistiche.
- La quota è misurata dal punto di decollo: su terreno in pendenza la scala è sbagliata, salvo GPS preciso.

## Rifare tutto da capo

```
python sviluppo/crea_zone.py zone.npz 3 1 < elenco_addestramento.txt
python sviluppo/addestra_ricerca.py zone.npz ricerca.onnx 12 PROVE_ZONE.npz
python sviluppo/inserisci_pesi.py ricerca.onnx -1.0
python sviluppo/crea_dati.py dati.npz 20 1 < elenco_addestramento.txt
python sviluppo/addestra.py dati.npz pesi.npz 13 PROVE_DATI.npz
python sviluppo/inserisci_pesi.py pesi.npz
python sviluppo/prove.py
python sviluppo/banco_di_prova.py voli VOLO.mp4
```

I comandi leggono un'immagine per riga, con il percorso sul proprio computer; le porzioni di Open Images si ottengono con `scegli_terreni.py`. Per l'addestramento serve PyTorch (`pip install torch onnx`).

## Migliorare con dati propri

1. Terreni: `estrai_terreni.py VIDEO CARTELLA` salva fotogrammi dei propri voli, su cui disegnare i meteoriti con `crea_zone.py` e `crea_dati.py`.
2. Esempi veri: `importa_esempi.py REALI.npz CARTELLA` raccoglie i file `esempi` e `giudizi`, oppure fotografie divise in `meteoriti` e `falsi`.
3. `riaddestra.py`, partendo da `rete_punteggio.pt`, aggiunge gli esempi veri e tiene fuori un quarto dei video per confrontare la rete nuova con quella attuale. Salva i pesi solo se sono migliori.
