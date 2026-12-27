# Cercameteoriti

Dai una cartella con i video dei voli, ottieni un report HTML con foto e coordinate GPS dei possibili meteoriti, la mappa del terreno esaminato e un registro che permette di ricontrollare tutto in seguito. È pensato per il DJI Mavic Mini, ma accetta anche i video degli altri DJI.

- **[PROTOCOLLO.md](PROTOCOLLO.md)**: come preparare e condurre una giornata di ricerca.
- **[METODO.md](METODO.md)**: come funziona, con quali dati è addestrato, quanto trova, limiti.

## Installazione (una volta sola)

Serve Python 3.10 o successivo.

```
pip install numpy opencv-python-headless av pillow
```

## Uso

| Quando | Comando |
|---|---|
| Prima di partire: quota, velocità e distanza fra le strisce | `python cercameteoriti.py --piano --massa 100 700` |
| Sul campo: i video vanno bene? | `python cercameteoriti.py --controllo CARTELLA --massa 100 700` |
| Analisi e report | `python cercameteoriti.py CARTELLA --massa 100 700` |
| Dopo: quante pietre di prova ha trovato? | `python cercameteoriti.py --valuta pietre_di_prova.csv giudizi_DATA.json` |

`--massa` è la massa attesa in grammi. Senza, cerca pietre da 3 a 20 cm.

L'analisi salva accanto ai video:

| File | Contenuto |
|---|---|
| `report_meteoriti_DATA.html` | candidati con foto, punteggio e coordinate, pulsanti per il giudizio, esportazione in Excel |
| `mappa_DATA.kml` | candidati, voli e area esaminata, per Google Earth e le app di mappe |
| `candidati_DATA.csv` | la stessa tabella, per altri programmi |
| `analisi_DATA.json` | versione, parametri, impronte dei video e conteggi: serve a ripetere e verificare l'analisi |
| `esempi_DATA.npz` | ritagli dei candidati e di alcuni scartati, per i futuri addestramenti |

## Come vengono scelti i candidati

Le reti neurali non lavorano a occhi chiusi: sono inserite in una serie di controlli geometrici e fisici, e l'ultima parola resta a chi guarda il report.

L'idea di partenza è quella di [`Meteor.py`](Meteor.py), la prima versione del 2023: un meteorite appena caduto ha la crosta scura, quindi si cercano le macchie scure abbastanza grandi. Lì la soglia era fissa (luminosità sotto 40, almeno 400 pixel) e dipendeva dalla luce e dalla quota. Qui l'idea è la stessa, ma il codice è riscritto e la soglia si adatta al terreno.

| Passaggio | Che cosa fa | Che cosa scarta |
|---|---|---|
| 1. Scala | Dalla quota ricava quanti millimetri vale un pixel | |
| 2. Ricerca | Due metodi affiancati segnalano gli oggetti scuri: il **contrasto** con il terreno intorno, erede di `Meteor.py`, e una **rete di ricerca** addestrata | Oggetti troppo piccoli o troppo grandi per la massa attesa. Il contrasto scarta anche quelli allungati, frastagliati o sfumati |
| 3. Conferma | Segue il movimento del terreno e controlla che l'oggetto ricompaia nello stesso punto in almeno 3 fotogrammi | Riflessi, disturbi dell'immagine, cose che si muovono |
| 4. Punteggio | Una **seconda rete** guarda da vicino solo gli oggetti rimasti e dà un voto da 0 a 100 | Oggetti che somigliano di più a buche, ombre, foglie o sassi comuni |
| 5. Giudizio | Una persona guarda foto e posizione nel report | Tutto il resto |

I due metodi del passaggio 2 si sommano: basta che uno dei due segnali un oggetto perché vada avanti. Il contrasto è una regola leggibile, che non dipende dagli esempi di addestramento, ma nell'erba perde molte pietre. La rete ne recupera una parte. Se il contrasto facesse da filtro prima della rete, quelle pietre sarebbero perse in partenza.

Nei quattro voli simulati descritti in [METODO.md](METODO.md#misure) la scrematura è stata questa:

| | Quanti |
|---|---|
| Segnalazioni nei singoli fotogrammi (lo stesso oggetto conta più volte) | 98.919 |
| Oggetti confermati in più fotogrammi | 9.398 |
| Con punteggio di almeno 50 | 1.316 |
| Mostrati nel report, dal punteggio più alto | 500 |

La scrematura può sbagliare: qualche meteorite viene scartato e molti oggetti qualunque restano. Per questo l'efficacia va misurata sul campo con le pietre di prova. Ogni analisi salva questi conteggi, quindi si può sempre ricostruire dove sono stati eliminati gli oggetti.

## In volo con il Mavic Mini

Sottotitoli del video attivi in DJI Fly, 2.7K, camera a -90°, 5 m di quota, 2-3 m/s, strisce ogni 5 m, tempo di scatto di 1/1000 s o più breve, meglio con cielo coperto. I dettagli e i motivi sono nel [protocollo](PROTOCOLLO.md).

Se il report avvisa che il GPS è scritto a passi larghi, carica il registro del volo su AirData e metti il CSV nella cartella dei video: il programma lo abbina da solo e usa le coordinate più precise.

## Altre opzioni

| Opzione | A cosa serve |
|---|---|
| `--quota 5` | Altezza dal terreno, se manca nei video o è sbagliata |
| `--min-cm 3 --max-cm 20` | Dimensioni cercate, al posto di `--massa` |
| `--punteggio-min 50` | Punteggio minimo per entrare nel report |
| `--max-candidati 500` | Righe massime del report, a partire dai punteggi più alti |
| `--processi 2` | Video analizzati insieme |

## Quanto trova

Nei voli simulati a 5 m, con pietre da 100 a 700 g, sole basso o cielo coperto:

| Terreno | Trovate | Trovate guardando solo i primi 500 candidati per ettaro |
|---|---|---|
| Sabbia con erba secca | 83 su 86 | 82 su 86 |
| Prato | 52 su 68 | 27 su 68 |

Le misure complete sono in [METODO.md](METODO.md#misure). Sono ottenute con meteoriti disegnati su foto di terreni reali e quindi ottimistiche: **su un volo vero l'efficacia non è ancora stata misurata.** Il volo di taratura del protocollo serve a questo.

Il programma indica dove guardare. Solo l'analisi del campione stabilisce se una pietra è un meteorite.

## Immagini usate

- Addestramento: [Open Images](https://storage.googleapis.com/openimages/web/index.html), OpenDroneMap (aukerman, bellus, copr), [CWFID](https://github.com/cwfid/dataset).
- Verifica: Open Images (immagini diverse), OpenDroneMap (pacifica) e [Fly High or Fly Low?](https://github.com/roguebytes/uav-survey-strategy-dataset) (Loewenich e altri, CC BY 4.0). Il prato del report di esempio viene da quest'ultima raccolta.
