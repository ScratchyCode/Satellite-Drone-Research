# Cercameteoriti

Dai una cartella con i video dei voli, ottieni un report HTML con foto e coordinate GPS dei possibili meteoriti. È pensato per il DJI Mavic Mini, ma accetta anche i video degli altri DJI.

## Installazione (una volta sola)

Serve Python 3.10 o successivo.

```
pip install numpy opencv-python-headless av pillow
```

## Uso

```
python cercameteoriti.py "C:\Voli\26 dicembre"
```

Senza argomenti il programma chiede la cartella. Il report (`report_meteoriti_DATA_ORA.html`) viene salvato accanto ai video, con una mappa `.kml` per Google Earth. Dal report si può:

- aprire ogni punto in Google Maps;
- segnare Sì, Forse, No e scrivere note;
- filtrare per punteggio e salvare la tabella in Excel.

## Come volare con il Mavic Mini

1. **Prima del volo attiva i sottotitoli del video nelle impostazioni della camera di DJI Fly.** Secondo gli utenti dei forum è così che il Mavic Mini scrive GPS e quota nel video. Senza, il programma chiede la quota ma non può dare le coordinate, a meno di usare il CSV di AirData (sotto).
2. Video 2.7K, camera verso il basso (-90°).
3. Quota di 6-8 m dal terreno. A 8 m un pixel vale circa 4 mm e la pietra più piccola riconoscibile misura circa 3 cm.
4. Velocità fino a 3 m/s, con sole alto e senza ombre lunghe.
5. Percorso a strisce parallele: a 8 m ogni striscia copre circa 11 m, quindi distanziale di 8-9 m.

### Coordinate più precise

Nei sottotitoli alcuni DJI scrivono il GPS a passi di circa 10 m; il programma avvisa quando succede. Se carichi il registro del volo su AirData e metti il CSV scaricato nella cartella dei video, il programma lo abbina da solo e usa le coordinate più precise.

## Opzioni utili

| Opzione | A cosa serve |
|---|---|
| `--quota 8` | Altezza dal terreno, se manca nei video |
| `--min-cm 3 --max-cm 20` | Dimensioni delle pietre cercate |
| `--punteggio-min 50` | Punteggio minimo per entrare nel report |
| `--max-candidati 500` | Righe massime del report, a partire dai punteggi più alti |
| `--contrasto 2.3` | Più basso trova pietre meno evidenti, ma è più lento |
| `--processi 2` | Video analizzati insieme |

## Limiti

- La rete è addestrata con meteoriti disegnati al computer dentro foto di terreni reali. Su un volo vero va ancora misurata.
- Non distingue un meteorite da un sasso scuro di aspetto simile. Indica dove guardare: solo l'analisi del campione stabilisce se è un meteorite.
- Una pietra coperta dall'erba alta, dalla neve o dagli alberi non si vede.
- In montagna la quota del drone è misurata dal punto di decollo. Il programma corregge la scala con il GPS solo se le coordinate sono abbastanza precise (CSV di AirData).
- Se il drone ripassa sulla stessa pietra, questa compare più volte.

## Migliorare la rete

Nel report, "Salva i giudizi" crea un file con le foto e i tuoi Sì, Forse, No. Conserva questi file: sono gli esempi veri che servono per addestrare di nuovo la rete sui tuoi terreni. I programmi usati per l'addestramento sono in `sviluppo/`.

## Prove su voli simulati

Due voli simulati di 11-12 secondi (2.7K, 8 m di quota) sopra foto reali di prato e di sabbia mai usate nell'addestramento, con 24 meteoriti disegnati da 4 a 12 cm:

| | Prato | Sabbia |
|---|---|---|
| Meteoriti trovati | 9 su 12 | 10 su 12 |
| Posizione in classifica | dal 1° al 9° posto | dal 1° al 10° posto |
| Altri candidati nel report | 65 | 11 |

I risultati sono ottimistici: le pietre di prova sono disegnate dallo stesso programma usato per l'addestramento, e su queste foto è stata regolata la sensibilità della ricerca.

## Immagini usate

- Addestramento: [Open Images](https://storage.googleapis.com/openimages/web/index.html), OpenDroneMap (aukerman, bellus, copr), [CWFID](https://github.com/cwfid/dataset).
- Verifica: OpenDroneMap (pacifica) e [Fly High or Fly Low?](https://github.com/roguebytes/uav-survey-strategy-dataset) (Loewenich e altri, CC BY 4.0). Il prato del report di esempio viene da quest'ultima raccolta.
