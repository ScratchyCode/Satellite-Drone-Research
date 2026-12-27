# Satellite & Drone Research

Programmi in Python che analizzano immagini satellitari e video da drone e riassumono i risultati in un report HTML da controllare a occhio. L'idea comune è automatizzare la prima parte della fotointerpretazione: il programma scarta il grosso delle immagini e a una persona resta da guardare una lista ordinata.

| Progetto | Cosa fa | Parte da | Produce |
|---|---|---|---|
| [Meteoriti](Meteoriti/) | Cerca possibili meteoriti nei video di un drone | Cartella con i video dei voli | Report HTML con foto e coordinate GPS, mappa KML |
| [Satelliti](Satelliti/) | Cerca attività commerciali in una zona e misura quanto verde hanno intorno | Coordinate, raggio e tipo di attività | Report HTML con contatti e foto satellitari, esportabile in Excel |

## Meteoriti

`cercameteoriti.py` legge i video dei voli, cerca gli oggetti scuri e compatti con una rete neurale e con il contrasto sul terreno, e tiene quelli che ricompaiono nello stesso punto in più fotogrammi. Una seconda rete dà a ciascuno un punteggio da 0 a 100. Le reti sono già dentro il file.

L'apprendimento automatico non decide da solo: è affiancato alla regola del contrasto, che riprende l'idea della prima versione del 2023, e ai controlli su dimensioni e ricomparsa dell'oggetto. L'ultima parola è di chi guarda il report. I passaggi sono spiegati in [Come vengono scelti i candidati](Meteoriti/README.md#come-vengono-scelti-i-candidati).

Per ogni candidato il report mostra foto, punteggio, coordinate GPS con link alla mappa e dimensione stimata, con i pulsanti per il giudizio. Un esempio ottenuto da voli simulati è in [`report_di_esempio.html`](Meteoriti/report_di_esempio.html): scaricalo e aprilo nel browser.

Serve Python 3.10 o successivo.

```
pip install numpy opencv-python-headless av pillow
python Meteoriti/cercameteoriti.py --piano --massa 100 700        come volare per pietre di quella massa
python Meteoriti/cercameteoriti.py --controllo CARTELLA           sul campo: i video vanno bene?
python Meteoriti/cercameteoriti.py CARTELLA --massa 100 700       analisi e report
```

Ogni analisi salva anche la mappa del terreno esaminato e un registro con parametri, versioni e impronte dei video, per poterla ripetere e verificare. Con pietre di prova posate sul campo il programma misura la propria efficacia.

| Documento | Contenuto |
|---|---|
| [README](Meteoriti/README.md) | installazione, uso e opzioni |
| [PROTOCOLLO](Meteoriti/PROTOCOLLO.md) | come condurre una giornata di ricerca |
| [METODO](Meteoriti/METODO.md) | funzionamento, addestramento, misure e limiti |

**Stato:** finora è stato provato solo su voli simulati; le misure sono in [METODO](Meteoriti/METODO.md#misure). Indica dove guardare: solo l'analisi del campione stabilisce se una pietra è un meteorite.

## Satelliti

I due programmi cercano le attività con Google Maps, scaricano la foto satellitare di ciascuna e calcolano la percentuale di pixel verdi. Contano anche quante recensioni contengono una parola scelta. Il report elenca prima le attività con più verde.

| Programma | Quando usarlo |
|---|---|
| `GoogleMapRGB.py` | Zone piccole: fa una sola ricerca, e Google restituisce [al massimo 60 risultati](https://developers.google.com/maps/documentation/places/web-service/legacy/search-nearby) per ricerca |
| `Hexagon2.py` | Zone grandi: copre l'area con una griglia esagonale di ricerche più piccole, toglie i doppioni e riprova in caso di errore |

```
pip install googlemaps Jinja2 numpy pillow
python Satelliti/Hexagon2.py
```

Prima di avviarli, scrivi la tua chiave di Google Maps Platform nella variabile `API_KEY` all'inizio del file. Il programma poi chiede:

| Domanda | Esempio |
|---|---|
| Lat, Lng (con virgola e spazio) | `41.9028, 12.4964` |
| Raggio di ricerca in km | `10` |
| Raggio dei cerchi piccoli in km (solo `Hexagon2.py`) | `1` |
| Tipo attività | `agriturismo` |
| Keyword recensioni | `giardino` |
| Metri corrispondenti a 1 cm sulla foto satellitare | `50` |

Il risultato è `report.html`, nella cartella da cui lanci il programma, insieme a una cartella con la foto di ogni attività.

**Attenzione:**

- Non pubblicare mai il file con la tua chiave dentro.
- Le richieste a Google sono a consumo: con raggi grandi e cerchi piccoli diventano molte.
- I programmi usano la versione precedente di Places API, che Google [non rende più disponibile nei nuovi progetti Cloud](https://developers.google.com/maps/legacy). Serve un progetto in cui sia già attiva, insieme a Maps Static API.

## Struttura

```
Meteoriti/
  cercameteoriti.py        programma completo, rete neurale compresa
  README.md                guida all'uso
  PROTOCOLLO.md            come condurre una giornata di ricerca
  METODO.md                funzionamento, misure e limiti
  report_di_esempio.html   report da aprire nel browser
  sviluppo/                programmi per addestrare e provare le reti
  Meteor.py                prima versione del 2023, lavora su singole foto
Satelliti/
  GoogleMapRGB.py          ricerca singola
  Hexagon2.py              ricerca su griglia esagonale
```

## Licenza

Il codice è distribuito con [licenza MIT](LICENSE). Le fonti delle immagini usate per l'addestramento e per il report di esempio sono nel [README di Meteoriti](Meteoriti/README.md#immagini-usate).

Autore: Pietro Squilla
