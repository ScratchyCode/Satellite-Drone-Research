# Protocollo di campo

Come preparare e condurre una giornata di ricerca con il drone, in modo che i dati servano sia a trovare la pietra sia a poter dire, dopo, che cosa è stato cercato e con quale efficacia.

L'esempio di riferimento è la caduta del 22 dicembre 2026 nel Vercellese, per la quale la rete PRISMA stima una massa residua fra [100 e 700 grammi](https://prisma.inaf.it/meteorite-nel-vercellese-e-in-corso-il-calcolo-dello-strewn-field/): pietre di circa 4-7 cm.

## 1. Nei giorni prima

**Permessi e regole**

- [ ] Registrazione su [d-flight](https://www.d-flight.it/) come operatore, codice QR sul drone e assicurazione: servono anche sotto i 250 g, se il drone ha una telecamera.
- [ ] Zona di volo controllata sulla mappa di d-flight il giorno stesso. Nel Vercellese attenzione alla base militare di Cameri e all'aeroporto di Vercelli.
- [ ] Parchi: una parte di Villata è nel [Parco naturale delle Lame del Sesia](https://it.wikipedia.org/wiki/Parco_naturale_delle_Lame_del_Sesia). Nei parchi del Piemonte la [legge regionale 19/2009, articolo 8](https://www.isprambiente.gov.it/files/reti-ecologiche/lr-piemonte-19.2009.pdf) vieta il sorvolo a bassa quota non autorizzato e l'asportazione di minerali. Prima di volare o raccogliere lì, chiedere all'ente di gestione.
- [ ] Permesso dei proprietari o dei conduttori dei campi.
- [ ] Contatto con PRISMA (prisma_support@inaf.it): chiedere la mappa aggiornata della zona di caduta, dire dove si intende cercare e chiedere quali zone sono già state battute.

**Meteo:** il cielo coperto ma luminoso è la condizione migliore. A fine dicembre in pianura padana il sole non supera i 22 gradi sull'orizzonte: le ombre delle zolle sono lunghe e scure come pietre. Con il sole, volare fra le 11 e le 14. Niente voli con nebbia, pioggia, neve o brina al suolo, né con temperature fuori dai limiti indicati dal manuale del drone.

**Materiale**

- [ ] Batterie cariche (tenute al caldo), schede di memoria vuote, computer con il programma già installato e provato a casa
- [ ] 30 pietre di prova numerate e la tabella `pietre_di_prova.csv`
- [ ] Metro, quattro coni o picchetti, bandierine
- [ ] Guanti di cotone, carta assorbente pulita, vasetti di vetro con tappo, moneta da 1 o 2 euro per la scala

## 2. Dove cercare

La pietra si vede solo se è rimasta in superficie. In ordine di resa:

1. strade bianche, aie, argini senza erba, campi asciutti e livellati;
2. campi arati asciutti: le zolle danno molti falsi allarmi;
3. prati e stoppie di riso basse: una pietra di 4 cm può restare nascosta, e sull'erba il programma ne trova meno;
4. da evitare: risaie allagate o fangose, dove una pietra può affondare, stoppie alte, boschi, greti pieni di sassi scuri.

Partire dalla zona più probabile per PRISMA e allargarsi, completando un campo prima di passare al successivo.

## 3. Impostazioni del drone

```
python cercameteoriti.py --piano --massa 100 700
```

stampa quota, distanza fra le strisce e velocità per la massa attesa. Per il Mavic Mini e pietre da 100 g:

| Voce | Valore |
|---|---|
| Video | 2.7K, 30 fotogrammi al secondo |
| Sottotitoli del video | attivi in DJI Fly: contengono quota, GPS e tempo di scatto |
| Esposizione | manuale, tempo di 1/1000 s o più breve, ISO il più basso possibile |
| Camera | verso il basso, -90° |
| Quota | 5 m dal terreno, 4 m sui prati |
| Velocità | 2-3 m/s, costante |
| Distanza fra le strisce | 5 m, 4 m sui prati |

La quota nei video è misurata dal punto di decollo: decollare dal campo che si sta esaminando. Per controllarla, stendere il metro a terra e riprenderlo: nel video a 5 m un metro deve misurare circa 377 pixel. Se la differenza supera il 10%, usare `--quota` con il valore corretto.

## 4. Volo di taratura (il primo della giornata)

Serve a misurare quante pietre trova davvero il programma su quel terreno e con quella luce. Senza, un risultato negativo non vuol dire niente.

1. Preparare le pietre: 20 simili a un meteorite (nere, opache o appena lucide, spigoli smussati, da 4 a 7 cm; sassi dipinti vanno bene) e 10 oggetti ingannevoli (sassi scuri del posto, zolle, pezzi di legno o plastica). **Scrivere l'etichetta sotto ogni pietra** e fotografarla: una pietra di prova dimenticata sul campo può essere scambiata per un ritrovamento.
2. Compilare `pietre_di_prova.csv` con le sole pietre simili a un meteorite:

   ```
   etichetta;diametro_cm;terreno
   P01;4,5;arato
   P02;6;prato
   ```
3. Farle posare a un'altra persona, sparse su circa 20 x 50 m, senza dire dove. Chi pilota e chi guarda il report non deve saperlo fino alla fine.
4. Volare come nella ricerca vera: stessa quota, stessa velocità, stesso schema. Ripetere il volo in senso perpendicolare.
5. Raccogliere tutte le pietre **e contarle**, prima di cominciare la ricerca.

Se si usano meteoriti veri, tenerli in superficie il meno possibile, maneggiarli con i guanti e non perderli di vista.

## 5. Voli di ricerca

- Un campo per volo, a strisce parallele. Tenere fermi quota e orientamento.
- Avviare la registrazione già in quota e fermarla prima di atterrare.
- Dopo il primo volo, e poi a ogni cambio di batteria, copiare i video e controllarli:

  ```
  python cercameteoriti.py --controllo CARTELLA --massa 100 700
  ```

  Impiega pochi secondi per video e dice se quota, GPS, nitidezza ed esposizione vanno bene o se il volo è da rifare.
- Tenere un diario: ora, campo, terreno, luce, volo, problemi.

## 6. Analisi e verifica

```
python cercameteoriti.py CARTELLA --massa 100 700
```

1. Guardare il report dall'alto in basso e segnare Sì, Forse o No. Il report mostra i 500 candidati con il punteggio più alto: per esaminarne di più, `--max-candidati 2000`. Segnare **Prova** le pietre posate, con l'etichetta nella nota.
2. Aprire la mappa `.kml` sul telefono: mostra i candidati e, in verde, il terreno esaminato. I buchi sono zone da rifare.
3. Raggiungere i Sì e i Forse. Il GPS del drone sbaglia di alcuni metri, e fino a una decina se il report avvisa che le coordinate sono a passi larghi: cercare intorno con la foto alla mano.
4. Salvare i giudizi e calcolare l'efficacia:

   ```
   python cercameteoriti.py --valuta pietre_di_prova.csv giudizi_DATA.json
   ```

## 7. Se si trova una pietra sospetta

Indicazioni della [rete PRISMA](https://prisma.inaf.it/bolide-nel-vercellese-strewn-field-e-istruzioni-per-luso/):

1. non toccarla e fotografarla com'è, con la moneta accanto;
2. annotare le coordinate GPS;
3. raccoglierla con guanti di cotone, senza rompere la crosta;
4. avvolgerla in carta assorbente pulita e chiuderla in un vasetto di vetro;
5. scrivere a prisma_support@inaf.it con foto, coordinate e descrizione.

Non lavarla, non raschiarla e **non avvicinare calamite**: cancellano la magnetizzazione originale, che è un dato scientifico.

## 8. Che cosa conservare

Per ogni giornata, una cartella con: i video originali, i file prodotti dal programma (`report`, `mappa`, `candidati`, `analisi`, `esempi`), i `giudizi`, `pietre_di_prova.csv`, la `valutazione` e il diario. Il file `analisi` contiene l'impronta digitale di ogni video, la versione del programma e i parametri: con questi chiunque può ripetere l'analisi e ottenere lo stesso risultato.
