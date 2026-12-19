# R1 kleinhirn-Bench: Tabelle

Stand 2026-12-19, Commit cbeceeb, Screening-Qualität (ein Lauf je Zelle und Engine, nicht offiziell). Quelle: `bench/results/r1-table.json`, erzeugt von `node bench/run-kbench.mjs summary`.

Median und p95 in ms je Aufruf, Download in MB, Speicher-Spitze in MiB (Chromium, Methode von `run-official.mjs`), Faktor ORT durch kleinhirn. Ein Stern am Median: Blockmessung (10 Aufrufe je Messwert, Festlegung 5), der p95 ist dort ein p95 über Blockmittel. Ein Kreuz (†): kürzere Stichprobe als die Norm (Firefox-WASM, n = 10 bei voller Länge und 50 echte Fälle statt 50 und 200). Parität kleinhirn: ok oder der Grund.

Engine gzip -9: kleinhirn 17868 B (`dist/kleinhirn.js`); ORT Web webgpu 7165493, jspi 4467935, jsep 7015971 B (JS und Wasm des Builds, im Mittel der Gewinner-Builds).

## chromium

### chromium, WebGPU f16

| Modell | Länge | kleinhirn Median | p95 | MB | MiB | ORT Median | p95 | MB | MiB | Faktor | Parität kleinhirn | ORT-Einstellung |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MiniLM | L128 voll | 3,00 | 3,19 | 44,3 | nicht gemessen | 5,15 | 5,41 | 71,8 | nicht gemessen | 1,72 | ok | graph=std build=webgpu capture=true |
| MiniLM | L512 voll | 9,13 | 9,33 | 44,3 | nicht gemessen | 11,50 | 11,82 | 71,8 | nicht gemessen | 1,26 | ok | graph=std build=webgpu capture=true |
| MiniLM | echte Länge | 1,97 | 2,72 | 44,3 | 163 | 5,09 | 5,40 | 114,9 | 905 | 2,58 | ok | graph=std build=webgpu capture=true |
| RoBERTa-base | L128 voll | 13,09 | 13,80 | 239,4 | nicht gemessen | 17,66 | 18,00 | 259,2 | nicht gemessen | 1,35 | ok | graph=std build=jspi capture=true |
| RoBERTa-base | L512 voll | 48,00 | 50,01 | 239,4 | nicht gemessen | 55,25 | 57,32 | 269,6 | nicht gemessen | 1,15 | ok | graph=std build=webgpu capture=true |
| RoBERTa-base | echte Länge | 7,34 | 47,72 | 239,4 | 461 | 21,63 | 68,91 | 259,3 | 1521 | 2,95 | ok | graph=std build=jspi capture=false dynamic=true |
| mMiniLM | L128 voll | 5,56 | 5,81 | 228,3 | nicht gemessen | 9,64 | 9,82 | 269,1 | nicht gemessen | 1,74 | ok | graph=std build=webgpu capture=true |
| mMiniLM | L512 voll | 17,28 | 17,50 | 228,3 | nicht gemessen | 22,09 | 22,41 | 258,7 | nicht gemessen | 1,28 | ok | graph=std build=jspi capture=true |
| mMiniLM | echte Länge | 4,01 | 4,86 | 228,3 | 514 | 9,60 | 9,96 | 493,7 | 2178 | 2,39 | ok | graph=std build=webgpu capture=true |
| DistilBERT | L128 voll | 6,84 | 6,97 | 129,0 | nicht gemessen | 9,73 | 10,08 | 145,8 | nicht gemessen | 1,42 | ok | graph=opt build=jspi capture=true |
| DistilBERT | L512 voll | 24,35 | 24,56 | 129,0 | nicht gemessen | 32,06 | 33,60 | 156,7 | nicht gemessen | 1,32 | ok | graph=opt build=webgpu capture=true |
| DistilBERT | echte Länge | 4,02 | 24,34 | 129,0 | 291 | 11,43 | 39,28 | 146,4 | 905 | 2,85 | ok | graph=opt build=jspi capture=false dynamic=true |
| DeBERTa-v3-base | L128 voll | 14,13 | 14,41 | 371,4 | nicht gemessen | 23,75 | 24,04 | 431,3 | nicht gemessen | 1,68 | ok | graph=opt build=jspi capture=false |
| DeBERTa-v3-base | L512 voll | 56,78 | 58,63 | 371,4 | nicht gemessen | 94,19 | 94,63 | 971,3 | nicht gemessen | 1,66 | ok | graph=opt build=jspi capture=false |
| DeBERTa-v3-base | echte Länge | 7,92 | 56,89 | 371,4 | 743 | 23,86 | 94,16 | 1376,6 | 5353 | 3,01 | ok | graph=opt build=jspi capture=false |
| granite | L128 voll | 6,15 | 6,27 | 92,5 | nicht gemessen | 10,98 | 11,31 | 122,8 | nicht gemessen | 1,78 | ok | graph=opt build=webgpu capture=true |
| granite | L512 voll | 17,91 | 20,79 | 92,5 | nicht gemessen | 29,19 | 29,71 | 112,8 | nicht gemessen | 1,63 | ok | graph=opt build=jspi capture=true |
| granite | echte Länge | 3,74 | 4,71 | 92,5 | 221 | 20,65 | 21,56 | 122,8 | 1095 | 5,52 | ok | graph=opt build=webgpu capture=false dynamic=true |

### chromium, WebGPU f32

| Modell | Länge | kleinhirn Median | p95 | MB | MiB | ORT Median | p95 | MB | MiB | Faktor | Parität kleinhirn | ORT-Einstellung |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MiniLM | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| MiniLM | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| MiniLM | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| RoBERTa-base | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| RoBERTa-base | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| RoBERTa-base | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| mMiniLM | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| mMiniLM | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| mMiniLM | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DistilBERT | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DistilBERT | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DistilBERT | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DeBERTa-v3-base | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DeBERTa-v3-base | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DeBERTa-v3-base | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| granite | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| granite | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| granite | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |

### chromium, WASM

| Modell | Länge | kleinhirn Median | p95 | MB | MiB | ORT Median | p95 | MB | MiB | Faktor | Parität kleinhirn | ORT-Einstellung |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MiniLM | L128 voll | 7,84 | 8,71 | 87,1 | nicht gemessen | 34,93 | 50,31 | 116,6 | nicht gemessen | 4,46 | ok | graph=std build=jsep capture=false threads=hc |
| MiniLM | L512 voll | 33,57 | 37,38 | 87,1 | nicht gemessen | 123,76 | 137,36 | 116,6 | nicht gemessen | 3,69 | ok | graph=std build=jsep capture=false threads=hc |
| MiniLM | echte Länge | 2,59 | 5,06 | 87,1 | 215 | 10,12 | 25,04 | 116,6 | 745 | 3,91 | ok | graph=std build=jsep capture=false dynamic=true threads=hc |
| RoBERTa-base | L128 voll | 48,34 | 49,42 | 476,9 | nicht gemessen | 203,44 | 218,64 | 509,0 | nicht gemessen | 4,21 | ok | graph=std build=jsep capture=false threads=hc |
| RoBERTa-base | L512 voll | 207,80 | 212,64 | 476,9 | nicht gemessen | 666,03 | 703,70 | 509,0 | nicht gemessen | 3,21 | ok | graph=std build=jsep capture=false threads=hc |
| RoBERTa-base | echte Länge | 16,21 | 205,71 | 476,9 | 979 | 62,99 | 623,54 | 509,1 | 2157 | 3,89 | ok | graph=std build=jsep capture=false dynamic=true threads=hc |
| mMiniLM | L128 voll | 14,86 | 15,47 | 452,4 | nicht gemessen | 65,23 | 78,93 | 495,2 | nicht gemessen | 4,39 | ok | graph=std build=jsep capture=false threads=hc |
| mMiniLM | L512 voll | 66,04 | 75,56 | 452,4 | nicht gemessen | 260,61 | 278,85 | 495,2 | nicht gemessen | 3,95 | ok | graph=std build=jsep capture=false threads=hc |
| mMiniLM | echte Länge | 7,44 | 11,39 | 452,4 | 671 | 30,31 | 53,12 | 495,2 | 1915 | 4,07 | ok | graph=std build=jsep capture=false dynamic=true threads=hc |
| DistilBERT | L128 voll | 24,61 | 25,74 | 256,5 | nicht gemessen | 103,31 | 118,55 | 285,0 | nicht gemessen | 4,20 | ok | graph=opt build=jsep capture=false threads=hc |
| DistilBERT | L512 voll | 103,99 | 105,36 | 256,5 | nicht gemessen | 340,07 | 393,52 | 286,1 | nicht gemessen | 3,27 | ok | graph=opt build=jsep capture=false threads=hc |
| DistilBERT | echte Länge | 8,56 | 102,34 | 256,5 | 383 | 32,94 | 337,06 | 286,2 | 1356 | 3,85 | ok | graph=opt build=jsep capture=false dynamic=true threads=hc |
| DeBERTa-v3-base | L128 voll | 53,02 | 56,31 | 740,2 | nicht gemessen | 226,22 | 238,68 | 812,4 | nicht gemessen | 4,27 | ok | graph=opt build=jsep capture=false threads=hc |
| DeBERTa-v3-base | L512 voll | 244,24 | 247,32 | 740,2 | nicht gemessen | 806,41 | 866,16 | 1352,4 | nicht gemessen | 3,30 | ok | graph=opt build=jsep capture=false threads=hc |
| DeBERTa-v3-base | echte Länge | 16,91 | 243,24 | 740,2 | 1449 | 80,02 | 805,15 | 776,8 | 3367 | 4,73 | ok | graph=opt build=jsep capture=false dynamic=true threads=hc |
| granite | L128 voll | 19,61 | 20,87 | 183,2 | nicht gemessen | 76,00 | 89,75 | 215,5 | nicht gemessen | 3,88 | ok | graph=opt build=jsep capture=false threads=hc |
| granite | L512 voll | 94,23 | 97,00 | 183,2 | nicht gemessen | 303,85 | 313,63 | 216,1 | nicht gemessen | 3,22 | ok | graph=opt build=jsep capture=false threads=hc |
| granite | echte Länge | 5,92 | 10,98 | 183,2 | 364 | 22,26 | 55,80 | 215,4 | 1387 | 3,76 | ok | graph=opt build=jsep capture=false dynamic=true threads=hc |

## webkit

### webkit, WebGPU f16

| Modell | Länge | kleinhirn Median | p95 | MB | MiB | ORT Median | p95 | MB | MiB | Faktor | Parität kleinhirn | ORT-Einstellung |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MiniLM | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| MiniLM | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| MiniLM | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| RoBERTa-base | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| RoBERTa-base | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| RoBERTa-base | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| mMiniLM | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| mMiniLM | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| mMiniLM | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DistilBERT | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DistilBERT | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DistilBERT | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DeBERTa-v3-base | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DeBERTa-v3-base | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DeBERTa-v3-base | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| granite | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| granite | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| granite | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |

### webkit, WebGPU f32

| Modell | Länge | kleinhirn Median | p95 | MB | MiB | ORT Median | p95 | MB | MiB | Faktor | Parität kleinhirn | ORT-Einstellung |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MiniLM | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| MiniLM | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| MiniLM | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| RoBERTa-base | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| RoBERTa-base | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| RoBERTa-base | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| mMiniLM | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| mMiniLM | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| mMiniLM | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DistilBERT | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DistilBERT | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DistilBERT | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DeBERTa-v3-base | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DeBERTa-v3-base | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DeBERTa-v3-base | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| granite | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| granite | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| granite | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |

### webkit, WASM

| Modell | Länge | kleinhirn Median | p95 | MB | MiB | ORT Median | p95 | MB | MiB | Faktor | Parität kleinhirn | ORT-Einstellung |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MiniLM | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| MiniLM | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| MiniLM | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| RoBERTa-base | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| RoBERTa-base | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| RoBERTa-base | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| mMiniLM | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| mMiniLM | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| mMiniLM | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DistilBERT | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DistilBERT | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DistilBERT | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DeBERTa-v3-base | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DeBERTa-v3-base | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DeBERTa-v3-base | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| granite | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| granite | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| granite | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |

## firefox

### firefox, WebGPU f16

| Modell | Länge | kleinhirn Median | p95 | MB | MiB | ORT Median | p95 | MB | MiB | Faktor | Parität kleinhirn | ORT-Einstellung |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MiniLM | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| MiniLM | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| MiniLM | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| RoBERTa-base | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| RoBERTa-base | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| RoBERTa-base | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| mMiniLM | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| mMiniLM | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| mMiniLM | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DistilBERT | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DistilBERT | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DistilBERT | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DeBERTa-v3-base | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DeBERTa-v3-base | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DeBERTa-v3-base | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| granite | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| granite | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| granite | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |

### firefox, WebGPU f32

| Modell | Länge | kleinhirn Median | p95 | MB | MiB | ORT Median | p95 | MB | MiB | Faktor | Parität kleinhirn | ORT-Einstellung |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MiniLM | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| MiniLM | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| MiniLM | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| RoBERTa-base | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| RoBERTa-base | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| RoBERTa-base | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| mMiniLM | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| mMiniLM | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| mMiniLM | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DistilBERT | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DistilBERT | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DistilBERT | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DeBERTa-v3-base | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DeBERTa-v3-base | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DeBERTa-v3-base | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| granite | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| granite | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| granite | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |

## firefox-reg

### firefox-reg, WASM

| Modell | Länge | kleinhirn Median | p95 | MB | MiB | ORT Median | p95 | MB | MiB | Faktor | Parität kleinhirn | ORT-Einstellung |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MiniLM | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| MiniLM | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| MiniLM | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| RoBERTa-base | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| RoBERTa-base | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| RoBERTa-base | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| mMiniLM | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| mMiniLM | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| mMiniLM | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DistilBERT | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DistilBERT | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DistilBERT | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DeBERTa-v3-base | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DeBERTa-v3-base | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DeBERTa-v3-base | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| granite | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| granite | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| granite | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |

## safari

### safari, WebGPU f16

| Modell | Länge | kleinhirn Median | p95 | MB | MiB | ORT Median | p95 | MB | MiB | Faktor | Parität kleinhirn | ORT-Einstellung |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MiniLM | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| MiniLM | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| MiniLM | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| RoBERTa-base | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| RoBERTa-base | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| RoBERTa-base | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| mMiniLM | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| mMiniLM | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| mMiniLM | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DistilBERT | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DistilBERT | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DistilBERT | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DeBERTa-v3-base | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DeBERTa-v3-base | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DeBERTa-v3-base | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| granite | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| granite | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| granite | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |

### safari, WebGPU f32

| Modell | Länge | kleinhirn Median | p95 | MB | MiB | ORT Median | p95 | MB | MiB | Faktor | Parität kleinhirn | ORT-Einstellung |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MiniLM | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| MiniLM | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| MiniLM | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| RoBERTa-base | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| RoBERTa-base | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| RoBERTa-base | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| mMiniLM | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| mMiniLM | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| mMiniLM | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DistilBERT | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DistilBERT | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DistilBERT | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DeBERTa-v3-base | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DeBERTa-v3-base | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DeBERTa-v3-base | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| granite | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| granite | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| granite | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |

### safari, WASM

| Modell | Länge | kleinhirn Median | p95 | MB | MiB | ORT Median | p95 | MB | MiB | Faktor | Parität kleinhirn | ORT-Einstellung |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MiniLM | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| MiniLM | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| MiniLM | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| RoBERTa-base | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| RoBERTa-base | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| RoBERTa-base | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| mMiniLM | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| mMiniLM | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| mMiniLM | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DistilBERT | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DistilBERT | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DistilBERT | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DeBERTa-v3-base | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DeBERTa-v3-base | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| DeBERTa-v3-base | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| granite | L128 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| granite | L512 voll | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |
| granite | echte Länge | fehlt: nicht gelaufen |  |  |  | fehlt: nicht gelaufen |  |  |  |  |  |  |

## iPhone

fehlt: R3, Gerät (alle Zellen).
