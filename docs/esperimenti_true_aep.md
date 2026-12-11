# Esperimenti sulla vera AEP: piano e variabili

Questo documento organizza gli esperimenti che ottimizzano direttamente la full AEP con metodi
quantum-inspired e controlli classici. Contiene le variabili in gioco, quali combinazioni hanno senso,
la cornice comune e lo storico. Il codice è descritto in `CLAUDE.md` (sezioni "Ottimizzazione sulla
vera AEP" e "VQA sulla vera AEP"). I run vanno registrati in `results/logbook.xlsx`.

Legenda dello stato: **fatto** = implementato in `src/`; **parziale** = implementato ma non esposto
o mai usato; **da fare** = non implementato.

## Variabili

| # | Dimensione | Opzioni | Stato | Valore usato finora / note |
|---|---|---|---|---|
| 1 | **Layout di partenza** | baseline del paper (`base.yaml`, 2851.10 GWh) | fatto | dal 10/12/2026 per tutti (44 turbine proiettate nel dominio, < 7 cm); esperimenti 1–4 da CP-SAT 2 m (2903.22) |
| 2 | **Codifica delle variabili** | `gradient_line_moves`: 1 bit per turbina, lungo il gradiente (81 qubit) | fatto | — |
| | | `gradient_quadrant_moves`: 2 bit per turbina, lungo il gradiente (162 qubit) | fatto | **usata finora** |
| | | `grid_moves`: griglia per asse, complemento a due | parziale | mai usata |
| | | spostamenti continui (bit "morbidi", `decode_soft`) | fatto | usati da PCE e `tanh_direct` |
| 3 | **Algoritmo quantum-inspired** | VQA campionato (CVaR + SPSA) | fatto | 64 shot, α = 0.25 |
| | | PCE (Pauli Correlation Encoding) | fatto | k = 2: 11 qubit per 162 variabili; notebook 11 |
| | | PUBO locale fittato sulla vera AEP + SQBM+ | da fare | — |
| 4 | **Controllo classico** (stesso budget) | `product_state`: stesso ansatz senza CNOT | fatto | controllo del VQA |
| | | `local_search`: flip di 1–3 bit | fatto | batch 64 |
| | | `tanh_direct`: stessa loss di PCE con un parametro per variabile | fatto | controllo di PCE |
| | | `pce_product`: PCE senza CNOT | fatto | controllo di PCE |
| 5 | **Ansatz** | `real_amplitudes`: RY + CNOT | fatto | **usato finora**, 6 layer |
| | | `efficient_su2`: RY + RZ + CNOT | fatto | `--ansatz efficient_su2`; notebook 10 |
| | | N-local generico (blocchi di rotazione ed entangler a scelta) | da fare | — |
| 6 | **Topologia dell'entanglement** | `brickwork` su catena 1D spaziale (`spatial_chain_order`) | fatto | **usata finora** |
| | | `linear` | parziale | mai usata |
| | | `none` (product state) | fatto | = controllo |
| | | `wake`: N-local guidato dalla scia | fatto | 2 partner per turbina, distanza sulla catena ≤ 4; nei layer dispari un gruppo sui bit x e uno sui bit y: sul baseline 101/101 legami, χ = 30 esatto, ~0.5 s per circuito; notebook 10 |
| 7 | **Inizializzazione** | warm start: bit indipendenti con P(1) = p₀ | fatto | p₀ = 0.03 |
| | | entangler inizializzati all'identità | da fare | — |
| | | parametri trasferiti da un round all'altro | da fare | oggi ogni round riparte dal warm start |
| 8 | **Simulatore locale** | MPS con quimb (`CircuitMPS`), produce **campioni** | fatto | esatto a χ = 8 con 6 layer; con 12 layer e χ = 64 ~60 s per circuito |
| | | statevector numpy (`pce.py`) | fatto | PCE a 11 qubit, esatto |
| | | MonoProp / Pauli propagation, solo **valori di aspettazione** | da fare | solo per PCE con molti qubit; licenza e disponibilità da verificare (alternativa: PauliPropagation.jl) |
| 9 | **Lettura del circuito / loss** | campioni → CVaR dell'AEP | fatto | VQA |
| | | ⟨correlatori di Pauli⟩ → tanh → AEP su layout continuo | fatto | PCE |
| | | lettura del risultato di PCE / `tanh_direct`: discreta (s > 0.5) oppure migliore fra discreta e continua (`--pce-readout best`) | fatto | dal baseline, 15k valutazioni: con la lettura continua PCE +0.78 GWh (vince in 6 round su 6), `tanh_direct` +0.28 |
| 10 | **Ottimizzatore dei parametri** | SPSA con numeri casuali comuni | fatto | — |
| | | Adam con gradiente esatto (gradiente AEP × parameter-shift) | fatto | PCE e `tanh_direct`, lr 0.3, ~326 valutazioni AEP per passo |
| 11 | **Loop esterno (trust region)** | `--schedule fixed`: passi decrescenti | fatto | esperimento 1 |
| | | `--schedule adaptive`: passo guidato da ρ | fatto | passo iniziale 4 m, tetto 16/32/64 m, pazienza 1500, max 6k valutazioni per round |
| 12 | **Mosse non locali** | nessuna | fatto | — |
| | | rilocazione fra regioni + ri-ottimizzazione (`--relocate`, basin hopping) | fatto | tentativi da 45k, passo iniziale 16 m, stop dopo 3 fallimenti |
| | | salti dentro la stessa regione | parziale | flag `inter_region_only=False` di `propose`, mai usato |
| | | scambi fra due turbine | da fare | — |
| 13 | **Vincoli** | repair `push_then_revert` | fatto | **usato** |
| | | penalty | parziale | mai usata |
| 14 | **Protocollo** | budget di valutazioni AEP, seed, metrica finale | fatto | 3 seed; AEP **ufficiale** sul layout finale; feasibility stretta |

## Combinazioni sensate

Le righe 8, 9 e 10 dipendono dall'algoritmo scelto:

| Algoritmo | Simulatore | Lettura / loss | Ottimizzatore | Controllo |
|---|---|---|---|---|
| VQA campionato | MPS (quimb) | campioni → CVaR | SPSA | product state + local search |
| PCE | statevector; MonoProp solo con molti qubit | correlatori → tanh → AEP continua | gradiente esatto | tanh(θ) + local search |
| PUBO + SQBM+ | nessuno | — | SQBM+ | local search sullo stesso PUBO |

- **MonoProp non si può usare con il VQA campionato**: non produce campioni, solo valori di
  aspettazione.
- **L'MPS non serve a PCE**: con ~11 qubit basta lo statevector.

## Cornice comune (decisa il 10/12/2026)

Le righe 1, 11, 12, 13 e 14 sono fissate una volta sola, uguali per tutti gli algoritmi. Poi si
cambia **una variabile alla volta** fra le righe 2–10, sempre contro il controllo classico
corrispondente e con lo stesso budget di valutazioni AEP.

- **partenza:** baseline del paper;
- **budget:** 400k valutazioni AEP per run;
- **trust region adattiva:** passo iniziale 4 m, tetto 32 m, round di al più 6k valutazioni;
- **rilocazioni:** dopo 50k valutazioni di trust region, tentativi da 40k (passo iniziale 16 m), stop
  dopo 3 tentativi falliti di fila;
- **seed:** 0, 1, 2;
- **valutazione:** AEP ufficiale e feasibility stretta sul layout finale.

In CLI: `ex.frame_args(400_000, relocate=True, step_max=32, initial_budget=50_000,
trial_budget=40_000)`, tag dei file `..._base400k_smax32_reloc`.

**Perché (pilota, local search, seed 0, 300k valutazioni):**

| Local search dal baseline (2851.10) | 50k | 100k | 150k | 200k | 250k | 300k |
|---|---|---|---|---|---|---|
| senza rilocazioni | 2864.75 | 2877.65 | 2887.86 | 2891.31 | 2891.66 | 2891.73 (ferma) |
| con rilocazioni dopo 150k | = | = | = | 2896.55 | 2902.52 | 2904.07 (sale ancora) |

Senza rilocazioni la ricerca si ferma in un ottimo locale sotto tutti i metodi del paper. Dal
baseline le rilocazioni guadagnano già subito (+3.9 e +3.0 GWh, mosse 3 → 4 e 0 → 4), a differenza
di quanto visto partendo da CP-SAT. Per questo partono prima (50k) e il budget sale a 400k.

## Storico

Esperimenti 1–4: partenza CP-SAT 2 m (2903.22 GWh). Valori in GWh, migliore su 3 seed, AEP ufficiale.

| Esp. | Cosa cambia | Budget | Local search | VQA-MPS | Product state | Posizione |
|---|---|---|---|---|---|---|
| 1 | passi fissi 8 → 0.5 m | 100k | 2905.39 | 2904.95 | 2905.12 | sotto GPS |
| 2 | passo adattivo, tetto 16 m | 100k | 2908.63 | 2908.18 | 2908.15 | 5° |
| 3 | tetto del passo 32 / 64 m | 100k | 2908.91 | 2908.27 | 2908.32 | 5° |
| 4 | + rilocazioni (basin hopping) | +150k | **2909.73** | 2908.28 | 2909.51 | **4°** |

Cosa abbiamo imparato:
- la leva più grande è stata la schedula del passo, non il metodo;
- il VQA è il più veloce a superare GPS (~20k valutazioni) ed è in testa a 25k, poi la local search
  lo supera; il vantaggio sul product state sparisce dopo 50–75k valutazioni (3 seed: indizio, non
  prova);
- oltre ~30 m il gradiente smette di prevedere il guadagno: alzare il tetto da 32 a 64 m non serve;
- le rilocazioni funzionano come salto per uscire da un ottimo locale (+0.6/+0.7 GWh rispetto al
  controllo), non perché cambiano la ripartizione fra regioni;
- il VQA rifiuta tutte le rilocazioni: è buono lontano dall'ottimo, debole nella rifinitura vicino
  all'ottimo.

Dettagli e grafici: `notebooks/pipelines/09_vqa_mps_true_aep.ipynb`.

### Esperimento 5 (11/12/2026): VQA dal baseline del paper (notebook 10)

Cornice `base400k_smax32_reloc`: partenza baseline (2851.095), 400k valutazioni, tetto del passo
32 m, rilocazioni dopo 50k. 15 run, 4.2–6 h ciascuno. AEP ufficiale; tutti i layout sono feasible
(d min ≥ 439 m) e coincidono con l'AEP veloce entro 3e-12 GWh.

| Variante | seed 0 | seed 1 | seed 2 | Media ± std | Migliore | Rilocazioni accettate |
|---|---|---|---|---|---|---|
| Local search | 2909.06 | 2908.97 | 2908.97 | **2909.00 ± 0.05** | **2909.06** | 5–6 su 8 |
| VQA RY + brickwork | 2907.54 | 2907.73 | 2909.04 | 2908.10 ± 0.82 | 2909.04 | 7 su 7 |
| VQA N-local scia | 2905.48 | 2907.74 | 2907.45 | 2906.89 ± 1.23 | 2907.74 | 7 su 7 |
| VQA RY + RZ + brickwork | 2904.74 | 2905.41 | 2908.86 | 2906.34 ± 2.21 | 2908.86 | 6–7 su 7 |
| Product state | 2903.71 | 2908.04 | 2905.08 | 2905.61 ± 2.21 | 2908.04 | 7 su 7 |

Media su 3 seed a parità di valutazioni:

| Valutazioni | Local search | VQA RY + brick | VQA RY + RZ + brick | VQA scia | Product state |
|---|---|---|---|---|---|
| 100k | 2881.48 | 2881.86 | **2882.15** | 2880.42 | 2879.30 |
| 200k | **2902.28** | 2900.12 | 2900.36 | 2898.84 | 2896.53 |
| 300k | **2908.57** | 2906.51 | 2904.67 | 2905.35 | 2902.25 |
| 400k | **2909.00** | 2908.10 | 2906.34 | 2906.89 | 2905.61 |

Posizione: la local search (2909.06) è 5ª, fra ADREMOG (2909.49) e PG (2907.62); il miglior VQA
(2909.04) è subito dietro.

Cosa abbiamo imparato:
- dal baseline le rilocazioni sono la leva principale (verso la regione 4 all'inizio, da +2 a +7 GWh
  di Δ immediata); dopo 3–4 mosse vengono accettate anche con Δ immediata negativa;
- tutte le varianti con circuito battono il product state in media (+0.7 / +1.3 / +2.5 GWh): il
  circuito aiuta rispetto al suo controllo senza entanglement, ma la varianza fra seed è grande;
- nessuna variante VQA batte la local search: in testa fino a ~100k, poi la local search rifinisce
  meglio (stesso schema degli esperimenti 1–4);
- i VQA accettano ancora tutte le rilocazioni a 400k, la local search ne rifiuta 2–3: i VQA non hanno
  finito di convergere, la local search sì;
- l'N-local con la scia non migliora sul brickwork ed è il più lento (~6 h); RZ (EfficientSU2) non
  aiuta e aumenta la varianza.

## Prossimi passi

1. ~~Esperimento VQA (notebook 10)~~: fatto, esperimento 5.
2. Esperimento PCE (notebook 11: PCE e `tanh_direct` con lettura discreta e continua + `pce_product`,
   15 run, ~6 h; la local search è condivisa con il notebook 10).
3. Ibrido: VQA o PCE nella fase a passo grande, local search nella rifinitura dopo le rilocazioni.
4. Altre varianti di ansatz: inizializzazione all'identità, parametri trasferiti fra round.
5. MonoProp solo se PCE funziona e serve scalare i qubit.
