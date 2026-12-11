# CLAUDE.md

Guida di progetto per Claude Code. Lingua del progetto: italiano (termini tecnici in inglese).

## Obiettivo

Riformulare in chiave **quantum-inspired (QUBO)** il benchmark **IEA Wind Task 37 – Case Study 4** di
Thomas et al. (2023), *A comparison of eight optimization methods applied to a wind farm layout
optimization problem* (`docs/papers/`).

- 81 turbine IEA 10 MW (D = 198 m), 5 regioni disconnesse/concave (`iea37-boundary-cs4.yaml`).
- Spacing minimo **396 m** (2D). Wind rose: 360 direzioni × 20 velocità.
- Obiettivo ufficiale: **massimizzare l'AEP**, calcolata da `calcAEPcs3` in
  `external/thomas-wflo-benchmark/src/physics-models/provided_model.py` (Gaussian wake semplificato,
  wake combinate con RSS). Questa è l'unica metrica che conta per il confronto con il paper.
- Riferimenti: baseline 2851.10 GWh (17.28 % wake loss), DEBO 2913.22 GWh (15.47 %, best del paper).

Documentazione: `docs/papers/` (paper benchmark + *Alleviating the quantum Big-M problem*),
`docs/penalties.tex` (derivazione delle penalty, in italiano), `docs/ppt/` (presentazione con
modellistica, risultati e limiti), `docs/esperimenti_true_aep.md` (piano degli esperimenti sulla vera
AEP: variabili, combinazioni sensate, cornice comune, storico).

## Modellistica

- Il dominio è discretizzato in N candidate locations; `z_i ∈ {0,1}` = turbina in posizione i; K = 81.
- `A0` = AEP di una turbina isolata; `L_ij = max(0, 2·A0 − AEP({i, j}))` = wake loss della coppia,
  calcolata con il modello fisico ufficiale.
- Con Σz = K il termine lineare è costante → si minimizza il surrogato pairwise
  `H = ½ zᵀ L z = Σ_{i<j} L_ij z_i z_j`.
- L è calcolata una sola volta per **displacement unico** (invarianza traslazionale del modello):
  `build_wake_loss_matrix_optimized` (griglia globale) e `build_local_wake_loss_matrix_optimized`
  (candidate locali) in `src/qubo_windfarm_layout/model.py`.
- QUBO con vincoli soft: `build_qubo_from_wake_matrix_optimized` →
  `Q = ½L + (λ_s/2) sulle coppie a distanza < 396 m + λ_N (Σz − K)²`, ritorna `(Q, offset)`.

**Limite principale (da tenere sempre presente):** H è un surrogato. La full AEP combina le wake via
RSS e la potenza è non lineare, quindi le interazioni a più turbine non sono rappresentate. Ogni
layout va rivalutato con la full AEP. Minimizzare meglio H non implica AEP migliore: Gurobi ottiene la
H più bassa ma CP-SAT ha AEP più alta, e i layout del paper hanno H peggiore ma AEP migliore. La
fedeltà del surrogato, non la risoluzione geometrica né il solver, è il collo di bottiglia.

## Calibrazione delle penalty (SDP)

`src/qubo_windfarm_layout/penalties.py`, basato sul paper Big-M:

- `λ = UB − LB + δ`.
- **UB** = H di un layout feasible di riferimento (`compute_upper_bound`).
- **LB** = SDP relaxation della classe di soluzioni che viola il vincolo: lifting
  `Y = [[1, xᵀ], [x, X]] ⪰ 0`, `diag(X) = x`, vincolo di rango 1 rimosso, opzionale `X ≥ 0`
  (`strong=True`). Si risolve con CVXPY + SCS.
  - Cardinalità (`sdp_fixed_cardinality`): classe Σz = 80. Il default `n_turbines=80` è voluto.
  - Spacing (`sdp_spacing_violation`): Σz = 81 con almeno una coppia invalida. Se λ_s < 0 si usa 0.
- **Invariante:** UB, LB e la Q finale devono usare lo **stesso** candidate set, la **stessa** L e lo
  stesso scaling, quantizzazione `safe_cast_uint16` compresa.
- Modalità globale `get_penalties` (legge `../results/precomputed/wake_loss_{h}m.npz`). Modalità
  locale `get_local_penalties` (attiva con `--wake-loss-path`, R = 2h).
- Va lanciato **da `src/`** (vedi `.vscode/launch.json`):
  `python qubo_windfarm_layout/penalties.py --grid-resolution 64 --penalty-type cardinality --reference-layout <yaml> [--wake-loss-path <npz>]`
- Le SDP sono molto pesanti in RAM: prima di lanciarle, chiedere.
- I risultati (UB, LB, λ, iterazioni SCS) vanno registrati nel foglio *Penalties* di `results/logbook.xlsx`.

## Pipeline multirisoluzione (local refinement)

1. **Solve globale** a 256/128 m (`notebooks/03_solve_qubo.ipynb`) → primo layout feasible.
2. Per h = 128, 64, 32, 16, 8, 4, 2 m:
   1. Le candidate locali sono l'unione dei cerchi di raggio R = 2h attorno alle 81 turbine
      (`build_local_candidates` in `model.py`, che include esplicitamente le posizioni di partenza).
   2. Si costruisce la L locale, con cache in
      `results/precomputed/<solver>/wake_loss_<prefix>_res_{h}m_rad_{2h}.npz`.
   3. Il warm start viene dalla soluzione della risoluzione precedente (`get_warmstart`).
   4. Solve, poi salvataggio YAML.
3. Notebook: `notebooks/pipelines/05_gurobi_miqp_pipeline`, `06_ortools_cpsat_pipeline`,
   `07_sqbm_pipeline`.

Con R = 2h il numero di candidate resta circa costante al variare di h. **Assunzione forte:** l'ottimo
alla scala successiva sta nell'unione dei neighborhood. Non c'è garanzia globale.

Ordine tipico dei notebook: `00_validate_benchmark` → `01_candidate_grid` → `02_qubo_model` →
`03_solve_qubo` → `pipelines/05|06|07` (iterati per risoluzione) → `04_evaluate_solution` →
`05_gurobi_report`.

## Solver (`src/solvers/`)

- `gurobi.py` – `solve_wflo_gurobi`: MIQP binario con cardinalità e spacing **hard**, warm start via
  `Start`. La licenza WLS viene letta da `.env` **già all'import del modulo**.
- `ortools.py` – `solve_wflo_cpsat`: CP-SAT con linearizzazione `y_ij` di ogni prodotto e coefficienti
  interi (`coefficient_scale=1000`), vincoli hard, warm start con `AddHint`. Il collo di bottiglia è la
  RAM: c'è una `y_ij` per ogni coppia.
- `sqbm.py` – `SQBMClient` / `solve_wflo_sqbm`: Toshiba SQBM+ via REST. Riceve solo la Q, quindi i
  vincoli sono soft e vanno validati dopo il solve. Host e porta sono definiti nei notebook.
  `solve_wflo_sqbm_qplib` è la variante con vincoli hard via endpoint qplib.
- `utils.py` – `get_invalid_pairs` (coppie < 396 m) e `save_benchmark_layout`, che salva lo YAML e
  calcola `aep_gwh` full-physics e `h_qubo`.
- **Legacy/sperimentali** (non parte della pipeline principale): `dwave.py`, `solve_wflo_gscip`,
  `notebooks/pipelines/08_gurobi_qubo_pipeline`, `notebooks/pipelines/06_postprocess` (Optuna),
  `notebooks/penalties.ipynb`.

## Valutazione e risultati

- `src/qubo_windfarm_layout/evaluation.py`:
  - `evaluate_layout` controlla cardinalità e spacing con tolleranza 1 m. Il boundary viene calcolato
    ma non entra in `valid`.
  - `get_benchmark_comparison` confronta tutti i layout con `results/reference_benchmark/thomas2023_results.csv`.
    **Side effect:** scrive `cached_metrics` dentro gli YAML.
- I layout seguono lo schema YAML del benchmark: `definitions.position.items` = `[[x, y], …]` in metri;
  `metadata` contiene solver, grid_resolution, n_turbines, time_limit_s, h_qubo, aep_gwh. Quindi sono
  leggibili anche da `getTurbLocYAML`.
- Naming: `results/layouts/<solver>/<solver>_local_{h}m_{T}s_warmstart.yaml`. Il solver effettivo è
  indicato dalla **cartella**, non da `metadata.solver`.
- Il report va in `notebooks/05_gurobi_report` e produce `results/report_figures/` (gitignored).
- Stato attuale a 2 m: CP-SAT 2903.22, Gurobi 2901.71, SQBM+ 2895.68 GWh. Tutti superano la baseline
  ma restano sotto tutti gli 8 metodi del paper.

## Ottimizzazione sulla vera AEP (fondamenta)

Servono a ottimizzare direttamente la full AEP con metodi quantum-inspired (VQA sampling-based, PUBO
locali), invece del surrogato H.

- `src/qubo_windfarm_layout/aep_fast.py`: re-implementazione vettorizzata di `calcAEPcs3`, con le
  stesse formule e lo stesso ordine delle operazioni.
  - `aep_fast(coords)` restituisce MWh, come `compute_aep_from_coords`; `aep_fast_gwh` restituisce GWh.
  - `aep_batch(coords (B, n, 2))` valuta un batch di layout.
  - `aep_gradient_fd(coords)` calcola il gradiente per differenze centrali.
  - Backend `numba` (≈1.5 ms/layout in batch) o `numpy` (≈60 ms/layout); l'ufficiale impiega ≈11.7 s.
  - Coincide con l'ufficiale entro 1e-9 relativo.
  - Va usata per la **ricerca**. I numeri finali da riportare si ricontrollano con
    `compute_aep_from_coords`.
- `src/qubo_windfarm_layout/move_encoding.py`: `MoveEncoding(base_layout, move_table, turbine_order)`.
  I qubit codificano gli spostamenti delle 81 turbine rispetto a un layout base: il bitstring tutto
  zero corrisponde al layout base (warm start naturale) e la cardinalità è sempre 81. Factory delle
  mosse:
  - `gradient_line_moves`: 1 bit per turbina (81 qubit);
  - `gradient_quadrant_moves`: 2 bit per turbina (162 qubit);
  - `grid_moves`: complemento a due per asse.

  `spatial_chain_order` ordina i qubit su una catena 1D spazialmente coerente, utile per le
  simulazioni MPS.
- `src/qubo_windfarm_layout/repair.py`: `FeasibilityChecker` con vincoli **stretti**: boundary con
  `covers` e spacing d ≥ 396 m, senza tolleranza.
  - `repair` lavora in modalità `push_then_revert`: proietta le turbine nel dominio, allontana le
    coppie troppo vicine, poi riporta alla base le turbine ancora in violazione. Se la base è
    feasible, l'output è sempre feasible.
  - `violation_measure` serve per la modalità a penalty.
- `src/qubo_windfarm_layout/objective.py`: `LayoutObjective(encoding, mode="repair"|"penalty")`, la
  black box bitstring → AEP [GWh]. Conta le valutazioni in `n_evals`, così i confronti fra metodi
  (quantum-inspired e controlli classici) si fanno a parità di budget.
- `src/qubo_windfarm_layout/relocation.py` implementa la mossa di rilocazione fra regioni: una
  turbina viene rimossa e reinserita in un punto libero di un'altra regione. È l'unica mossa che
  cambia la ripartizione fra regioni, che la codifica a spostamenti non può toccare.
  - `RelocationProposer.propose` stima ΔAEP ≈ g_p − r_i e poi calcola la ΔAEP esatta delle coppie
    migliori per regione. r_i è la perdita di rimozione della turbina i, g_p il guadagno di
    inserimento nel punto libero p (griglia 50 m + punti sul bordo, a ≥ 396 m da tutte le turbine).
  - Il layout risultante è sempre feasible. Una proposta costa ~10k valutazioni, contate in
    `n_evals`.
  - Sui layout già ottimizzati la ΔAEP immediata è sempre negativa (da −0.35 a −1.4 GWh): la mossa
    ha senso solo seguita da una ri-ottimizzazione locale (`run_basin_hopping`).
  - `region_index` e `region_counts` danno la ripartizione delle turbine fra le regioni.
- **Layout di partenza:** dal 10/12/2026 tutti gli algoritmi sulla vera AEP partono dal **baseline del
  paper** (`base.yaml`, 2851.10 GWh; `DEFAULT_START` in `true_aep_search.py`). 44 turbine del baseline
  sono fuori dal dominio di < 7 cm: `load_start_layout` / `FeasibilityChecker.snap_to_domain` le
  proiettano dentro (AEP 2851.095). Gli esperimenti 1-4 partivano da CP-SAT a 2 m (`CPSAT_START`).

## Algoritmi quantum-inspired sulla vera AEP e controlli classici

**Prima di progettare o lanciare un nuovo esperimento sulla vera AEP leggere
`docs/esperimenti_true_aep.md`** (variabili, combinazioni sensate, cornice comune, storico dei
risultati) e aggiornarlo a esperimento concluso.

- `src/solvers/vqa_mps.py`: VQA campionato. Ansatz `real_amplitudes` (RY) o `efficient_su2`
  (RY + RZ) su una catena di qubit.
  - Entanglement `brickwork`, `linear`, `none` (product state) oppure `wake`: N-local guidato dalla
    scia. `wake_entangler_layers` lega i qubit delle turbine con la perdita per scia di coppia più
    alta (2 partner per turbina, distanza sulla catena ≤ 4) e si ricalcola a ogni round. Le AEP
    di coppia sono contate a parte (`pair_evals`), non nel budget.
  - La simulazione è un MPS quimb (`CircuitMPS`, ricostruito per ogni set di parametri);
    `sample_mps` campiona in modo esatto con uniformi passate dall'esterno (numeri casuali comuni).
  - Warm start: prodotto di Bernoulli(p₀), identico con e senza CNOT. Con 6 layer l'MPS è esatto a
    χ = 8 con il brickwork e a χ ≈ 30 con la scia (entro il default `max_bond = 32`); con ≥ 12
    layer e χ = 64 quimb impiega ~60 s per circuito.
  - Scia: nei layer dispari un gruppo di legami sui bit x e uno sui bit y, ogni gruppo una sola
    volta (ripeterli raddoppia χ). Con 6 layer ci sono 6 posti: sul baseline bastano per tutti i
    101 legami.
- `src/solvers/spsa.py` (`run_spsa_vqa`): loss = −CVaR, SPSA con numeri casuali comuni.
- `src/solvers/pce.py`: Pauli Correlation Encoding. 162 variabili nei correlatori P_aP_b su 11 qubit,
  bit morbidi s = (1 − tanh(α⟨Π⟩))/2, loss = −AEP(layout continuo, `MoveEncoding.decode_soft`) +
  penalty, gradiente esatto (AEP per differenze finite × parameter-shift su statevector numpy),
  Adam (lr 0.3).
  - Controlli: `pce_product` (senza CNOT) e `tanh_direct` (un parametro per variabile, stessa loss).
  - Lettura (`--pce-readout`): `discrete` (default, layout dei bit s > 0.5 con repair) oppure
    `best` (anche il layout continuo, con repair se serve; vince il migliore, `best_source` nei
    round). Le AEP del layout continuo e del gradiente sono contate con
    `LayoutObjective.evaluate_coords`.
- `src/solvers/local_search.py` (`run_local_search`): controllo classico generico.
- `src/solvers/true_aep_search.py`: loop esterno di re-centering (`run_trust_region`: gradiente →
  codifica a 162 qubit → metodo interno → nuova base) e basin hopping con rilocazioni
  (`run_basin_hopping`).
  - Metodi: `vqa_mps`, `product_state`, `local_search`, `pce`, `pce_product`, `tanh_direct`.
  - CLI dalla root:
    `python -m src.solvers.true_aep_search --method <metodo> --seed k [--ansatz ...] [--entanglement ...]`.
    Schedula `--schedule fixed|adaptive` (`--step0`, `--step-max`, `--total-budget`,
    `--budget-per-round`); rilocazioni `--relocate` (`--initial-budget`, `--trial-budget`,
    `--trial-step0`, `--max-failures`; config in `RelocationConfig`).
  - Partenza di default: baseline del paper (`DEFAULT_START`).
- `src/solvers/experiments.py`: helper per i notebook. `RunSpec`, `frame_args` (cornice comune),
  `launch` (run in background con la CLI, sopravvivono al kernel), `status`, `load_runs`,
  `plot_best_vs_evals`, `validation_table` (AEP ufficiale + feasibility), `paper_ranking`,
  `append_logbook`.
- Notebook (uno per algoritmo, in `notebooks/pipelines/`):
  - `10_vqa_true_aep.ipynb`: VQA con 3 ansatz + product state + local search;
  - `11_pce_true_aep.ipynb`: PCE e `tanh_direct` con lettura discreta e continua, `pce_product`,
    local search (gli stessi run del notebook 10).

  Spiegano algoritmo, ansatz e ottimizzatore, poi lanciano i run con `RUN_EXPERIMENTS = True`
  (default False) e analizzano solo i run finiti. La cornice comune (budget, rilocazioni) è
  nella cella `FRAME`. `09_vqa_mps_true_aep.ipynb` è lo storico degli esperimenti 1–4, partiti da
  CP-SAT.
- Script degli esperimenti 1–4 e del pilota: `results/true_aep/run_*.sh`.
- Output:
  - `results/true_aep/<metodo>_seed<k>_<tag>.json`, con la storia del run;
  - `results/layouts/<cartella del metodo>/<metodo>_true_aep_seed<k>_<tag>.yaml`, con l'AEP
    ufficiale nei metadata (cartelle in `LAYOUT_FOLDERS`).
- Regola: ogni algoritmo quantum-inspired va confrontato **a parità di valutazioni AEP** con:
  - il suo controllo senza entanglement (`product_state`, `pce_product`);
  - il controllo classico diretto (`tanh_direct` per PCE);
  - `local_search`.

  Senza questo confronto non si può attribuire un guadagno al circuito.

## Test

- `.venv/bin/python -m pytest -m "not slow"` esegue la suite veloce (~1.5 min), che confronta anche l'AEP
  veloce con i valori di `thomas2023_results.csv`.
- `.venv/bin/python -m pytest -m slow` (~4.5 min) confronta direttamente con l'AEP ufficiale su tutti
  i layout del paper e sui nostri layout a 2 m.

## Ambiente

- Usare `.venv/` (Python 3.12). `requirements.txt` è un freeze pinnato. `optuna` e `gurobi-optimods`
  sono installati ma non elencati; `numba`, `pytest`, `quimb`, `nbclient`/`nbformat` (per eseguire i notebook
  headless) e `openpyxl` (per il logbook) sono elencati.
- `external/thomas-wflo-benchmark` è un git submodule: è il **riferimento ufficiale** e **non va
  modificato**. Contiene input files, physics model e layout del paper (`results/optimization-results/`).
- Non c'è packaging né linter; i test sono in `tests/` (pytest, configurato in `pytest.ini`). `src/` non ha `__init__.py`: gli import sono
  `from src.<pkg>.<mod> import …` e servono la root del progetto su `sys.path`
  (`sys.path.append("..")` nei notebook, `"../.."` in `notebooks/pipelines/`).
- Molti path sono **relativi al cwd** (es. `../results/precomputed/...`). Gli script vanno lanciati da
  `src/` e i notebook dalla loro cartella.

## Regole di lavoro

- La logica nuova va in `src/`; i notebook servono solo a orchestrare e visualizzare. Non modificare i
  notebook se non è richiesto.
- `results/precomputed/` (wake-loss matrix e cache, gitignored) **non va mai rigenerato, sovrascritto o
  cancellato senza chiedere**: il calcolo è costoso in tempo e RAM.
- Ogni nuovo esperimento va annotato in `results/logbook.xlsx` (fogli *Classical*, *Quantum Inspired*,
  *Penalties*).
- Ogni layout prodotto va valutato con la **full AEP**, non solo con H.
- Non leggere, stampare o committare `.env` (credenziali Gurobi WLS). Non mettere host o credenziali
  nel codice condiviso.

## Trappole note

- Le pipeline `05_gurobi_miqp` e `06_ortools_cpsat` sono disallineate con `src/`:
  - importano `plot_gurobi_refinement`, che ora si chiama `plot_refinement`;
  - chiamano `build_local_candidates(gurobi_positions=…)`, ma l'argomento ora è `positions=`;
  - la 06 non importa `solve_wflo_cpsat`;
  - mescolano i path `gurobi` e `gurobi_miqp`.
- `solve_wflo_dwave` non ha `return`.
- In `solve_wflo_sqbm` il greedy repair è commentato, quindi la funzione può restituire layout
  infeasible.
- `sparsify_wake_by_percentile` (`src/common/utils.py`) è rotta.
- Negli YAML `sqbm_qubo_local_*`, `metadata.solver` vale `ortools` (hardcoded nella pipeline 07).
- `penalties.py` in modalità locale ignora `--save-memory` e `--strong`.
- `valid` in `evaluate_layout` esclude il boundary, mentre il CSV di riferimento lo include (vedi DPA).
- `get_invalid_pairs` usa una `cdist` densa, con memoria O(N²).
