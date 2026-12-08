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
modellistica, risultati e limiti).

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
- Nel confronto con il paper, il layout di partenza deve essere uno dei nostri (CP-SAT, Gurobi o
  SQBM+), **non** un layout del paper.

## Test

- `.venv/bin/python -m pytest -m "not slow"` esegue la suite veloce (~5 s), che confronta anche l'AEP
  veloce con i valori di `thomas2023_results.csv`.
- `.venv/bin/python -m pytest -m slow` (~4.5 min) confronta direttamente con l'AEP ufficiale su tutti
  i layout del paper e sui nostri layout a 2 m.

## Ambiente

- Usare `.venv/` (Python 3.12). `requirements.txt` è un freeze pinnato. `optuna` e `gurobi-optimods`
  sono installati ma non elencati; `numba` e `pytest` sono elencati; `openpyxl` (serve per il logbook) non è installato.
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
