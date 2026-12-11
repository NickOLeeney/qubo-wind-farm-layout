"""
Ricerca sulla vera AEP con re-centering (trust region) e metodi interni:

    - "vqa_mps":       ansatz brickwork simulato come MPS, CVaR + SPSA;
    - "product_state": stesso ansatz e ottimizzatore senza CNOT (chi = 1);
    - "local_search":  hill climbing stocastico sugli stessi bitstring;
    - "pce":           Pauli Correlation Encoding (11 qubit, Adam sulla loss
                       rilassata, ``pce.py``);
    - "pce_product":   PCE senza CNOT;
    - "tanh_direct":   stessa loss rilassata, un parametro per variabile.

Per ogni round:
    1. gradiente FD dell'AEP sul layout base (4n valutazioni, contate nel budget);
    2. codifica a 2 bit per turbina orientata col gradiente (162 qubit), passo s;
    3. metodo interno con al più ``budget_per_round`` valutazioni AEP (cache: i
       bitstring ripetuti non contano);
    4. la base diventa il miglior layout feasible trovato, se migliora.

Schedule del passo:
    - "fixed":    s = steps_m[r], un round per elemento della lista, round lunghi
                  (``budget_per_round``), nessuno stop anticipato;
    - "adaptive": trust region classica. Il round si chiude quando il miglior
                  valore non migliora da ``patience_evals`` valutazioni (o al tetto
                  ``budget_per_round``). Poi rho = guadagno reale / guadagno
                  previsto dal modello lineare (gradiente · spostamento):
                  rho >= rho_grow -> s *= grow (fino a step_max);
                  rho < rho_shrink o nessun guadagno -> s *= shrink.
                  Si continua finché il budget totale non è finito o s < step_min.

Basin hopping (``run_basin_hopping``, opzione ``--relocate``): fra una trust
region e l'altra una turbina viene rilocata in un'altra regione
(``relocation.py``), poi la trust region ri-ottimizza; si accetta solo se alla
fine si batte l'incumbent. È l'unica mossa che cambia la ripartizione delle
turbine fra le regioni.

CLI (dalla root del progetto):
    python -m src.solvers.true_aep_search --method vqa_mps --seed 0
    python -m src.solvers.true_aep_search --method local_search --schedule adaptive \
        --relocate --initial-budget 100000 --total-budget 200000
"""

import argparse
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from src.qubo_windfarm_layout.aep_fast import aep_batch, aep_gradient_fd
from src.qubo_windfarm_layout.evaluation import load_layout_coordinates
from src.qubo_windfarm_layout.move_encoding import (
    MoveEncoding,
    gradient_quadrant_moves,
    spatial_chain_order,
)
from src.qubo_windfarm_layout.objective import LayoutObjective
from src.qubo_windfarm_layout.repair import FeasibilityChecker
from src.solvers.local_search import run_local_search
from src.solvers.pce import PCEModel, TanhModel, run_pce
from src.solvers.spsa import run_spsa_vqa
from src.solvers.vqa_mps import MPSAnsatz, wake_entangler_layers

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# Layout di partenza di default: il baseline del paper (2851.10 GWh). È anche il punto di partenza
# comune per confrontare tutti i nostri algoritmi. Gli esperimenti 1-4 partivano invece da CP-SAT a 2 m.
PAPER_BASELINE_START = "external/thomas-wflo-benchmark/results/optimization-results/base.yaml"
CPSAT_START = "results/layouts/ortools_cpsat/ortools_cpsat_local_2m_1800s_warmstart.yaml"
DEFAULT_START = PAPER_BASELINE_START
RESULTS_DIR = PROJECT_ROOT / "results" / "true_aep"
METHODS = ("vqa_mps", "product_state", "local_search", "pce", "pce_product", "tanh_direct")
LAYOUT_FOLDERS = {
    "vqa_mps": "vqa_mps",
    "product_state": "product_state_vqa",
    "local_search": "local_search_true_aep",
    "pce": "pce",
    "pce_product": "pce_product",
    "tanh_direct": "tanh_direct",
}


@dataclass
class SearchConfig:
    steps_m: list = field(default_factory=lambda: [8.0, 6.0, 4.0, 3.0, 2.0, 1.5, 1.0, 0.5])
    budget_per_round: int = 12_000
    grad_h: float = 0.5
    # schedule del passo
    schedule: str = "fixed"
    total_budget: int = 100_000
    step0: float = 4.0
    step_min: float = 0.25
    step_max: float = 16.0
    grow: float = 1.5
    shrink: float = 0.5
    rho_grow: float = 0.75
    rho_shrink: float = 0.25
    patience_evals: int = 1500
    # VQA
    shots: int = 64
    alpha: float = 0.25
    n_layers: int = 6
    ansatz: str = "real_amplitudes"
    max_bond: int = 32
    entanglement: str = "brickwork"  # entanglement del VQA: brickwork | linear | wake
    wake_k: int = 2
    wake_max_chain_dist: int = 4
    cutoff: float = 1e-10
    p0: float = 0.03
    spsa_c: float = 0.15
    target_step: float = 0.3
    # PCE e controllo tanh_direct (Adam sulla loss rilassata)
    pce_lr: float = 0.3
    pce_penalty_mu: float = 0.1
    pce_entanglement: str = "brickwork"
    pce_readout: str = "discrete"  # discrete | best (anche il layout continuo)
    # local search
    ls_batch: int = 64
    ls_max_flips: int = 3


def run_trust_region(method, base_layout, config, seed, verbose=True):
    if method not in METHODS:
        raise ValueError(f"Metodo sconosciuto: {method}")
    rng = np.random.default_rng(seed)
    checker = FeasibilityChecker()
    base = np.asarray(base_layout, dtype=np.float64)
    if not checker.is_feasible(base):
        raise ValueError("Il layout di partenza non è feasible.")

    t_start = time.time()
    total_evals = 0
    pair_evals = 0
    history, rounds = [], []
    start_aep = None

    if config.schedule not in ("fixed", "adaptive"):
        raise ValueError(f"schedule sconosciuta: {config.schedule}")
    adaptive = config.schedule == "adaptive"
    step = config.step0 if adaptive else None
    n_grad = 4 * len(base)
    r = -1

    while True:
        r += 1
        if adaptive:
            remaining = config.total_budget - total_evals - n_grad
            if remaining <= 0 or step < config.step_min:
                break
            round_budget = min(config.budget_per_round, remaining)
            patience = config.patience_evals
        else:
            if r >= len(config.steps_m):
                break
            step = config.steps_m[r]
            round_budget = config.budget_per_round
            patience = None

        grad = aep_gradient_fd(base, h=config.grad_h)
        total_evals += n_grad

        enc = MoveEncoding(
            base,
            gradient_quadrant_moves(step, grad),
            turbine_order=spatial_chain_order(base),
        )
        objective = LayoutObjective(enc, checker=checker, cache=True)
        base_aep = objective.base_aep_gwh
        if start_aep is None:
            start_aep = base_aep
        offset = total_evals

        def log(record, r=r, offset=offset, step=step):
            record = dict(record, round=r, step_m=step, total_evals=offset + record["evals"])
            history.append(record)

        out = _run_inner(method, objective, enc, config, round_budget, patience, rng, log)
        pair_evals += out.get("pair_evals", 0)

        total_evals += objective.n_evals
        best = out["best"]
        improved = best.aep_gwh is not None and best.aep_gwh > base_aep
        gain = best.aep_gwh - base_aep if improved else 0.0
        predicted = float(np.sum(grad * (best.coords - base)) / 1e3) if improved else 0.0
        rho = gain / predicted if predicted > 0 else 0.0
        round_step = step
        if improved:
            base = best.coords
        if adaptive:
            if not improved or rho < config.rho_shrink:
                step *= config.shrink
            elif rho >= config.rho_grow:
                step = min(step * config.grow, config.step_max)
        rounds.append(
            {
                "round": r,
                "step_m": round_step,
                "predicted_gain_gwh": predicted,
                "rho": rho,
                "base_aep_gwh": base_aep,
                "best_aep_gwh": best.aep_gwh,
                "improved": bool(improved),
                "best_source": out.get("best_source"),
                "evals": objective.n_evals,
                "total_evals": total_evals,
                "seconds": time.time() - t_start,
            }
        )
        if verbose:
            print(
                f"[{method} seed={seed}] round {r} step {round_step:.3g} m: "
                f"{base_aep:.3f} -> {best.aep_gwh:.3f} GWh (rho {rho:.2f}) "
                f"(evals {objective.n_evals}, tot {total_evals}, {time.time() - t_start:.0f} s)",
                flush=True,
            )

    assert checker.is_feasible(base)
    return {
        "method": method,
        "seed": seed,
        "config": asdict(config),
        "start_aep_gwh": start_aep,
        "best_aep_gwh_fast": float(aep_batch(base)[0] / 1e3),
        "best_layout": base.tolist(),
        "total_evals": total_evals,
        "pair_evals": pair_evals,
        "seconds": time.time() - t_start,
        "rounds": rounds,
        "history": history,
    }


def _run_inner(method, objective, enc, config, round_budget, patience, rng, log):
    """Metodo interno di un round della trust region (stessa objective e budget)."""
    if method == "local_search":
        return run_local_search(
            objective,
            enc.n_qubits,
            round_budget,
            rng,
            batch=config.ls_batch,
            max_flips=config.ls_max_flips,
            patience_evals=patience,
            callback=log,
        )

    if method in ("pce", "pce_product", "tanh_direct"):
        if method == "tanh_direct":
            model = TanhModel(enc.n_qubits, p0=config.p0)
        else:
            model = PCEModel(
                enc.n_qubits,
                n_layers=config.n_layers,
                entanglement=config.pce_entanglement if method == "pce" else "none",
                p0=config.p0,
            )
        return run_pce(
            objective,
            model,
            round_budget,
            lr=config.pce_lr,
            penalty_mu=config.pce_penalty_mu,
            grad_h=config.grad_h,
            patience_evals=patience,
            readout=config.pce_readout,
            callback=log,
        )

    # VQA campionato (vqa_mps) e suo controllo senza CNOT (product_state)
    entanglement = config.entanglement if method == "vqa_mps" else "none"
    layers, pair_evals = None, 0
    if entanglement == "wake":
        layers, info = wake_entangler_layers(
            enc.base_layout,
            enc.turbine_order,
            config.n_layers,
            bits_per_turbine=enc.bits_per_turbine,
            k=config.wake_k,
            max_chain_dist=config.wake_max_chain_dist,
        )
        pair_evals = info["n_pair_evals"]
    ansatz = MPSAnsatz(
        enc.n_qubits,
        n_layers=config.n_layers,
        ansatz=config.ansatz,
        entanglement=entanglement,
        max_bond=config.max_bond,
        cutoff=config.cutoff,
        entangler_layers=layers,
    )
    out = run_spsa_vqa(
        objective,
        ansatz,
        round_budget,
        rng,
        shots=config.shots,
        alpha=config.alpha,
        p0=config.p0,
        c=config.spsa_c,
        target_step=config.target_step,
        patience_evals=patience,
        callback=log,
    )
    out["pair_evals"] = pair_evals
    return out


@dataclass
class RelocationConfig:
    """Basin hopping con rilocazioni fra regioni (vedi ``run_basin_hopping``)."""

    initial_budget: int = 0
    trial_budget: int = 25_000
    trial_step0: float = None  # passo iniziale dei tentativi (None = config.step0)
    max_failures: int = 4
    grid_step: float = 50.0
    boundary_step: float = 25.0
    n_remove_per_region: int = 4
    n_insert_per_region: int = 40


def run_basin_hopping(method, base_layout, config, reloc_config, seed, verbose=True):
    """
    Trust region + rilocazioni fra regioni, con budget totale ``config.total_budget``.

    1. (opzionale) trust region per ``initial_budget`` valutazioni;
    2. proposta: per ogni coppia (regione di partenza, di arrivo) la
       rilocazione con la ΔAEP immediata migliore (``RelocationProposer``);
    3. le proposte si provano in ordine: rilocazione -> trust region per
       ``trial_budget`` valutazioni -> si accetta se batte l'incumbent, e si
       riparte dal punto 2; dopo ``max_failures`` tentativi falliti di fila ci
       si ferma;
    4. il budget rimasto va alla trust region sull'incumbent (stesso budget
       totale del controllo senza rilocazioni).

    Tutte le valutazioni (proposte comprese) sono contate.
    """
    from src.qubo_windfarm_layout.relocation import (
        RelocationProposer,
        best_per_region_pair,
        region_counts,
    )

    checker = FeasibilityChecker()
    proposer = RelocationProposer(
        checker=checker,
        grid_step=reloc_config.grid_step,
        boundary_step=reloc_config.boundary_step,
    )
    t_start = time.time()
    incumbent = np.asarray(base_layout, dtype=np.float64)
    incumbent_aep = float(aep_batch(incumbent)[0] / 1e3)
    start_aep = incumbent_aep
    total_evals = 0
    history = [{"total_evals": 0, "evals": 0, "best_aep_gwh": start_aep, "phase": "start"}]
    rounds, trials = [], []
    n_runs = 0

    def remaining():
        return config.total_budget - total_evals

    pair_evals = 0

    def run_tr(start, budget, phase, step0=None):
        nonlocal total_evals, n_runs, pair_evals
        cfg = SearchConfig(**{**asdict(config), "total_budget": budget})
        if step0 is not None:
            cfg.step0 = step0
        res = run_trust_region(method, start, cfg, seed=seed * 1000 + n_runs, verbose=False)
        n_runs += 1
        for rec in res["history"]:
            history.append(dict(rec, total_evals=total_evals + rec["total_evals"], phase=phase))
        for rec in res["rounds"]:
            rounds.append(dict(rec, total_evals=total_evals + rec["total_evals"], phase=phase))
        total_evals += res["total_evals"]
        pair_evals += res.get("pair_evals", 0)
        return np.asarray(res["best_layout"]), res["best_aep_gwh_fast"]

    def say(msg):
        if verbose:
            print(f"[{method} seed={seed} bh] {msg} (tot {total_evals}, {time.time() - t_start:.0f} s)", flush=True)

    if reloc_config.initial_budget > 0:
        incumbent, incumbent_aep = run_tr(incumbent, min(reloc_config.initial_budget, remaining()), "initial")
        say(f"trust region iniziale -> {incumbent_aep:.3f} GWh")

    failures = 0
    # serve budget per la proposta e almeno un tentativo completo
    while failures < reloc_config.max_failures and remaining() > reloc_config.trial_budget:
        before = proposer.n_evals
        proposals = best_per_region_pair(
            proposer.propose(
                incumbent,
                n_remove_per_region=reloc_config.n_remove_per_region,
                n_insert_per_region=reloc_config.n_insert_per_region,
                base_aep_gwh=incumbent_aep,
            )
        )
        total_evals += proposer.n_evals - before
        accepted = False
        for reloc in proposals:
            if failures >= reloc_config.max_failures or remaining() <= 0:
                break
            budget = min(reloc_config.trial_budget, remaining())
            layout, aep = run_tr(reloc.coords, budget, f"trial{len(trials)}", reloc_config.trial_step0)
            ok = aep > incumbent_aep
            trials.append(
                {
                    "trial": len(trials),
                    "turbine": reloc.turbine,
                    "from_region": reloc.from_region,
                    "to_region": reloc.to_region,
                    "immediate_delta_gwh": reloc.delta_gwh,
                    "incumbent_aep_gwh": incumbent_aep,
                    "result_aep_gwh": aep,
                    "accepted": bool(ok),
                    "budget": budget,
                    "total_evals": total_evals,
                    "region_counts": region_counts(layout, proposer.polygons),
                }
            )
            say(
                f"rilocazione {reloc.from_region}->{reloc.to_region} (Δ immediata {reloc.delta_gwh:+.3f}): "
                f"{aep:.3f} vs {incumbent_aep:.3f} GWh -> {'ACCETTATA' if ok else 'rifiutata'}"
            )
            if ok:
                incumbent, incumbent_aep = layout, aep
                failures = 0
                accepted = True
                break
            failures += 1
        if not accepted and not proposals:
            break

    if remaining() > 4 * len(incumbent):
        incumbent, incumbent_aep = run_tr(incumbent, remaining(), "final")
        say(f"trust region finale -> {incumbent_aep:.3f} GWh")

    assert checker.is_feasible(incumbent)
    return {
        "method": method,
        "seed": seed,
        "config": asdict(config),
        "relocation_config": asdict(reloc_config),
        "start_aep_gwh": start_aep,
        "best_aep_gwh_fast": incumbent_aep,
        "best_layout": incumbent.tolist(),
        "region_counts": region_counts(incumbent, proposer.polygons),
        "total_evals": total_evals,
        "pair_evals": pair_evals,
        "seconds": time.time() - t_start,
        "trials": trials,
        "rounds": rounds,
        "history": history,
    }


def load_start_layout(path, checker=None, snap_tol=1.0):
    """
    Carica il layout di partenza e proietta nel dominio le turbine fuori di al
    più ``snap_tol`` m (il baseline del paper ha 44 turbine fuori di < 7 cm).

    Returns:
        (coords, info{n_snapped, max_offset_m})
    """
    checker = checker if checker is not None else FeasibilityChecker()
    coords = np.asarray(load_layout_coordinates(PROJECT_ROOT / path), dtype=float)
    return checker.snap_to_domain(coords, tol=snap_tol)


def save_result(result, tag=""):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    suffix = f"_{tag}" if tag else ""
    path = RESULTS_DIR / f"{result['method']}_seed{result['seed']}{suffix}.json"
    with open(path, "w") as f:
        json.dump(result, f, indent=1, default=float)
    return path


def save_layout_yaml(result, tag=""):
    """Salva il layout migliore (calcola l'AEP ufficiale, ~11 s)."""
    from src.solvers.utils import save_benchmark_layout

    suffix = f"_{tag}" if tag else ""
    method = result["method"]
    return save_benchmark_layout(
        np.asarray(result["best_layout"]),
        solver_name=method,
        filename=f"{method}_true_aep_seed{result['seed']}{suffix}.yaml",
        output_dir=f"results/layouts/{LAYOUT_FOLDERS[method]}",
        time_limit_s=round(result["seconds"]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--start-layout", default=DEFAULT_START)
    parser.add_argument("--schedule", choices=["fixed", "adaptive"], default=None)
    parser.add_argument("--total-budget", type=int, default=None)
    parser.add_argument("--step-max", type=float, default=None)
    parser.add_argument("--step0", type=float, default=None)
    parser.add_argument("--steps", type=float, nargs="+", default=None)
    parser.add_argument("--budget-per-round", type=int, default=None)
    parser.add_argument("--shots", type=int, default=None)
    parser.add_argument("--layers", type=int, default=None)
    parser.add_argument("--max-bond", type=int, default=None)
    parser.add_argument("--ansatz", choices=["real_amplitudes", "efficient_su2"], default=None)
    parser.add_argument("--entanglement", choices=["brickwork", "linear", "wake"], default=None)
    parser.add_argument("--pce-lr", type=float, default=None)
    parser.add_argument("--pce-penalty-mu", type=float, default=None)
    parser.add_argument("--pce-readout", choices=["discrete", "best"], default=None)
    parser.add_argument("--relocate", action="store_true", help="basin hopping con rilocazioni fra regioni")
    parser.add_argument("--initial-budget", type=int, default=None)
    parser.add_argument("--trial-budget", type=int, default=None)
    parser.add_argument("--max-failures", type=int, default=None)
    parser.add_argument("--trial-step0", type=float, default=None)
    parser.add_argument("--tag", default="")
    parser.add_argument("--no-save-layout", action="store_true")
    args = parser.parse_args()

    config = SearchConfig()
    if args.steps:
        config.steps_m = args.steps
    for name, attr in [
        ("schedule", "schedule"),
        ("total_budget", "total_budget"),
        ("step_max", "step_max"),
        ("step0", "step0"),
        ("budget_per_round", "budget_per_round"),
        ("shots", "shots"),
        ("layers", "n_layers"),
        ("max_bond", "max_bond"),
        ("ansatz", "ansatz"),
        ("entanglement", "entanglement"),
        ("pce_lr", "pce_lr"),
        ("pce_penalty_mu", "pce_penalty_mu"),
        ("pce_readout", "pce_readout"),
    ]:
        value = getattr(args, name)
        if value is not None:
            setattr(config, attr, value)

    start, snap = load_start_layout(args.start_layout)
    if snap["n_snapped"]:
        print(f"Layout di partenza: {snap['n_snapped']} turbine proiettate nel dominio "
              f"(max {snap['max_offset_m']:.3f} m)")
    if args.relocate:
        reloc = RelocationConfig()
        for name in ("initial_budget", "trial_budget", "max_failures", "trial_step0"):
            if getattr(args, name) is not None:
                setattr(reloc, name, getattr(args, name))
        result = run_basin_hopping(args.method, start, config, reloc, args.seed)
    else:
        result = run_trust_region(args.method, start, config, args.seed)
    result["start_layout"] = args.start_layout
    result["start_snap"] = snap
    print("Risultati:", save_result(result, args.tag))
    if not args.no_save_layout:
        print("Layout:", save_layout_yaml(result, args.tag))


if __name__ == "__main__":
    main()
