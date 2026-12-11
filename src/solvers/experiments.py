"""
Helper condivisi dai notebook degli esperimenti sulla vera AEP (10_vqa, 11_pce).

Un run è descritto da ``RunSpec`` (metodo, seed, tag, argomenti CLI propri).
La **cornice** comune (partenza, schedula, budget, rilocazioni) è una lista di
argomenti CLI uguale per tutti i run di un esperimento (``frame_args``).

I run si lanciano in background con la CLI ``src.solvers.true_aep_search``
(processi indipendenti dal kernel del notebook) e producono:
    results/true_aep/<method>_seed<k>_<tag>.json
    results/layouts/<cartella>/<method>_true_aep_seed<k>_<tag>.yaml  (AEP ufficiale)

Le funzioni di analisi lavorano sui run già finiti e ignorano quelli mancanti.
"""

import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.qubo_windfarm_layout.evaluation import load_layout_coordinates
from src.qubo_windfarm_layout.repair import FeasibilityChecker
from src.solvers.true_aep_search import LAYOUT_FOLDERS, PROJECT_ROOT, RESULTS_DIR

LOGS_DIR = RESULTS_DIR / "logs"
REFERENCE_CSV = PROJECT_ROOT / "results/reference_benchmark/thomas2023_results.csv"
LOGBOOK = PROJECT_ROOT / "results/logbook.xlsx"
LOGBOOK_HEADER = [
    "Data", "Metodo", "Seed", "Layout di partenza", "Encoding", "Qubit", "Passi round [m]",
    "Budget valutazioni AEP", "Shots", "Layer ansatz", "AEP partenza [GWh]", "AEP veloce [GWh]",
    "AEP ufficiale [GWh]", "Δ vs partenza [GWh]", "Δ vs GPS [GWh]", "Feasible (stretto)",
    "Tempo [min]", "File risultati", "Note",
]
QUANTUM_METHODS = {"vqa_mps", "pce"}


def frame_args(total_budget, relocate=False, step_max=32.0, budget_per_round=6000,
               trial_budget=45_000, initial_budget=None, trial_step0=16.0, max_failures=3):
    """Argomenti CLI della cornice comune (partenza: baseline del paper, default della CLI)."""
    args = ["--schedule", "adaptive", "--total-budget", str(total_budget),
            "--budget-per-round", str(budget_per_round), "--step-max", str(step_max)]
    if relocate:
        initial = total_budget // 2 if initial_budget is None else initial_budget
        args += ["--relocate", "--initial-budget", str(initial), "--trial-budget", str(trial_budget),
                 "--trial-step0", str(trial_step0), "--max-failures", str(max_failures)]
    return args


@dataclass
class RunSpec:
    method: str
    seed: int
    tag: str
    label: str = ""
    args: list = field(default_factory=list)

    @property
    def name(self):
        return f"{self.method}_seed{self.seed}_{self.tag}"

    @property
    def result_path(self):
        return RESULTS_DIR / f"{self.name}.json"

    @property
    def layout_path(self):
        folder = LAYOUT_FOLDERS[self.method]
        return PROJECT_ROOT / "results/layouts" / folder / f"{self.method}_true_aep_seed{self.seed}_{self.tag}.yaml"

    @property
    def log_path(self):
        return LOGS_DIR / f"{self.name}.log"

    @property
    def done(self):
        return self.result_path.exists() and self.layout_path.exists()

    def command(self, frame):
        return [sys.executable, "-m", "src.solvers.true_aep_search", "--method", self.method,
                "--seed", str(self.seed), "--tag", self.tag, *frame, *self.args]


# ------------------------------------------------------------------
# Lancio e stato
# ------------------------------------------------------------------

def launch(specs, frame, skip_done=True, numba_threads=1):
    """Lancia i run in background (sopravvivono al kernel). Restituisce {nome: pid}."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, NUMBA_NUM_THREADS=str(numba_threads), OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONWARNINGS="ignore")
    pids = {}
    for spec in specs:
        if skip_done and spec.done:
            continue
        with open(spec.log_path, "w") as log:
            proc = subprocess.Popen(spec.command(frame), cwd=PROJECT_ROOT, env=env, stdout=log,
                                    stderr=subprocess.STDOUT, start_new_session=True)
        pids[spec.name] = proc.pid
    return pids


def status(specs):
    rows = []
    for spec in specs:
        last = ""
        if spec.log_path.exists():
            lines = [ln for ln in spec.log_path.read_text().splitlines() if ln.strip()]
            last = lines[-1][-120:] if lines else ""
        rows.append({"run": spec.name, "finito": spec.done, "ultima riga del log": last})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------
# Analisi
# ------------------------------------------------------------------

def paper_reference():
    return pd.read_csv(REFERENCE_CSV).set_index("method")["aep_gwh"]


def load_runs(specs):
    """{spec.name: (spec, result)} per i run finiti."""
    return {s.name: (s, json.loads(s.result_path.read_text())) for s in specs if s.done}


def best_curve(result):
    """(valutazioni cumulative, miglior AEP trovata) dalla storia di un run."""
    h = pd.DataFrame(result["history"]).dropna(subset=["best_aep_gwh"])
    return h["total_evals"].to_numpy(), h["best_aep_gwh"].cummax().to_numpy()


def plot_best_vs_evals(runs, ax, colors=None, paper=("GPS", "ADREMOG", "SNOPT + WEC", "DEBO"), ylim=None):
    ref = paper_reference()
    palette = {}
    for name, (spec, result) in sorted(runs.items()):
        key = spec.label or spec.method
        first = key not in palette
        if first:
            palette[key] = (colors or {}).get(key, f"C{len(palette)}")
        x, y = best_curve(result)
        ax.plot(x, y, color=palette[key], alpha=0.85, lw=1.4, label=key if first else None)
    for k, method in enumerate(paper):
        ax.axhline(ref[method], color="k", lw=0.8, ls=["--", "-.", ":", "-"][k % 4])
        ax.text(ax.get_xlim()[0], ref[method], f" {method}", va="bottom", fontsize=8)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_xlabel("valutazioni AEP (cumulative)")
    ax.set_ylabel("miglior AEP trovata [GWh]")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")


def validation_table(runs, checker=None):
    """AEP ufficiale (dal YAML) e feasibility stretta del layout finale di ogni run."""
    checker = checker if checker is not None else FeasibilityChecker()
    ref = paper_reference()
    rows = []
    for name, (spec, result) in sorted(runs.items()):
        meta = yaml.safe_load(spec.layout_path.read_text())["metadata"]
        coords = np.asarray(load_layout_coordinates(spec.layout_path), dtype=float)
        d = np.linalg.norm(coords[:, None] - coords[None], axis=2) + np.eye(len(coords)) * 1e9
        rows.append({
            "variante": spec.label or spec.method, "metodo": spec.method, "seed": spec.seed,
            "AEP partenza": result["start_aep_gwh"], "AEP ufficiale [GWh]": meta["aep_gwh"],
            "|ufficiale − veloce|": abs(meta["aep_gwh"] - result["best_aep_gwh_fast"]),
            "Δ vs GPS": meta["aep_gwh"] - ref["GPS"], "valutazioni": result["total_evals"],
            "turbine": len(coords), "d min [m]": d.min(),
            "feasible": bool(checker.is_feasible(coords)) and len(coords) == 81,
            "minuti": result["seconds"] / 60,
        })
    return pd.DataFrame(rows)


def summary_table(validation):
    """Media, deviazione standard e massimo per variante."""
    if validation.empty:
        return validation
    out = validation.groupby("variante")["AEP ufficiale [GWh]"].agg(["mean", "std", "max", "count"])
    return out.sort_values("max", ascending=False)


def paper_ranking(validation):
    """Classifica del paper con il migliore di ogni variante."""
    ranking = paper_reference().drop("Baseline").to_dict()
    if not validation.empty:
        for variant, value in validation.groupby("variante")["AEP ufficiale [GWh]"].max().items():
            ranking[f"→ {variant}"] = value
    return pd.Series(ranking, name="AEP [GWh]").sort_values(ascending=False).to_frame()


def append_logbook(runs, experiment_note):
    """Aggiunge una riga per run al logbook (VQA/PCE in 'Quantum Inspired', il resto in 'Classical')."""
    from openpyxl import load_workbook

    ref = paper_reference()
    checker = FeasibilityChecker()
    wb = load_workbook(LOGBOOK)
    for sheet in ("Quantum Inspired", "Classical"):
        ws = wb[sheet]
        if ws.max_row == 1 and ws.cell(1, 1).value is None:
            ws.append(LOGBOOK_HEADER)
    for name, (spec, r) in sorted(runs.items()):
        cfg = r["config"]
        official = yaml.safe_load(spec.layout_path.read_text())["metadata"]["aep_gwh"]
        coords = np.asarray(load_layout_coordinates(spec.layout_path), dtype=float)
        quantum = spec.method in QUANTUM_METHODS
        variational = spec.method != "local_search"
        wb["Quantum Inspired" if quantum else "Classical"].append([
            date.today().isoformat(), spec.label or spec.method, spec.seed, r.get("start_layout", ""),
            "gradient_quadrant_moves (2 bit/turbina)", 162,
            f"adattivo: {len(r['rounds'])} round, passo {cfg['step0']}→max {cfg['step_max']} m",
            r["total_evals"], cfg.get("shots") if spec.method in ("vqa_mps", "product_state") else None,
            cfg.get("n_layers") if variational else None,
            round(r["start_aep_gwh"], 4), round(r["best_aep_gwh_fast"], 4), round(official, 4),
            round(official - r["start_aep_gwh"], 4), round(official - ref["GPS"], 4),
            bool(checker.is_feasible(coords)) and len(coords) == 81,
            round(r["seconds"] / 60, 1), str(spec.result_path.relative_to(PROJECT_ROOT)),
            f"{experiment_note} | args: {' '.join(spec.args)}",
        ])
    wb.save(LOGBOOK)
