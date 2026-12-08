"""
Objective black-box sulla vera AEP: bitstring -> layout -> (repair) -> AEP.

È la funzione da massimizzare per VQA sampling-based, fit di PUBO locali e
controlli classici. Conta le valutazioni AEP, così i confronti fra metodi si
fanno a parità di budget.

Modalità:
    - "repair":  ogni bitstring diventa un layout feasible
                 (``FeasibilityChecker.repair``), valore = AEP del layout
                 riparato;
    - "penalty": nessun repair, valore = AEP - penalty_weight * violazione [m].
"""

from dataclasses import dataclass

import numpy as np

from src.qubo_windfarm_layout.aep_fast import aep_batch
from src.qubo_windfarm_layout.repair import FeasibilityChecker


@dataclass
class EvaluationResult:
    value: np.ndarray  # (B,) valore dell'objective [GWh]
    aep_gwh: np.ndarray  # (B,) AEP del layout valutato [GWh]
    feasible: np.ndarray  # (B,) bool
    coords: np.ndarray  # (B, n, 2) layout valutati (riparati in modalità repair)
    n_reverted: np.ndarray  # (B,) turbine riportate alla base dal repair
    violation: np.ndarray  # (B,) violazione [m] prima del repair / in penalty


class LayoutObjective:
    def __init__(
        self,
        encoding,
        checker=None,
        mode="repair",
        penalty_weight=1.0,
        repair_mode="push_then_revert",
        max_push_iters=20,
        backend="auto",
    ):
        if mode not in ("repair", "penalty"):
            raise ValueError(f"mode sconosciuto: {mode}")
        self.encoding = encoding
        self.checker = checker if checker is not None else FeasibilityChecker()
        self.mode = mode
        self.penalty_weight = float(penalty_weight)
        self.repair_mode = repair_mode
        self.max_push_iters = max_push_iters
        self.backend = backend
        self.n_evals = 0

        if not self.checker.is_feasible(encoding.base_layout):
            raise ValueError("Il layout base dell'encoding non è feasible.")
        self.base_aep_gwh = float(aep_batch(encoding.base_layout, backend=backend)[0] / 1e3)

    def evaluate(self, bits):
        bits = np.asarray(bits)
        if bits.ndim == 1:
            bits = bits[None, :]
        coords = self.encoding.decode(bits)
        base = self.encoding.base_layout

        violation = np.array([self.checker.violation_measure(c) for c in coords])
        n_reverted = np.zeros(len(coords), dtype=np.int64)

        if self.mode == "repair":
            coords, infos = self.checker.repair_batch(
                coords,
                base,
                mode=self.repair_mode,
                max_push_iters=self.max_push_iters,
            )
            n_reverted = np.array([info["n_reverted"] for info in infos])
            feasible = np.ones(len(coords), dtype=bool)
        else:
            feasible = violation == 0.0

        aep_gwh = aep_batch(coords, backend=self.backend) / 1e3
        self.n_evals += len(coords)

        value = aep_gwh.copy()
        if self.mode == "penalty":
            value -= self.penalty_weight * violation

        return EvaluationResult(
            value=value,
            aep_gwh=aep_gwh,
            feasible=feasible,
            coords=coords,
            n_reverted=n_reverted,
            violation=violation,
        )

    def __call__(self, bits):
        """Valore dell'objective [GWh]: float per un bitstring, array per un batch."""
        bits = np.asarray(bits)
        values = self.evaluate(bits).value
        return float(values[0]) if bits.ndim == 1 else values
