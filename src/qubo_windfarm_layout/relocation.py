"""
Mossa di rilocazione: una turbina viene rimossa e reinserita in un punto
libero, di norma in un'altra regione. È l'unica mossa che cambia la
ripartizione delle turbine fra le 5 regioni, che la codifica a spostamenti
(``move_encoding``) non può toccare.

Stima del guadagno:
    ΔAEP(i -> p) ≈ g_p - r_i
dove r_i = AEP(L) - AEP(L \\ i) è la perdita di rimozione della turbina i
(n valutazioni con n-1 turbine) e g_p = AEP(L ∪ p) - AEP(L) è il guadagno di
inserimento nel punto libero p (M valutazioni con n+1 turbine). Per le coppie
più promettenti (le turbine con r_i più basso e i punti con g_p più alto,
per regione) si calcola poi la ΔAEP esatta.

Un punto è libero se sta nel dominio ed è a distanza >= min_spacing da
**tutte** le turbine, compresa quella che si sposta: il layout risultante è
quindi sempre feasible (stretto).

Su un layout già ottimizzato la ΔAEP immediata è di norma negativa: la
rilocazione va seguita da una ri-ottimizzazione locale (basin hopping, vedi
``src/solvers/true_aep_search.run_basin_hopping``).

Tutte le valutazioni AEP sono contate in ``n_evals``.
"""

from dataclasses import dataclass

import numpy as np
import shapely
from scipy.spatial import cKDTree

from src.qubo_windfarm_layout.aep_fast import aep_batch
from src.qubo_windfarm_layout.model import get_farm_area
from src.qubo_windfarm_layout.repair import FeasibilityChecker


@dataclass
class Relocation:
    turbine: int
    position: np.ndarray
    from_region: int
    to_region: int
    approx_delta_gwh: float
    delta_gwh: float
    coords: np.ndarray


def region_index(coords, polygons):
    """Indice della regione (0..len(polygons)-1) di ogni punto, -1 se fuori."""
    pts = shapely.points(np.asarray(coords, dtype=np.float64))
    out = np.full(len(pts), -1, dtype=np.int64)
    for k, poly in enumerate(polygons):
        out[shapely.covers(poly, pts) & (out < 0)] = k
    return out


def region_counts(coords, polygons):
    idx = region_index(coords, polygons)
    return [int((idx == k).sum()) for k in range(len(polygons))]


class RelocationProposer:
    def __init__(
        self,
        checker=None,
        polygons=None,
        grid_step=50.0,
        boundary_step=25.0,
        spacing_margin=1e-3,
        batch_size=2048,
        backend="auto",
    ):
        if polygons is None:
            polygons, _ = get_farm_area()
        self.polygons = list(polygons)
        self.checker = checker if checker is not None else FeasibilityChecker()
        self.spacing_margin = float(spacing_margin)
        self.batch_size = int(batch_size)
        self.backend = backend
        self.n_evals = 0
        self.positions = self._candidate_positions(grid_step, boundary_step)
        self.position_region = region_index(self.positions, self.polygons)

    # --------------------------------------------------------
    # Punti candidati (indipendenti dal layout)
    # --------------------------------------------------------

    def _candidate_positions(self, grid_step, boundary_step):
        x0, y0, x1, y1 = self.checker.farm_area.bounds
        grid = np.mgrid[x0:x1:grid_step, y0:y1:grid_step].reshape(2, -1).T
        boundary = []
        inner = self.checker._inner_area
        geoms = getattr(inner, "geoms", [inner])
        for poly in geoms:
            ring = poly.exterior
            for s in np.arange(0.0, ring.length, boundary_step):
                q = ring.interpolate(s)
                boundary.append((q.x, q.y))
        pts = np.vstack([grid, np.asarray(boundary, dtype=np.float64).reshape(-1, 2)])
        return pts[self.checker.inside(pts)]

    def free_mask(self, layout):
        """Bool (M,): punto candidato a >= min_spacing da tutte le turbine."""
        d, _ = cKDTree(np.asarray(layout, dtype=np.float64)).query(self.positions)
        return d >= self.checker.min_spacing + self.spacing_margin

    # --------------------------------------------------------
    # Valutazioni
    # --------------------------------------------------------

    def _aep_gwh(self, batch):
        batch = np.asarray(batch, dtype=np.float64)
        out = np.concatenate(
            [
                aep_batch(batch[i : i + self.batch_size], backend=self.backend)
                for i in range(0, len(batch), self.batch_size)
            ]
        )
        self.n_evals += len(batch)
        return out / 1e3

    def removal_losses(self, layout, base_aep_gwh):
        layout = np.asarray(layout, dtype=np.float64)
        n = len(layout)
        batch = np.stack([np.delete(layout, i, axis=0) for i in range(n)])
        return base_aep_gwh - self._aep_gwh(batch)

    def insertion_gains(self, layout, positions, base_aep_gwh):
        layout = np.asarray(layout, dtype=np.float64)
        positions = np.asarray(positions, dtype=np.float64).reshape(-1, 2)
        batch = np.concatenate(
            [np.repeat(layout[None], len(positions), axis=0), positions[:, None]], axis=1
        )
        return self._aep_gwh(batch) - base_aep_gwh

    # --------------------------------------------------------
    # Proposta
    # --------------------------------------------------------

    def propose(
        self,
        layout,
        n_remove_per_region=4,
        n_insert_per_region=40,
        inter_region_only=True,
        base_aep_gwh=None,
    ):
        """
        Restituisce le rilocazioni valutate, ordinate per ΔAEP esatta
        decrescente. Costo: n + M_liberi + (coppie esatte) valutazioni.
        """
        layout = np.asarray(layout, dtype=np.float64)
        if base_aep_gwh is None:
            base_aep_gwh = float(self._aep_gwh(layout[None])[0])
        turbine_region = region_index(layout, self.polygons)

        free = np.flatnonzero(self.free_mask(layout))
        gains = self.insertion_gains(layout, self.positions[free], base_aep_gwh)
        losses = self.removal_losses(layout, base_aep_gwh)

        removers, inserts = [], []
        for k in range(len(self.polygons)):
            t = np.flatnonzero(turbine_region == k)
            removers.extend(t[np.argsort(losses[t])[:n_remove_per_region]])
            f = np.flatnonzero(self.position_region[free] == k)
            inserts.extend(f[np.argsort(gains[f])[::-1][:n_insert_per_region]])

        pairs = [
            (i, j)
            for i in removers
            for j in inserts
            if not inter_region_only or turbine_region[i] != self.position_region[free[j]]
        ]
        if not pairs:
            return []
        layouts = np.repeat(layout[None], len(pairs), axis=0)
        for b, (i, j) in enumerate(pairs):
            layouts[b, i] = self.positions[free[j]]
        exact = self._aep_gwh(layouts) - base_aep_gwh

        out = [
            Relocation(
                turbine=int(i),
                position=self.positions[free[j]].copy(),
                from_region=int(turbine_region[i]),
                to_region=int(self.position_region[free[j]]),
                approx_delta_gwh=float(gains[j] - losses[i]),
                delta_gwh=float(exact[b]),
                coords=layouts[b],
            )
            for b, (i, j) in enumerate(pairs)
        ]
        out.sort(key=lambda r: r.delta_gwh, reverse=True)
        return out


def best_per_region_pair(relocations):
    """La migliore rilocazione per ogni coppia (regione di partenza, di arrivo)."""
    best = {}
    for r in relocations:
        key = (r.from_region, r.to_region)
        if key not in best or r.delta_gwh > best[key].delta_gwh:
            best[key] = r
    return sorted(best.values(), key=lambda r: r.delta_gwh, reverse=True)
