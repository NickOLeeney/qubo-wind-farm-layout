"""
Feasibility e repair dei layout per IEA37 CS4.

Vincoli (stretti, nessuna tolleranza):
    - boundary: ogni turbina dentro o sul bordo dell'unione delle 5 regioni
      (``shapely.covers``);
    - spacing: distanza fra ogni coppia d >= 396 m (violazione se d < 396).

Repair ``push_then_revert``:
    1. project: le turbine fuori dominio vanno sul punto più vicino del
       dominio ristretto di ``boundary_margin`` (così restano dentro anche
       con l'arrotondamento floating point);
    2. push: ogni coppia troppo vicina si allontana simmetricamente lungo la
       congiungente fino a min_spacing + push_margin, poi si ri-proietta;
       ripetuto fino a ``max_push_iters`` volte;
    3. revert: le turbine ancora coinvolte in violazioni che non sono nella
       posizione base tornano alla posizione base, finché il layout è
       feasible.

Se il layout base è feasible il passo 3 termina sempre (ogni giro riporta
almeno una turbina alla base) e l'output è feasible.
"""

import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely.geometry import Point
from shapely.ops import nearest_points

from src.qubo_windfarm_layout.model import get_farm_area

MIN_SPACING = 396.0


class FeasibilityChecker:
    def __init__(
        self,
        farm_area=None,
        min_spacing=MIN_SPACING,
        boundary_margin=1e-3,
        push_margin=1e-3,
    ):
        if farm_area is None:
            _, farm_area = get_farm_area()
        self.farm_area = farm_area
        self.min_spacing = float(min_spacing)
        self.push_margin = float(push_margin)
        self._inner_area = farm_area.buffer(-boundary_margin)
        shapely.prepare(self.farm_area)

    # --------------------------------------------------------
    # Check
    # --------------------------------------------------------

    def inside(self, coords):
        """Bool (n,): turbina dentro o sul bordo del dominio."""
        coords = np.asarray(coords, dtype=np.float64)
        return shapely.covers(self.farm_area, shapely.points(coords))

    def spacing_pairs(self, coords):
        """Coppie (m, 2) con distanza < min_spacing."""
        coords = np.asarray(coords, dtype=np.float64)
        pairs = cKDTree(coords).query_pairs(r=self.min_spacing, output_type="ndarray")
        if len(pairs) == 0:
            return pairs.reshape(0, 2)
        d = np.linalg.norm(coords[pairs[:, 0]] - coords[pairs[:, 1]], axis=1)
        return pairs[d < self.min_spacing]

    def is_feasible(self, coords):
        return bool(np.all(self.inside(coords)) and len(self.spacing_pairs(coords)) == 0)

    def violation_measure(self, coords):
        """
        Violazione totale [m]: somma dei deficit di spacing
        (min_spacing - d) più la distanza dal dominio delle turbine fuori.
        """
        coords = np.asarray(coords, dtype=np.float64)
        pairs = self.spacing_pairs(coords)
        spacing = 0.0
        if len(pairs):
            d = np.linalg.norm(coords[pairs[:, 0]] - coords[pairs[:, 1]], axis=1)
            spacing = float(np.sum(self.min_spacing - d))
        outside = ~self.inside(coords)
        boundary = 0.0
        if np.any(outside):
            boundary = float(
                np.sum(shapely.distance(self.farm_area, shapely.points(coords[outside])))
            )
        return spacing + boundary

    # --------------------------------------------------------
    # Repair
    # --------------------------------------------------------

    def snap_to_domain(self, coords, tol=1.0):
        """
        Proietta nel dominio le turbine fuori di al più ``tol`` metri (errori di
        arrotondamento sul bordo, es. il baseline del paper: 44 turbine fuori di
        < 7 cm). Errore se una turbina è fuori di più di ``tol``.

        Returns:
            (coords proiettate, info{n_snapped, max_offset_m})
        """
        coords = np.array(coords, dtype=np.float64)
        dist = shapely.distance(self.farm_area, shapely.points(coords))
        if dist.max() > tol:
            raise ValueError(
                f"{int((dist > tol).sum())} turbine fuori dal dominio di più di {tol} m "
                f"(max {dist.max():.3f} m)"
            )
        n = self._project_outside(coords)
        return coords, {"n_snapped": int(n), "max_offset_m": float(dist.max())}

    def _project_outside(self, coords):
        outside = np.flatnonzero(~self.inside(coords))
        for t in outside:
            p = nearest_points(self._inner_area, Point(coords[t]))[0]
            coords[t] = (p.x, p.y)
        return len(outside)

    def _push_once(self, coords, pairs):
        i, j = pairs[:, 0], pairs[:, 1]
        delta = coords[i] - coords[j]
        d = np.linalg.norm(delta, axis=1)
        unit = np.zeros_like(delta)
        ok = d > 1e-9
        unit[ok] = delta[ok] / d[ok, None]
        unit[~ok] = (1.0, 0.0)  # turbine coincidenti: direzione arbitraria
        half = 0.5 * (self.min_spacing + self.push_margin - d)
        disp = np.zeros_like(coords)
        np.add.at(disp, i, unit * half[:, None])
        np.add.at(disp, j, -unit * half[:, None])
        coords += disp

    def repair(self, coords, base_layout, mode="push_then_revert", max_push_iters=20):
        """
        Restituisce (coords_feasible, info).

        info: projected (turbine proiettate nel dominio), push_iters,
        n_reverted (turbine riportate alla base), n_moved (turbine diverse
        dalla base nell'output), feasible.
        """
        if mode not in ("push_then_revert", "revert"):
            raise ValueError(f"mode sconosciuto: {mode}")

        coords = np.array(coords, dtype=np.float64, copy=True)
        base = np.asarray(base_layout, dtype=np.float64)
        info = {"projected": 0, "push_iters": 0, "n_reverted": 0}

        if mode == "push_then_revert" and not self.is_feasible(coords):
            info["projected"] += self._project_outside(coords)
            for _ in range(max_push_iters):
                pairs = self.spacing_pairs(coords)
                if len(pairs) == 0:
                    break
                self._push_once(coords, pairs)
                info["projected"] += self._project_outside(coords)
                info["push_iters"] += 1

        while True:
            bad = set(np.flatnonzero(~self.inside(coords)).tolist())
            bad.update(self.spacing_pairs(coords).ravel().tolist())
            if not bad:
                break
            moved = [t for t in bad if np.any(coords[t] != base[t])]
            if not moved:
                raise ValueError(
                    "Il layout base non è feasible: impossibile garantire il repair."
                )
            coords[moved] = base[moved]
            info["n_reverted"] += len(moved)

        info["n_moved"] = int(np.sum(np.any(coords != base, axis=1)))
        info["feasible"] = True
        return coords, info

    def repair_batch(self, coords_batch, base_layout, **kwargs):
        """Repair di (B, n, 2). Restituisce (coords (B, n, 2), lista di info)."""
        out = np.empty_like(np.asarray(coords_batch, dtype=np.float64))
        infos = []
        for b, layout in enumerate(coords_batch):
            out[b], info = self.repair(layout, base_layout, **kwargs)
            infos.append(info)
        return out, infos
