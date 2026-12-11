import numpy as np
import pytest

from src.qubo_windfarm_layout.aep_fast import aep_gradient_fd
from src.qubo_windfarm_layout.move_encoding import (
    MoveEncoding,
    gradient_quadrant_moves,
    grid_moves,
)
from src.qubo_windfarm_layout.objective import LayoutObjective


def _strictly_feasible(checker, coords):
    d = np.linalg.norm(coords[:, None] - coords[None], axis=2)
    d[np.diag_indices(len(coords))] = np.inf
    return bool(d.min() >= 396.0 and checker.inside(coords).all())


def test_base_is_feasible_and_unchanged(checker, cpsat_layout):
    assert checker.is_feasible(cpsat_layout)
    out, info = checker.repair(cpsat_layout, cpsat_layout)
    np.testing.assert_array_equal(out, cpsat_layout)
    assert info["n_reverted"] == 0 and info["n_moved"] == 0


def test_outside_turbine_projected_inside(checker, cpsat_layout):
    coords = cpsat_layout.copy()
    t = int(np.argmax(coords[:, 0]))
    coords[t, 0] += 300.0  # fuori dal dominio
    assert not checker.inside(coords)[t]
    out, info = checker.repair(coords, cpsat_layout)
    assert _strictly_feasible(checker, out)
    assert info["projected"] >= 1


def test_close_pair_is_repaired(checker, cpsat_layout):
    coords = cpsat_layout.copy()
    pairs = np.argsort(
        np.linalg.norm(coords[:, None] - coords[None], axis=2) + np.eye(81) * 1e9, axis=None
    )
    i, j = np.unravel_index(pairs[0], (81, 81))
    coords[i] = coords[j] + (coords[i] - coords[j]) * (300.0 / np.linalg.norm(coords[i] - coords[j]))
    assert len(checker.spacing_pairs(coords)) > 0
    out, _ = checker.repair(coords, cpsat_layout)
    assert _strictly_feasible(checker, out)


@pytest.mark.parametrize("mode", ["push_then_revert", "revert"])
def test_random_bitstrings_always_feasible(checker, cpsat_layout, mode):
    rng = np.random.default_rng(4)
    enc = MoveEncoding(cpsat_layout, grid_moves(81, 40.0, 2))  # mosse grandi: molte violazioni
    bits = rng.integers(0, 2, size=(100, enc.n_qubits))
    decoded = enc.decode(bits)
    n_infeasible = sum(not checker.is_feasible(layout) for layout in decoded)
    assert n_infeasible > 10  # il test esercita davvero il repair
    out, _ = checker.repair_batch(decoded, cpsat_layout, mode=mode)
    assert all(_strictly_feasible(checker, layout) for layout in out)


def test_infeasible_base_raises(checker, cpsat_layout):
    bad_base = cpsat_layout.copy()
    bad_base[1] = bad_base[0] + [10.0, 0.0]
    with pytest.raises(ValueError):
        checker.repair(bad_base + [[1.0, 0.0]], bad_base)


def test_violation_measure(checker, cpsat_layout):
    assert checker.violation_measure(cpsat_layout) == 0.0
    coords = cpsat_layout.copy()
    coords[1] = coords[0] + [100.0, 0.0]
    assert checker.violation_measure(coords) >= 296.0 - 1e-9


def test_objective_repair_and_penalty(checker, cpsat_layout):
    grad = aep_gradient_fd(cpsat_layout)
    enc = MoveEncoding(cpsat_layout, gradient_quadrant_moves(2.0, grad))
    obj = LayoutObjective(enc, checker=checker)
    assert obj(enc.zero_state()) == pytest.approx(obj.base_aep_gwh)

    rng = np.random.default_rng(5)
    bits = rng.integers(0, 2, size=(20, enc.n_qubits))
    res = obj.evaluate(bits)
    assert res.feasible.all()
    assert all(_strictly_feasible(checker, layout) for layout in res.coords)
    assert obj.n_evals == 21

    pen = LayoutObjective(enc, checker=checker, mode="penalty", penalty_weight=0.1)
    res_p = pen.evaluate(bits)
    np.testing.assert_allclose(res_p.value, res_p.aep_gwh - 0.1 * res_p.violation)


def test_snap_paper_baseline(checker):
    from tests.conftest import PAPER_LAYOUT_DIR, load_coords

    base = load_coords(PAPER_LAYOUT_DIR / "base.yaml")
    assert not checker.is_feasible(base)
    snapped, info = checker.snap_to_domain(base, tol=1.0)
    assert checker.is_feasible(snapped)
    assert info["n_snapped"] > 0 and info["max_offset_m"] < 0.1
    assert np.abs(snapped - base).max() < 0.1
    with pytest.raises(ValueError):
        checker.snap_to_domain(base + np.array([500.0, 0.0]), tol=1.0)
