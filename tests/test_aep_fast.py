import csv

import numpy as np
import pytest

from conftest import OWN_2M_LAYOUTS, PAPER_LAYOUT_DIR, PAPER_LAYOUTS, PROJECT_ROOT, load_coords
from src.qubo_windfarm_layout.aep_fast import (
    NUMBA_AVAILABLE,
    aep_batch,
    aep_fast,
    aep_fast_gwh,
    aep_gradient_fd,
)
from src.qubo_windfarm_layout.model import compute_aep_from_coords

BACKENDS = ["numpy"] + (["numba"] if NUMBA_AVAILABLE else [])
RTOL = 1e-9


def _reference_csv():
    path = PROJECT_ROOT / "results" / "reference_benchmark" / "thomas2023_results.csv"
    with open(path) as f:
        return [(row["layout_file"], float(row["aep_gwh"])) for row in csv.DictReader(f)]


SMALL_LAYOUTS = {
    # x == 0 esatto per la direzione 270 deg (frame = coordinate mappa)
    "same_x": [[0.0, 0.0], [0.0, 500.0]],
    # perfettamente allineate lungo x
    "aligned": [[0.0, 0.0], [1000.0, 0.0]],
    "coincident": [[100.0, 100.0], [100.0, 100.0]],
    "single": [[1234.5, -987.6]],
    "random6": np.random.default_rng(0).uniform(0, 3000, size=(6, 2)).tolist(),
}


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name", SMALL_LAYOUTS)
def test_small_layouts_match_official(name, backend):
    coords = np.asarray(SMALL_LAYOUTS[name])
    expected = compute_aep_from_coords(coords)
    assert aep_fast(coords, backend=backend) == pytest.approx(expected, rel=RTOL)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("layout_file,aep_gwh", _reference_csv())
def test_paper_layouts_match_reference_csv(layout_file, aep_gwh, backend):
    coords = load_coords(PAPER_LAYOUT_DIR / layout_file)
    assert aep_fast_gwh(coords, backend=backend) == pytest.approx(aep_gwh, rel=RTOL)


@pytest.mark.skipif(not NUMBA_AVAILABLE, reason="numba non installato")
def test_numba_matches_numpy(cpsat_layout):
    rng = np.random.default_rng(1)
    batch = cpsat_layout[None] + rng.normal(scale=20.0, size=(8, *cpsat_layout.shape))
    np.testing.assert_allclose(
        aep_batch(batch, backend="numba"), aep_batch(batch, backend="numpy"), rtol=1e-12
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_batch_matches_single(cpsat_layout, backend):
    rng = np.random.default_rng(2)
    batch = cpsat_layout[None] + rng.normal(scale=5.0, size=(3, *cpsat_layout.shape))
    singles = [aep_fast(layout, backend=backend) for layout in batch]
    np.testing.assert_allclose(aep_batch(batch, backend=backend), singles, rtol=1e-13)


def test_numpy_dir_chunk_invariant(cpsat_layout):
    a = aep_batch(cpsat_layout, backend="numpy", dir_chunk=360)
    b = aep_batch(cpsat_layout, backend="numpy", dir_chunk=7)
    np.testing.assert_allclose(a, b, rtol=1e-13)


def test_gradient_fd(cpsat_layout):
    h = 0.5
    grad = aep_gradient_fd(cpsat_layout, h=h)
    assert grad.shape == cpsat_layout.shape
    for t, axis in [(0, 0), (40, 1), (80, 0)]:
        plus = cpsat_layout.copy()
        minus = cpsat_layout.copy()
        plus[t, axis] += h
        minus[t, axis] -= h
        direct = (aep_fast(plus) - aep_fast(minus)) / (2 * h)
        assert grad[t, axis] == pytest.approx(direct, rel=1e-9, abs=1e-9)


def test_bad_shape_raises():
    with pytest.raises(ValueError):
        aep_batch(np.zeros((3, 3)))


@pytest.mark.slow
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "layout_path", PAPER_LAYOUTS + OWN_2M_LAYOUTS, ids=lambda p: p.stem
)
def test_full_layouts_match_official(layout_path, backend):
    coords = load_coords(layout_path)
    expected = compute_aep_from_coords(coords)
    assert aep_fast(coords, backend=backend) == pytest.approx(expected, rel=RTOL)
