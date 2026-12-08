import numpy as np
import pytest

from src.qubo_windfarm_layout.move_encoding import (
    MoveEncoding,
    gradient_line_moves,
    gradient_quadrant_moves,
    grid_moves,
    spatial_chain_order,
    twos_complement_levels,
)


@pytest.fixture
def base():
    return np.random.default_rng(0).uniform(0, 5000, size=(81, 2))


@pytest.fixture
def grad():
    g = np.random.default_rng(1).normal(size=(81, 2))
    g[3] = 0.0  # turbina con gradiente nullo
    return g


def test_qubit_counts(base, grad):
    assert MoveEncoding(base, gradient_line_moves(10.0, grad)).n_qubits == 81
    assert MoveEncoding(base, gradient_quadrant_moves(10.0, grad)).n_qubits == 162
    assert MoveEncoding(base, grid_moves(81, 10.0, 2)).n_qubits == 324


@pytest.mark.parametrize("factory", ["line", "quadrant", "grid1", "grid2"])
def test_zero_state_is_base(base, grad, factory):
    table = {
        "line": gradient_line_moves(10.0, grad),
        "quadrant": gradient_quadrant_moves(10.0, grad),
        "grid1": grid_moves(81, 10.0, 1),
        "grid2": grid_moves(81, 10.0, 2),
    }[factory]
    enc = MoveEncoding(base, table, turbine_order=spatial_chain_order(base))
    np.testing.assert_array_equal(enc.decode(enc.zero_state()), base)


def test_line_moves_follow_gradient(base, grad):
    enc = MoveEncoding(base, gradient_line_moves(10.0, grad))
    moved = enc.decode(np.ones(81, dtype=int)) - base
    np.testing.assert_allclose(np.linalg.norm(moved[[0, 1, 2]], axis=1), 10.0)
    np.testing.assert_allclose(moved[3], 0.0)  # gradiente nullo -> resta
    cos = np.sum(moved[0] * grad[0]) / (10.0 * np.linalg.norm(grad[0]))
    assert cos == pytest.approx(1.0)


def test_quadrant_moves_signs(base, grad):
    enc = MoveEncoding(base, gradient_quadrant_moves(5.0, grad))
    idx = np.full(81, 3)  # entrambi gli assi
    moved = enc.decode(enc.encode_indices(idx)) - base
    expected = 5.0 * np.where(grad >= 0, 1.0, -1.0)
    np.testing.assert_allclose(moved, expected)


def test_twos_complement_levels():
    np.testing.assert_array_equal(twos_complement_levels(1), [0, -1])
    np.testing.assert_array_equal(twos_complement_levels(2), [0, 1, -2, -1])
    np.testing.assert_array_equal(twos_complement_levels(3), [0, 1, 2, 3, -4, -3, -2, -1])


def test_grid_moves_cover_symmetric_grid():
    table = grid_moves(1, 2.0, 2)[0]
    levels = {-4.0, -2.0, 0.0, 2.0}
    assert {tuple(row) for row in table} == {(x, y) for x in levels for y in levels}
    np.testing.assert_array_equal(table[0], [0.0, 0.0])


def test_encode_decode_roundtrip(base):
    order = spatial_chain_order(base)
    enc = MoveEncoding(base, grid_moves(81, 3.0, 2), turbine_order=order)
    rng = np.random.default_rng(3)
    bits = rng.integers(0, 2, size=(50, enc.n_qubits))
    idx = enc.decode_indices(bits)
    np.testing.assert_array_equal(enc.encode_indices(idx), bits)
    coords = enc.decode(bits)
    assert coords.shape == (50, 81, 2)
    np.testing.assert_allclose(coords[7], base + enc.move_table[np.arange(81), idx[7]])


def test_turbine_order_maps_blocks(base):
    order = np.roll(np.arange(81), 5)
    enc = MoveEncoding(base, grid_moves(81, 1.0, 1), turbine_order=order)
    bits = np.zeros(enc.n_qubits, dtype=int)
    bits[0] = 1  # primo bit del blocco 0 -> turbina order[0], mossa 1 = (-1, 0)
    moved = enc.decode(bits) - base
    assert np.flatnonzero(np.any(moved != 0, axis=1)).tolist() == [order[0]]
    np.testing.assert_allclose(moved[order[0]], [-1.0, 0.0])


def test_spatial_chain_order_is_permutation_and_short(base):
    order = spatial_chain_order(base)
    assert sorted(order.tolist()) == list(range(81))
    length = np.sum(np.linalg.norm(np.diff(base[order], axis=0), axis=1))
    identity = np.sum(np.linalg.norm(np.diff(base, axis=0), axis=1))
    assert length < 0.5 * identity


def test_invalid_inputs(base):
    with pytest.raises(ValueError):
        MoveEncoding(base, np.ones((81, 2, 2)))  # mossa 0 non nulla
    with pytest.raises(ValueError):
        MoveEncoding(base, np.zeros((81, 3, 2)))  # non potenza di 2
    enc = MoveEncoding(base, grid_moves(81, 1.0, 1))
    with pytest.raises(ValueError):
        enc.decode(np.full(enc.n_qubits, 2))
