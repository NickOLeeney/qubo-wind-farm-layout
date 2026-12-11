import numpy as np
import pytest
import quimb.tensor as qtn

from src.qubo_windfarm_layout.aep_fast import aep_gradient_fd
from src.qubo_windfarm_layout.move_encoding import (
    MoveEncoding,
    gradient_quadrant_moves,
    grid_moves,
    spatial_chain_order,
)
from src.qubo_windfarm_layout.objective import LayoutObjective
from src.solvers.pce import (
    PCEModel,
    TanhModel,
    correlator_list,
    min_qubits,
    pauli_pair_expectations,
    run_pce,
    simulate,
)
from src.solvers.true_aep_search import SearchConfig, run_trust_region
from src.solvers.vqa_mps import entangler_pairs


def _quimb_state(theta, n, layers, entanglement):
    t = theta.reshape(layers + 1, 2, n)
    circ = qtn.Circuit(n)
    for layer in range(layers + 1):
        for q in range(n):
            circ.ry(t[layer, 0, q], q)
            circ.rz(t[layer, 1, q], q)
        if layer < layers:
            for a, b in entangler_pairs(n, layer, entanglement):
                circ.cnot(a, b)
    return np.asarray(circ.to_dense()).ravel()


def test_encoding_size():
    assert min_qubits(162) == 11
    corr = correlator_list(11, 162)
    assert len(corr) == len(set(corr)) == 162
    with pytest.raises(ValueError):
        correlator_list(5, 162)


@pytest.mark.parametrize("entanglement", ["brickwork", "linear", "none"])
def test_statevector_matches_quimb(entanglement):
    n, layers = 4, 3
    theta = np.random.default_rng(0).normal(0, 1, (layers + 1) * 2 * n)
    ours = simulate(theta[None], n, layers, entanglement)[0].ravel()
    assert abs(np.vdot(_quimb_state(theta, n, layers, entanglement), ours)) == pytest.approx(1.0, abs=1e-10)


def test_pair_expectations_match_dense():
    n, layers = 3, 2
    theta = np.random.default_rng(1).normal(0, 1, (layers + 1) * 2 * n)
    psi = simulate(theta[None], n, layers)[0].ravel()
    ev = pauli_pair_expectations(simulate(theta[None], n, layers), n)
    paulis = {"X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1, -1])}
    for p, mat in paulis.items():
        ops = [np.eye(2)] * n
        ops[0], ops[2] = mat, mat
        full = ops[0]
        for op in ops[1:]:
            full = np.kron(full, op)
        assert ev[p][0, 0, 2] == pytest.approx(np.real(psi.conj() @ full @ psi), abs=1e-10)
        assert -1 - 1e-12 <= ev[p].min() and ev[p].max() <= 1 + 1e-12


@pytest.mark.parametrize("entanglement", ["brickwork", "none"])
def test_warm_start_soft_bits(entanglement):
    model = PCEModel(162, n_layers=3, entanglement=entanglement, p0=0.03)
    assert np.allclose(model.soft_bits(model.warm_start()), 0.03, atol=1e-9)
    tanh = TanhModel(162, p0=0.03)
    assert np.allclose(tanh.soft_bits(tanh.warm_start()), 0.03)


@pytest.mark.parametrize("model", [PCEModel(30, n_layers=2), TanhModel(30)])
def test_vjp_matches_finite_differences(model):
    rng = np.random.default_rng(2)
    theta = model.warm_start() + rng.normal(0, 0.3, model.n_params)
    v = rng.normal(size=model.n_vars)
    _, vjp = model.soft_bits_and_vjp(theta)
    g = vjp(v)
    for j in rng.choice(model.n_params, 4, replace=False):
        e = np.zeros(model.n_params)
        e[j] = 1e-5
        fd = (v @ model.soft_bits(theta + e) - v @ model.soft_bits(theta - e)) / 2e-5
        assert g[j] == pytest.approx(fd, rel=1e-5, abs=1e-8)


def test_decode_soft_matches_decode(cpsat_layout):
    grad = aep_gradient_fd(cpsat_layout)
    enc = MoveEncoding(cpsat_layout, gradient_quadrant_moves(4.0, grad), spatial_chain_order(cpsat_layout))
    assert enc.is_additive
    bits = np.random.default_rng(3).integers(0, 2, (5, enc.n_qubits))
    assert np.allclose(enc.decode_soft(bits), enc.decode(bits))
    half = enc.decode_soft(np.full(enc.n_qubits, 0.5))
    assert np.allclose(half, 0.5 * (enc.decode(np.ones(enc.n_qubits, int)) + cpsat_layout))
    # anche il complemento a due è additivo; una tabella non additiva va rifiutata
    assert MoveEncoding(cpsat_layout, grid_moves(81, 4.0, 2)).is_additive
    table = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [5.0, 5.0]])
    with pytest.raises(ValueError):
        MoveEncoding(cpsat_layout, table).decode_soft(np.zeros(162))
    with pytest.raises(ValueError):
        enc.decode_soft(np.zeros(10))


@pytest.mark.parametrize("model_name", ["pce", "tanh"])
def test_run_pce_improves_and_counts(cpsat_layout, model_name):
    grad = aep_gradient_fd(cpsat_layout)
    enc = MoveEncoding(cpsat_layout, gradient_quadrant_moves(4.0, grad), spatial_chain_order(cpsat_layout))
    obj = LayoutObjective(enc, cache=True)
    model = PCEModel(enc.n_qubits, n_layers=2) if model_name == "pce" else TanhModel(enc.n_qubits)
    out = run_pce(obj, model, budget=3000, lr=0.3)
    assert out["best"].aep_gwh > obj.base_aep_gwh  # sul layout CP-SAT il gradiente dà un guadagno
    assert 3000 <= obj.n_evals <= 3000 + 4 * 81 + 2
    assert len(out["history"]) >= 5


@pytest.mark.parametrize("method", ["pce", "pce_product", "tanh_direct"])
def test_trust_region_pce_end_to_end(cpsat_layout, method):
    config = SearchConfig(steps_m=[4.0], budget_per_round=1000, n_layers=2)
    result = run_trust_region(method, cpsat_layout, config, seed=0, verbose=False)
    assert result["best_aep_gwh_fast"] >= result["start_aep_gwh"]
    layout = np.asarray(result["best_layout"])
    d = np.linalg.norm(layout[:, None] - layout[None], axis=2) + np.eye(81) * 1e9
    assert d.min() >= 396.0


def test_readout_best_dominates_discrete(cpsat_layout, checker):
    grad = aep_gradient_fd(cpsat_layout)
    enc = MoveEncoding(cpsat_layout, gradient_quadrant_moves(4.0, grad), spatial_chain_order(cpsat_layout))
    results = {}
    for readout in ("discrete", "best"):
        obj = LayoutObjective(enc, cache=True)
        results[readout] = run_pce(obj, TanhModel(enc.n_qubits), budget=3000, lr=0.3, readout=readout)
    disc, best = results["discrete"], results["best"]
    # stessa traiettoria dei parametri (la lettura non entra nel gradiente)
    assert np.allclose(disc["theta"], best["theta"])
    assert best["best"].aep_gwh >= disc["best"].aep_gwh
    assert checker.is_feasible(best["best"].coords)
    assert all(r["continuous_aep_gwh"] is not None for r in best["history"])
    assert all(r["continuous_aep_gwh"] is None for r in disc["history"])
    assert best["best_source"] in ("discrete", "continuous")
    with pytest.raises(ValueError):
        run_pce(LayoutObjective(enc), TanhModel(enc.n_qubits), budget=10, readout="boh")
