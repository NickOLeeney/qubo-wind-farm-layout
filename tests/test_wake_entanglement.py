import numpy as np
import pytest

from src.qubo_windfarm_layout.move_encoding import spatial_chain_order
from src.solvers.true_aep_search import SearchConfig, run_trust_region
from src.solvers.vqa_mps import (
    MPSAnsatz,
    build_circuit,
    mps_site_arrays,
    sample_mps,
    wake_entangler_layers,
    wake_pair_losses,
)


@pytest.fixture(scope="module")
def wake(cpsat_layout):
    order = spatial_chain_order(cpsat_layout)
    layers, info = wake_entangler_layers(cpsat_layout, order, n_layers=6, max_chain_dist=4)
    return order, layers, info


def test_pair_losses_symmetric_nonnegative(cpsat_layout):
    w, n_evals = wake_pair_losses(cpsat_layout[:10])
    assert np.allclose(w, w.T) and (w >= 0).all() and np.all(np.diag(w) == 0)
    assert n_evals >= 1
    # coppie lontane oltre il raggio: nessuna interazione registrata
    d = np.linalg.norm(cpsat_layout[:10, None] - cpsat_layout[None, :10], axis=2)
    assert np.all(w[d >= 2500.0] == 0)


def test_wake_layers_structure(wake):
    order, layers, info = wake
    assert len(layers) == 6
    pos = np.empty(81, int)
    pos[order] = np.arange(81)
    assert info["n_edges"] > 50 and info["max_chain_dist"] <= 4
    for layer, pairs in enumerate(layers):
        qubits = [q for p in pairs for q in p]
        assert len(qubits) == len(set(qubits)), "un qubit compare in due CNOT dello stesso layer"
        assert all(0 <= q < 162 for q in qubits)
        if layer % 2 == 0:
            assert pairs == [(2 * k, 2 * k + 1) for k in range(81)]
        else:
            assert all(abs(a - b) <= 2 * 4 for a, b in pairs)
            assert all(a % 2 == b % 2 for a, b in pairs)  # x con x, y con y
    # con 3 layer dispari e 2 assi ci sono 6 posti: tutti i legami sono usati, ognuno una volta
    assert info["n_groups"] <= 6
    assert info["n_edges_used"] == info["n_edges"]
    wake_pairs = [p for layer in (1, 3, 5) for p in layers[layer]]
    assert len(wake_pairs) == len(set(wake_pairs)) == info["n_edges"]


def test_wake_circuit_exact_and_warm_start(wake):
    _, layers, _ = wake
    ansatz = MPSAnsatz(162, n_layers=6, entanglement="wake", max_bond=64, entangler_layers=layers)
    # parametri casuali: bond dimension piccola, troncamento trascurabile
    rng = np.random.default_rng(0)
    circ = ansatz.circuit(rng.normal(0, 0.5, ansatz.n_params))
    assert circ.psi.max_bond() <= 32
    assert circ.error_estimate() < 1e-8  # esatto entro il max_bond di default
    # warm start: Bernoulli(p0) indipendenti anche con i CNOT della scia
    bits = ansatz.sample(ansatz.warm_start(0.03), rng.random((4000, 162)))
    assert abs(bits.mean() - 0.03) < 0.005


def test_wake_baseline_uses_all_edges_exactly():
    from src.solvers.true_aep_search import DEFAULT_START, load_start_layout

    base, _ = load_start_layout(DEFAULT_START)
    order = spatial_chain_order(base)
    layers, info = wake_entangler_layers(base, order, n_layers=6)
    assert info["n_edges_used"] == info["n_edges"]
    ansatz = MPSAnsatz(162, n_layers=6, entanglement="wake", max_bond=32, entangler_layers=layers)
    theta = ansatz.warm_start(0.03) + np.random.default_rng(0).normal(0, 0.3, ansatz.n_params)
    ansatz.sample(theta, np.random.default_rng(1).random((8, 162)))
    assert ansatz.last_max_bond <= 32 and ansatz.last_error < 1e-8


def test_wake_requires_layers():
    with pytest.raises(ValueError):
        MPSAnsatz(10, n_layers=2, entanglement="wake")


def test_wake_small_circuit_matches_dense():
    # 3 turbine, 2 bit ciascuna: CNOT non adiacenti, confronto con lo stato denso
    layers = [[(0, 1), (2, 3), (4, 5)], [(0, 4)], [(0, 1), (2, 3), (4, 5)]]
    rng = np.random.default_rng(1)
    params = rng.normal(0, 1, 4 * 6)
    circ = build_circuit(params, 6, 3, entanglement="wake", entangler_layers=layers)
    probs = np.abs(np.asarray(circ.to_dense()).ravel()) ** 2
    bits = sample_mps(mps_site_arrays(circ.psi), rng.random((40000, 6)))
    idx = bits.astype(np.int64) @ (1 << np.arange(6)[::-1])
    emp = np.bincount(idx, minlength=64) / len(bits)
    assert np.abs(emp - probs).max() < 0.01


def test_trust_region_wake_end_to_end(cpsat_layout):
    config = SearchConfig(steps_m=[4.0], budget_per_round=300, shots=16, n_layers=2,
                          entanglement="wake", ansatz="efficient_su2")
    result = run_trust_region("vqa_mps", cpsat_layout, config, seed=0, verbose=False)
    assert result["pair_evals"] > 0
    assert result["best_aep_gwh_fast"] >= result["start_aep_gwh"]
