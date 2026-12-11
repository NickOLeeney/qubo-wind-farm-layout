import warnings

import numpy as np
import pytest

warnings.filterwarnings("ignore")

from src.qubo_windfarm_layout.move_encoding import (  # noqa: E402
    MoveEncoding,
    gradient_quadrant_moves,
    spatial_chain_order,
)
from src.qubo_windfarm_layout.objective import LayoutObjective  # noqa: E402
from src.solvers.local_search import run_local_search  # noqa: E402
from src.solvers.spsa import run_spsa_vqa  # noqa: E402
from src.solvers.true_aep_search import SearchConfig, run_trust_region  # noqa: E402
from src.solvers.vqa_mps import (  # noqa: E402
    ANSATZE,
    MPSAnsatz,
    bit_marginals,
    build_circuit,
    cvar,
    mps_site_arrays,
    n_params,
    sample_mps,
    warm_start_params,
)


def _dense_probs(circ, n):
    """Probabilità esatte con qubit 0 = bit più significativo (convenzione quimb)."""
    return np.abs(np.asarray(circ.to_dense()).ravel()) ** 2


def _empirical(bits):
    n = bits.shape[1]
    idx = bits.astype(np.int64) @ (1 << np.arange(n)[::-1])
    return np.bincount(idx, minlength=2**n) / len(bits)


@pytest.mark.parametrize("ansatz", ANSATZE)
@pytest.mark.parametrize("entanglement", ["brickwork", "linear"])
def test_sampler_matches_dense(ansatz, entanglement):
    n, layers = 6, 3
    rng = np.random.default_rng(0)
    params = rng.normal(0, 1, n_params(n, layers, ansatz))
    circ = build_circuit(params, n, layers, ansatz, entanglement, max_bond=None)
    dense = _dense_probs(circ, n)
    bits = sample_mps(mps_site_arrays(circ.psi), rng.random((100_000, n)))
    tv = 0.5 * np.abs(_empirical(bits) - dense).sum()
    assert tv < 0.02


def test_marginals_match_dense():
    n, layers = 5, 2
    params = np.random.default_rng(1).normal(0, 1, n_params(n, layers))
    circ = build_circuit(params, n, layers, max_bond=None)
    dense = _dense_probs(circ, n)
    expected = [sum(dense[i] for i in range(2**n) if (i >> (n - 1 - k)) & 1) for k in range(n)]
    np.testing.assert_allclose(bit_marginals(mps_site_arrays(circ.psi)), expected, atol=1e-10)


def test_zero_params_give_zero_state():
    a = MPSAnsatz(20, n_layers=4)
    bits = a.sample(np.zeros(a.n_params), np.random.default_rng(2).random((200, 20)))
    assert bits.sum() == 0


@pytest.mark.parametrize("entanglement", ["brickwork", "none"])
def test_warm_start_is_independent_bernoulli(entanglement):
    n, p0 = 30, 0.1
    a = MPSAnsatz(n, n_layers=4, entanglement=entanglement)
    circ = a.circuit(a.warm_start(p0))
    assert circ.psi.max_bond() == 1  # stato prodotto
    marg = bit_marginals(mps_site_arrays(circ.psi))
    np.testing.assert_allclose(marg, p0, atol=1e-12)


def test_product_state_ansatz_has_bond_one():
    a = MPSAnsatz(12, n_layers=4, entanglement="none")
    params = np.random.default_rng(3).normal(0, 1, a.n_params)
    a.sample(params, np.random.default_rng(4).random((10, 12)))
    assert a.last_max_bond == 1


def test_common_random_numbers_are_reproducible():
    a = MPSAnsatz(16, n_layers=2)
    params = np.random.default_rng(5).normal(0, 0.5, a.n_params)
    u = np.random.default_rng(6).random((50, 16))
    np.testing.assert_array_equal(a.sample(params, u), a.sample(params, u))


def test_cvar():
    values = np.arange(10.0)
    assert cvar(values, 0.2) == pytest.approx(8.5)
    assert cvar(values, 0.01) == pytest.approx(9.0)
    assert cvar(values, 1.0) == pytest.approx(4.5)


class _ToyObjective:
    """Massimo nel bitstring target; conta le valutazioni come LayoutObjective."""

    def __init__(self, target):
        self.target = np.asarray(target)
        self.n_evals = 0

    def evaluate(self, bits):
        from src.qubo_windfarm_layout.objective import EvaluationResult

        bits = np.atleast_2d(bits)
        self.n_evals += len(bits)
        value = -np.sum(bits != self.target, axis=1).astype(float)
        zeros = np.zeros(len(bits))
        return EvaluationResult(
            value=value,
            aep_gwh=value,
            feasible=np.ones(len(bits), bool),
            coords=np.zeros((len(bits), 1, 2)),
            n_reverted=zeros,
            violation=zeros,
        )


def test_spsa_improves_toy():
    n = 12
    target = np.array([1, 0] * (n // 2))
    obj = _ToyObjective(target)
    out = run_spsa_vqa(obj, MPSAnsatz(n, n_layers=2), budget=6000, rng=np.random.default_rng(7),
                       shots=32, alpha=0.25, target_step=0.3)
    assert out["best"].value > -n / 2 + 1  # meglio dello stato iniziale (≈ -n/2)


def test_local_search_improves_toy():
    n = 30
    obj = _ToyObjective(np.ones(n, dtype=int))
    out = run_local_search(obj, n, budget=3000, rng=np.random.default_rng(8), batch=16)
    assert out["best"].value == 0.0


def test_objective_cache(cpsat_layout, checker):
    from src.qubo_windfarm_layout.aep_fast import aep_gradient_fd

    enc = MoveEncoding(cpsat_layout, gradient_quadrant_moves(2.0, aep_gradient_fd(cpsat_layout)))
    obj = LayoutObjective(enc, checker=checker, cache=True)
    bits = np.random.default_rng(9).integers(0, 2, size=(5, enc.n_qubits))
    first = obj.evaluate(np.vstack([bits, bits]))
    assert obj.n_evals == 5
    second = obj.evaluate(bits)
    assert obj.n_evals == 5
    np.testing.assert_array_equal(first.value[:5], second.value)


@pytest.mark.parametrize("method", ["vqa_mps", "product_state", "local_search"])
def test_trust_region_end_to_end(cpsat_layout, method):
    config = SearchConfig(steps_m=[4.0], budget_per_round=300, shots=16, n_layers=2, ls_batch=16)
    result = run_trust_region(method, cpsat_layout, config, seed=0, verbose=False)
    assert result["best_aep_gwh_fast"] >= result["start_aep_gwh"]
    assert result["total_evals"] >= 4 * 81
    layout = np.asarray(result["best_layout"])
    d = np.linalg.norm(layout[:, None] - layout[None], axis=2) + np.eye(81) * 1e9
    assert d.min() >= 396.0


def test_patience_stops_local_search_early():
    n = 20
    obj = _ToyObjective(np.zeros(n, dtype=int))  # lo stato iniziale è già l'ottimo
    out = run_local_search(obj, n, budget=10_000, rng=np.random.default_rng(10), batch=16,
                           patience_evals=200)
    assert obj.n_evals < 400


def test_patience_stops_spsa_early():
    n = 8
    obj = _ToyObjective(np.zeros(n, dtype=int))
    run_spsa_vqa(obj, MPSAnsatz(n, n_layers=1), budget=50_000, rng=np.random.default_rng(11),
                 shots=16, patience_evals=500)
    assert obj.n_evals < 2_000


def test_adaptive_schedule_end_to_end(cpsat_layout):
    config = SearchConfig(schedule="adaptive", total_budget=1500, budget_per_round=300,
                          patience_evals=150, step0=4.0, ls_batch=16)
    result = run_trust_region("local_search", cpsat_layout, config, seed=0, verbose=False)
    assert result["total_evals"] <= 1500 + 64  # al più un batch oltre il budget
    assert len(result["rounds"]) >= 2
    assert all("rho" in rd for rd in result["rounds"])
    assert result["best_aep_gwh_fast"] >= result["start_aep_gwh"]
