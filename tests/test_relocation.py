import numpy as np
import pytest

from src.qubo_windfarm_layout.aep_fast import aep_batch
from src.qubo_windfarm_layout.relocation import (
    RelocationProposer,
    best_per_region_pair,
    region_counts,
    region_index,
)


@pytest.fixture(scope="module")
def proposer(checker):
    # griglia grossolana: test veloce
    return RelocationProposer(checker=checker, grid_step=200.0, boundary_step=200.0)


def test_region_index_cpsat(proposer, cpsat_layout):
    idx = region_index(cpsat_layout, proposer.polygons)
    assert (idx >= 0).all()
    assert sum(region_counts(cpsat_layout, proposer.polygons)) == len(cpsat_layout)


def test_candidate_positions_inside(proposer):
    assert len(proposer.positions) > 100
    assert proposer.checker.inside(proposer.positions).all()
    assert (proposer.position_region >= 0).all()


def test_free_positions_respect_spacing(proposer, cpsat_layout):
    free = proposer.positions[proposer.free_mask(cpsat_layout)]
    d = np.linalg.norm(free[:, None] - cpsat_layout[None], axis=2).min(axis=1)
    assert (d >= proposer.checker.min_spacing).all()


def test_removal_and_insertion_match_direct_aep(proposer, cpsat_layout):
    base = aep_batch(cpsat_layout)[0] / 1e3
    losses = proposer.removal_losses(cpsat_layout[:5], aep_batch(cpsat_layout[:5])[0] / 1e3)
    direct = aep_batch(cpsat_layout[:5])[0] / 1e3 - aep_batch(cpsat_layout[1:5])[0] / 1e3
    assert losses[0] == pytest.approx(direct, rel=1e-12)
    p = proposer.positions[proposer.free_mask(cpsat_layout)][:3]
    gains = proposer.insertion_gains(cpsat_layout, p, base)
    direct = aep_batch(np.vstack([cpsat_layout, p[1]]))[0] / 1e3 - base
    assert gains[1] == pytest.approx(direct, rel=1e-9)


def test_propose_inter_region_feasible_and_counted(proposer, cpsat_layout):
    proposer.n_evals = 0
    relocs = proposer.propose(cpsat_layout, n_remove_per_region=1, n_insert_per_region=2)
    assert relocs, "nessuna rilocazione proposta"
    n_free = int(proposer.free_mask(cpsat_layout).sum())
    # base + n rimozioni + inserimenti liberi + coppie esatte
    assert proposer.n_evals == 1 + len(cpsat_layout) + n_free + len(relocs)
    base = aep_batch(cpsat_layout)[0] / 1e3
    deltas = [r.delta_gwh for r in relocs]
    assert deltas == sorted(deltas, reverse=True)
    for r in relocs[:5]:
        assert r.from_region != r.to_region
        assert proposer.checker.is_feasible(r.coords)
        assert len(r.coords) == len(cpsat_layout)
        assert np.array_equal(r.coords[r.turbine], r.position)
        assert aep_batch(r.coords)[0] / 1e3 - base == pytest.approx(r.delta_gwh, abs=1e-9)
        counts = region_counts(r.coords, proposer.polygons)
        before = region_counts(cpsat_layout, proposer.polygons)
        assert counts[r.from_region] == before[r.from_region] - 1
        assert counts[r.to_region] == before[r.to_region] + 1


def test_best_per_region_pair_unique(proposer, cpsat_layout):
    relocs = proposer.propose(cpsat_layout, n_remove_per_region=1, n_insert_per_region=2)
    best = best_per_region_pair(relocs)
    keys = [(r.from_region, r.to_region) for r in best]
    assert len(keys) == len(set(keys))
    for r in best:
        assert r.delta_gwh == max(
            x.delta_gwh for x in relocs if (x.from_region, x.to_region) == (r.from_region, r.to_region)
        )


def test_basin_hopping_end_to_end(cpsat_layout):
    from src.qubo_windfarm_layout.repair import FeasibilityChecker
    from src.solvers.true_aep_search import RelocationConfig, SearchConfig, run_basin_hopping

    config = SearchConfig(schedule="adaptive", total_budget=3500, budget_per_round=300,
                          patience_evals=150, ls_batch=16)
    reloc = RelocationConfig(initial_budget=600, trial_budget=500, max_failures=1,
                             grid_step=400.0, boundary_step=400.0,
                             n_remove_per_region=1, n_insert_per_region=1)
    res = run_basin_hopping("local_search", cpsat_layout, config, reloc, seed=0, verbose=False)
    assert FeasibilityChecker().is_feasible(np.asarray(res["best_layout"]))
    assert res["best_aep_gwh_fast"] >= res["start_aep_gwh"]
    assert res["total_evals"] <= config.total_budget + 64  # tetto sforabile solo di un batch
    assert len(res["trials"]) >= 1
    t = res["trials"][0]
    assert t["from_region"] != t["to_region"] and sum(t["region_counts"]) == 81
    evals = [h["total_evals"] for h in res["history"]]
    assert evals == sorted(evals)
    assert res["best_aep_gwh_fast"] == pytest.approx(aep_batch(np.asarray(res["best_layout"]))[0] / 1e3)
