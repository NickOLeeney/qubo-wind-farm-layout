import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.qubo_windfarm_layout.evaluation import load_layout_coordinates  # noqa: E402

PAPER_LAYOUT_DIR = (
    PROJECT_ROOT / "external" / "thomas-wflo-benchmark" / "results" / "optimization-results"
)
PAPER_LAYOUTS = sorted(PAPER_LAYOUT_DIR.glob("*.yaml"))
OWN_2M_LAYOUTS = sorted((PROJECT_ROOT / "results" / "layouts").glob("*/*_local_2m_*.yaml"))
CPSAT_2M = PROJECT_ROOT / "results/layouts/ortools_cpsat/ortools_cpsat_local_2m_1800s_warmstart.yaml"


def load_coords(path):
    return np.asarray(load_layout_coordinates(path), dtype=np.float64)


@pytest.fixture(scope="session")
def cpsat_layout():
    return load_coords(CPSAT_2M)


@pytest.fixture(scope="session")
def checker():
    from src.qubo_windfarm_layout.repair import FeasibilityChecker

    return FeasibilityChecker()
