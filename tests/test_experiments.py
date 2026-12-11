import pandas as pd

from src.solvers.experiments import (
    RunSpec,
    frame_args,
    load_runs,
    paper_ranking,
    status,
    summary_table,
    validation_table,
)


def test_frame_args():
    args = frame_args(200_000)
    assert args[args.index("--total-budget") + 1] == "200000"
    assert "--relocate" not in args
    reloc = frame_args(200_000, relocate=True)
    assert reloc[reloc.index("--initial-budget") + 1] == "100000"


def test_runspec_paths_and_command():
    spec = RunSpec("vqa_mps", 1, "base", label="VQA", args=["--entanglement", "wake"])
    assert spec.name == "vqa_mps_seed1_base"
    assert spec.result_path.name == "vqa_mps_seed1_base.json"
    assert spec.layout_path.name == "vqa_mps_true_aep_seed1_base.yaml"
    cmd = spec.command(frame_args(1000))
    assert cmd[1:3] == ["-m", "src.solvers.true_aep_search"]
    assert cmd[-2:] == ["--entanglement", "wake"]


def test_analysis_on_existing_runs():
    # run dell'esperimento 4 già salvati (local search con rilocazioni)
    specs = [RunSpec("local_search", s, "reloc", label="LS") for s in range(3)]
    specs.append(RunSpec("local_search", 9, "inesistente", label="LS"))
    assert len(status(specs)) == 4
    runs = load_runs(specs)
    assert len(runs) == 3
    table = validation_table(runs)
    assert table["feasible"].all()
    assert (table["|ufficiale − veloce|"] < 1e-6).all()
    summary = summary_table(table)
    assert summary.loc["LS", "count"] == 3
    ranking = paper_ranking(table)
    assert "→ LS" in ranking.index and "Baseline" not in ranking.index
    assert isinstance(validation_table({}), pd.DataFrame)
