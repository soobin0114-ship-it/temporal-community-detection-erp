# End-to-end execution commands

Run every command from the repository root. Paths below are explicit release
interfaces; do not edit personal absolute paths into retained historical scripts.

## 1. Environment

PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r environment\python_requirements.txt
python --version
```

The canonical analysis and reproduction interpreter is Python 3.12.7 with NetworkX
3.3. A compatible 3.12 patch release may execute the portable integrity checks, but it
does not define a second research environment. Retain the solved package list and
compare outputs with the release evidence. MATLAB R2024b with the recorded GenLouvain
commit and R 4.5.0 with dynsbm 0.8 are additionally required for the Mucha and dSBM
routes.

## 2. Data preflight and real weekly graphs

```powershell
$RawDataDir = 'D:\path\to\dunnhumby-nine-zips'
$WorkDir = 'D:\erp-reproduction'
python 01_data_preparation\dunnhumby_real_zip_preflight.py --zip-dir $RawDataDir --report-dir "$WorkDir\preflight" --expected-parts 9 --expected-weeks 117
python 01_data_preparation\build_real_weekly_copurchase_graphs.py --zip-dir $RawDataDir --output-dir "$WorkDir\real_graphs" --report-dir "$WorkDir\real_graph_audit" --top-n 250 --expected-zero-spend-rows 1045
```

Stop if the preflight does not report nine parts and 117 weeks, or if graph construction
does not reproduce the fixed 250-category universe and recorded row audit. The raw
provider archives and generated weekly graphs are intentionally outside this repository.

## 3. Synthetic generation and input assembly

```powershell
python 01_data_preparation\phase1_synthesis_data_F.py
python tools\run_with_repo_paths.py 01_data_preparation\phase2_step09_build_binary_inputs.py --split all
python tools\run_with_repo_paths.py 01_data_preparation\phase2_step13_build_weighted_inputs.py --split all
```

The generator writes the retained historical layout under `01_data/synthetic` and
`03_experiments/phase1_synthesis_data`. Do not use `--clean` unless you explicitly want
to remove a prior generated synthetic tree.

## 4. Method execution routes

The following are the exact Python entry points and subcommands. Louvain tasks can be
run locally one task at a time; Mucha requires the supplied MATLAB task functions; dSBM
requires R/dynsbm. At CSF scale, the original scheduler task indices must be supplied by
the operator and logged.

```powershell
# Louvain binary
python tools\run_with_repo_paths.py 02_methods\louvain\phase2_louvain_v9_membership.py prepare-v9
python tools\run_with_repo_paths.py 02_methods\louvain\phase2_louvain_v9_membership.py run-task --task-index 1
python tools\run_with_repo_paths.py 02_methods\louvain\phase2_louvain_v9_membership.py score-v9
python tools\run_with_repo_paths.py 02_methods\louvain\phase2_louvain_v9_membership.py summarise-v9

# Louvain weighted (the locked winner is gamma=0.55)
python tools\run_with_repo_paths.py 02_methods\louvain\phase2_louvain_weighted.py prepare-local --winner-gamma 0.55
python tools\run_with_repo_paths.py 02_methods\louvain\phase2_louvain_weighted.py run-task --task-index 1
python tools\run_with_repo_paths.py 02_methods\louvain\phase2_louvain_weighted.py score-v9
python tools\run_with_repo_paths.py 02_methods\louvain\phase2_louvain_weighted.py summarise-v9

# Mucha task preparation; execute run_mucha_*_task.m in MATLAB for each prepared task
python tools\run_with_repo_paths.py 02_methods\mucha\phase2_mucha_binary.py prepare-m3
python tools\run_with_repo_paths.py 02_methods\mucha\phase2_mucha_weighted.py prepare-m3

# dSBM binary control
python tools\run_with_repo_paths.py 02_methods\dsbm\dsbm_full_calibration_control.py prepare
python tools\run_with_repo_paths.py 02_methods\dsbm\dsbm_full_calibration_control.py status
python tools\run_with_repo_paths.py 02_methods\dsbm\dsbm_full_calibration_control.py summarise
```

`--task-index 1` demonstrates the exact interface; full reproduction requires iterating
over every task emitted by the relevant prepare stage. The retained scripts preserve
historical output locations, so a full rerun must use an isolated clone or workspace.

## 5. Evaluation and report assembly

```powershell
python tools\run_with_repo_paths.py 03_evaluation\evaluator_v9_C3_C7\test_c7_event_f1_v9_FF.py
python tools\run_with_repo_paths.py 04_experiments\heldout_paper_strengthening_suite.py preflight
python tools\run_with_repo_paths.py 04_experiments\heldout_paper_strengthening_suite.py posthoc
python tools\run_with_repo_paths.py 04_experiments\heldout_paper_strengthening_suite.py c8-collect
python tools\run_with_repo_paths.py 04_experiments\heldout_paper_strengthening_suite.py agreement-collect
python tools\run_with_repo_paths.py 04_experiments\heldout_paper_strengthening_suite.py audit
python tools\run_with_repo_paths.py 04_experiments\real_data_comparator_analysis.py self-test
python tools\run_with_repo_paths.py 04_experiments\real_data_comparator_analysis.py run
```

These commands require the upstream membership and scenario outputs produced by the
fit stages. The release packaging process did not re-execute those stochastic fits.

## 6. Deterministic release verification

This route is runnable without restricted data or proprietary method software:

```powershell
python tools\verify_release_evidence.py
python tools\run_with_repo_paths.py 03_evaluation\evaluator_v9_C3_C7\test_c7_event_f1_v9_FF.py
python tools\generate_manifest.py
```

The first command validates SHA-256 integrity of aggregate sources for the headline
claims and exact cell-level equality of the curated table exports. It verifies the
release package, not a fresh refit.
