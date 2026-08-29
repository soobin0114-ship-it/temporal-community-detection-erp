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

# dSBM binary control
python tools\run_with_repo_paths.py 02_methods\dsbm\dsbm_full_calibration_control.py prepare
python tools\run_with_repo_paths.py 02_methods\dsbm\dsbm_full_calibration_control.py status
python tools\run_with_repo_paths.py 02_methods\dsbm\dsbm_full_calibration_control.py summarise
```

`--task-index 1` demonstrates the exact interface; full reproduction requires iterating
over every task emitted by the relevant prepare stage. The retained scripts preserve
historical output locations, so a full rerun must use an isolated clone or workspace.

### 4.1 Mucha calibration: prepare, run every MATLAB task, and inspect

Each preparation command writes the authoritative CSV manifest. Do not infer an array
range from a previous run: submit exactly the `task_index` values in the generated
manifest. The local PowerShell loops below are equivalent to a CSF array submission;
on CSF, set the array specification to those same indices and replace `$TaskIndex`
with `$env:SLURM_ARRAY_TASK_ID` in the MATLAB call.

```powershell
# Pilot 4, then M1 screening (binary and weighted)
python tools\run_with_repo_paths.py 02_methods\mucha\phase2_mucha_binary.py prepare-pilot4
python tools\run_with_repo_paths.py 02_methods\mucha\phase2_mucha_weighted.py prepare-pilot4
python tools\run_with_repo_paths.py 02_methods\mucha\phase2_mucha_binary.py prepare-m1
python tools\run_with_repo_paths.py 02_methods\mucha\phase2_mucha_weighted.py prepare-m1

$BinaryPilot = '03_experiments\phase2_mucha_genlouvain\configs\mucha_binary_pilot4_tasks.csv'
$WeightedPilot = '03_experiments\phase2_mucha_weighted\configs\mucha_weighted_pilot4_tasks.csv'
foreach ($TaskIndex in (Import-Csv $BinaryPilot).task_index) {
    matlab -batch "addpath('02_methods/mucha'); run_mucha_binary_task($TaskIndex,'$($BinaryPilot -replace '\\','/')')"
}
foreach ($TaskIndex in (Import-Csv $WeightedPilot).task_index) {
    matlab -batch "addpath('02_methods/mucha'); run_mucha_weighted_task($TaskIndex,'$($WeightedPilot -replace '\\','/')')"
}
python tools\run_with_repo_paths.py 02_methods\mucha\phase2_mucha_binary.py summarise-pilot4
python tools\run_with_repo_paths.py 02_methods\mucha\phase2_mucha_weighted.py summarise-pilot4

$BinaryM1 = '03_experiments\phase2_mucha_genlouvain\configs\mucha_binary_m1_tasks.csv'
$WeightedM1 = '03_experiments\phase2_mucha_weighted\configs\mucha_weighted_m1_tasks.csv'
foreach ($TaskIndex in (Import-Csv $BinaryM1).task_index) {
    matlab -batch "addpath('02_methods/mucha'); run_mucha_binary_task($TaskIndex,'$($BinaryM1 -replace '\\','/')')"
}
foreach ($TaskIndex in (Import-Csv $WeightedM1).task_index) {
    matlab -batch "addpath('02_methods/mucha'); run_mucha_weighted_task($TaskIndex,'$($WeightedM1 -replace '\\','/')')"
}
python tools\run_with_repo_paths.py 04_experiments\phase2_supervisor_diagnostics.py score-profile --profile mucha_binary_m1
```

The weighted and binary M1 retention CSVs in each method's `tables` directory record
the frozen screening decision. With those files present, prepare M2, run every emitted
task, then prepare and run M3. Binary M3 emits 18,900 new-fit tasks (indices 1-18,900).
Weighted M3 contains 9,450 rows, but rows marked `reuse_from_m2=true` are not refitted;
submit only rows where that flag is false (8,820 new fits).

```powershell
python tools\run_with_repo_paths.py 02_methods\mucha\phase2_mucha_binary.py prepare-m2
python tools\run_with_repo_paths.py 02_methods\mucha\phase2_mucha_weighted.py prepare-m2

$BinaryM2 = '03_experiments\phase2_mucha_genlouvain\configs\mucha_binary_m2_tasks.csv'
$WeightedM2 = '03_experiments\phase2_mucha_weighted\configs\mucha_weighted_m2_tasks.csv'
foreach ($TaskIndex in (Import-Csv $BinaryM2).task_index) {
    matlab -batch "addpath('02_methods/mucha'); run_mucha_binary_task($TaskIndex,'$($BinaryM2 -replace '\\','/')')"
}
foreach ($TaskIndex in (Import-Csv $WeightedM2).task_index) {
    matlab -batch "addpath('02_methods/mucha'); run_mucha_weighted_task($TaskIndex,'$($WeightedM2 -replace '\\','/')')"
}

python tools\run_with_repo_paths.py 02_methods\mucha\phase2_mucha_binary.py prepare-m3
python tools\run_with_repo_paths.py 02_methods\mucha\phase2_mucha_weighted.py prepare-m3
$BinaryM3 = '03_experiments\phase2_mucha_genlouvain\configs\mucha_binary_m3_new_tasks.csv'
$WeightedM3 = '03_experiments\phase2_mucha_weighted\configs\mucha_weighted_m3_new_tasks.csv'
foreach ($TaskIndex in (Import-Csv $BinaryM3).task_index) {
    matlab -batch "addpath('02_methods/mucha'); run_mucha_binary_task($TaskIndex,'$($BinaryM3 -replace '\\','/')')"
}
foreach ($TaskIndex in ((Import-Csv $WeightedM3) | Where-Object { $_.reuse_from_m2 -ne 'True' }).task_index) {
    matlab -batch "addpath('02_methods/mucha'); run_mucha_weighted_task($TaskIndex,'$($WeightedM3 -replace '\\','/')')"
}
python tools\run_with_repo_paths.py 04_experiments\phase2_supervisor_diagnostics.py score-profile --profile mucha_binary_m2
python tools\run_with_repo_paths.py 04_experiments\phase2_supervisor_diagnostics.py score-profile --profile mucha_binary_m3
```

The diagnostics command is the retained collection/scoring interface for the binary
M1-M3 calibration. The weighted M2-M3 lock is consumed by the integrated freeze and
held-out pipeline in Section 5; there is no separate weighted `summarise-m3` subcommand.

### 4.2 Weighted dSBM calibration

`prepare` creates one 4,356-row master manifest: 4,158 full R1-R3 fits plus 198
seed-007 stability fits for R4-R5. The four generated `*_remaining.txt` files are the
CSF array specifications and must be refreshed after completed tasks are collected.

```powershell
python tools\run_with_repo_paths.py 02_methods\dsbm\dsbm_weighted_calibration_control.py prepare
python tools\run_with_repo_paths.py 02_methods\dsbm\dsbm_weighted_calibration_control.py refresh-specs

$env:DSBM_METHOD_ROOT = '03_experiments/phase2_dsbm_weighted_calibration'
$env:DSBM_Q_TASK_PATH = '03_experiments/phase2_dsbm_weighted_calibration/configs/dsbm_weighted_master_q_tasks.csv'
$WeightedTasks = Import-Csv $env:DSBM_Q_TASK_PATH
foreach ($TaskIndex in $WeightedTasks.task_index) {
    python tools\run_with_repo_paths.py 02_methods\dsbm\dsbm_weighted_calibration_control.py task-complete --task-index $TaskIndex
    if ($LASTEXITCODE -ne 0) {
        Rscript --vanilla 02_methods/dsbm/dsbm_binary_stability_pilot.R run-q-task --task-index $TaskIndex --nb-cores 1
    }
}
python tools\run_with_repo_paths.py 02_methods\dsbm\dsbm_weighted_calibration_control.py status
python tools\run_with_repo_paths.py 02_methods\dsbm\dsbm_weighted_calibration_control.py checkpoint --min-completed 297 --require-ready
python tools\run_with_repo_paths.py 02_methods\dsbm\dsbm_weighted_calibration_control.py summarise
Remove-Item Env:DSBM_METHOD_ROOT,Env:DSBM_Q_TASK_PATH
```

At CSF scale, submit the pilot specification first, inspect the checkpoint, then submit
the post-pilot and R4-R5 specifications. `task-complete` is a pre-fit reuse guard: a
zero exit status means that a metadata-matched PASS result already exists and the R
fit should be skipped; a nonzero status means the worker must run the fit.

### 4.3 Real-data dSBM base, boundary extension, and final collection

Replace `<FEASIBILITY_ARRAY_JOB_ID>` with the numeric CSF job id validated by the
feasibility stage. Base tasks are exactly 1-95 (Q=2-20 x five runs). Extension tasks
are exactly 1-25 (Q=21-25 x five runs) and are prepared only if `collect-base` records
that the predeclared Q=20 boundary gate fired.

```powershell
python tools\run_with_repo_paths.py 02_methods\dsbm\dsbm_real_production_control.py self-test
python tools\run_with_repo_paths.py 02_methods\dsbm\dsbm_real_production_control.py freeze --feasibility-array-job-id <FEASIBILITY_ARRAY_JOB_ID>
python tools\run_with_repo_paths.py 02_methods\dsbm\dsbm_real_production_control.py prepare-base

$env:DSBM_N_NODES = '250'
$env:DSBM_T_WEEKS = '117'
$env:DSBM_METHOD_ROOT = '03_experiments/phase2_dsbm_real_production'
$env:DSBM_Q_TASK_PATH = '03_experiments/phase2_dsbm_real_production/configs/dsbm_real_production_q_tasks.csv'
foreach ($TaskIndex in 1..95) {
    python tools\run_with_repo_paths.py 02_methods\dsbm\dsbm_real_production_control.py task-complete --scope base --task-index $TaskIndex
    if ($LASTEXITCODE -ne 0) {
        Rscript --vanilla 02_methods/dsbm/dsbm_binary_stability_pilot.R run-q-task --task-index $TaskIndex --nb-cores 1
    }
}
python tools\run_with_repo_paths.py 02_methods\dsbm\dsbm_real_production_control.py status --scope base
python tools\run_with_repo_paths.py 02_methods\dsbm\dsbm_real_production_control.py collect-base

# Run these only when the base collection report requires the Q=21-25 extension.
python tools\run_with_repo_paths.py 02_methods\dsbm\dsbm_real_production_control.py prepare-extension
$env:DSBM_METHOD_ROOT = '03_experiments/phase2_dsbm_real_q21_q25_extension'
$env:DSBM_Q_TASK_PATH = '03_experiments/phase2_dsbm_real_q21_q25_extension/configs/dsbm_real_q21_q25_tasks.csv'
foreach ($TaskIndex in 1..25) {
    python tools\run_with_repo_paths.py 02_methods\dsbm\dsbm_real_production_control.py task-complete --scope extension --task-index $TaskIndex
    if ($LASTEXITCODE -ne 0) {
        Rscript --vanilla 02_methods/dsbm/dsbm_binary_stability_pilot.R run-q-task --task-index $TaskIndex --nb-cores 1
    }
}
python tools\run_with_repo_paths.py 02_methods\dsbm\dsbm_real_production_control.py status --scope extension
python tools\run_with_repo_paths.py 02_methods\dsbm\dsbm_real_production_control.py collect-final
Remove-Item Env:DSBM_N_NODES,Env:DSBM_T_WEEKS,Env:DSBM_METHOD_ROOT,Env:DSBM_Q_TASK_PATH
```

For scheduler workers, call `task-complete` first and run R only when no reusable PASS
result exists. After `collect-base`, skip the extension block when the report says no
extension is required and call `collect-final` directly.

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
# Independent comparison after a fresh run:
python tools\verify_release_evidence.py --actual-root D:\erp-reproduction\reference-shaped-outputs
python tools\run_with_repo_paths.py 03_evaluation\evaluator_v9_C3_C7\test_c7_event_f1_v9_FF.py
python tools\generate_manifest.py
```

Without `--actual-root`, the first command is explicitly a packaged-reference
self-check: it validates SHA-256 integrity of aggregate sources and exact cell-level
equality inside the release package, not a fresh refit. Supplying `--actual-root`
compares newly generated candidate CSVs with the frozen reference exports.
