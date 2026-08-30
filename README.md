# Temporal Community Detection ERP Repository

## Purpose

This repository contains the code, configuration, environment records, and small
aggregated CSV outputs needed to understand and reproduce the temporal retail
co-purchase network workflow. This README is a directory and data-location guide.

Raw Dunnhumby transactions and large generated working files are not stored in the
repository.

## Repository layout

```text
.
|-- 01_data_preparation/   Raw-data checks and synthetic/real input builders
|-- 02_methods/            Louvain, Mucha, and dSBM implementations
|-- 03_evaluation/         Common lineage and event evaluator
|-- 04_experiments/        Analysis and comparison scripts
|-- 05_reference_outputs/  Small aggregated CSV outputs by analysis track
|-- config/                Frozen analysis settings
|-- data/                  Data-access and local-placement instructions
|-- docs/                  End-to-end commands and file-flow documentation
|-- environment/           Python, R, MATLAB, and CSF environment records
|-- manifests/             Script, input, output, and stored-file indexes
`-- tools/                 Repository helper scripts
```

## Data locations

### Raw retail data

The empirical analysis uses Dunnhumby's *Let's Get Sort-of-Real* full dataset. The
provider distributes it as nine compressed parts. Keep the archives in a directory
outside this repository and pass that directory to the preparation scripts with
`--zip-dir`.

See `data/README.md` for:

- the source-data location;
- required input fields;
- expected archive and week counts;
- audited row exclusions and category universe; and
- example raw-data, graph-output, and audit-output locations.

No raw transactions, customer-level data, basket-level data, weekly edge lists, or
other restricted derivatives are committed here.

### Generated working data

Generated inputs, memberships, model fits, and evaluation outputs are written to
user-supplied working directories. Their locations are set by command-line arguments
or the relevant control script.

| Data group | Builder or route | Main output |
|---|---|---|
| Raw-data audit | `01_data_preparation/dunnhumby_real_zip_preflight.py` | Archive, field, and week audit files |
| Real weekly networks | `01_data_preparation/build_real_weekly_copurchase_graphs.py` | Weekly binary and cosine-weighted graphs plus audit summaries |
| Synthetic benchmark | `01_data_preparation/phase1_synthesis_data_F.py` | Synthetic temporal graphs and planted memberships/events |
| Synthetic scenario manifest | `01_data_preparation/phase2_step01_protocol_manifest.py` | Validated 180-scenario manifest consumed by both input builders |
| Synthetic binary inputs | `01_data_preparation/phase2_step09_build_binary_inputs.py` | Binary method-input files |
| Synthetic weighted inputs | `01_data_preparation/phase2_step13_build_weighted_inputs.py` | Weighted method-input files |
| Method outputs | `02_methods/` | Louvain, Mucha, and dSBM memberships or fit summaries |
| Evaluation outputs | `03_evaluation/` | Correspondence, lineage, episode, and Event-F1 files |
| Analysis outputs | `04_experiments/` | Held-out and real-network summary files |

The complete script-to-input/output index is
`manifests/script_output_map.csv`. Exact command forms and expected output locations
are documented in `docs/END_TO_END.md`.

### Committed CSV outputs

Small, non-row-level CSV files are stored under `05_reference_outputs/`:

```text
05_reference_outputs/
|-- heldout_binary/        Binary held-out summary tables
|-- heldout_weighted/      Weighted held-out summary tables
|-- real_network/          Real-network structure and diagnostic tables
|-- threshold_sweep/       Threshold-profile and audit tables
`-- core_claim_sources/    Aggregated analysis-source CSVs
```

| Folder | File structure |
|---|---|
| `heldout_binary/` | One row per method with event precision, recall, Event-F1, interval, and episode-inflation fields |
| `heldout_weighted/` | One row per method with event and partition-recovery fields |
| `real_network/` | Method summaries, dSBM run selections, candidate-rate tables, and week-level network diagnostics |
| `threshold_sweep/` | Rows organised by representation/profile or audit item across stored threshold values |
| `core_claim_sources/` | Aggregated scenario-, condition-, event-type-, method-, hierarchy-, case-, week-, or runtime-level records |

Use `manifests/reference_outputs.csv` to locate the stored table-style CSVs and
`manifests/core_claim_coverage.csv` to locate the aggregated source CSVs.

## Code locations

### Data preparation

- `01_data_preparation/dunnhumby_real_zip_preflight.py`: checks the nine provider
  archives before graph construction.
- `01_data_preparation/build_real_weekly_copurchase_graphs.py`: builds the weekly real
  binary and weighted networks.
- `01_data_preparation/phase1_synthesis_data_F.py`: generates synthetic temporal
  networks and ground truth.
- `01_data_preparation/phase2_step01_protocol_manifest.py`: validates the generated
  scenario index and creates the shared Phase 2 scenario manifest.
- `01_data_preparation/phase2_step09_build_binary_inputs.py`: assembles synthetic
  binary inputs.
- `01_data_preparation/phase2_step13_build_weighted_inputs.py`: assembles synthetic
  weighted inputs.

### Community-detection methods

```text
02_methods/
|-- louvain/   Python scripts for binary and weighted slice-by-slice Louvain
|-- mucha/     Python control scripts and MATLAB GenLouvain task files
`-- dsbm/      Python control scripts and R/dynsbm fitting code
```

### Evaluation and analysis

- `03_evaluation/evaluator_v9_C3_C7/` contains the shared correspondence, lineage,
  episode, and Event-F1 evaluator.
- `04_experiments/` contains held-out, weighted, real-network, and supporting analysis
  scripts that consume method outputs.
- `config/frozen_analysis.yaml` contains the settings used by the preparation,
  fitting, and evaluation routes.

## Reproduction files

| Need | Location |
|---|---|
| Data access and raw-data layout | `data/README.md` |
| End-to-end commands and output locations | `docs/END_TO_END.md` |
| Script, input, configuration, and output map | `manifests/script_output_map.csv` |
| Stored table-output index | `manifests/reference_outputs.csv` |
| Stored aggregate-source index | `manifests/core_claim_coverage.csv` |
| Event and node-churn field specification | `manifests/event_node_churn_specification.csv` |
| Python package record | `environment/python_requirements.txt` |
| R session record | `environment/r_session_info.txt` |
| MATLAB toolbox record | `environment/matlab_toolboxes.txt` |
| CSF module record | `environment/csf_modules.txt` |

## File formats

- `.py`: data preparation, orchestration, evaluation, and analysis
- `.R`: dSBM fitting
- `.m`: Mucha/GenLouvain tasks
- `.yaml`: frozen configuration
- `.csv`: manifests and small aggregated outputs
- `.md` and `.txt`: instructions and environment records
