# Comparing Community Detection Methods in Temporal Retail Co-Purchase Network

## Overview

This is the reproducibility repository accompanying the ERP report. It provides the
frozen configuration, the core data-preparation and method code, the common evaluator,
selected orchestration scripts, small reference outputs, and a deterministic release
checker. The Technical Appendix is the formal procedural specification; this README is
the execution entry point.

Repository URL: https://github.com/soobin0114-ship-it/temporal-community-detection-erp

## What is included and not included

Included: original project code required to identify the reported execution paths,
frozen settings, environment records, script-to-output mapping, selected reported
reference tables, provenance records, and the reference-output checker.

Not included: Dunnhumby raw files, row-level or basket-level derivatives, large weekly
edge lists, model-fit bodies, scheduler logs, credentials, personal absolute paths,
GenLouvain source, compiled MEX files, or a licence grant for third-party software.

## Data access

Obtain Dunnhumby's **Let's Get Sort-of-Real** full nine-part dataset directly from
https://www.dunnhumby.com/source-files/. Follow `data/README.md`. The release expects
117 fiscal weeks and a fixed universe of 250 `PROD_CODE_10` categories after the
documented audit; it does not automate redistribution or download.

## Requirements

- Python environment recorded in `environment/python_requirements.txt`.
- R 4.5.0 with dynsbm 0.8 for the dSBM route.
- MATLAB R2024b and GenLouvain 2.2.0 at commit
  `4d7afc15ec6a8c0a5e979611bb383b58e61afe8a` for the Mucha route.
- CPU execution; CSF/Slurm is required only for reproducing the original large-scale
  scheduling pattern.

## Release identity

- Status: **public release**
- Release date: **2026-08-21**
- Public repository: https://github.com/soobin0114-ship-it/temporal-community-detection-erp
- Examiner-facing tag: `v1.0.2`
- Release commit: `007f9f290642b20a7252686b2772c7aa830b064a`
- Tagged source ZIP: `temporal-community-detection-erp-1.0.2.zip`
- Tagged source ZIP SHA-256: `4e9f90ad3f910ab7a72b116e7cbb682c2224266d0e4a69d566b4dd6caa9946b9`
- Fixed ERP PDF used for the release audit: `BM-14213617-ERP_DATA72000_FF.pdf`
- Fixed ERP PDF SHA-256: `ef4c6fcc1cab741ea638b2940f13702373d88dee7a3e14af1af3d0eda026804d`

The tag is the authoritative frozen identifier. The release record also names the
commit resolved by that tag and the checksum of the downloaded tagged source ZIP.

Post-tag validation from a new public clone: manifest 76/76 OK, aggregate source hashes
12/12 PASS, exact reference tables 11/11 PASS and C7 evaluator cases 14/14 PASS.

## Reproduction in six steps

1. **Prepare an isolated environment.** Install the recorded packages and third-party
   components. Save your own Python package list, R `sessionInfo()`, and MATLAB `ver`
   output. Expected time: environment-dependent.
2. **Obtain and audit the data.** Place the nine provider archives outside the
   repository, set `DUNNHUMBY_RAW_DIR`, and run the preflight. Confirm the totals in
   `data/README.md`. Expected time: storage and hardware dependent; the full input is
   approximately 4.3 GB compressed.
3. **Build inputs.** Run the synthetic generator and binary/weighted input builders, or
   build the 117 real weekly graphs. Inputs and outputs are listed in
   `manifests/script_output_map.csv`. Expected time: hardware dependent.
4. **Fit the three methods under the frozen settings.** Use the scripts in
   `02_methods/` and `config/frozen_analysis.yaml`. Do not tune on held-out or real
   outputs. Expected time: CSF/scheduler dependent.
5. **Evaluate and assemble reported outputs.** Apply the common evaluator in
   `03_evaluation/evaluator_v9_C3_C7/`, followed by only the mapped experiment scripts
   in `04_experiments/`. Expected time: scheduler dependent; no portable wall-time is
   asserted because the retained evidence records task counts rather than a complete
   cross-platform timing log.
6. **Verify release outputs.** From the repository root run:

   ```text
   python tools/verify_release_evidence.py
   ```

   Expected time: under one minute on a typical workstation. This validates release
   packaging; it is not a substitute for refitting the stochastic models.

Exact PowerShell and POSIX commands, output locations and stop conditions are in
`docs/END_TO_END.md`. For retained scripts that import modules from another repository
folder, use the cross-platform launcher rather than editing `PYTHONPATH`, for example:

```text
python tools/run_with_repo_paths.py 03_evaluation/evaluator_v9_C3_C7/test_c7_event_f1_v9_FF.py
python tools/run_with_repo_paths.py 01_data_preparation/phase2_step09_build_binary_inputs.py --help
```

## Script-to-output map

`manifests/script_output_map.csv` maps every main Table 1-7 and the headline appendix
tables in F.1-F.5, G.1-G.2, H.1-H.2, and I.1-I.3 to a generating or assembly route.
Derived diagnostics are assigned to their parent route rather than expanded into an
unbounded file catalogue.

## Verifying reference outputs

`manifests/reference_outputs.csv` lists the exact table exports checked cell by cell.
`manifests/core_claim_coverage.csv` extends the audit to the aggregate source files for
Tables 3-7, Figures 4-6 and the principal appendix diagnostics. The release verifier
checks those files by SHA-256 and then executes the cell-level table comparison. This
is an integrity and coverage test of the packaged evidence; it is not a claim that a
new stochastic refit will be bit-identical.

## Repository release and provenance

The repository is a public release dated 2026-08-21. Tag `v1.0.2`, its resolved commit,
the tagged source-ZIP SHA-256 and the validation transcript are controlled in
`REPRODUCIBILITY_STATUS.md`. The release process regenerates
`manifests/MANIFEST.sha256`, runs the privacy scan, performs clean-clone checks and runs
`python tools/verify_release_evidence.py`. See `PROVENANCE.md`.

The final manifest check is:

```text
python tools/generate_manifest.py
sha256sum -c manifests/MANIFEST.sha256
```

The generator writes LF line endings on every platform so the second command is
portable to GNU `sha256sum` on GitHub/Linux and Git Bash on Windows.

## Python and bootstrap record

The canonical analysis and reproduction interpreter recorded in the fixed ERP PDF is
Python 3.12.7, with NetworkX 3.3. Python 3.13.2 was an earlier packaging-only capture
and is not an analysis runtime. A compatible Python 3.12 patch release may run the
portable integrity checks, but it does not define a second research environment. See
`environment/python_requirements.txt` and `REPRODUCIBILITY_STATUS.md`.

All executable inference code, frozen configuration and final report documentation
record 5,000 bootstrap resamples (seed 20260802; event-type seed 20260803). This is the
single analysis and reproduction setting used throughout the release.

## Table 54 hierarchy-level verification

Table 54 reports hierarchy-purity values for `PROD_CODE_20`, `PROD_CODE_30` and
`PROD_CODE_40`. After report rounding, all values map to the corresponding columns in
`05_reference_outputs/core_claim_sources/method_size_weighted_hierarchy_purity.csv`.
The size-weighted ordering Mucha > dSBM-ICL > Louvain is consistent across all three
hierarchy levels; the unweighted ordering varies by level.

## Known limitations

- Raw and derived restricted data are absent, so the empirical route requires separate
  provider access.
- The full synthetic and empirical model-fitting pipeline was not re-executed while
  packaging this release.
- Historical scripts retain some CSF-oriented defaults; the release interface is the
  documented CLI/config path, not a personal absolute path.
- GenLouvain/MATLAB and dynsbm/R results can be sensitive to version, compiler, and
  optimiser details; compare against the supplied references and record deviations.
- Real-network lifecycle candidates are descriptive and have no ground-truth labels.

## AI-assisted work

The required AI-use disclosure is provided in the submitted ERP report and is not
duplicated here. AI assistance was used to organise this release and improve procedural
documentation. No model was refit and no new numerical research result was introduced
during packaging; the reported values were exported from, and checked against, the
final report.

## Citation and contact

Use the citation details in the submitted ERP report. Dataset-access questions should
be directed to Dunnhumby through its Source Files page. Repository release contact is
the owner of the GitHub account shown in the repository URL.
