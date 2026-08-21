# Reproducibility status

This is the single release-identity record for the Technical Appendix and repository.

## Stable identifiers

- Repository URL: https://github.com/soobin0114-ship-it/temporal-community-detection-erp
- Release status: public release
- Release date: 2026-08-21
- Visibility checked: public on 2026-08-21
- Fixed ERP PDF SHA-256: `affd72aeaee0e0dccaeF62af20e2163778bd7d175732deddd4b94757f6b73c80`
- Examiner-facing release tag: `v1.0.1`
- Commit resolved by that tag: `fffc9c43587e63404c94d617cef84ed9a6bc2802`
- GitHub-generated source ZIP filename: `temporal-community-detection-erp-1.0.1.zip`
- GitHub-generated source ZIP SHA-256: `2841a25478652fa1ff5b6eb40dfdf00bef0e6f18efaf72de2c8dd5441edec1b6`

Do not substitute the checksum of a historical CSF evidence archive for the tagged
GitHub source archive.

## Historical evidence archives

| Role | Filename | SHA-256 | Availability in current tree |
|---|---|---|---|
| Execution-time archive recorded in the fixed ERP PDF | `appendix_evidence_bundle_20260809.zip` | `2ab0d49db65cfc53ae2304cc8160421c8833702f96009c81a50a4ade686b3ba9` | Not found locally |
| Later packaging source located in the project tree | `CSF_appendix_evidence_upload_20260809.zip` | `e9d7a9012f830db1a5a9fd19a63c6fd0e5bd8628d479b3a0df806eef729c2f28` | Present outside repository |

These are different artefacts and are intentionally not described as interchangeable.

## Environment and inference record

| Purpose | Recorded value | Status |
|---|---|---|
| Canonical analysis and reproduction interpreter | Python 3.12.7; NetworkX 3.3 | Fixed ERP Appendix K.2 |
| Earlier packaging-only interpreter | Python 3.13.2 | Superseded; not the analysis runtime |
| Portable integrity-check compatibility | Python 3.12.x | Does not define a second research environment |
| Bootstrap resamples | 5,000 | Executable scripts and detailed Appendix D.6/F.6 |
| Bootstrap seeds | 20260802; event type 20260803 | Executable scripts and detailed appendix |

All executable code, frozen configuration and final report documentation specify 5,000
bootstrap resamples. This is the release's single recorded and verifiable setting.

## Table 54 hierarchy-level verification

The displayed Table 54 values match the `PROD_CODE_40` columns in
`05_reference_outputs/core_claim_sources/method_size_weighted_hierarchy_purity.csv`:
Louvain 0.920/0.344/0.322, Mucha 0.945/0.879 and dSBM-ICL 0.617/0.497 after the report's
rounding. They do not match the `PROD_CODE_20` or `PROD_CODE_30` columns. Accordingly,
the correct hierarchy label is `PROD_CODE_40`; no numerical value is changed.

## Final validation transcript

Post-tag validation from a new public clone on 2026-08-21:

- tag resolved to commit `fffc9c43587e63404c94d617cef84ed9a6bc2802`
- `sha256sum -c manifests/MANIFEST.sha256`: 76/76 OK
- aggregate claim-source hashes: 12/12 PASS
- exact reference-table comparisons: 11/11 PASS
- C7 evaluator cases: 14/14 PASS
- public tag clean-clone validation: PASS

Commands:

```text
python --version
python tools/verify_release_evidence.py
python tools/run_with_repo_paths.py 03_evaluation/evaluator_v9_C3_C7/test_c7_event_f1_v9_FF.py
python tools/generate_manifest.py
git status --short
git rev-parse HEAD
```

The metadata commit on `main` records the immutable tag target and archive checksum;
tag `v1.0.1` remains the authoritative release snapshot.
