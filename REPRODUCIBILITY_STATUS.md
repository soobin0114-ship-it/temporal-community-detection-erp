# Reproducibility status

This is the single release-identity record for the Technical Appendix and repository.

## Stable identifiers

- Repository URL: https://github.com/soobin0114-ship-it/temporal-community-detection-erp
- Release status: public release
- Release date: 2026-08-29
- Visibility checked: public on 2026-08-29
- Fixed ERP PDF: `BM-14213617-ERP_DATA72000_Final.pdf`
- Fixed ERP PDF SHA-256: `518535f47bb4db2af1c59e5e117293331bc3c88bdd8ad2847b81ba7be358d7a1`
- (post-tag correction recorded on the default branch; tag v1.0.3 is unchanged)
- Examiner-facing release tag: `v1.0.3`
- Commit resolved by that tag: `2b6183ae6ccaa881667f73552b81b392f16f9e4c`; confirm with `git rev-parse v1.0.3^{}`

The default branch contains post-tag portability corrections to missing modules,
curated paths and the manifest hand-off. They do not move or redefine the v1.0.3
examiner snapshot. Its 76/76 validation transcript below remains a statement about
that tag, while the default-branch manifest describes the current corrected tree.

No checksum is claimed for GitHub-generated source archives. Use
`manifests/MANIFEST.sha256` and `tools/verify_release_evidence.py` to verify the tagged
tree.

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

## Final validation transcript

Validation performed on the tree published under tag `v1.0.3`:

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

Tag `v1.0.3` is the authoritative release snapshot. Its resolved commit is recorded
outside the tagged tree.
