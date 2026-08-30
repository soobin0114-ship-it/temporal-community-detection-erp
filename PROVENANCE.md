# Provenance

This repository is the curated reproducibility release for the ERP report
*Comparing Community Detection Methods in Temporal Retail Co-Purchase Network*.

The release was audited against the fixed submitted report
`BM-14213617-ERP_DATA72000_Final.pdf` (SHA-256
`518535f47bb4db2af1c59e5e117293331bc3c88bdd8ad2847b81ba7be358d7a1`),
the project code tree, the CSF execution packages, and the archived project input bundle.
Only code, configuration, procedural documentation, and small reference outputs are
included. No raw or derived Dunnhumby transaction data are included.

(post-tag correction recorded on the default branch; tag v1.0.3 is unchanged)

The default branch additionally restores release-curation omissions needed to follow
the documented execution routes: the scenario-manifest stage, the real dSBM analysis
module, the real Mucha task worker, and paths updated for the curated directory layout.
These are portability corrections only; the frozen settings, submitted results,
report identity and examiner-facing v1.0.3 tag are unchanged.

The synthetic and real-data analyses were executed before this release was assembled.
The packaging step did not refit models, reselect parameters, or generate new research
claims. Reference CSV files are exact exports of the reported tables and are provided
for deterministic release checking.

Release status: public release. Release date: 2026-08-29. The repository is publicly
reachable at https://github.com/soobin0114-ship-it/temporal-community-detection-erp.
The examiner-facing release tag is `v1.0.3`, which resolves to commit
`2b6183ae6ccaa881667f73552b81b392f16f9e4c`. The identifier is recorded on the
default branch, in the GitHub Release notes and in the submitted Technical Appendix;
it is deliberately not written into the tagged tree, because a commit cannot contain
its own identifier. Confirm it with `git rev-parse v1.0.3^{}`.

Release history: tag `v1.0.2` was created and subsequently re-pointed while provenance
placeholders were being completed. It is superseded and must not be used for
examination. `v1.0.3` is the authoritative snapshot and has not been moved.

GitHub-generated source archives are not byte-reproducible, so no checksum is claimed
for the auto-generated ZIP. Integrity is established instead by
`manifests/MANIFEST.sha256` and `tools/verify_release_evidence.py`.

The fixed report separately records the execution-time evidence archive
`appendix_evidence_bundle_20260809.zip` with SHA-256
`2ab0d49db65cfc53ae2304cc8160421c8833702f96009c81a50a4ade686b3ba9`.
That historical archive was not found in the current local release tree and must not be
silently relabelled as the later packaging file `CSF_appendix_evidence_upload_20260809.zip`.
The latter has SHA-256
`e9d7a9012f830db1a5a9fd19a63c6fd0e5bd8628d479b3a0df806eef729c2f28`.
