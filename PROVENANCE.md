# Provenance

This repository is the curated reproducibility release for the ERP report
*Comparison of Temporal Community Detection Methods in Dynamic Cross-Selling Networks*.

The release was audited against the fixed submitted report
`BM-14213617-ERP_DATA72000_F.pdf` (SHA-256
`affd72aeaee0e0dccaeF62af20e2163778bd7d175732deddd4b94757f6b73c80`),
the project code tree, the CSF execution packages, and the archived project input bundle.
Only code, configuration, procedural documentation, and small reference outputs are
included. No raw or derived Dunnhumby transaction data are included.

The synthetic and real-data analyses were executed before this release was assembled.
The packaging step did not refit models, reselect parameters, or generate new research
claims. Reference CSV files are exact exports of the reported tables and are provided
for deterministic release checking.

Release status: public release. Release date: 2026-08-21. The repository is publicly
reachable at https://github.com/soobin0114-ship-it/temporal-community-detection-erp.
The examiner-facing release tag is `v1.0.1`; its resolved commit, tagged source-ZIP
checksum, manifest result and clean-clone result are recorded together in
`REPRODUCIBILITY_STATUS.md`.

Tag `v1.0.1` resolves to commit
`fffc9c43587e63404c94d617cef84ed9a6bc2802`. The downloaded archive
`temporal-community-detection-erp-1.0.1.zip` has SHA-256
`2841a25478652fa1ff5b6eb40dfdf00bef0e6f18efaf72de2c8dd5441edec1b6`.

Post-tag validation from a new public clone produced 76/76 manifest entries OK, 12/12
aggregate source hashes PASS, 11/11 exact reference-table comparisons PASS and 14/14
C7 evaluator cases PASS. The clean-clone validation result was PASS.

The fixed report separately records the execution-time evidence archive
`appendix_evidence_bundle_20260809.zip` with SHA-256
`2ab0d49db65cfc53ae2304cc8160421c8833702f96009c81a50a4ade686b3ba9`.
That historical archive was not found in the current local release tree and must not be
silently relabelled as the later packaging file `CSF_appendix_evidence_upload_20260809.zip`.
The latter has SHA-256
`e9d7a9012f830db1a5a9fd19a63c6fd0e5bd8628d479b3a0df806eef729c2f28`.
