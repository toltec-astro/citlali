# Scan diagnostics and product indexing · 2026-12-17

Grant owns execution. This Tier 2 output-only candidate starts on clean
`codex/beam-output-20261217` in the corresponding Citlali worktree at
`56ec94cc0543652521e36e8e8da113fba8e34836`. Engineering Governance,
Timestream Successor Governance and Review and Conformance were read.
The current status, ADR 0018, ADR 0024 and validation/product_contracts.json
govern. Preserve the common operation ownership in ADR 0025 on the separate
protection trial. No change to input authority, sample identity, pointing,
learning, masks, PCA, weights, maps, product units or checkpoint semantics.
Do not move the two pinned launch branches or adopt either pending trial.

In 137758 job 3299724 the first RTC pass took 229 s, with 199 ordered
diagnostic writes spanning 228 s. The different source-aware pass took
12 s without those writes. Final PTC diagnostics took 99 s. Index plus
checkpoint took 202 s. Separate these timers and test both costs.

The observation output policy owns optional per-scan RTC and PTC NetCDF
files for BEAM, POINT and SCIENCE. The index writer owns checksums and
ordered publication. Preserve native-only restrictions, failure propagation,
compact exclusions, detector statistics, fit evidence, configured crossing
samples, map-level summaries, noise members and provenance. Reassess on
any changed scientific decisions, missing required products, stale cached
scan state, altered digests, changed native support or excessive memory use.
Focused shared CLI tests and matched Unity Spack replays are owner-run.
Broader CTest, baseline tools, config preflight and independent exact-SHA
review remain separate gates. No integration, release, push or cleanup.

## Development adoption · 2026-12-17

Grant selected the defaults from `7d1338c62878c5d04634c470960839c862dfa6cb`
for `codex/beam-baseline-20261217` on top of `2a22d7467b36cbd58299fa13165529a8c0fcc463`.
The original output work order above describes the isolated experiment.
The new development candidate keeps explicit source protection and N+4,
with full variance weighting. No change to pointing, masks, calibration,
gridding, sample ordering or persistent required products in this increment.

Build 3308922 qualified 57 shared checks. In 3308923 all three individual
reductions returned zero. CLI times were 2264.9, 1851.9 and 1611.7 seconds
respectively. Indexing alone took 217.0, 212.7 and 92.5 seconds. Cleaning
also varied across runs. Treat the 28.8% observed wall-time reduction as
a single ordered comparison. The benchmark ran without explicit protection.

The exact report failed after recording matching FITS data and axes, APT
data, statistics, detector decisions, native samples and convergence.
The exceptions were map_rms and map_sig2noise in the QC table. Preserve the
original failure and compare the three collected 6022-row tables separately.
For this job alone, allow up to eight representable binary64 steps for
same-sign finite normal values of those two fields. Sixteen-digit decimal
output can change by several binary64 steps in its final printed digit.
Keep every other field, row identity, flags and the recorded product hashes
exact. No global tolerance. The Mac rescore relies on the recorded Unity
hashes for the remote products and checks local QC data against those hashes.
Grant's qc-rescore-arhnp39i passed. Of 6022 rows the quiet arm had 22 RMS
and 19 S/N changes, maxima 5 and 7 steps. The indexed arm had 35 and 32,
maxima 5 and 6 steps. Source ff23db4132ac0af9f204bcf48bb307769907171a9e7ab062614b980211a5c8cf.
The original exact failure remains recorded. Combined incremental Spack build, shared tests,
matched replay, independent review and release qualification remain pending.

## Serial baseline and [parallel trial](BEAM_MAP_PARALLEL_2026-12-17.md)

In the indexed profile, map population accounted for 551.4 seconds across
five passes. Naive unpolarized detector maps use the shared projection loop
in `naive_mm.h`. The detector route visits scans in order and builds and
merges sparse updates serially. Map normalization already uses the parallel
policy. First profile pointing, accumulation, sparse conversion and commit.
A future parallel implementation should prove unique output slots, retain
scan and sample order per detector, avoid shared mutable diagnostic records,
preflight all updates before publication and preserve the shared path for
overlapping destinations. Verify native gaps, forward and reverse slews,
frozen maps and all products at one and multiple workers. Keep Ceres fits
serial until their earlier parallel allocator and covariance issues are resolved.

## Operation

For the common observation writer, leave `CITLALI_SCAN_DIAGNOSTICS` unset
or use `off`. Select `rtc`, `ptc` or `all` explicitly for a diagnostic run.
Run legacy validation profiles requiring both sidecars with `all`. The
existing native-required restriction and OOF behavior are unchanged.
Verbose logging and explicit science TOD selection are independent.
The effective choice is in the timestream provenance. Standalone POINT
uses its own compact publication path without this writer or index.

The index still reads and hashes every immutable file. Parallel runtimes
use up to eight readers within the configured thread budget, serial runtimes
use one. Set `CITLALI_INDEX_SERIAL=1` to force one. YAML is emitted in
canonical order, after worker errors have propagated. Preserve live file
exclusions, child and opaque bundle bindings and atomic index replacement.

## Matched comparison

Use the same qualified CLI with `--beam-v3`, the 137758 saved packet
ledger, two POINT brackets, +16.384 ms native lookup, N+4, and five naive
passes. Run both sidecars with serial indexing, default off with serial
indexing, then both defaults. Each arm writes to a fresh directory.
Require BeamNativeTime forward/reverse slew and BeamNativePrior forward/reverse
locator cases in the shared qualification. Compare saved occurrences, times,
pointing and data through the selected detector TOD, along with detector
tables, maps and convergence. Verify index digests independently. Record
elapsed CLI time, peak memory, first RTC pass, final PTC diagnostics,
indexing and checkpoint time. Timings are single ordered runs on one host.
