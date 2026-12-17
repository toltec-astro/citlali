# Detector BEAM map population · 2026-12-17

## Preflight

Grant owns builds, tests, benchmarks and adoption. Tier 2 development,
one bounded work item on clean codex/beam-baseline-20261217 in
~/.codex/worktrees/beam-baseline-20261217/citlali-refactor. Development
parent 04cf41c8c22d5b4980c816eec8fc788e6ab13876, no integration change.
Engineering Governance, Timestream Successor Governance and Review and
Conformance were read. REFACTOR_STATUS and BEAM_OUTPUT_2026-12-17 record
the decision and the 551.4 s map population measurement in 3308923.
SCIENTIFIC_CONVENTIONS, ADR 0018, ADR 0025 and the existing ordinary
Stokes-I map contract govern native support, shared math and validity.

The BEAM driver owns the per-pass thread budget and timing record. The
shared naive mapmaker owns projection, accumulation, sparse conversion,
preflight and ordered merge. Keep all scan and detector identities, signed
signal, weight, coverage seconds, kernel, frozen maps and sample order.
Do not parallelize publication, change fits, modify solver settings or
activate experimental weighting. No new products, installs or Unity writes.
Scope includes those headers, the native pixel fixture, shared test list
and the decision notes. Stop on shared writable slots, partial commits,
wrong pixels or masks, product differences, memory or timing regressions.

Grant's focused gate uses the shared Spack qualification and native
moving-pointing fixture. Broader CTest including SCIENCE map truth and
JINC, baseline tools, config preflight, matched 137758 Unity replay,
independent exact-revision review and adoption remain pending.

## Development baseline after Grant's rescore

Grant authorized the saved-table rule from job 3308923 for job 3318302.
The original exact comparison failed and remains unchanged. The separate
rescore passed on all 6,022 identities. Only map_rms and map_sig2noise
were allowed up to eight binary64 steps. Each changed in 31 rows, with
maxima of eight and four steps respectively. All other QC fields and
the recorded map, APT data, native crossings, convergence, saved sample
and statistics hashes agreed. Acceptance was 3071 / 1017 / 834.
The two APT manifest digests are distinct. The products compared here
are the scientific payloads.

The qualified source was e62e686ce1cf8907d60ff5ff59727842f8677898,
job 3318301, followed by the serial then parallel pair on toltec-cpu002.
Evidence is in beam_map_137758/run-417ef6b5374f761d6a1327733384ece14b12760e460a46dc7edbdfeb01824450,
including comparison.json and the separate qc-rescore result.
Map population took 564.03 and 182.51 seconds. Total CLI elapsed time
fell from 1692.74 to 1350.14 seconds. Peak RSS rose from 54.03 to 54.67 GiB.

With the override unset, native naive detector maps can use the configured
OpenMP worker budget. Serial runtimes and single-thread jobs retain one
worker. The existing per-scan safety checks and ordered merge are unchanged.
Use CITLALI_BEAM_MAP_WORK=serial for the control. Both sides of the separate
interpolation trial remain pinned to serial. No weighting change here.

This Tier 2 follow-up continues the same clean development worktree and
governance. Grant owns execution. The existing both-slew test covers the
parallel path. The new default-selection cases, rebuild, shared checks,
broader gates and independent review remain pending for the new commit.
No production activation, integration or push.

## Original trial and review

Leave CITLALI_BEAM_MAP_WORK unset by default. In the --beam-v3 paired
experiment use serial and parallel with identical 16-thread omp runtime
settings. The budget applies to the inner phases only. Report one record
per pass with completed scans, concurrent dispatch count, peak active
blocks and elapsed times. Gather includes native projection. Sparse includes
conversion. Check includes merge lock wait. Merge is serial. The enclosing
populate timer also includes allocation, teardown and loop overhead.

The consumer uses the same network-specific BeamNativeSupport detector
pointing in both arms. The ordered scan loop passes a stack-owned work
record to the existing naive primitive. Only a bijection from detector
columns to map slots can use multiple workers. Noise, shared contribution
records, SCIENCE products and overlapping slots retain serial dispatch.
Reuse utils::parallel_for with disjoint blocks. Join and propagate errors
in index order before modifying the destination maps. Require the moving
two-network forward/reverse BeamNativeTime tests, including the shifted
sample, gap, repeated additions, frozen map, duplicate destination and
overflow cases. Do not change native sample support or the pointing prior.

For 137758 require matching FITS data and axes, APT, fit QC, detector
decisions, statistics, native crossing data and convergence. Preserve exact
failures for inspection. No tolerance carried over from job 3308923.
Compare the protected historical arm separately because its PCA solver
was full. Verify actual concurrency and compare time and RSS on the same
node. The owner packet uses campaign/beam-map-137758 in the refactor
beammaps project and the locked incremental Spack builder. Runtime evidence
is pending. No push or production qualification.
