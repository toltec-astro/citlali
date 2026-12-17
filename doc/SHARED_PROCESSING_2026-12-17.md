# Shared processing development candidate · 17 December 2026

## Tier 2 work order

Grant requested common PCA, source protection and FRUIT for native POINT,
BEAM and SCIENCE. Codex continues the clean shared development branch from
69a230a8f74e250fa22328201cf7b90cc91b0e5a, the build qualified in Unity
job 3297286. Grant authorized local tests and builds. Grant runs science
comparisons and Unity jobs and decides integration. Engineering Governance,
Timestream Successor Governance and Review and Conformance apply as in
[the original work order](SHARED_REDUCTION_2026-12-16.md).

Move the three operations into their existing owners. Keep parameter choices,
native support and map products distinct. Do not change the data selection,
clock, source radius, interpolation method, map estimator or controller stops.
Preserve observed ALS for weighted feeds and masked orthogonal projection
for the detector experiment. Reassess on an unexpressible scientific policy,
unbounded storage, lost provenance or changed controls. Exercise moving
sources in both directions, gaps, excluded payloads, kernel transfer, exact
operand reuse and a direct projection oracle. Check the incremental Spack
CLI, enabled CTest suite, baseline tooling, config audit and packet binding.
Exact revision review and matched observations remain open.

## Processing authority

A difference in input representation ends at the adapter. Add a new common
operation in the existing pipeline library, give each affected route a test,
and add those cases to the shared qualification tool. Mode choices should be
arguments to that operation. Keep control-only paths out of native campaigns.

* [Source disks](../include/citlali/core/pipeline/source_disks.h) accept
  source-relative AltAz offsets from the network-time AST schedule. The
  POINT and SCIENCE noise masks protect the boundary as before. BEAM uses
  the open 15 arcsec disks around the fitted and registered positions when
  present. A lack of off-source training support does not by itself veto a
  sky sample. The paired RTC guard still needs x and r evidence.
* [PTC](../src/citlali/core/pipeline/timestream_ptc_numerics.cpp) owns
  centering, masked covariance, basis learning, projection and response.
  POINT and SCIENCE retain reference-noise whitening and observed ALS.
  The source mask determines reference and remaining noise. POINT retains
  its 200-update limit. BEAM groups correlated channels within one network
  before the common solve. Its fixed-rank covariance policy leaves
  protected entries out of projection, gives unsupported off-diagonal
  pairs zero covariance and applies the same basis to the kernel. At
  complete equal-weight support the policies should agree. With holes
  they need not agree. No missing values become valid measurements.
  BEAM now uses the common Eigen eigensolver instead of Spectra. Compare
  projected signals and kernels, since basis signs are arbitrary. Tied
  eigenvalues at the cutoff and rounding near thresholds warrant attention.
* [FRUIT](../include/citlali/core/pipeline/fruit_transfer.h) owns exact
  subtraction and restoration on surviving support. Its [pass budget](../include/citlali/core/pipeline/fruit_pass.h)
  counts M0 once. BEAM projects the selected model only once and carries
  the actual operand across the notch and PCA stages. It retains at most
  two additional double planes per concurrent measurement scan, or
  16 bytes per sample per detector for signal plus kernel. Release is
  scoped to that scan. Check peak RSS and elapsed time on Unity.
  Model selection, interpolation, stopping evidence, output units and
  map products stay mode-specific. The common SCIENCE pass can consume
  a supplied model. No new SCIENCE coadd feedback is enabled.

## Qualification boundary

Retain the Unity build of the parent as the control. Compare the shared
projection against both a direct covariance oracle and the historical
cleaner on synthetic identical samples. Verify stale and foreign feedback,
flag changes, kernel transfer, both slew directions, noncoincident network
times and gaps. For matched observations hold V3 input, POINT tables,
masks, cuts and iteration budget fixed. Review disagreement by network
in timestamps, support, recovered source counts, position, widths and
flux scale before attributing any gain to processing. These software
checks alone confer no release or integration approval.

## Scan-parallel BEAM follow-up · 17 December 2026

Tier 2 performance work on clean parent 273ef58a6, same execution owners and
authorities as above. Earlier 16-thread Unity profiles (137217 and 137389,
build run-e83e89ab7b65d2a2) spent 39.35 and 36.00 minutes respectively
in cleaning. That includes model projection, spectral filtering, PCA,
weighting and statistics. It does not identify any one operation as the
cause. In both cases cleaning jumped from under 27 seconds at M0 to over
530 seconds per measurement pass. Filtering after model subtraction held
a single pass-wide lock throughout the spectral analysis of each scan.

* In native detector BEAM each scan owns its samples, kernel, flags,
  calibration and filter coefficients. Verify scan slots before dispatch.
  RTCProc retains the locks on its scan-keyed summaries and operator lists.
  Independent scans may perform their spectral work concurrently on Eigen's
  default FFT backend. Keep the old exclusion for legacy inputs and FFTW
  or MKL planners. Reuse FFT plans within a single line audit, never across
  workers. Preserve contiguous runs, sample rates, all detectors, fixed
  filters, dynamic line selection and edge guards.
* Frozen detector maps retain their current model and map weights. Both
  convergence consumers skip them, so release only their redundant previous
  snapshots. Keep the complete cleaning population, including detectors
  whose output maps froze. Removing them from a group changes its PCA.
* Compare the six independent line injections serially and concurrently.
  Require the same selected filters, signal, kernel, flags and weights.
  Also check scan ownership, live frozen models, distinct network phases,
  gap and projection controls, and the other modes in the common build.
  No speed threshold on shared test hosts.
* Read beammap.ptc.line_audit in citlali_profile.ecsv as wall seconds with
  at least one scan auditing. The worker_s context sums overlapping elapsed
  intervals, not CPU seconds. Divide worker_s by the active wall seconds
  to estimate mean concurrency during the audit. The audit is nested in
  beammap.ptc.cleaning. Do not sum the two. The separate
  beammap.iteration.prepare includes buffer copies and gate setup.
  Check total time, peak memory and output agreement at fixed workers
  and identical inputs before adoption. Review any difference in applied
  filters, support or detector products. Timing alone cannot qualify them.
