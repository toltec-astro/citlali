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
