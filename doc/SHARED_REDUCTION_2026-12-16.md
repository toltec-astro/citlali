# Shared reduction candidate · 2026-12-16

## Development work order and preflight

Grant Wilson requested one current code base for POINT, BEAM and SCIENCE and
authorized local builds and tests. Codex owns preparation of this Tier 2
spine increment on codex/shared-reduction-20261216 in
~/.codex/worktrees/shared-reduction-20261216/citlali-refactor. Clean base
dd198cabfe0046e9504b2e07ee42a5dd315bb916 includes canonical
157546e1b8fe9188bd718a990269b0bda5133598. Recover the BEAM changes from
187df04b21e942701cf41e6d9c50883922fd65aa to
60ba996de507443433b4ca65314384f6d930df79. Preserve the accepted SCIENCE
M0 behavior, including the bounded notch correction. No new feedback,
calibration, flagging threshold or detector admission policy is authorized.

Read Engineering Governance, Timestream Successor Governance and Review and
Conformance per the integration ledger and September development amendment.
Current state, refactor status, architecture, application baselines, scientific
conventions, the WP-7.1 authority router, ADRs 0017–0024 and the December 12
clock decision govern. Resolve overlapping edits at the typed boundaries.
The observation owns clock evidence before overlap. AST supplies network
occurrence, corrected UTC seconds and supported pointing in tangent AltAz
radians. RTC preserves source support and gaps. PTC and map consumers retain
their named input and weighting policies. Keep the 122 Hz BEAM lookup separate
from clock correction. Retain x/r provenance for successor consumers and
never invent r for the x-only V3 packet route. No new mutable Engine state.

Check corrected and unchanged clocks, distinct phases, a gap, both slew
directions, unmodified POINT window behavior and SCIENCE projection. Exercise
the shared CLI, focused C++ tests, configuration and baseline checks, and
stale-build rejection. Use the existing Mac LLVM20 Spack lock and incremental
build. Check memory overhead for any per-sample change. Reassess on new
scientific dependencies, ownership changes, loss of identity, conformance
differences or divergent controls. Unity Spack, matched observational
comparisons, independent review at the exact candidate SHA and Grant's
integration decision remain separate gates. No merge to mainline, remote
access, activation, new reductions or cleanup.

## What drifted

The survey branch added the standalone POINT controller and successor
configuration entry point. The saved-table campaign still pinned a separate
December 2 BEAM executable, with a different CLI and no later epoch repair.
Importing offsets from new pointing tables supplies only the fitted
corrections. It cannot transfer clock reconstruction or mask behavior
into the process reading the detector packets.

Use one CMake CLI target. Explicit `--point CONFIG PROFILE_DIR` selects
POINT. The ordinary successor schema remains the SCIENCE development entry
point. `--beam-v3 CONFIG` accepts only the commissioned beammap recipe
and bound V3 packet inputs. A malformed request never chooses another mode.
Configured SCIENCE retains the explicit post-notch diagnostic opt-in
from `fc0bfcdc8` for resident CAL. The separate SCIENCE coadd
feedback experiment is outside this candidate.

## Who owns each operation

* `native_timing_io.h` reads scalar and repeated clock headers, rates
  and native time words in occurrence order. Both full observations and
  bounded slices use the same row-major loader. A negative or out-of-range
  request fails before allocation. Preserve the first-value convention.
* For fresh observations, `NativeClockInputs` screens the receiver axis,
  reconciles whole seconds with two aligned witnesses and records each
  network before deriving overlap. Preserve gaps, recording identities and
  assignment residuals. A saved generation retains its clock history.
* AST evaluates the encoder trajectory and bracket interpolation on native
  lookup times. POINT and BEAM use `evaluate_ast_source_offset_schedule` for
  horizontal coordinates. The SCIENCE FK5 projection shares the schedule
  evaluator and keeps its celestial center. AST already subtracts the
  elevation correction. The BEAM packet adapter adds the configured 122 Hz
  lookup shift once, separately from any whole-second correction.
* The retained BEAM controller consumes an external V3 x packet and
  detector ledger. It still owns per-network PCA, the 15 arcsec mask,
  five-pass detector-map feedback, fitting and APT publication. It cannot
  supply the paired x/r history needed by successor transient screening.
  POINT and SCIENCE use the shared weighted solver and forward projector.
  POINT's planet mask, partial window decisions and 200-iteration setting
  have mode-specific scope. Extending these to other modes needs matched
  observations, loss accounting and a named science decision.

Change common behavior at the shared owner. Add a moving-pointing or
other consumer regression for every affected mode. For an intentional
difference, document the different inputs and retain a test for it.
Do not silently reuse an earlier per-mode executable in a new campaign.

## Reproduce the compatibility check

In a clean checkout inside the Spack build environment, with the incremental
build configured from `cmake/spack`, choose a fresh receipt path. On the Mac
use `-DPython3_EXECUTABLE="$HOME/tolteca/bin/python"` at CMake configuration.

```bash
rev=$(git rev-parse HEAD)
b=build/spack-citlali-dev
q=tools/build/qualify_shared_reduction.py
"$HOME/tolteca/bin/python" "$q" qualify "$b/shared-$rev.json" "$rev" --build "$b"
"$HOME/tolteca/bin/python" "$q" verify "$b/shared-$rev.json" "$rev" --build "$b"
```

Qualify rebuilds the CLI and test targets together, checks actual CLI routing
using invalid data-free requests, then requires the named consumer tests.
Verify checks the receipt against the pinned checker, revision and executable
bytes. Inspect checks receipt metadata only. Use verify at launch and in the
worker. Bind the receipt into the packet checksum. The full CTest suite,
archive comparisons and platform approval remain separate. A Mac receipt
cannot qualify a Unity executable.
