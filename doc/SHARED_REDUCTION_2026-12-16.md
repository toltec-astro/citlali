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
