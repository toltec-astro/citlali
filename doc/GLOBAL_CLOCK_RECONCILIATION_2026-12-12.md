# Global native clock reconciliation · 2026-12-12

## Bounded work order

Grant Wilson requested a shared whole-second correction across POINT, BEAM and
SCIENCE. Tier 2 candidate on `codex/global-clock-20261212`, from clean
`codex/refactor-mainline` at `736b84593fa035a4e657633d03b8d048d84aa58a`,
in `~/.codex/worktrees/global-clock-20261212/citlali-refactor`. One change
at observation ingestion, before overlap, processing slots or pointing.
Keep Engine free of new synchronization state. Share the decision between
the retained alignment routes and fresh successor observation preparation.
Record the decision with each input network. No telescope reconstruction,
sample shifting, changes to fit policy or fractional delay estimation.

Preflight covered Engineering Governance, Timestream Successor Governance,
and Review and Conformance. The affected areas are the clock adapter and
policy, alignment state and receipt, successor scan preparation and CLI,
native carrier and input binding tests, and the global operating guidance.

[Native network time](SCIENTIFIC_CONVENTIONS.md#native-network-time) and
[ADR 0018](adr/0018-network-specific-timing-and-common-analysis-grid.md)
remain in force. See [WP-7 authority](../validation/wp7_timestream_successor_authority.json).
This changes the interpretation of an ambiguous UTC epoch. Existing qualified
binaries, realized historical generations and previously saved products
remain separate controls. Grant owns all execution, publication and activation.
Independent review of the exact candidate, owner-run qualification and
integration are pending. Retain the worktree and evidence through review.

## How the decision works

For each physical network, reconstruct the usual UTC sequence from the
initial clock words, PPS count and FPGA phase. The sign convention is
`output UTC = input UTC + applied_sec`. Estimate the possible whole second
by rounding the median of `Data.Toltec.RecvTime − input UTC`, in seconds.
The receiver's fractional delay remains in the diagnostic.

1. Require at least five distinct PPS blocks, unchanged initialization words,
   nondecreasing PPS, finite strictly increasing timestamps and valid arrivals
   for at least 95% of rows. Every block must have a valid arrival. Require
   every block median and at least 95% of valid individual differences
   within 100 ms of the same integer. These are the December 12 clock
   survey criteria.
2. Allow only +1 or −1 second. A stable zero supplies a reference. Require
   at least two other zero-shift networks in the same acquisition whose
   residual medians agree within 20 ms and whose first and last native times
   each agree within 100 ms after the proposed shift. Corrected candidates
   cannot corroborate one another. These extra guards are conservative
   engineering choices pending qualification. A real late start with
   consistent arrival times stays late. A common host offset, a buffered
   stream, differing recording lengths or a single-network run can leave
   the ambiguity unresolved.
3. Add the accepted integer to every native time before overlap. There is
   no resampling, cropping to match a peer, packet replacement or phase fit
   in this step. Preserve counters, missing occurrences and sample validity.
   A missing or incompatible receive axis, inconclusive evidence or an
   explicit nonzero interface offset leaves the existing axis in force.
   Record the reason. Existing input integrity and telescope support checks
   still apply. Keep the separate +16.384 ms 122 Hz BEAM telescope lookup
   where it is configured. There is no per-observation exception list.

## Ownership and evidence

The shared [decision](../include/citlali/core/pipeline/timestream_clock_reconciliation.h)
and [file adapter](../include/citlali/core/pipeline/timestream_clock_input.h)
run once per input population. The observation owner verifies the acquisition
and network identities. Only the summaries cross network boundaries. The
receiver axis, residuals and block scratch are transient per file. Check peak
memory and elapsed time on a long raster. Witness order is canonical.

- Retained Citlali direct and gap-aware alignment use the same corrected
  clocks for overlap, masks and native carriers. The observation directory
  receives `native-epochs.txt` even when optional logs are off.
- Fresh successor processing uses those clocks for scan assignment and
  RTC native identities. CAL and saved or in-memory MAP consume the same
  per-network axis. The CLI records `native_epoch` in the observation's
  network entries and carries the decision with native-time digests.
  Previously realized processing requests keep their original clocks.
  Isolated learn-only tools have no evidence from peers. Do not reapply
  a shift to saved times.
- A record identifies the network within the observation, input and output
  endpoints, row and PPS evidence, signed receiver difference, explicit
  offset, inferred and applied seconds, decision and corroborating networks.
  Preserve raw source bindings and the resulting native time digest with
  the record. Use the signed **applied** value to interpret the result.

## Evidence required before use

The owner-run survey of 497 tune files recorded 486 zero, four −1 s
candidates and seven uncertain. Tune durations vary by network. This
inventory screens for anomalies only. Never transfer a tune decision to a
telescope scan. The raw November diagnostic verified all 24 clock digests
against `c1eac6955313d69fbb85fedaf37d610d9ea4f4a6`. In 123424 and 123426
the −1 s trial on NW9, NW11 and NW12 reduced the counts outside telescope
support from 102 and 147 respectively to zero. These numbers describe the
owner's diagnostic, before this change.

- Grant runs the Mac checks below. The new `NativeEpoch.*` and
  `SuccessorInputBindings.NativeEpoch*` cases exercise real NetCDF layout,
  synthetic data, both signs, host delay, a true late start, missing and
  inconsistent evidence, packet loss, both scan directions, and preservation
  of distinct phases at telescope interpolation.
- For each mode bind the exact CLI revision, binary digest, Spack graph,
  configuration, raw file digests and per-network decisions. Run the
  moving-source consumer checks through masking, weighting, FRUIT and final
  accumulation, including a missing occurrence. Require unchanged native
  time digests on unaffected networks, unchanged counter sequences, identical
  decisions across worker schedules, and no new support loss. Review any
  occurrence, sign, phase or coverage discrepancy before activation.
- Qualify the change on the survey POINT source and commissioning BEAM
  source before replacing their pinned executables. Replay 123424 and
  123426 with the survey recipe. Check the three shifts, zero unsupported
  endpoints, three-band tables and centroids. Explicitly inspect 130337's
  fractional discrepancy separately. The March telescope reversals require
  their own study. This change supplies no telescope repair.
- Scientific evidence is pending. Architecture review places the policy
  before slot assignment and keeps stored raw inputs immutable. The branch
  preserves prior baselines. Obtain independent exact-commit review of all
  three areas before integration. Revert the candidate as a unit if the
  policy proves unsafe, and retain affected receipts.

## Mac qualification commands for Grant

Use the candidate worktree. Prepare its pinned dependencies and local
environment once. The developer build uses a persistent Ninja tree.

```bash
(
  set -euo pipefail
  cd "$HOME/.codex/worktrees/global-clock-20261212/citlali-refactor"
  py="$HOME/tolteca/bin/python"
  spack_bin="$HOME/GitHub/spack/bin/spack"
  env_dir="$PWD/spack/environments/citlali-macos-llvm20"
  "$py" tools/build/prepare_spack_sources.py
  "$py" tools/build/verify_spack_source_revisions.py
  "$py" tools/build/check_macos_spack_prerequisites.py --spack "$spack_bin"
  if [[ ! -f "$env_dir/spack.lock" ]]; then
    "$spack_bin" -e "$env_dir" concretize
  fi
  "$spack_bin" -e "$env_dir" install -y --only dependencies citlali
  "$py" tools/build/run_spack_citlali_dev.py all
  "$py" -m unittest discover -s tools/baseline -p 'test_*.py'
  "$py" tools/config/run_config_preflight.py --require-all
)
```
