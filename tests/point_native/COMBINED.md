# Six-worker POINT comparison on the Mac · 16 December 2026

The three preparation optimizations were already the configured POINT
development defaults in `be551b0cc`. The [first C++ loop comparison](CLOSED_LOOP.md)
used an older executable. This comparison joins that work at
`a81f8fe31` to the optimized executable on a separate development branch.
The configured POINT CLI and its RTC implementation are unchanged from
`be551b0cc`. There is no change to SCIENCE, BEAM or production routing.

## Results

All nine reductions reached M9 with eligible three-band pointing tables.
Times are seconds from launching the configured process through its exit.
Each cell is one timed run. These observations do not establish campaign-wide
speed or convergence.

| Observation | Run order | Old | Defaults | Defaults + C++ | Time saved vs old |
|---|---|---:|---:|---:|---:|
| 131228 · 3C273 | old, defaults, native | 119.05 | 85.98 | 83.95 | 29.5% |
| 143121 · Uranus | native, old, defaults | 119.73 | 72.86 | 74.97 | 37.4% |
| 123426 · Neptune | defaults, native, old | 131.83 | 87.80 | 86.56 | 34.3% |
| Mean | | 123.53 | 82.21 | 81.82 | 33.8% |

| Mean per observation | Old | Defaults | Defaults + C++ |
|---|---:|---:|---:|
| Preparation through CAL, s | 76.25 | 37.25 | 37.00 |
| Weighted stage including health and ten passes, s | 44.55 | 42.29 | 39.30 |
| Ten map calls within that stage, s | 23.36 | 22.04 | 21.78 |
| Whole-run CPU time, s | 456.66 | 242.04 | 240.82 |
| Sampled peak summed RSS, GiB | 5.78 | 6.31 | 5.70 |
| Peak individual RSS, GiB | 5.26 | 5.63 | 5.58 |

Relative to the default Python controller, C++ saved 2.03 s on 131228
and 1.24 s on 123426 and took 2.11 s longer on 143121. That spread is
larger than its 0.39 s mean saving. Summed RSS fell in all three by
0.54–0.74 GiB. Process-tree sampling at about 0.1 s can miss brief peaks
and double-count shared pages. Individual peaks did not consistently fall.
Keep the existing worker memory allowance.

All 35 network instances matched across runs in native times, calibrated
payload inventories, acquisition and window decisions, and detector drops.
Each optimized run continued its stable screen on every network. 123426
applied −1 s on NW9, NW11 and NW12 and zero elsewhere in every arm.
The two Python runs matched exactly on 90 band maps, 81 feedback images
and all published table numbers. C++ preserved M0 exactly. Later changes
were within the existing limits. The largest signal difference normalized
to the corresponding peak was 2.58e-9. The largest centroid displacement
was 8.84e-7 arcsec, width difference 1.92e-6 arcsec and fractional amplitude
difference 7.47e-8. Independent C++ table checks passed as well.

## What the three runs measure

Each run starts from the raw network streams, matched APT, telescope file and
KMP fit reports, uses six workers, and gets fresh output directories. The
input configuration for 123426 originally requested three workers. All three
runs set it to six. Verbose output and optional intermediate retention are off.

| Run | Preparation | FRUIT controller |
|---|---|---|
| old | Repeat the stable screen, generate full transient evidence and compute peer correlations | Python |
| defaults | Continue the stable pass, skip unused report formatting and peer correlations | Python |
| native | Same three defaults | C++ |

The control uses explicit `repeat-v1` and `full` switches on the same binary.
These switches also emit small comparison traces. Both optimized runs leave
the switches unset. The timing difference includes the control traces.
The separate opt-in scheduling and reader experiments from `8cc303611`
are outside this comparison.

The frozen Mac launcher sets up the observation and publishes the final
table for all three treatments. The C++ trial owns the nine feedback decisions
and drives the ten passes against the live native map worker. The separate
C++ table writer is checked outside the timer. The standalone C++ reduction
described in [ADR 0024](../../doc/adr/0024-native-reduction-boundary.md)
remains a development goal.

## Reproduction

Use the CLI from the clean source commit
`fe3b36a40f2f09f5e102da6175cba327c555d354` with the scripts in this
directory. The incremental builder started a fresh tree with the local Spack LLVM 20
environment, SDK 26.5 and DAG `ghed6pu2e7oyh45ob5faavrh5nxfsmm2`.
Use the [supplemental CMake build](README.md) for the trial controller,
controls and table writer. The Mac reference launcher lives under
`point_replay_mac/f97bb43bfa499e135d28b56577922219cfb6fcb9` in the local
beammap data area. Keep the original survey inputs and pilot directories
read-only. The source directories are the same as in the first comparison
plus `point_stable_mac/6c022b8a2a8efd2624f16b1adf32878d18a3d9cd/results/123426-25m4__d8/standard`.

Set `build` to the absolute CLI build directory, `out` to the supplemental
build, `pilot` to the reference launcher root above, and `trial` to a new
absolute scratch directory. Supply `POINT_WINDOW_CONTROL_RECEIPTS` for
129079 and 133412, `POINT_MIXED_CONTROL` for 151601 and
`POINT_PARTIAL_CONTROL` for 123426. Run the following from the repository
root. Set `source_dir` and `obs` for each observation. Keep runs serial and
rotate the order as shown in the results. Score after timing is finished.

```bash
py="$HOME/tolteca/bin/python"
tools=tests/point_native
"$py" -B "$tools/qualify_combined.py" "$build" "$out" "$pilot" "$trial/checks"

receipt="$trial/checks/qualification.json"
"$py" -B "$tools/bench_loop.py" "$source_dir" "$build/citlali" "$trial/$obs-old" reference --repeat-full "$receipt"
"$py" -B "$tools/bench_loop.py" "$source_dir" "$build/citlali" "$trial/$obs-defaults" reference --defaults "$receipt"
"$py" -B "$tools/bench_loop.py" "$source_dir" "$build/citlali" "$trial/$obs-native" "$out/point_live_loop" --defaults "$receipt"
"$py" -B "$tools/compare_combined.py" "$trial" "$obs" "$out/point_saved_table" "$trial/check-$obs"
```

## Comparison criteria

Use the same native network time and original sample support through
calibration, moving-source protection and projection. The focused tests
exercise distinct phases, both slew directions and a gap. Verify the
November epoch repair on NW9, NW11 and NW12 in 123426. Match the calibrated
payload digests, sample times, exclusions and support for each network.

Require identical map and feedback pixels and final table values when only
preparation changes. When changing the controller, apply the
[original numerical comparison](CLOSED_LOOP.md#measurement) to both controls.
Check M0 exactly, then every feedback input, window, mask, fit and final
publication. Every arm must issue an eligible three-band table at M9.
The fixed pass count makes no convergence claim.

## Evidence

Grant authorized local execution for this C++ development exercise.
The two native CTest controls and 90 selected GoogleTests passed without
skips. The native worker reported `gfe3b36a40`. The trial controller used
the revised typed request writer on all three observations. These are
supplemental Mac checks. Independent review, broader application and config
checks, mainline integration and release remain separate.

The local `point-native-audit/combined-mac` directory holds qualification
records, timing, and the three pairwise comparisons per target. The
compiled components and compact reports have the following SHA-256 digests.

| Item | Digest |
|---|---|
| CLI | `ab0f3f2e682802bdc0e10cf8cfb521dd838c3764350156ca17399c57c496dede` |
| C++ loop | `14a1270dc8016085463e1df58a21094f960181d8b71d4ba0154e305ea97cf532` |
| C++ table | `78d60c1e23368eb86ec27644fce314fb006354e932c079e49d1e2913edb770cc` |
| timing.csv | `7f70e5c12646e2f34f99019bc3cde731d42b677e6292a9c2a74201ab276532a3` |
| accuracy.csv | `36328ad29ca728994585cf09b9b28b84351ec1f06e28bfffd78161b193d864ee` |
