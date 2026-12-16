# POINT closed-loop comparison on the Mac

## Results on 16 December 2026

All eight runs reached the requested M9 and issued eligible tables in all
three bands. These are fixed-budget runs. They do not establish convergence.
The table below gives wall time in seconds and peak summed RSS in GiB.
The first pair for each target ran the reference first. The repeat ran
the C++ controller first.

| Observation | Pair | Reference | C++ | Time saved | Reference RSS | C++ RSS | Saved MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| 131228 | First | 122.16 | 116.11 | 6.05 | 6.16 | 5.68 | 493 |
| 131228 | Reverse | 114.41 | 114.21 | 0.19 | 6.13 | 5.71 | 428 |
| 143121 | First | 119.76 | 119.64 | 0.12 | 5.36 | 4.86 | 514 |
| 143121 | Reverse | 123.40 | 119.33 | 4.07 | 5.24 | 4.81 | 449 |

The four-pair average fell from 119.93 to 117.32 s (2.18%) and from
5.72 to 5.26 GiB (8.04%). CPU time was essentially unchanged at 459.2 vs
459.3 CPU seconds. Largest single-process RSS averaged 5.04 vs 5.13 GiB.
The measured memory benefit concerns the whole process tree. The
experiment does not justify a smaller memory reservation for the map
worker. Two distinct observations give too little evidence for a
campaign-wide speed estimate.

| Mean seconds | Reference | C++ |
|---|---:|---:|
| Upstream processing through CAL | 75.81 | 75.72 |
| Health and full weighted loop | 41.18 | 36.46 |
| Of which health | 8.53 | 8.63 |
| Of which ten native map passes | 20.56 | 20.50 |
| Remaining time inside weighted stage | 12.09 | 7.33 |
| Outside upstream and weighted timers | 2.94 | 5.14 |

Look first at upstream work for larger speed gains. Investigate the
remaining weighted-stage overhead separately, including YAML support
receipt processing. The residual includes multiple operations and does
not measure any one of them. The reference writes additional progress
snapshots. The native arm defers the Python pool startup to publication.

The 120 paired band maps and 108 paired feedback decisions include
repeats. M0 pixel values agreed exactly. Starting at M1, small numerical
differences were measurable. All discrete checks passed. Both paths
excluded the same nonconverged NW12 segment on scan 3 of 143121 at M0.
Native time hashes agreed across the 12 and 11 networks respectively.
The maximum absolute signal difference was 1.50e-9 of the largest
absolute pixel on that reference map, on 131228 a1400 at M6. Maximum
centroid separation was 1.57e-8 arcsec, maximum FWHM change 7.72e-8
arcsec and maximum relative amplitude change 1.17e-8 or less. The
independently rendered native tables also passed. The per-pass numerical
comparison and final fit differences repeated exactly in reverse order.

### Executable and evidence identities

The first three native trials used controller
`3165d2f1972280c7f7363b0d923321379cdff0b65f3009b78ed59f8d3bab000c`.
On subsequent requests its YAML emitter quoted cycle and verbose scalars.
The native reader converted them to the required types. The revised writer
preserves integer and boolean JSON types. The reverse 143121 trial used
the revised controller
`14a1270dc8016085463e1df58a21094f960181d8b71d4ba0154e305ea97cf532`.
The interrupted-pipe check also exercised this writer. With the M1
acknowledgement withheld it failed and left no completion receipt.
The updated writer has not been rerun on 131228.

The local point-native-audit/phase1-mac directory contains paired-timing.csv
and the following independently scored JSON records.

| File | SHA-256 |
|---|---|
| 131228-first.json | `7ba46a547b67e8b54ac56841d965b02b6f81ef8bec051accd48fcf91995d6809` |
| 131228-reverse.json | `540ef3c936c4c99016b99c9de8d2c52bf8f8f7c1f3cd0644daf3bbeb6f8c235a` |
| 143121-first.json | `9712208bca0116a8193fdbab81e2057ca7ab826d5fddbdd68ef9296ab1669fd5` |
| 143121-reverse.json | `bf279a6353f6088163ee368c9a7fdb048c57a140b78fabb28a86ffcf472f89d1` |

Both local native CTest targets passed. Independent review, full application
tests, config and baseline validation, standalone packaging, downstream
registration and the broader archive comparison are pending. This local
experiment has no integration or release authority.

## Scope

This experiment replaces the FRUIT coordinator from M0 to the last map.
The reference is the Mac POINT `f97bb43bfa499e135d28b56577922219cfb6fcb9`
pilot with its own 52 focused checks. Both arms invoke the same six-worker
Spack executable and the same frozen Python launcher. Each arm starts
from the local raw streams, KMP reports, telescope stream and matched APT.
The source configuration differs only in the fresh output directory.
131228 uses 3C273 and 143121 uses Uranus with optical protection.
Verbose mode and optional intermediate retention are off.

* CLI SHA-256 `82ecb86810fb0dd34b61846953f241b0748f5106bb3b0e967ae495c164340684`
* Reference weighted coordinator SHA-256 `9db2fa282fddc11924a100c2694705cb9e2dd7d8b74086dfe7b81ec47610d05d`

The CLI owns the in-memory calibrated network streams, health and weighted
map passes. The unchanged native POINT consumer projects the source at the
per-network detector coordinates, subtracts it from the original eligible
CAL samples and relearns weights on the residual each time. Its focused
checks include `WeightedPointMapsNativePhasesBothSlewsAndLeavesGap`,
`WeightedPointPreservesRelativeNetworkPhaseAtMovingSourceMask` and
`ProtectionUsesNetworkTimeOnBothSlews`. No common-tick replay is used.

The native arm uses [run_fruit](../../include/citlali/core/point/fruit_loop.h)
for sequencing, frozen noise, all-band source replacement and stopping.
[The test adapter](live_loop.cpp) owns the live child's two control pipes
during the loop. It keeps the existing FITS and file-digest exchange for
testing. After all three maps are checked, each ready model supplies the
next pass. A missing model retains the last complete set of three maps.
No model is learned from the last requested map. The synthetic cases cover
disabled feedback, missing anchors, cross-band coordination and a wrong
grid on the terminal pass.

Python configures the trial, binds the live health generation, checks window
receipts and publishes the final outputs in both arms. Reference workers
start during feedback. Native-arm Python workers first start for final
fitting. This shifts some overhead across the timing boundary. In the
native arm, window receipts are checked together before final publication,
and the per-pass diagnostic records are more compact. An independent C++
table publication on the resulting maps is checked outside the timed run.
This is a local experimental transport. The production driver is unchanged.

## Measurement

Use a fresh output directory for each run, serially, alternating order.
The wall clock starts before launching the configured Python process and
ends after it exits. The weighted timer includes health, all ten passes and
feedback bookkeeping. The monitor samples summed resident memory of the
process tree about every 0.1 s. It can miss brief peaks and double count
shared pages. Largest individual resident size is recorded separately.
CPU seconds cover the child tree. No build or queue time is included.

The comparison checks each run's configuration and processing request
digests separately. The effective configuration embeds the output path.
Its hash enters the processing generation and propagates into product IDs.
All other effective settings, timing inputs, raw and tune parents, detector
health summaries and per-network native time digests must agree. Map
science and normalization support, hit counts, per-window membership and
stopping decisions, source masks, anchors and warnings are compared exactly.
Every selected model is checked against the next pass's request. FITS
checksums and hashes are verified independently. The floating comparison
uses maximum absolute difference divided by the largest absolute reference
pixel per plane (limit 1e-5), and the original 1e-4 arcsec and 1e-5 relative
fit limits. The diagnostic records nonzero differences even within limits.
Different request hashes and small floating differences preclude a claim
of byte identity. The specific paired score requires M9 and published tables.

## Replay

Build the standalone targets per [README](README.md). Set `out` to the
absolute build directory, `source_dir` to one original pilot directory with
its point.yaml, and `cli` to the absolute qualified Mac executable. Use a
new `pair` folder per comparison. The sampler needs local process visibility.

```bash
(
  set -euo pipefail
  mkdir "$pair"
  py="$HOME/tolteca/bin/python"
  tests=tests/point_native
  "$py" -B "$tests/bench_loop.py" "$source_dir" "$cli" "$pair/reference" reference
  "$py" -B "$tests/bench_loop.py" "$source_dir" "$cli" "$pair/native" "$out/point_live_loop"
  "$py" -B "$tests/compare_loop.py" "$pair/reference" "$pair/native" \
    "$pair/comparison.json" "$out/point_saved_table"
)
```

The baseline source folders are under
`point_replay_mac/f97bb43bfa499e135d28b56577922219cfb6fcb9` in the local
beammap data area. They are `results/131228-e1m2iri_` and
`eight/trial-3jvkiats/143121-t11t2a8r`. The pilot executable is
`build/spack-citlali-dev/citlali` in the point-overlap-20261214 checkout.
No pilot files are edited. No table is registered.
