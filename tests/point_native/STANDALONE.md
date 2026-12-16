# Standalone three-band POINT on the Mac · 16 December 2026

For the combined weighted POINT v2 recipe use the built executable directly.

```sh
"$build/citlali" --point "$resolved_config" "$rtc_profiles"
```

The configuration is a single resolved acquisition with absolute telescope,
raw TolTEC, matched APT manifest, KMP directory and output paths. The second
argument is the directory containing the three pinned `a*-rtc.json` low-pass
plans from `data/development/bright_point_base_v1`. Select all three arrays,
per-band window support, paired disturbance exclusions, the observed ALS
cleaner, containing-pixel maps, zero interface offsets, fit diagnostics and
numbered output directories. Leave verbose and intermediate retention off.
Use the same resolved configuration as the combined survey. The native
route selects optical source protection for Uranus and Neptune. Do not
supply trial environment overrides. This entry point makes no choice of
tune, APT, archive or telescope clock repair on behalf of the project.

The C++ session validates the inputs, prepares each network through CAL,
holds calibrated data in observation memory, computes detector health, runs
the forward map and FRUIT, fits the final maps and publishes the FITS, JSON
and ECSV products. It carries the native sample and time through the same
weighted map consumer. The controller still uses the existing on-disk
per-cycle FITS, request and receipt interfaces. The bulk CAL channel arrays
stay in process. No interpreter controls a step or finishes a product.

Read `reduNN/RUN.json` after a successful exit. It uses the new
`citlali-native-point-run-v1` schema. Check the table decision separately
from run completion. A map with no accepted table is diagnostic only.
The native fit reports describe the native optimizer. They do not replicate
SciPy optimizer internals. No calibration eligibility follows from a pointing
table. The project launcher and its downstream reader remain separate
integration checks under [ADR 0024](../../doc/adr/0024-native-reduction-boundary.md).
Keep the existing mixed route for comparisons.

## Six-worker results

Each fresh run finished M0 through M9 and published all three table rows.
The previous loop column uses the earlier C++ FRUIT driver with Python
setup and publication. Both controls come from the saved combined runs.

| Observation | Previous loop (s) | Standalone (s) | Previous peak GiB | Standalone peak GiB |
|---|---:|---:|---:|---:|
| 131228 · 3C273 | 83.95 | 82.33 | 5.87 | 5.87 |
| 143121 · Uranus | 74.97 | 66.03 | 5.13 | 5.18 |
| 123426 · Neptune | 86.56 | 75.08 | 6.11 | 6.24 |
| Mean | 81.82 | 74.48 | 5.70 | 5.76 |

The measured wall-time decrease was 9.0%. Mean process CPU time went from
240.82 to 242.25 s. The first complete standalone attempt averaged 80.93 s,
so the magnitude of the wall-time change is uncertain. That attempt caught
last-place rounding during YAML to JSON conversion of health values. The
underlying detector decisions agreed. The second build preserved the values,
restored the per-array drop summary and passed the unchanged health check.

All 35 network instances matched on timing and calibrated sample inventories.
NW9, NW11 and NW12 on 123426 applied −1 s. All other networks on that
observation applied zero. All M0 planes, discrete detector and window
decisions, health, hit counts and support agreed. The following are maxima
over the three observations and all three bands.

| Comparison control | Primary difference / peak over 90 maps | Position (arcsec) | Width (arcsec) | Relative amplitude | Relative S/N |
|---|---:|---:|---:|---:|---:|
| Previous C++ loop | 7.41e-14 | 5.94e-15 | 2.93e-14 | 1.00e-15 | 9.55e-15 |
| Earlier Python loop with optimized preparation | 2.58e-9 | 8.84e-7 | 1.92e-6 | 7.47e-8 | 8.17e-8 |

Against the previous C++ loop, 72 primary planes had at least one floating
point difference. All 81 model comparisons and both sets of 90 maps passed.
The table checks include units, sky metadata, map provenance and an
independent native reconstruction. There is no claim of binary identity.

The tested CLI came from `f3a6a4121c3ac5603c93b17cb3c58cc569659cfc` in
the incremental Mac Spack build. Its SHA-256 was
`75efe622b416464865fc9f79d0f6c5c896ad79b4d1402dac940985dd8548a541`.
The version reported `gf3a6a4121-dirty` while the Python comparison scripts
were being edited. The native sources and CMake files matched the commit.
Direct library inspection showed no Python dependency and monitoring
observed no child process. The external comparison used Python.

Ninety focused native tests and both supplemental fit and table suites passed.
Timing checks included `WeightedPointPreservesRelativeNetworkPhaseAtMovingSourceMask`
and `WeightedPointMapsNativePhasesBothSlewsAndLeavesGap`. Five malformed
cases rejected invalid workers, a duplicate network, unknown window policy,
incompatible diagnostics and a changed profile without publishing a product.
The full repository gates, external project launch, Unity and the 72-pointing
survey remain untested for this candidate.

## Reproducing the comparison

Use the [combined run](COMBINED.md) controls, including the original raw
files and the same low-pass profiles. Build the CLI and the seven focused
test binaries from one checkout and build the comparison programs in
`tests/point_native`. The qualification step uses the same three
POINT control environment variables as the combined comparison. Use fresh
output paths. Here `native` is the test program build directory and
`pilot` is the original launcher data root. The script uses Python as an
external stopwatch, test runner and reader only.

```sh
py="$HOME/tolteca/bin/python"
script=tests/point_native/standalone_bench.py
profiles="$pilot/launcher/data/development/bright_point_base_v1"
checks="$out/checks/qualification.json"
"$py" -B "$script" qualify "$build" "$native" "$pilot" "$out/checks" "$(git rev-parse HEAD)" &&
"$py" -B "$script" "$previous" "$out/run" "$build/citlali" "$checks" "$profiles" &&
"$py" -B "$script" controls "$previous" "$out/controls" "$build/citlali" "$checks" "$profiles" &&
"$py" -B "$script" score "$previous" "$out/run" "$native/point_saved_table" "$checks" "$out/score"
```

The timer spans process start through exit, with an empty executable search
directory and a sampled child-process check. Peak resident memory is sampled
at approximately 0.1 s intervals. The old runs sum simultaneous process RSS
and can count shared pages more than once. Compare times as individual
observations. A few seconds of variation cannot establish a speedup.

The scorer binds each binary to its checks, verifies the resolved configuration
apart from the new output location and compares network identities, native
times, CAL inventories, exclusions and all ten map cycles in all bands.
Discrete decisions, integer planes, support and M0 values must agree exactly.
The floating-plane limit is 1e-5 of the reference plane maximum absolute
value. Table limits are 0.0001 arcsec for position and width and 1e-5 for
relative amplitude and S/N. The separate table reader checks the products
against another native publication from the final FITS.
