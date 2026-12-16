# Native POINT saved-map comparisons

For complete reductions from resolved inputs, see the
[standalone six-worker Mac comparison](STANDALONE.md).

The [closed-loop Mac trial](CLOSED_LOOP.md) follows these comparisons and
actually sends each native selection into the next cleaning pass.

## Phase 2 • FRUIT source selection on fixed maps

One C++ selector consumes consecutive total maps for a single observation,
band and frozen health record. It learns the fit covariance and threshold
scale from M0 and keeps both fixed. Each pass refits the source, removes
the fitted background and takes the connected pixels at or above three
times the local noise scale around the centroid within 40 arcsec. Valid
pixels outside this component contribute zero. Unsupported pixels remain
unavailable. Record boundary contacts and missing neighbors separately.
The final measurement still estimates its own noise from the final map.

Build the local targets as described below. The selector reads only the
input bundles and maps. The comparison reads the original feedback records
and candidate images independently. Use a new output filename for each run.

```bash
"$HOME/tolteca/bin/python" -B tests/point_native/compare_feedback.py \
  "$out/point_saved_feedback" "$HOME/work_toltec/local_data/beammaps_refactor" "$out/feedback.json"
```

The Mac comparison on 16 December used 40 runs of 17 observations from
`point_bright_mac` and `point_replay_mac`, covering 120 band histories.
All 984 decisions agreed. The 977 ready models selected the same 166,669
pixels among 1,226,681 valid pixels summed over passes. Anchors, validity,
zero and missing values, 137 boundary contacts and 57 models with unsupported
neighbors agreed. The seven stops agreed on both pass and reason. Two had
insufficient core support, two lacked quadrant support, two had no candidate
at the anchor and one hit the width floor.

The maximum pixel difference divided by fitted peak was 1.27e-8 or less.
Centroids differed by at most 2.76e-7 arcsec and widths by at most 5.51e-6
arcsec. Both focused CTest targets, the 204 final measurements, 66 table
comparisons and 11 controlled cases passed again with this build.

* Selector SHA-256 `2ae560ea8c238514e859c4cce7ee8a9bdf373c20bf787edb9f56c63a7c88ae8b`
* Comparison SHA-256 `3073b20eba6ea7466a81e4e847d3a97e7b8b582b776f3450027240b9d6f12ef4`

Each next map in Phase 2 was already fixed by the reference reduction.
This comparison cannot establish convergence or end-to-end performance.

## Phase 1 • Native table publication

The original map-only comparison below remains available. The separate
`point_saved_table` target uses yaml-cpp 0.8 to read the surveyed recipe,
resolved telescope path and offsets, input summary and per-band product
receipts. It verifies map hashes, remeasures the three images, then stages
and publishes the table and decision together under a fresh output root.
The native renderer uses the already-bound telescope identity, including
derived clock-repair hashes. This saved-map test never reopens a telescope
stream. Its output directory does not register a production table.

Supply yaml-cpp through CMAKE_PREFIX_PATH or yaml-cpp_DIR. With the same
survey directory used below, run

```bash
"$HOME/tolteca/bin/python" -B tests/point_native/compare_tables.py \
  "$out/point_saved_table" "$survey" "$out/new-tables"
```

The independent Astropy readback matched all 66 survey tables, including
metadata, units, array order, unavailable errors and all eligibility fields.
Maximum centroid difference was 2.79e-7 arcsec and peak relative difference
5.79e-8. Table bytes can differ. Each decision binds its actual output hash.
Native controls cover withholding and hard integrity errors including a
missing band, unavailable metadata, nonzero applied corrections, duplicate
bands, inconsistent cycles and invalid accepted measurements. Application
integration, TolTECA consumer testing and independent review remain pending.

[ADR 0024](../../doc/adr/0024-native-reduction-boundary.md) • Local comparison, 16 December 2026

## Phase 1 • Original final measurement comparison

Grant authorized local builds and runs for the initial port. This isolated
module starts at an existing horizontal POINT map. It returns the final
Gaussian measurement, support and S/N decisions and signed numerical row.
It has no access to the telescope, raw detector records or subsequent FRUIT
passes. No timing conversion occurs here. It cannot qualify the upstream
timing path. Production POINT, SCIENCE and BEAM are unchanged.

The source reference is the masked horizontal POINT measurement shipped
in the frozen map benchmark launcher (SHA-256
`593e2f0df8db0f029fdb7d5e0eec21e08e5c795b8fc5b423070ec8e94d2f59ef`).
The canonical development base is `157546e1b8fe9188bd718a990269b0bda5133598`.
That base alone does not identify the December Python reference. Keep
the launcher separate from the new executable.

* `final_measurement.cpp` implements one bounded trust-region fit with
  Jacobian scaling and an analytic seven-column Jacobian. Masking controls
  membership. The fit uses equal residual weights. The SVD accounts for
  nuisance parameters, including a possibly unidentifiable angle.
* `final_noise.cpp` learns a fresh full-map background model around the
  fitted center, using a four-major-FWHM exclusion, coverage bins and
  mask-corrected lag estimates. The tapered, nonnegative spectrum gives the
  conditional amplitude variance. The final measurement does not reuse
  the feedback noise estimate. This implementation constructs FFTW plans
  serially. Resolve planner ownership before introducing concurrent calls.
* `point_saved_fit` reads checksum-verified FITS planes through CFITSIO
  and reports diagnostics. An unusable measurement emits no pointing row.
  The row retains the tangent offsets in arcseconds. The conditional noise
  estimate is not an ECSV error column. Metadata validation, nonzero applied
  correction handling, all-band eligibility and ECSV writing still belong to
  the current publisher. Do not register the comparison output.

## Local comparison

The 66 complete survey observations give 198 maps. Add the 151601 recovery
and the earlier 137574 maps, giving 204 final images and 68 table instances
from **67 distinct observations**. All these recorded fits were accepted.
This sample cannot establish the false acceptance rate. The comparison checks
the saved FITS and ECSV hashes against the corresponding receipts, matches
raw signed values to the recorded rows and verifies support, selection and
effective Jacobian rank. The Python programs in this directory are comparison
tools only.

| Check | Preselected engineering limit | Largest observed difference |
|---|---:|---:|
| Centroid distance | 0.0001″ | 0.000000391″ |
| Larger of the two sorted FWHM differences | 0.0001″ | 0.000001216″ |
| Peak, relative | 0.00001 | 0.0000000864 |
| Conditional amplitude uncertainty, relative | 0.00001 | 0.0000000538 |
| S/N, relative | 0.00001 | 0.0000000504 |
| Background divided by reference peak, absolute change | 0.00001 | 0.00000000176 |
| Ellipse shape, relative, invariant to axis swap | 0.00001 | 0.0000000810 |

All 204 comparisons passed. The original 137574 a1400 case used 1,255
supported pixels and gave (+8.5614234″, −16.1371269″). Repeating the full
comparison produced identical JSON bytes. Separate generated controls matched
the frozen Python decisions and cause categories in 11/11 cases. Two passed,
six failed scientifically and three were computationally unavailable.
The negative cases are constructed examples. Numerical limits are local port
checks chosen before comparing maps, with no change to the science thresholds.

## Reproduce on the Mac

This is a small incremental CMake target outside the production build.
The local AppleClang 21 build used Spack Eigen 3.4.0 and CFITSIO 4.7.0 plus
Homebrew FFTW. This mixed setup is supplemental evidence. Use dependency
prefixes appropriate to the local machine. The commands assume the repository
root, a new output directory, and a verified extraction of the benchmark
launcher at `$reference`.

```bash
cmake -S tests/point_native -B "$out" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$eigen_prefix;$fftw_prefix;$cfitsio_prefix"
cmake --build "$out" -j 2
ctest --test-dir "$out" --output-on-failure
MPLBACKEND=Agg MPLCONFIGDIR="$out/mpl" XDG_CACHE_HOME="$out/cache" \
  "$HOME/tolteca/bin/python" -B tests/point_native/compare_controls.py \
  "$out/point_saved_fit" "$reference"
d="$HOME/work_toltec/local_data/beammaps_refactor"
"$HOME/tolteca/bin/python" tests/point_native/compare_saved.py \
  "$out/point_saved_fit" \
  "$d/point_72_combined/run-ad065d59d605fee9dc67fd01020a87e1db42921463b08a794070be84b960e15a" \
  "$d/point_replay_mac/62f005b5b995e7bf4390717388704faff2118a65/results/151601-recovery/review" \
  "$d/point_137574_horizontal/run-0a1368df839eeae6/map-review" \
  "$d/point_137574_masked_support/saved-36oRDwgU/result/review.json" \
  "$out/comparison.json"
```

The focused native CTest passed. A single warm serial invocation with
`env -i PATH=/nonexistent` read and measured 204 images in 0.66 s with
18,120,704 bytes maximum resident memory. No equivalent Python timing or
end-to-end speedup was measured.

* Local executable SHA-256 `5a5ec41f038f5d6d721e714860ea01065dbe78385e8e8bd56f6f5f625eb75731`
* Comparison SHA-256 `afabb8ef6b3e821a03a668d9d804681366f2c9deb0878fea174e0ae5c9c9d811`

## Review boundary

Scientific evidence covers accepted maps and controlled failures. Numerical
agreement on these maps does not imply identical decisions near every bound.
The architecture keeps this code isolated with one read-only map input.
The existing production binary has no new dependencies. Broader application
CTest, config preflight, baseline validation, independent exact-revision
review, production packaging and downstream qualification remain pending.
Real feedback stops are now covered above. A separate comparison of real
withheld final tables remains desirable before using the publisher in a
reduction.
