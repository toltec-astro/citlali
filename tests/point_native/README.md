# Native POINT final measurement • Phase 1

[ADR 0024](../../doc/adr/0024-native-reduction-boundary.md) • Local comparison, 16 December 2026

## Scope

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
The next comparison should include real rejected maps if available and
jointly exercise publication metadata and withheld tables before using
these measurements in a reduction.
