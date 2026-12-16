# Horizontal POINT development baseline, 13 December 2026

Grant selected the 123426 behavior for continued POINT development.
The [prior baseline](../point_baseline_2026-12-12/README.md) supplies the
launcher, observation-specific recipe, window controls and survey source
identities. The [comparison roster](observations.csv) records one observed
outcome per original pointing in survey order. The evidence column identifies
the Unity job or array. A blank cycle means the run stopped upstream.
Use these outcomes for comparison, never as inputs to a reduction.

## Scope and evidence

The POINT branch is `codex/point-clock-20261212`. Grant runs builds, tests,
reductions and GitHub publication. The existing weighted POINT window
decision is the only implementation scope. No change to RTC, the 33% limit,
ALS, AST, source selection, acceptance cuts or SCIENCE. No mainline merge,
production release or automatic pointing registration.

* From the original 42 eligible tables, the two window replay arrays
  recovered 2 and 14. Job 3127052 on
  `d185ceb13b3425a91ebe6b94f9dd28fe0460a311` recovered 123424 and stopped at
  123426 M0. Both matched all 12 network clocks including −1 s on 9, 11 and 12.
  The control key was `c9a979975b588305bc02324484d2cab23da49d9bc36933d47e3d126da6770e9b`.
* Jobs 3131163 and 3131164 tested
  `4c887870a15586e67de9d653b4c1435e23a3a4dd` with the partial rule enabled
  for a2000. Unity Spack GNU 13.3.0, DAG `nuefnc6fkaul2m5x7l2x6qbblvsxezoe`,
  CLI SHA-256 `be26165741a9f279dc6ecfb94b06122df20758b328511d4904aeb2b8640a4d30`.
  The run key under `campaign/point-clock-replay` was
  `6ba58f46fec179017f76594ac36ee02342d4694bd226a7a2401168ec660f277c`.
  All 20 focused tests passed. 123426 reached M9 with three accepted bands,
  a maximum inter-band separation of 1.07″ and a pointing-eligible table.
  The 2 mm centroid moved 0.27″ from M0 versus 48.36″ in the archive.
  Review the final shapes before any beam or calibration use.

On scan 3 the first decision rejected the band at 403/772. With a single
converged network over the limit solely from new zero-input losses, omit
its entire projection for that exact interval only. Require an unsplit
segment, a mapped peer in the same window and a passing surviving population
including inherited losses. Preserve the original counts and reasons.
At M0 through M7 the partial rule removed NW12. At M8 and M9 the existing
nonconvergence rule already gave it zero weight. The trial checker looked
only for omitted nonempty projections and reported two discrepancies. Check
the actual disposition and mapped members for both paths in future comparisons.
NW11 mapped 2,932 of 2,967 scheduled samples within 10″ of the archive
1.1 mm M0 position throughout. At M0 it preserved 99.6% of the available
weight. The aperture was diagnostic only.

Ordinary weighted a2000 POINT with per-band support now records
`partial_window_policy: converged-no-input-v1` in the plan and support report.
No trial variable or aperture audit is needed. Comparison, injection and
single-network arms stay outside this rule. Metadata and tests changed after
the trial. Recheck the default on the build selected for publication.

## Remaining work before the clean survey

1. Resolve the two acquisition support stops. Use 151601 against 151599 to
   distinguish missing input to the low-pass filter from loss at its output.
   Check 131228 for the same mechanism before generalizing the result.
2. For the telescope clock reversals in 129686, 129688 and 130153, compare
   dropping the affected span with a two-sided reconstruction using the saved
   cadence and encoder checks. For 131090 first test omission of the 144
   trailing rows. Keep the original files intact. A detector epoch correction
   does not repair these telescope records.
3. Look at the four M0 fit failures together. Compare hits, weight and core
   support on 143121, 143139 and 143441. Use 143459 as a wrong-peak control.
   Test any revised cuts in reporting mode. Leave 148717 and 148719 outside
   calibrated use because opacity exceeds the model range. Do not clip it.

## Verification and handoff

* Build incrementally on Unity with the packaged launcher and original data
  resources. Keep `POINT_A2000_TRIAL=combined`, `POINT_CROSS_BAND_AUDIT=0`,
  zero additional POINT delay, ordinary settings and compact output. Leave
  `POINT_PARTIAL_WINDOW_TRIAL` unset. Bind the CLI version, launcher, native
  binary and inputs. Run the 123426 control and the original 129079 and
  133412 receipt tests. The focused window filter now selects 14 tests
  including `PointPartialWindow.DefaultOnlyForOrdinaryTwoMillimeterPoint`.
  Retain the two moving-mask and two-slew gap tests, three native epoch
  tests and two epoch input-binding tests. No missing or skipped controls.
* Use the configured POINT launcher with native Citlali. Paired KMP x/r,
  corrected network UTC and native occurrences feed CAL and horizontal
  pointing, moving masks, weighting and the forward map through FRUIT.
  Check `ForwardMap.WeightedPointPreservesRelativeNetworkPhaseAtMovingSourceMask`
  and `ForwardMap.WeightedPointMapsNativePhasesBothSlewsAndLeavesGap` on
  this executable. Review default-path 123426 versus the trial including
  all passes and both exclusion reasons. Broader CTest, baseline tools,
  config preflight and independent exact-revision review remain pending.
* After Grant pushes, rebuild from the published revision with the same
  launcher and one frozen recipe. Use fresh output directories and 72
  independent tasks. No saved CAL, maps, tables or success-based retries.
  Bind the original roster SHA-256
  `8a363fb97c3305fff90c7e1f456259c8263224872c669de26419814b14d6db15`.
  Apply the [survey scorecard](../point_baseline_2026-12-12/SURVEY_SCORECARD.md)
  to all 216 band opportunities. Report regressions by ID even if net yield
  rises. Compare same-cycle centroids and their motion, coverage, widths,
  S/N and early endpoints. Keep both APT strata. Inspect 137188 and 153481
  for peak migration and verify new recoveries before using them.
* The mixed historical comparison has 53 eligible M9 tables, seven eligible
  earlier tables, four completed maps without a table and eight upstream
  stops. Both brackets exist for 27 of 39 represented parents in the
  43-target first pass. Seven more parents have both brackets listed but
  need at least one recovery. Five have one listed bracket. Four are outside
  this survey. For batch BEAM select only verified pairs from the fresh run,
  checking raw files, tune readiness, APT identity and calibration separately.
