# Configured POINT survey candidate

This adapter belongs to the survey job. The CLI does not infer the source
or repair telescope data automatically. Use the frozen observation JSON
from the 72-pointing packet, a fresh work directory and the original,
validated survey YAML and binding after resolving the input paths locally.

```python
prepared, bound = point_recipe.prepare(
    item, cfg, binding, work / "survey-inputs", seed=seed_manifest,
    request=original_match_request, cli=native_cli)
env = point_recipe.environment(item, os.environ)
```

Write the returned YAML and binding into the job. Pass the environment to
the configured POINT launcher with the matching native CLI. Check the
upstream products with `point_recipe.check_receipts(work / "survey-inputs", products)`.
Keep the ordinary input, native clock, archive comparison and table checks.
No new correction is applied to detector time. Do not mix a shortened
131090 acquisition with its original matched APT.

The optical trial uses the matched APT and actual network time at each
occurrence for Uranus and Neptune. It changes provisional masks only for
resolved events. Paired recovery of unresolved events retains the guard
around every seed. All observations keep the 33% band rule. The March
exceptions are limited to the original four telescope hashes. Three have
two good anchors. The fourth omits the unanchored tail and reissues the APT
using the same TolProj matches, comparing detector and calibration rows.

Grant runs the Mac qualification. Call `check_recipe.check(packet, fresh_directory)`
with the frozen survey packet for the input tests. These exercise source
selection and four telescope copies without running the maps. Full end-to-end
checks on the protected and shortened acquisitions remain separate.

## POINT development baseline, 16 December 2026

Ordinary weighted POINT with in-memory CAL and window support now continues
the final stable screen and uses compact transient processing. Verbose runs
default to repeated screening and full evidence. The earlier experiments
below describe explicit overrides. See [benchmark scope](map_benchmark.md).

## Historical POINT stable screening experiment

This is a Tier 2 performance candidate against survey source
`f97bb43bfa499e135d28b56577922219cfb6fcb9`. Grant executes the checks and
reductions. To reproduce the earlier comparison, after calling
`point_recipe.environment`, set `CITLALI_POINT_STABLE_SCREEN` to
`repeat-v1` for the control or `continue-v1` to reuse the stable network
pass. Use the same binary and launcher with three workers, separate fresh
directories and the same M0 capture in both runs. Keep verbose and retained
intermediates off. The Mac comparison covers 131228, 123426 and 128578.

Only the configured POINT in-memory CAL path can continue. A changed roster
retires the provisional data and forces another screen. The first exclusion
evidence survives. The final stable pass retains the original x/r, network
occurrences and native times through the existing CAL and horizontal pointing
consumer. It still executes disturbance handling, terminal validation, band
support, weighting and feedback. The network worker owns the scratch
product until it finishes. A failure is terminal. A continued screen leaves
its screening receipt in place and its single time trace at the network root.

Run the native epoch, both-slew moving mask and gap, optical, recovery,
band support, inverse-noise and `rtc_window_support.*` tests first. Then
call `stable_screen.compare(pair, obs, revision, binary_sha256)` after
the survey scorer has populated both review directories. Each arm also
records launcher wall time in `elapsed.json`. Compare calibrated values,
scheduled slots and cause bits by inventory digest. Compare native times,
scan associations, jump decisions, detector support, all cleaning windows,
M0 and published FITS planes, fit decisions and pointing rows. Preserve
path-specific provenance separately. Any difference needs investigation.
Report preparation, process CPU, peak memory and elapsed time separately.
One pair per source is a first measurement. Reverse run order for repeat
timings before adopting the change. Independent review and wider validation
remain pending before integration.
