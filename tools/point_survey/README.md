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
