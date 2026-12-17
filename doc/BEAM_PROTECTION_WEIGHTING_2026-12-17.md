# Neptune 137758 · source protection and weighting

Grant requested separate comparisons. Tier 2 development on the clean
2f4b2b5a89b343aa7ae28d68a9d8add508c99103 baseline, branch
codex/beam-protect-20261217. Engineering Governance, Timestream Successor
Governance and Review and Conformance apply as in the prior
[shared work order](SHARED_REDUCTION_2026-12-16.md). ADRs 0018, 0024 and
0025 apply. Grant owns builds, tests, Unity execution and adoption.

## Matched template membership · 137758 a1400

Grant's common385-u44hfgeg comparison rebuilt the control and experimental
weighting templates from the intersection of the two 500-detector libraries.
On the same 1,013 paired fits the median end-to-end flxscale increase was
11.36% originally and 11.78% with common membership (quartiles 5.37% and
20.05%). The difference between those medians is 0.41 percentage points.
The median paired change is 0.35 points. With the control map and pixel
weights held fixed, swapping only the template gave 8.56% and 9.13%.
The latter remained 9.00% on 399 detectors outside both original libraries
and 9.36% on all pairs with a common pixel mask. A change in membership
cannot account for this shift. Investigate the normalized profiles of the
same contributors before reconsidering weighting. No optical inference.

## Adoption · 2026-12-17

Grant selected the protection arm of job 3305317 for the development baseline.
The trial source remains pinned at 60435049dc51e4fa25d8fc4f24042abcc57990f2.
The baseline starts at 56ec94cc0543652521e36e8e8da113fba8e34836 on
codex/beam-baseline-20261217. Grant owns execution. Engineering, successor
and review governance were reviewed for this bounded follow-up.
Use finite feedback and registered centers together when available for
native BEAM detector processing. No center means no implicit origin disk.
Keep the configured radii, open disk boundary, full variance estimator,
resets, cuts, N+4 and the native network sample-to-pointing path. No trial
environment variable is required. POINT and SCIENCE retain their prior
center/edge policies. This branch does not include the weight cap or
the pending output optimization.

Unity qualified 54 checks on the trial source. All three arms completed five
passes with matching native occurrences, times, associations and pointing.
Protection gained seven and lost one accepted fit, with no central losses.
Weighting gained 19 and lost 13. These are fit-cut changes only.
The new combined default requires Grant's incremental Spack build, shared
qualification including explicit unknown versus origin on both slews,
and matched 137758 replay before promotion. Neither pinned packet is changed.

## 1.4 mm calibration follow-up

Grant authorized the local saved-product diagnostic
`amplitude_weights_137758.py` for job 3305317. The three statistics files
matched the published digests. After omitting fully flagged detector-scans,
positive weight counts matched the network reports on all 199 scans for
NW7–9. Join the three arms by network, tone and UID. Compare detectors
accepted in each pair, taking the median percentage change per detector.

| Change from control | Matched | Local peak | Gaussian amplitude | Template amplitude | flxscale |
| --- | ---: | ---: | ---: | ---: | ---: |
| Protection | 1,016 | 0.00% | 0.00% | −0.12% | +0.12% |
| Experimental weighting | 1,014 | −0.45% | −0.38% | −10.21% | +11.36% |

With experimental weighting, 1,013 used the empirical template in both
arms and the same one used the Gaussian fallback. The product of calibration
amplitude and flxscale stayed fixed. The ratio of the two flxscale medians
gave a different summary (+13.95%). Neither measures absolute accuracy.

Only 140 matched detectors used pass 5 in both arms. Of these, 126 identified
the same closest scan in both arms (10 NW7, 28 NW8, 88 NW9). Compare that
scan's coefficient divided by the sum of the detector's scan coefficients.
Its median relative change was −60.60%. Spearman correlations of that change
with Gaussian amplitude, template amplitude and flxscale changes were +0.08,
+0.18 and −0.18. Median template amplitude fell 11.12% for the 94 whose
share decreased and 11.77% for the 32 whose share increased. This subset
overrepresents NW9. The last-pass coefficients cannot describe maps frozen
earlier or individual pixel weights.

Each arm rebuilt the band template. To distinguish a changed template from
a changed spatial weighting of the fit, hold each signal map fixed and
vary the template and pixel weights independently. Track fitted background
and included pixels. The saved comparison alone cannot isolate those effects.

## Frozen comparison (historical)

Use one incremental Unity Spack build of citlali --beam-v3. Start each
reduction independently from standard run-336eVq9p, its saved continuous x,
137741 and 137759 brackets, acquisition identities and soft fit prior.
Keep the native epoch decision, network occurrence, +16.384 ms telescope
lookup at 122.0703125 Hz, naïve detector maps, full eigensolve removing
three modes, FRUIT, five-pass ceiling, radii and cuts fixed. Check both
slews, distinct phases and a gap at the native consumers before launch.
Compare the delivered occurrence, time, pointing and association arrays.
Each explicit BEAM_NOISE_TRIAL value selects one plan. Ordinary runs
retain their previous behavior. A PCA benchmark override is incompatible.

* control uses the historical training masks and full variance weights.
* protection uses the union of available finite feedback and registered
  15 arcsec disks for centering, grouping, cleaning, detector rejection
  and full noise weighting. A genuine origin remains valid. With no known
  center, do not invent a disk around (0,0). This can expose the M0 signal
  of a central detector to cleaning. Check central detectors separately.
  The soft fit prior supplies no independent cleaning sites in this recipe.
  Both TOD inverse-variance rejection limits are zero. The rejection
  difference alone cannot affect this observation. Retain the open BEAM
  disk edge and the closed POINT and SCIENCE noise edge.
* weighting retains the control masks and PCA. On measurement scans only,
  PTC estimates the reference variance after the existing model subtraction
  and line audit and before PCA, independently within each native network.
  Use the POINT/SCIENCE leave-one-out median regression on unflagged,
  source-free samples in detector signal units. Limit the positive full
  inverse variance after restoration to the inverse reference variance
  before the unchanged group resets. Keep a missing reference advisory.
  Leave zero weights and locator weights unchanged. This isolates the
  weight floor from whitening, ALS, fit selection and new vetoes.

## Interpretation and gates

The trial emits one row per scan and network per pass. Unknown centers
and origin-only samples refer to the input. Counts in known disks refer
to each arm's own prior-pass positions and can move between arms. They
cannot establish recovery at an independent position. Positive, limited
and unavailable count detector-scans before weight resets. Count surviving
support again after resets. Check fit flag transitions by detector identity,
network and band, position shifts, width changes, map RMS and flux-scale
dispersion for the same accepted detectors. A tighter distribution alone
does not establish accuracy. Inspect central losses and unexplained changes
before extending to 143138 or 134784. No new production cuts or defaults.

At trial preparation, shared consumer tests, builds, archive evidence,
broader CTest, baseline and config checks, independent exact-revision review
and integration were pending. Stop on inconsistent identities, masks
admitting invalid data or a changed control. No change to POINT/SCIENCE
input selection, published units, estimator semantics or feedback budgets.
