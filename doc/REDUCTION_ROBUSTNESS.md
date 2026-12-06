# Qualifying scientific checks on archive observations

The aim is to deliver trustworthy pointing tables, detector calibrations and
maps across the archive. Count how often the pipeline delivers one **and**
whether it is scientifically usable. This development strategy was recorded
on 2026-12-06. Changes to an accepted cut or publication rule require a
separate decision.

## Decide what a failed check tells us

| Finding | Action |
| --- | --- |
| Wrong detector or observation, inconsistent input bindings, corrupt required data, or pointing evaluated on the wrong network clock | Stop the calculation that relies on that input. Identify the broken assumption and withhold its dependent products. |
| An established cut finds too few eligible samples for one detector in one window | Flag the detector in that window. Stop for investigation if **more than 33%** of the band's entering detectors lack sample support in that window. Otherwise continue with those that have support. Report band totals and network counts, distinguishing new exclusions from inherited ones by detector identity. |
| A proposed diagnostic cannot establish optical response or gives a warning | Record the reason for the named detector, band or observation. During evaluation, run the established reduction with its existing cuts and record what the proposed rule would have excluded. Keep unresolved response distinct from measured weak or reversed response. |
| No eligible detectors reach a stage for a band | Mark that band's product unavailable and name the upstream decision. A loss percentage for an empty entering population is undefined. Preserve independently usable products and hold downstream products that require the missing band or bracket. |

## Before a new diagnostic can veto data

1. State the failure it is meant to catch, what it would exclude, and what
   result would justify adopting it. Select archive observations in advance,
   including known good products and known failures in the bands concerned.
2. Compare the proposed decision with the established route on the same
   inputs and settings. Keep every selected observation in the count,
   including runs that stop. Report usable products kept, lost and recovered,
   bad products caught or still accepted, and cases with insufficient evidence.
   For POINT, check centroid agreement with an independent reference and count
   false source identifications alongside usable pointing tables delivered.
3. Present that comparison to the owner before enabling the veto. A unit test
   can verify that a cut fires at its threshold. Its cost in real pointings
   and its value in preventing bad calibrations come from the archive
   comparison. If the evidence is inconclusive, keep the diagnostic advisory.

## Why the distinction matters on POINT 137741

In Neptune 137758 campaign run `run-VyCCAcSD` (job `2708678`), RTC excluded
**5 of 944** entering 2.0 mm detectors for sample support. NW11 lost 2/485
and NW12 lost 3/459. The band continued at **0.53%** loss.

The optical check then reported **881 unresolved** because cross-band
corroboration was unavailable, and recorded a further **80** as
`prior_unavailable`. It retained zero. Of the 881, 877 had a positive
same-band response estimate. Whether
those detectors could support a trustworthy pointing remained an open
scientific question. At weighting, zero detectors entered the native segments
and zero were newly excluded. The band summary nevertheless reported the five
inherited exclusions as **5/5** on scans 0–5. The immediate reason the band
could supply no map was the empty optical selection. Raising the window-loss
threshold would leave that cause in place.

The owner-collected records are `detector-health.json`, `window-support.json`
and `window-support-a2000.yaml` under
`campaign/137758/run-VyCCAcSD/point-137741/`.

## Keep the 137758 tune comparison matched

The tune question is whether the refit gives more trustworthy 1.1 mm beams.
First check for already accepted pointing tables for **both 137741 and
137759**. Verify their observation identities, time coverage, coordinate
frame, units and correction convention. If suitable, bind the exact same
tables to the standard and refit runs, retain their provenance, and keep the
frozen beam scorecard and all other settings fixed. Record the result as a
tune comparison. Qualification of the routine raw-to-APT route still requires
the refactor to produce its own usable brackets. If either reference is
unavailable, record the missing prerequisite before launching the comparison.
