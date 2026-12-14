# Horizontal POINT development baseline, 14 December 2026

Grant selected the behavior exercised by the 151601 and 151599 Mac replays.
The tested source is `62f005b5b995e7bf4390717388704faff2118a65` on
`codex/point-overlap-20261214`, tree `7f077fbd216f2e1e854bfd845505e24264b2fa24`.
The commit documenting this selection changes no executable code. The scope
is POINT development. Integration, production use, automatic registration
and the 72-observation rerun are separate decisions.

## Reproduce the selection

Start with the [survey launcher and recipe](../point_baseline_2026-12-12/README.md)
and the [13 December timing and 2 mm rules](../point_baseline_2026-12-13/README.md).
Use the configured POINT CLI, observation-specific KMP reports, matched APT
and telescope record. Set these values explicitly in the job environment
after clearing inherited trial overrides. Paired recovery requires opt-in.

```sh
export CITLALI_POINT_REENTRY=paired-v1
export POINT_A2000_TRIAL=combined
export POINT_CROSS_BAND_AUDIT=0
export OMP_NUM_THREADS=6
```

Keep native network occurrence and reconstructed time through moving masks
and horizontal projection, with zero added delay. Use six workers,
`successor.rtc.window_support: per-band-33-percent-v1`, inverse-noise
weighting, observed ALS ranks 3/4/6, 2″ pixels, 30″ search, 40″ fit disk
and M0 plus up to nine feedback passes. Keep verbose output and retained
intermediates off. First-map capture and the source-window audit were
comparison diagnostics.

Paired reentry uses stable flanks around unresolved events. Insufficient
pair overlap can exclude an identified detector for its window. A network
with zero output can have both identified support shortages and exhausted
iterations. Require complete accounting, a mapped peer in the same window
and the 33% safeguard on the surviving band including inherited losses.
Record full losses too. Preserve the separate 2 mm partial-projection rule.
No relaxation of the cleaning convergence criterion.

## Owner-run evidence

Grant's incremental Mac Spack build used Clang 20.1.8 and SDK 26.5.
The 49 focused checks included moving pointing with distinct network phases,
both slews and a gap, paired recovery, overlap exclusions and mixed losses.
The evidence root is `point_replay_mac/<tested source>/` under the local
beammap archive. See `mixed-qualified.json` and each
`results/<obs>-recovery/review/` for completion, comparison and window records.

| Artifact | SHA-256 |
| --- | --- |
| Mac CLI | `00f7c0e54da0d77c44212675dc280c6ecf0dc26d539b76ded4ab85615af1144a` |
| Launcher archive | `593e2f0df8db0f029fdb7d5e0eec21e08e5c795b8fc5b423070ec8e94d2f59ef` |
| Mac mixed replay script | `4daa4afae09b53b78353101bb6f79587106aafd1e394d5f42d4da2b9a84c1b03` |

Both observations reached M9 with eligible three-band tables. Control
151599 retained the band results of `cf2b7efbad8d224a44b2e681f6025be233a9d6b9`.
151601 gave the following horizontal offsets. Archive comparisons can
include APT reference differences.

| Band | Az | El | Distance from archive M9 | Movement since M0 |
| --- | ---: | ---: | ---: | ---: |
| 1.1 mm | +4.29″ | −4.12″ | 1.075″ | 0.139″ |
| 1.4 mm | +3.69″ | −3.73″ | 1.166″ | 1.648″ |
| 2.0 mm | +4.00″ | −4.29″ | 1.056″ | 0.216″ |

In scan index 1, window [1220, 2440), the 1.4 mm 7.5″ aperture around
the archived M0 center had 2,311 scheduled and 1,559 eligible samples.
NW8 had zero output throughout. NW7 and NW9 mapped 1,545 at M0 and M1.
NW9 reached the iteration limit starting at M2. NW7 mapped 205 at M2,
then 194 at M3–M9. At M9 the surviving loss count was 1/62, versus
140/201 including omitted networks. Track [NW9](../../doc/RETAINED_DEBT.md#point-151601-nw9-convergence)
without adding a source-coverage veto.

## Reading the 2 mm signal-to-noise ratio

For 151601 the fitted amplitude and its conditional uncertainty are in
mJy per nominal beam. The statistic is their ratio.

| Map | Amplitude | Conditional uncertainty | S/N | Noise reference |
| --- | ---: | ---: | ---: | --- |
| M0 | 1,836.34 | 9.844 | 186.54 | M0 |
| M8 | 6,501.86 | 9.086 | 715.56 | M0 |
| Published M9 | 6,570.44 | 6.576 | 999.15 | M9 |

In `tools/timestream_successor`, `configured_point_feedback.py` reuses
the initial noise model. The final fit in `configured_point_products.py`
calls `point_reference.measure_forward` on the published map, including
via `configured_point_parallel.py`. It learns the noise model again.
`point_expected.py` propagates it through the local fit sensitivity.
The frozen reference label therefore has different origins across these
records. Control 151599 reached 1,177.38 at M9.

Label these references separately. For a consistent trajectory evaluate
the final fit sensitivity under the M0 model too. Check uncertainty against
repeat or split data with comparable coverage before interpreting this
ratio as empirical precision. The existing fit cut is unchanged.

## Work before the fresh survey

The [previous roster](../point_baseline_2026-12-13/observations.csv) accounts
for 60 eligible tables. Four March cases, four Uranus cases and 151601
bring the cumulative count to 69 of 72 across different trials.

1. Bring the March telescope input handling into the runner. Reproduce the
   two-anchor corrections on 129686, 129688 and 130153 and the 144-row
   unsupported tail omission on 131090 with matching detector support.
   Preserve original inputs and verify all clocks. The four Mac replays
   reached M9 at `05b7c4b5f72339d86d5bc885088992b86f6d25ff`.
2. Combine the separate bright-source work at
   `92592fdbf3699cb5d9d2c325ed50f8aa2d9ca2bc` with paired recovery.
   Both protection arms recovered 143121, 143139, 143441 and 143459.
   Select one planet policy and check the combined path on the four
   challenges and six controls before freezing it.
3. Test 131228 with paired recovery. Its original 1.1 mm acquisition loss
   was 1,230/3,533, upstream of map windows. Keep 148717 and 148719 as
   expected calibration exceptions. Their opacities of 0.299 and 0.288
   exceed the 0.25 limit. Do not clip them.
4. Review and qualify one exact combined revision and recipe on Unity.
   Include native-time consumer checks and the successful 123424/123426
   and 151599/151601 pairs. Freeze the [scorecard](../point_baseline_2026-12-12/SURVEY_SCORECARD.md)
   with coverage and noise-reference reporting. Run independent fresh jobs
   for all 72, recording early endpoints, losses, table eligibility,
   centroid changes, APT provenance and paired bracket availability.
   Grant owns builds, tests, reductions and GitHub publication.
