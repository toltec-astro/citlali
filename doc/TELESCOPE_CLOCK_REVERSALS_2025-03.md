# Telescope clock reversals in March 2025

## Operations finding recorded 14 December 2026

Kamal checked the telescope logs and reported that he was working on
GPS/NTP synchronization in March 2025. He attributed the observed clock
reversals to that work. The timing of the events agrees with his account.
The dates below bound detections in the available files. They do not
establish the exact maintenance interval or a verified fix date.

## Telescope evidence

The local survey covered 684 nominal 50 Hz telescope records from 660
observations (68.66 nominal hours) between March 2024 and September 2026.
It selected one file per date, observation, subobservation and scan,
preferring original filenames (416) over recomputed copies (268).
It counted negative adjacent differences in `Data.TelescopeBackend.TelTime`
in acquisition order. Multiple reversals can occur in one observation.

| Sample | Observations with reversals | Backward steps |
| --- | ---: | ---: |
| Before 8 March 2025 | 0 of 23 | 0 |
| 8–19 March 2025 inclusive | 16 of 23 | 60 |
| After 19 March 2025 | 0 of 614 | 0 |

The later sample spans 58.59 nominal hours, with only two observations
after 4 March 2026. This is a selected archive with gaps in coverage.
The absence of later detections does not establish continuous clock health.

| March 2025 | Observation numbers with reversals |
| --- | --- |
| 8 | 129652, 129660, 129686, 129687, 129688 |
| 10 | 130021, 130023 |
| 11 | 130153, 130155 |
| 12 | 130311, 130313, 130337 |
| 16 | 130922 |
| 18 | 131089, 131090 |
| 19 | 131245 |

At all 60 reversals, `Data.TelescopeBackend.TelUtc` and
`Data.TelescopeBackend.TelLst` also stepped backwards. To allow for scan
motion, compare the coordinate increment at the step with the mean of
the two adjoining increments. `Data.TelescopeBackend.SourceRaAct` had
negative excess at all 60 steps (median −0.563″ in RA coordinate angle).
`Data.TelescopeBackend.SourceDecAct` showed no consistent sign (median
absolute excess 0.040″). These are local changes, not absolute pointing
errors. The largest reversals, 18.099 s in 130155 and 21.975 s in 130311,
were seen in recomputed files. Check the originals before repairing them.

## Consequences for reductions

The four affected POINT observations in the 72-pointing survey have
matching `TelTime` anomalies in original and recomputed files. The trial
brackets the affected interval with valid times for 129686, 129688 and
130153. For 131090 the trial omits the final 144 rows because there is
no second anchor. These are observation-specific replay choices. The
operational explanation alone cannot verify missing records or authorize
automatic interpolation. Keep original times, row identities and the
disposition of any affected rows. Check the parent BEAM records separately
even when both POINT brackets succeed.

Keep telescope clock integrity checks in place. This finding is independent
of the TolTEC network whole-second UTC ambiguity and the provisional
[122 Hz BEAM lookup offset](BEAM_TIMING_ON_SKY_2026-11-30.md).
[Native network time](SCIENTIFIC_CONVENTIONS.md#native-network-time)
continues to govern assignment of detector samples to pointing.

## Evidence locators

Grant's local collections under `beammaps_refactor/point_telescope_six/`
include `march-check-h9s3s6c9/{actual,steps}.csv` and
`tel-inventory-l9wbxs4b/`. The latter contains the following survey outputs.

| File | SHA-256 |
| --- | --- |
| `monthly.csv` | `d23c47aff05ee598ada116b571cbe4af04c7b9bf0ac8778da6e958f5630ab674` |
| `records.csv` | `67d4d91fb4b08945f60a079455156a44a439fefc694cb20277a414fd56e0d866` |
| `events.csv` | `0a801fd721c35cadbf4ae39e4b9c39b3c2e8fea18b3d71316ca0b457fad36fa3` |
