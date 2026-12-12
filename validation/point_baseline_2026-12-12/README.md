# Horizontal POINT development baseline, 12 December 2026

Use this snapshot as the comparison for the next beammap bracket investigations.
The snapshot puts the native program and the Python files used together on
Unity in one checkout. The original survey and replays used separate checkouts.
The [frozen survey scorecard](SURVEY_SCORECARD.md) describes the original arm.

## Source and recipe

- The native replay revision is `cfe1a4b1ff123955a011aee75638c00ef30902c5`,
  two commits after the survey revision `c1eac6955313d69fbb85fedaf37d610d9ea4f4a6`.
  Native code and tests come from the replay revision unchanged.
- The Python launcher starts at `bab2455481b0799df184af06590bede1d0a3cf56`.
  The survey applied radius, capture, m5 and neighbor patches in that order.
  Their contents are already included here. The Unity [launcher manifest](launcher.sha256)
  covers all 266 Python files under `tools/timestream_successor`.
- Invoke `tools/timestream_successor/configured_point_cli.py` with the native
  Citlali executable and an observation-specific `citlali-point-v2` YAML.
  The survey explicitly set `POINT_A2000_TRIAL=combined` and
  `POINT_CROSS_BAND_AUDIT=0` for POINT. The first setting keeps individual
  2 mm response checks and treats cross-band disagreement as advisory.
  Preserve the observation's paired KMP inputs, matched APT and telescope file.
  Native network times drive moving source masks and horizontal projection.
  POINT uses zero additional timing offset here.
- Use `successor.rtc.window_support: per-band-33-percent-v1`, noise-weighted
  observed ALS with ranks 3/4/6, 2″ containing pixels, 15% map coverage and
  up to nine FRUIT applications after M0. Keep verbose output and retained
  intermediates off. First-map capture and window audits are optional.
- Horizontal POINT searches within 30″ and fits supported pixels in the 40″
  disk. A supported feedback footprint may touch the disk edge or border
  unsupported pixels. Record the warning and continue requiring support for
  every admitted pixel. An unavailable source model can leave a valid early
  pointing table. Check the actual endpoint and all three fit decisions.

The replay excludes a fully accounted zero-output network interval after
cleaning exhausts its iteration budget or every entrant lacks eligible input.
Another network must map samples in the same interval and the remaining
networks must pass the band loss check. The earlier decision is recorded.
This does not recover the excluded samples, change ALS convergence or extend
the exclusion policy to SCIENCE. The source aperture is measured independently
of the continuation decision.

## Owner-run evidence

Unity used the Spack build with GNU 13.3.0 and DAG
`nuefnc6fkaul2m5x7l2x6qbblvsxezoe`. Survey setup recorded 22 passing
launcher tests. Replay qualification job 3050787 recorded eight passing
window tests and two passing forward-map tests, including moving source
masking, independent network phases, both slew directions and a gap.
The qualified native executable SHA-256 was
`aa3d9d598969a18172a3a09cf094427136cf166567425a8845bfab0ac751669f`.
The launcher manifest SHA-256 was
`ab2ffa923ee4569ee8c016fb4e4e1fd386ff15f00bd9832b7d2d0ea824d9fb26`.

| Unity array | Campaign | Run key | Usable three-band tables |
| --- | --- | --- | --- |
| 3043631 | point-72-survey | `b6781ca51d643fc82fdab8da80203feeb14ae7abd01462a73ec9204d55c11208` | 42 of 72 |
| 3050788 | point-window-replay | `38f0f6c70d8fc2f670743c7dd720da512d93a4722df5a94fa324b76d6c61b862` | 2 of 2 |
| 3086915 | point-window-replay | `fa89ae3d194ef466aa7d7bc0bbdb6d826e18b0ac3a09e6c3166b206eca0beedc` | 14 of 15 |

Only the 17 original window stops were replayed. Combining their outcomes
with the unrepeated survey rows gives **58 of 72 usable tables** and **26 of
39 beammaps with both brackets available**. The last array produced 12 M9
tables and two M0 tables (144176 and 153143). Pointing 143139 still lacked
1.1 mm core support. Inspect 153481's 2 mm centroid motion separately.
Archive positions can differ with the APT. Compare the same cycle and the
change since M0.

The remaining 14 pointings are 123424, 123426, 129686, 129688, 130153,
131090, 131228, 143121, 143139, 143441, 143459, 148717, 148719 and 151601.

This is a source snapshot for continued POINT development. The combined
checkout has not been rebuilt or independently qualified as a release.
Canonical integration, production use and registration of pointing tables
remain separate decisions.
