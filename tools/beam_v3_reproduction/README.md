# V3 tune fitting and continuous readout used for the BEAM survey

Start with [the network fitter](front/readout_tunes.py), [the fit screen](front/standard_tune_fit.py)
and [the native readout driver](front/readout.py). The survey ran these outside
the Citlali executable. The parent of this snapshot is the exact BEAM consumer.
This branch preserves the standard V3 survey, excluding experimental refits and
the subsequent NW8 binding trials.

Unity array 3410550 used packet
`26b431566148ad54b5db0207d1bd3dd2c0ecf07ec84807fcfeeee151a7534908`.
[Campaign checksums](campaign.sha256) are the corresponding entries from its
manifest. [Support checksums](support.sha256) cover the inherited exporter,
binding and Python sources. [Generated checksums](generated.sha256) are the
five source digests from the Unity build receipt. These checks identify code.
Rebuilding with another compiler can change the executable and numerical output.

## Revisions

All repositories belong to [toltec-astro](https://github.com/toltec-astro).

| Repository | Revision | Role |
|---|---|---|
| [tolteca](https://github.com/toltec-astro/tolteca/tree/77740e04f0892ada6d24b0d307b8f0bddf554240/examples/tune_model_comparison) | `77740e04f0892ada6d24b0d307b8f0bddf554240` | V3 model, fit.yaml, measured-sweep QA |
| tollan | `eb4f1739f6dbf6572de8fd21c895a716b9552fcc` | Python support |
| kidscpp | `1f04c1a1751e6f49f4203dc84f2a2e4e7e601d56` | Base for both C++ exporters |
| tula | `c688da001854d95fc917f3bf5b6d0fe5e54b671d` | Headers |
| citlali | `eaf6b571fafeee3728c69b19c8bd6928a4748b9b` | Five-pass parallel naïve BEAM consumer |

## Inspect the actual sources

Run from this directory with full local Git clones containing the pins.
The three support repositories have the branch `codex/grant-tune-comparison-20261120`.
Use Python 3.12 or later. The helper writes only to a new directory, runs no
build, and needs no observations or Unity connection.

```bash
repos="$HOME/GitHub"
out="$PWD/survey-sources"
PYTHON="$HOME/tolteca/bin/python" bash prepare_sources.sh "$out" \
  "$repos/tolteca" "$repos/tollan" "$repos/kidscpp" "$repos/tula"
```

Compare `scalar/kidscpp/include/kids/{model/joint,reduce/timestream}.h`
against the corresponding files under `joint/`. The scalar copy has the original
headers. [patch_joint.py](front/patch_joint.py) and [prepare.py](front/prepare.py)
apply the checkpoint and flag-stream changes to the joint copy and generate
the driver from [continuous.cpp](front/continuous.cpp). Each directory has a
CMake target `v3-packets`. The original Unity build used Spack
`nuefnc6fkaul2m5x7l2x6qbblvsxezoe`. [build.sh](front/build.sh) is the
historical site-specific joint build recipe.

## What changed in the front end

1. The driver binds each network's raw file and sweep to its physical channels
   and selected calibration block. [schedule.py](front/schedule.py) dispatches
   four networks concurrently. The fit adapter screens initial Q within
   500–200,000 and records high starts above 100,000. An invalid start blocks
   its group. [tune_bounds.py](support/tune_bounds.py) supplies the initial
   values. [detector_routes](support/v3_pole_cost_native.py) binds the model
   components. Inspect `fits/models/detectors.tsv` for the actual admission
   decisions. QA warnings alone do not define that ledger.
2. [make_readout.py](support/make_readout.py) handles the scalar route and
   shared packet bookkeeping. The joint route follows a group continuously
   through successive native rows. It preserves gaps and resets at invalid
   I/Q boundaries. [balance.py](front/balance.py) and the 137758 cost table
   distribute groups across workers. Each group retains its native order.
3. [plan.h](front/plan.h) and [fast.h](front/fast.h) implement the guarded
   solver. Eligible groups learn a squared-residual threshold from clean
   exhaustive solves. An ambiguity or domain failure latches protection.
   If the group took shortcuts, the driver replays its entire observation
   from row zero with exhaustive multi-start searches, replacing both x and
   validity for the group's original columns. See `retro.csv` and
   `retro.json` for the before/after counts.
4. [qualify.py](front/qualify.py) records the five-group 137758 test. The
   original Unity qualification (3410549) protected 358 known ambiguous
   group rows, including 13 earlier NW5 rows. This test does not measure
   missed ambiguities in groups that never trigger.

## Reproduction boundary

The following is the survey invocation for **already prepared** inputs in the
pinned Python environment. The environment must actually import the pinned
TolTECA and Tollan packages. `BEAM_V3_RELEASE` selects the recipe and support
files. It does not install the packages. The campaign-specific input and QA
scripts here document the original TolProj bindings and require its site
inventory. No observation data, credentials, compiled products or Slurm
submission are included.

```bash
# here = absolute path to this directory, out = reconstructed sources
# obs = observation number, run = fresh attempt with v3/input.yaml
# apt = acquisition APT named in that YAML, tunes = Bash array of
# --tune /absolute/path.nc pairs, one per selected network
export BEAM_V3_RELEASE="$out/release" V3_PACKET="$here/support"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
# 16 CPUs allocated. RETRO_BINARY names the qualified joint exporter.
"$vpy" -Bu "$here/front/readout_tunes.py" --network-jobs 4 --obsnum "$obs" \
    --config "$run/v3/input.yaml" --apt "$apt" "${tunes[@]}" --out "$run/v3/fits"
"$vpy" -Bu "$here/front/readout.py" --config "$run/v3/input.yaml" \
    --models "$run/v3/fits/models" --out "$run/v3/readout" --workers 16
```

The frozen driver expects `SLURM_CPUS_PER_TASK=16` and verifies the archived
scalar executable at the Unity path in `support/make_readout.py`. The survey
scalar SHA-256 was `afdfb7905f6dccab5e397fbf7029be7d74373892ed5f834644b067c1a9dd6512`.
The joint SHA-256 was `1340df82fc89ead575d82b171ab18f4da6228d01bba1c018a709c585ade8ec30`.
For another site, qualify and record the new builds separately. The archived
`front/check.py` also refers to Grant's original local source checkout.
Source reconstruction alone establishes no new science qualification.

Readout ends with physical optical x and validity in native network row and
ledger column order. The `citlali --beam-v3` consumer reconstructs each
network's epoch and samples telescope pointing at network time plus 16.384 ms
for this 122.0703125 Hz survey. The relevant consumer checks are
`BeamNativeTime.ParallelMapsMatchBothSlewsAndCommitAtomically` and
`BeamSparseNetwork.CorrectedEpochThenLookupReachesPixelsOnBothSlews`.
For comparisons, retain obsnum, network, native occurrence, time and detector
identity. Compare flags and support separately from common-valid x.
