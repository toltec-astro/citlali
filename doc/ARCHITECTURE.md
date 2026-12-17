# Citlali Architecture

## Scientific operations across modes

[ADR 0025](adr/0025-shared-scientific-operations.md) requires a single owner
for each operation used by multiple modes. Keep the choice of estimator,
input domain and product distinct from the implementation of the operation.

## Reduction boundary across modes

The [native reduction rule](adr/0024-native-reduction-boundary.md) governs new
work. Starting with the rendered configuration and its declared inputs, a
standalone C++ invocation owns all science decisions, iteration control and
required outputs. The mixed routes described below remain the working
reference while native replacements are qualified.

## Configured two-observation SCIENCE M0

The configured SCIENCE entry accepts the ordered 152390 and 152392 bracket
inputs in one merged YAML with `coadd.enabled: true`. It resolves both native
observation plans before reserving a single reduction. Each member runs to M0
with its own dated pointing corrections and observation session. Its native
workers close before the next member starts. The individual receipts and maps
live under `members/<obs>/` in the reduction directory.

The configured MAP product owner consumes each authenticated published signal
and its scientific support on the requested common celestial grid. It retains
one sum and count image per array. Under
`SCI-MAP:uniform_observation_coadd_coefficient@1` a supported observation
contributes once. The unshifted arithmetic mean uses the individual maps'
fixed nominal beam. Unsupported pixels have zero count and unavailable signal.
All three FITS files and their binding receipt become visible together under
`coadd/`. During execution the receipt lives in `.coadd-pending/RUN.json`.
The same file is published as `coadd/RUN.json` on success. This engineering
increment has no feedback, measured response or coadd covariance.

[Current integration and release scope](CURRENT_STATE.md) distinguish the
accepted development baseline from scientific acceptance and historical checkpoints.
The concrete `citlali_successor_input_bindings` library owns application-boundary
config/NetCDF/Tune/APT/raw binding and product loading. Production execution
and acceptance tooling link it; production no longer includes the acceptance
program. Historical telescope/mapping and masked-covariance domains remain
explicit in `successor_experiment_profiles.h`, without broader admission.
Native saved MAP/FRUIT output uses an exclusive staged-directory owner and
no-replace publication. Native RTC/CAL/PTC uses `NativeRtcOutputLayout` to
exclusively claim the final run directory and prepare selected network,
treatment, CAL and PTC directories at setup, before shared preparation or
workers. Directory existence is not completion; failed attempts are preserved
and existing paths cannot be reused. Performance logging and downstream
publishers consume prepared paths. Required FITS closes and FFTW creation have explicit resource
owners. Configured POINT's separate atomic `reduNN` creation is unchanged.

On Linux NFS the staged-directory owner writes a complete native stage into
a hidden sibling directory. The pending name points there during construction.
Publication hard-links that relative symlink to the final name and then removes
the pending alias. An existing final name stops publication. A failed attempt
retains its data. To archive or move a stage, keep its enclosing directory
including hidden entries, or copy the contents through the published name.
Configured observation FITS products are ordinary files.

Native PTC settings are checked by the private application-boundary
`NativePtcConfiguration` during setup. It resolves `NativePtcSetup` from the
verified APT array identity before native ingress (single network) or shared
preparation (observation), including every selected network before workers start.
The scientific PTC owner receives the prepared `PtcSolverRequest`; it does not
reload YAML after RTC/CAL. Observation workers recheck each network request's
exact input binding before ingress. Required `setup.yaml` records and readable startup summaries
separate configured rank, explicit override and effective rank; completion
summaries consume actual RTC/CAL/PTC receipt counts. Setup is not execution or
scientific acceptance. Existing detailed Learn/Consider/Apply receipts remain
authoritative for individual decisions.

## Current application entry points

The [accepted SCIENCE compact-source increment](../validation/science_single_2026-11-06/OWNER_ACCEPTANCE.json)
adds `configured_science_cli.py` as an explicit mode entry to the shared
configured coordinator. It currently admits only 152389_0_2. The new profile
uses existing AST FK5/J2000 TAN coordinates at exact RTC times; health/noise
source exclusion continues to use AST's corrected source-offset AltAz domain.
FITS and feedback carry the celestial center, degree axes and reference system.
The existing compact-source learner consumes tangent arcseconds through its
established unit adapter; native FRUIT still subtracts and restores the exact
sampled operand. This is not extended-field or coadd policy.

CAL and health lifetimes, APT admission, deterministic native worker pools and
the persistent array pool are shared with POINT. SCIENCE may request up to
32 native workers, bounded by discovered availability; POINT keeps its existing
twelve-worker ceiling. Ordinary mode retains in-memory transfers and detective
exports remain opt-in. `configured_science_products.py` publishes three required
maps and explicit metadata without POINT fits, table or assessment. Native
session names retain their historical POINT spelling as a shared transport
interface; no scientific decisions move into orchestration or Engine.
Grant qualified the six-worker Mac route through M5 on observation 152389.

The configured POINT parallel candidate uses `runtime.n_threads` as the CPU
worker budget. Native setup resolves the existing Slurm/affinity/hardware cap;
the Python array executor consumes that realized budget. Native health workers
own indexed network/detector results, joining before cohort identity and array
normalization. Weighted cleaning uses worker-sized batches of independent
physical segments with private matrices and evidence; the caller merges in the
original network/segment/sample/detector order. Final MAP accumulation and
required publication remain sequential. YAML configuration is resolved before
concurrent callbacks; only task-local evidence is written by workers.

`configured_point_parallel.PointArrayExecutor` owns up to three spawn processes
for one reduction. They inherit numerical-library limits before imports, own
separate array paths, and join before the next feedback pass or publication.
The same pool is reused across feedback and final fits and shut down on success
or failure; idle workers never compete with native stages for computation.
No pool, cache or observation state survives a reduction. Python worker CPU and
process-lifetime peak RSS are separate from native stage measurements; per-job
RSS values must not be summed as an observation peak. `execution.yaml` and
`RUN.json` contain execution diagnostics, not scientific identity or acceptance.

For ordinary configured weighted POINT with intermediate retention off,
`PointObservationSession` owns one native child from RTC/CAL through the
final input check after fits. Python submits the hash of
each existing development request in order. The child derives the expected
stage path, checks the bound request, publishes the stage, and acknowledges its
digest over a private pipe. Each network CAL producer fills its own
`PointCalNetwork` with channel values (mJy/nominal beam), scheduled slots
and cause bits. The CAL receipt declares their exact byte digests and memory
storage. Workers join before health begins. Health checks the original
ordered network, receipt, channels, dimensions, slots and digests and
consumes each handoff once. Python owns feedback and early stopping and
joins the child before public publication or transport release. Retained
intermediates and standalone replay use the saved channel transport.

`PreparedPointCal` retains only original CAL numerical values, scheduled masks,
coordinates, segment/occurrence associations and compact detector metadata.
One observation ledger holds original source digests and APT generations.
Every reused pass checks the same effective config and ordered network
bindings. The in-memory CAL channel data have no filesystem locator to
reopen. The full external APT generation admitted at upstream setup also
serves health. The APT owner verifies its mutable backing, including the
manifest, members and directory, at the existing integrity boundaries.
RTC and CAL name the digest of the admitted table when recording detector
factors and population identities. Each network worker consumes the request
authenticated at setup. Its locator and digest stay with the CAL handoff.
Remaining file-backed originals are checked before use and publication.
Models, residuals,
weights and products have independent per-pass ownership. Each publication
rechecks original and pass-specific inputs. The execution receipt times final
source verification separately with wall and process CPU clocks. Process
lifetime peak RSS spans upstream and maps on the in-memory route. Stage
receipts distinguish channel, original-ledger, pass-ledger and retained APT
file reads. A final receipt binds the remaining original inputs checked
after final fits, while products are still staged. The child returns the digest
of the exact final receipt bytes over the private pipe. Python verifies it
before making the observation public.

Saved CAL loading remains serial. Diagnostic comparison and standalone MAP
replay retain their single-stage execution paths.
Configured v1/historical saved MAP and JINC retain serial admission; only
configured weighted saved MAP accepts a parallel budget. Other native modes
retain their existing scheduling. Retained-standard execution is unchanged.

| Entry | Owner and behavior |
| --- | --- |
| Native `citlali` | `main.cpp` dispatches the `citlali-development-v1` request through `default_development_execution.h` and `citlali_rtc_execution`; omitted terminal defaults to `ptc`, with explicit `rtc-only`, `cal`, saved `map` and bounded `point-fruit` routes |
| Configured POINT | Python `configured_point_cli.py` orchestrates merged configuration, native subprocesses, reserved reduction directories and publication; `configured_point_*` helpers own preparation/resources/products; native RTC/CAL/PTC/MAP execution remains in C++, while Python retains configured POINT source-feedback and diagnostic helpers |
| Shared native input service | `successor_input_bindings.*` owns configuration, NetCDF/Tune/APT/raw binding and product loading for application execution and acceptance tools |
| Retained standard reduction | `standard_reduction_execution.h`, `ReductionSession`, mode processors and the retained `Engine` document compatibility and historical validation execution |

The configured POINT wrapper is a separate application interface; it does not
change the native omitted-terminal default. Packaging membership is explicit in
`configured_point_runtime.RUNTIME_MODULES`, including retained helper dependencies.
The [September bright-POINT pipeline](BRIGHT_POINT_PIPELINE.md) records the earlier
MAP / BASE-POINT development checkpoint. Later configured POINT workflow and
qualification are routed through [current state](CURRENT_STATE.md). Scientific
admission, unavailable products and production limits retain their named owners.

The accepted `configured_point_assessment` adapter snapshots existing final
POINT map/fit facts once at observation publication. It owns the versioned
`point-assessment.json` diagnostic and its serialized-byte binding; map and fit
producers retain scientific authority. The existing table handoff stays separate
from the explicitly unevaluated future rule result. Its
[interface and design handoff](POINT_POLICY_FOUNDATION_HANDOFF_2026-11-06.md)
do not authorize new rules or downstream correction behavior.


## Current development entry — owner direction 2026-09-17

The ordinary `citlali <configuration>` entry now selects the implemented
Timestream Successor. `default_development_execution.h` owns request loading and
exact input binding; `src/citlali/cli/rtc_pipeline_execution.cpp` owns the direct
application sequence using the existing typed Learn/Consider/Apply, RTC grid,
VAL terminal and `CalRtcSource` owners. The separate comparison executable is
a thin wrapper around that same application implementation. There is no legacy
fallback. The default endpoint is now PTC/VAL; explicit `cal` or `rtc-only`
requests stop earlier. The private `cal_pipeline_execution.h` adapter resolves selected
APT/TEL/config inputs, while `AstRtcCoordinates` owns the existing bounded V2
geometry on the exact RTC schedule. `CalEvidence`, `CalPlan` and
`CalAppliedSignal` implement Learn, Consider and Apply; the frozen atmosphere
and WVR owners contain their numerical rules. `ValCalOutputFacts` references
the immutable result once in a new VAL generation, without a finding per cell
or copying observation provenance. There is no ownership cycle: signal ->
plan -> evidence -> RTC input VAL; the new output VAL references the signal.

Under the 2026-09-18 owner correction, a single observation-associated WVR
reading defines constant opacity over the exact original observation interval;
multiple readings retain their source-time interpolation. The WVR owner retains
which representation was used, and the input adapter preserves raw header
update metadata. Constant opacity still uses each sample's AST elevation.
Missing or invalid opacity produces explicit unavailable CAL support. General
legacy-input conversion remains unavailable. Explicit saved-MAP and bounded
POINT-FRUIT terminals exist; they do not imply general mode or production
qualification. Missing required
pointing stops the requested CAL handoff; neither input failure selects a
successful RTC-only fallback. See `data/development/README.md` and status.

`PtcCalSource` binds the immutable calibrated realization and its exact VAL
snapshot. `PtcEvidence` learns an observed-entry configured-rank basis per
network/physical processing segment; `PtcPlan` freezes it; `PtcAppliedSignal`
executes full-rank masked application. `ValPtcOutputFacts` references that
result in one subsequent VAL generation. No `Engine` state or cross-stage
policy is added. The private PTC adapter consumes the setup-resolved request and
publishes artifacts; the numerical owner implements ALS and the explicitly
selectable pairwise covariance comparator. Parent values and memberships stay
fixed. Exact local response action is available, but an absent complete
upstream response is not manufactured. See the 2026-09-18 owner binding.

This is an active development path, not a scientific-production qualification.
Earlier standard-reduction descriptions below document the retained historical
and validation implementation, not the new default. The old canonical is a
frozen comparison, with no parallel maintenance route. Existing scientific
owners, thresholds, input identities and validity rules remain unchanged.

## APT-PROD-003 compact v2 repair boundary

The original compact-v2 repair checkpoint suspended APT-dependent validation
and new issuance pending its gates. Current representation/admission authority
is the compact-v2 record linked below; the historical suspension is not a new
blanket stop on subsequent owner-approved work. The verbose observation APT v1
contract is historical:
its detector-by-field transformation ledger is not admitted by any ordinary
producer or guardian. The current authority is
[`CANONICAL_APT_V2.md`](CANONICAL_APT_V2.md) and [ADR 0012](adr/0012-canonical-apt-v2-compact-normalization.md).

V2 is a normalized, content-addressed set of transparent ECSV components with
one root manifest and one root receipt. Its logical size is O(target rows +
fields + genuine exceptions). Citlali owns encoding, validation, issuance,
guardian admission, and publication; TolAPT owns matching science; TolProj
orchestrates only. Runtime consumers receive a scientific APT table only after
the root receipt and every component have been verified once. Bare ECSV, v1,
migration-marked v2, or synthesized fallback APTs are rejected by default.

Pointing-derived flux calibration follows the same ownership boundary. TolProj
owns correction estimation and its request/report evidence; Citlali alone
issues and admits the immutable calibrated-v2 child. The child retains the
matched detector relation, changes only positive finite `flxscale` cells under
typed exceptions, and binds its matched parent plus all three exact array
factors. Science setup selects the recorded child rather than mutating or
copying an APT into a parallel library.

## Status And Authority

This document is the canonical human-readable map of the current Citlali
software architecture. It describes the active executable path, the intended
direction of dependencies, lifecycle ownership, compatibility boundaries, and
the rules for extending the system without reopening the structural refactor.

It is deliberately honest about the transition. Citlali now has explicit
configuration, session, orchestration, failure, provenance, and validation
contracts, but much of the established numerical implementation is still
header-defined and operates through the broad `Engine` aggregate. The desired
dependency direction in this document governs new work; it does not assert
that every historical include already conforms to that direction.

Use these companion authorities:

- [`REFACTOR_STATUS.md`](REFACTOR_STATUS.md) for the current phase, gates, and
  accepted validation snapshots;
- [`APPLICATION_BASELINES.md`](APPLICATION_BASELINES.md) for named application
  and contract landmarks and their independent status axes;
- [ADR 0014](adr/0014-spack-build-foundation.md) for build-environment
  authority and `validation/citlali_v2_spack_validation_authority.json` for
  the exact Spack-backed V2 campaign binding;
- [`WP7_TIMESTREAM_SUCCESSOR_PROGRAM.md`](WP7_TIMESTREAM_SUCCESSOR_PROGRAM.md)
  and `validation/wp7_timestream_successor_authority.json` for the active
  WP-7.1 canonical-reconciliation boundary;
- [`SCIENTIFIC_CONVENTIONS.md`](SCIENTIFIC_CONVENTIONS.md) for scientific
  identities, units, coordinate frames, indexing, and validity;
- [`CANONICAL_APT_V2.md`](CANONICAL_APT_V2.md) for current compact-v2
  representation and admission; [`CANONICAL_APT_V1.md`](CANONICAL_APT_V1.md) and
  [`CANONICAL_APT_OBSERVATION_V1.md`](CANONICAL_APT_OBSERVATION_V1.md) retain
  historical v1 contracts for explicit migration/comparison;
- [`RETAINED_DEBT.md`](RETAINED_DEBT.md) for deliberate limitations, role
  owners, reopening triggers, and exit conditions;
- [`adr/README.md`](adr/README.md) for durable consequential decisions;
- `validation/product_contracts.json` for executable product requirements;
- `tools/config/config_leaf_contract_resolved.json` for low-level config
  ownership and value domains; and
- `validation/validation_profiles.json` and `validation/accepted_runs.json`
  for active numerical policy and evidence.

A disagreement among this document, executable contracts, and active code is a
defect to resolve. Historical plans and handoff notes explain how the project
arrived here but do not override the living status or this architecture map.

## Application Lineage And WP-7.1 Program Boundary

Canonical application ancestry and scientific-contract ancestry are distinct.
The canonical application authority is `codex/refactor-mainline`;
[CURRENT_STATE.md](CURRENT_STATE.md) records the accepted source. At the
historical August checkpoint it was
`cb3d568c701217ee0248c77f6dccd0bab7deef31`. Exact integrated application
`f0f423827ab321640e0cbcb003f7bf015368f694` is the Native Integration
Baseline. It is integrated and substantially validated, but it is not labeled
WP-7.1-conformant.

The WP-7.1 scientific source
`170ecea9de1ee810da7d7e45a489a4545ccd623d` and scientific closure
`20ba6ae5dcf0b90a24ac3e778a75eff0a1bbe2aa` form the separate WP-7.1
Timestream Contract Baseline. Contract closure does not select application
ancestry or prove implementation conformance, performance, observational
validation, readiness, or production authorization.

The August governance-reconciliation checkpoint placed the successor program on
`codex/wp7-governance-reconciliation`, based exactly on canonical
`cb3d568c...`. The divergent branch
`codex/wp7-rtc-fixed-decimation-authority` is preserved at committed head
`49fe73e757daa1885cd23127e8441cba47e648d2` as implementation, tooling, and
evidence input. It is not a second application authority and is not merged or
rebased wholesale. Its work may enter canonical ancestry only as a bounded
reviewed replay unit after the governance gates close.

Canonical WP-7 ADRs are 0017--0023. Their former divergent numbers 0014--0020
are provenance locators only; canonical ADRs 0014--0016 remain the Spack,
release-bundle, and stage-boundary runtime-state decisions. No runtime path in
this tree acquires WP-7.1 conformance merely because the authority documents
are present.

## System Context

Citlali is the C++ reduction engine in a larger operational system. It does not
discover reduction projects or merge the user-facing numbered configuration
files used by TolTECA.

```mermaid
flowchart LR
    user["Reduction author"]
    overlays["TolTECA NN*.yaml files"]
    tolteca["TolTECA project discovery and merge"]
    lowlevel["Generated low-level Citlali YAML"]
    raw["KIDs, telescope, and calibration inputs"]
    cli["Citlali CLI"]
    pipeline["Citlali reduction session and pipeline"]
    products["FITS, NetCDF, ECSV, CSV, logs, and provenance"]
    consumers["TolProj and scientific analysis"]

    user --> overlays --> tolteca --> lowlevel --> cli
    raw --> pipeline
    cli --> pipeline --> products --> consumers
```

The ownership boundary is:

- TolTECA owns discovery, ordering, and merge semantics for `NN*.yaml`
  authoring files, input collection, and upstream calibration selection.
- The generated low-level YAML is Citlali's immutable configuration boundary.
- Citlali owns validation and execution from that boundary through required
  product publication and provenance.
- TolProj and downstream tools own calibrator selection, higher-level
  interpretation, and analysis beyond Citlali's declared product contracts.

The CLI can technically accept and merge more than one low-level config path.
The normal TolTECA workflow supplies the generated low-level file. Citlali
records the source paths and exact merged content it actually received; it
does not reconstruct unavailable upstream overlay history.

## Active Build And Entry Points

Spack is the current validated dependency/build realization for the Native
Integration Baseline application generation. The owner-accepted
`citlali-validation/v2` campaign used the integrated `unity-gcc13` graph; it
is not build-environment-neutral. The established non-Spack CMake graph
remains compatibility and supplemental smoke-test infrastructure while release
composition and rollback decisions remain open. A successful fallback build
does not reproduce the Spack-backed V2 campaign. Both graphs must carry the
same production core source and strict-FP declarations from
`cmake/citlali_core_sources.cmake`. Their dependency discovery remains separate.
The application service is declared in `cmake/citlali_successor_input_bindings.cmake`:


| Target | Role | Active implementation |
| --- | --- | --- |
| `citlali` / `citlali::citlali` | Static library and shared include/dependency boundary | 26 implementation files from the shared CMake manifest plus the header-defined numerical and orchestration graph |
| `citlali_successor_input_bindings` | Shared internal application service | Concrete configuration and product/input binding consumed by runtime and acceptance tools |
| `citlali_rtc_execution` | Shared application-boundary execution library | Direct successor RTC sequence, used by the ordinary CLI and comparison wrapper |
| `citlali_cli` | Development executable, emitted as `citlali` | Three CLI translation units: the two versioned canonical-APT protocol adapters and `src/citlali/cli/main.cpp`, linked to `citlali::citlali` and `citlali_rtc_execution` |

The compiled library sources cover timestream enum
definitions, output-root leasing, restart-checkpoint publication, calibration,
telescope data, Gaussian models, PTC sensitivity, and map primitives. Mode
engines, much of pipeline orchestration, and mature numerical code remain
template- or header-defined. This is the current physical build shape, not the
desired final compilation boundary.

The ordinary executable entry is
`src/citlali/cli/main.cpp`. It:

1. dispatches the explicit versioned canonical-APT contract protocol, when
   requested, before reduction configuration or logging is initialized;
2. handles the uncontaminated default-config dump path;
3. initializes logging and parses process arguments;
4. applies process-control policy such as dry-run handling;
5. configures and restores the CLI run environment; and
6. invokes the successor development execution boundary, reports diagnostics, and returns
   the selected process exit code.

The contract protocol is a strict JSON request/response control boundary. It
does not serialize APT scientific data as JSON, enter ordinary reduction
dispatch, or activate the candidate product in a production profile.

No scientific processor or reusable library component may choose a process
exit code.

## Component Map

The following historical standard-reduction map describes the retained
implementation. The successor entry and its current stop are stated above;
the ownership direction and Engine restrictions continue to govern new work.

```mermaid
flowchart TD
    external["External boundary<br/>TolTECA config and raw inputs"]
    cli["Application adapter<br/>citlali::cli"]
    session["Run boundary<br/>citlali::session"]
    orchestration["Pipeline orchestration<br/>citlali::pipeline"]
    config["Typed requests and validation<br/>citlali::config"]
    modes["Mode processors<br/>Lali, Pointing, Beammap"]
    engine["Engine compatibility aggregate"]
    rtcptc["RTC and PTC processors"]
    maps["Mapmaking and filtering"]
    models["Calibration, telescope, KIDs, and data models"]
    outputs["Required product and provenance adapters"]
    errors["Canonical error contracts"]
    products["Published reduction products"]

    external --> cli --> session --> orchestration
    orchestration --> config
    orchestration --> modes --> engine
    engine --> rtcptc
    engine --> maps
    engine --> models
    orchestration --> outputs --> products

    config -. "validated request and plan" .-> engine
    rtcptc -. "data and diagnostics" .-> outputs
    maps -. "maps and fits" .-> outputs
    errors -. "failures propagate upward" .-> session
```

The solid arrows describe control and implementation use. Failure propagation
moves in the opposite direction through return values and exceptions until the
session classifies it and the CLI applies process policy.

### Dependency Rules For New Work

1. `citlali::config` and scientific value contracts are lower-level islands.
   They must not depend on CLI policy or the mutable engine aggregate.
2. `citlali::session` is the reusable run/result boundary. Its only pipeline
   dependency should be a narrow run-owned service such as profiling, not
   scientific mode state.
3. `citlali::pipeline` owns orchestration and cold-boundary policy. It may
   invoke mode and numerical interfaces, but it must not depend on CLI process
   behavior.
4. RTC, PTC, mapmaking, calibration, and telescope code must not depend on the
   CLI or select process outcomes.
5. Output adapters consume explicit product identity and state. Required
   output failures propagate; they are not converted to log-only success.
6. New cross-cutting mutable state does not go into `Engine`. Add a bounded
   owner or pass an existing context explicitly.
7. A new reverse dependency requires an architectural reason, a focused test,
   and documentation. Convenience alone is not sufficient.

Historical exceptions remain in the header graph. In particular, engine
headers include many pipeline helpers, and pipeline templates operate on
engine-shaped arguments without always naming an interface. These are finite
compatibility costs, not patterns to copy.

## Retained Standard-Reduction Control Flow

This compatibility/historical runtime is a session around fresh reduction
inputs and a selected mode processor. Current successor and configured POINT
entry points are distinguished above.

```mermaid
sequenceDiagram
    participant CLI
    participant Session as ReductionSession
    participant Inputs as Config and IO inputs
    participant Processor as Selected TOD processor
    participant Pipeline
    participant Output

    CLI->>Session: run(operation)
    Session->>Session: reset run-owned profiler and enter running state
    Session->>Inputs: load low-level YAML and create SeqIOCoordinator
    Inputs->>Processor: select Science, Pointing/OOF, or Beammap
    Processor->>Processor: validate config and configure runtime
    Processor->>Output: acquire exclusive output-root lease
    Processor->>Pipeline: prepare initial geometry
    loop fruit-loop or learning iterations
        Pipeline->>Pipeline: begin iteration and allocate buffers
        loop observations
            Pipeline->>Pipeline: prepare observation inputs and calibration
            Pipeline->>Processor: setup and run mode TOD pipeline
            Processor->>Output: write observation products or accumulate coadd
        end
        Pipeline->>Output: write coadd/filter/fit/finalization products
    end
    Processor->>Output: publish config and execution provenance
    Processor-->>Session: ReductionResult
    Session-->>CLI: classified status, diagnostics, roots, and provenance
```

### Startup

`load_standard_reduction_inputs` loads the accepted YAML and constructs a
`SeqIOCoordinator` for the configured input collection. Processor selection
constructs one of these by value:

- `TimeOrderedDataProc<Lali>` for science;
- `TimeOrderedDataProc<Pointing>` for the distinct pointing and OOF reduction
  identities, which deliberately share one numerical processor; or
- `TimeOrderedDataProc<Beammap>` for Beammap.

`TimeOrderedDataProc` owns its mode engine by value. The selected variant is
local to the session operation, so a subsequent run constructs fresh config,
coordinator, processor, and engine state.

### Runtime Preparation

Before scientific execution, Citlali validates the startup schema, reads the
typed configuration, constructs effective execution plans, reports config
diagnostics, configures logging and thread policy, and acquires an exclusive
lease on the output root. The lease prevents two Citlali processes from
publishing into the same reduction directory at the same time.

### Geometry, Iterations, And Observations

The initial observation pass establishes map extents, map coordinates, coadd
geometry, and observation-resolved setup needed before iteration. It is
outside the fruit-loop back edge.

Each reduction iteration then:

1. begins the fruit-loop, mapmaking, pointing, post-processing, and Beammap
   lifecycles that apply to the selected mode;
2. prepares iteration output layout and buffers;
3. visits each input observation in order;
4. prepares calibration, sample rate, detector diagnostics, telescope and
   pointing data, map buffers, timing gaps, and output layout;
5. runs the selected mode's RTC/PTC and mapmaking pipeline when enabled;
6. writes raw observation products or accumulates the observation into a
   coadd; and
7. writes iteration coadds, filtering/fitting products, learning records, the
   required restart checkpoint when fruit loops are enabled, and finalization
   outputs.

The next fruit-loop iteration returns to step 1. It does not rerun TolTECA
merge logic or the initial geometry pass.

An exact fruit-loop continuation is initialized at the iteration boundary from
an explicit completed reduction directory. The local iteration owner restores
the compacted operational learning state and absolute next iteration before
the loop begins. The first resumed pass reads the source map from that completed
directory and publishes into a newly prepared output layout; following passes
use the ordinary preceding-output rule. The checkpoint is required and atomic,
and incompatible observation order, fruit-loop type, learning policy, schema,
or state fails before science execution. Diagnostic learning history is not
runtime state and is not restored. See ADR 0006.

## Scientific Data Flow

The control architecture wraps, but does not replace, the established
scientific data path.

```mermaid
flowchart LR
    inputs["KIDs and telescope inputs"]
    calibration["Existing APT/calibration, astrometry, and photometry inputs"]
    rtc["RTC<br/>raw timestream corrections"]
    ptc["PTC<br/>cleaning and weighting"]
    mapmaking["Naive, JINC, or ML mapmaking"]
    obs["Observation maps and diagnostics"]
    coadd["Coadd and noise products"]
    filter["Wiener or configured map filtering"]
    fit["Source finding, fitting, and mode finalization"]
    output["Versioned products and provenance"]
    canonicalapt["Candidate canonical Beammap baseline APT output"]

    inputs --> rtc --> ptc --> mapmaking --> obs
    calibration --> rtc
    calibration --> mapmaking
    obs --> coadd --> filter --> fit --> output
    obs --> filter
    fit -. "typed output adapter" .-> canonicalapt
```

The candidate canonical baseline APT is an output-only product constructed at
the Beammap product boundary from current raw/telescope inventory and the
unchanged Beammap table values. It does not feed RTC, PTC, mapmaking, or fitting.
The existing APT/calibration input arrow above refers to established calibration
ingestion, not permission to seed the canonical producer from historical APTs.
Historical APTs remain historical or test-only for this new contract.

RTC, PTC, JINC, and Wiener implementations are mature, performance-sensitive
code. The structural architecture supplies checked inputs, explicit failure
contracts, lifecycle ownership, and validation around them. It does not grant
permission for broad numerical rewrites. A hot-path change requires measured
motivation and a successor validation record when behavior changes.

## Configuration Architecture

Configuration facts move in one direction:

```mermaid
flowchart LR
    yaml["Accepted low-level YAML"]
    request["Immutable typed request"]
    effective["Effective execution plan"]
    observation["Observation-resolved plan"]
    realized["Realized execution state"]
    provenance["Versioned provenance"]
    adapter["One-way legacy adapter"]
    kernels["Established processors"]

    yaml --> request --> effective --> observation --> realized --> provenance
    effective --> adapter --> kernels
    observation --> adapter
    kernels --> realized
```

- **Requested** means what the accepted low-level YAML asked for.
- **Effective** means the context-free policy Citlali will execute after
  activation, defaults, and compatibility rules are resolved.
- **Observation-resolved** means values that require observation metadata,
  sample rate, calibration, or support observations.
- **Realized** means what actually ran and what products were completed.

All current low-level leaves have an explicit authority disposition. Typed
requests and execution plans live in `citlali::config` and
`citlali::pipeline`; the aggregate `ReductionConfigState` is currently stored
inside the compatibility engine. Established numerical processors may still
receive legacy-shaped fields through one-way adapters. Those fields are
downstream execution inputs, not a second authority, and must never update the
typed request in reverse.

YAML access belongs at config loading and observation-resolution boundaries.
Migrated core execution paths do not reread raw YAML. The compact-config tools
are translation and compatibility tooling only; compact config is not the
production authority.

The `inputs` subtree is externally owned by TolTECA. Citlali validates its own
low-level schema while preserving that explicit upstream boundary.

## State And Lifetime Ownership

| Lifetime | Current owner | Architectural rule |
| --- | --- | --- |
| Process | CLI argument, logging, signal, and environment helpers | Process policy stays outside reusable execution. |
| One sequential run | `ReductionSession` | Own run state and `StageProfileCollector`; reject nested use and classify the final result. |
| One invocation's inputs | `StandardReductionInputs` and selected processor variant | Load a fresh config/coordinator and construct a fresh mode engine for each run. |
| Reduction | Selected `TimeOrderedDataProc`, its engine, execution plans, and `OutputRootLease` | Keep output identity and reduction-wide plans bounded to the run. |
| Fruit-loop iteration | Local `ReductionIterationState` plus temporary compatibility fields in `Engine::iteration` | Local state is authoritative; exact restart restores it and compacted learning state at this boundary; compatibility fields must not become a new shared owner. |
| Observation | Local KIDs processor and `ReductionObservationContext`; observation plans plus compatibility state in `Engine` | Observation-specific calibration, astrometry, photometry, and buffers are replaced or reset at observation boundaries. |
| Scan/chunk | RTC/PTC processor state, explicit cursors, chunk contexts, and writer tasks | Validate identity and bounds before hot loops; do not use process-lifetime mutable cursors. |
| Ordered output | `OrderedWriter`, product-specific file owners, atomic publication helpers | Record the first failure, cancel/wake waiting work, and propagate required failures. |

Sequential repeated reductions in one process are supported and tested,
including recovery after a failed run. Concurrent reductions in one process
are not a requirement. Concurrent processes must use distinct output roots.

No new mutable process static, singleton, or implicit reset protocol is
allowed. If state cannot be assigned a clear lifetime owner, its interface is
not ready to be added.

## The Engine Compatibility Boundary

`Engine` currently inherits or contains calibration, telescope, I/O,
diagnostic, RTC, PTC, mapmaking, filtering, config-plan, output, observation,
iteration, and progress state. `Lali`, `Pointing`, and `Beammap` inherit from
it, and `TimeOrderedDataProc` owns the selected mode object.

This aggregate remains necessary to preserve the validated numerical
implementation while ownership is made explicit around it. Its status is:

- **active:** the standard reduction path uses it;
- **transitional:** it is not the desired general-purpose library interface;
- **frozen for growth:** new cross-cutting public state must not be added; and
- **replaceable by bounded contracts:** a field may leave only when a named
  owner, one-way adapter, and validation gate make the change safer.

The presence of a typed object inside `Engine` does not make `Engine` its
conceptual owner. The session, reduction, iteration, observation, or product
lifecycle named by the object is the architectural owner.

## Failure And Success Contract

Reusable code reports failure through canonical `citlali::error::Error`
categories, structured config diagnostics, or an explicit unsuccessful stage
result. `ReductionSession` converts escaping errors and exceptions into a
`ReductionResult` with one of these statuses:

- invalid request;
- processor selection failure;
- input/output I/O failure;
- execution failure;
- required product output failure;
- unhandled exception; or
- invalid session state.

The result also carries path-aware diagnostics, published product roots, and
published provenance artifacts. The CLI alone prints those diagnostics and
maps the status to an exit code.

Required outputs are part of reduction success. A failed required FITS,
NetCDF, ECSV, CSV, manifest, or required provenance write must fail the run.
Optional diagnostics must be explicitly classified as optional; a catch-all
log-and-continue policy is not acceptable. Ordered concurrent writers must
cancel safely and wake every waiter after a failure.

For the candidate canonical baseline APT, the adjacent envelope-bound receipt
is the publication-completion transition. The producer stages and rereads the
typed ECSV, recomputes semantic, envelope, and exact-byte identities, publishes
the artifact without replacement, revalidates it, and publishes the receipt
last. The receipt is not a product-identity or raw-relation sidecar and cannot
substitute for the embedded contract. This candidate protocol is not yet an
active production-profile requirement.

The observation-specific candidate uses the same completion rule for exactly
one final `.apt.ecsv` and its adjacent receipt. Its complete target and relation
records are integrity-covered metadata inside that ECSV, not separately
published products. Publication refuses to replace either final path, makes the
receipt visible last, and treats a missing receipt as incomplete.

A successful reduction has:

- a successful session result and zero exit status;
- zero unexpected error-, critical-, or fatal-level log records;
- every config-requested required product present;
- every disabled product absent when the contract requires absence;
- valid required provenance; and
- complete expected schema and cardinality.

## Product And Provenance Boundary

### Bounded native Science provenance

ADR 0013 separates native runtime sample state from canonical provenance and
diagnostic tracing, and ADR 0016 bounds that runtime state at natural stage
scope. Established dense matrices and compact masks remain exact in-memory
execution authority. Row/network anchors preserve support and identity, while
one scan operation gate commits a complete validated stage. No per-cell
binding, update batch, revision vector, node-based value map, invalidity
string, or projection record is retained as an operation narrative. The
canonical successor
`citlali-native-cohort-product-provenance-v3` does not copy those rectangular
objects into a permanent detector-by-sample history.

At observation scope, v3 binds the compact-v2 APT and detector relation, raw
manifest, alignment and pointing plans, complete accepted/effective config
identity, config-source checksums, Citlali source/build identity, policy
versions, detector populations, and each APT exclusion once per detector. At
scan scope it records dimensions, compact RTC/PTC summaries, distinct raw-input
and RTC-generated flag authorities, named operation and weight-exclusion
causes, reconciled sample and weight populations, zero-weight detector scope,
map indices, and scientific product identity. It does not hide an exhaustive
sample history behind a digest.

The generic product index v2 retains its legacy filename inventory while
adding byte size and SHA-256 for files, child-index identity for ordinary
directories, and root manifest/receipt checksums for opaque compact-v2 APT
bundles. A required native index is written only after required outputs and
the bounded sidecar validate. Failure leaves no new canonical completion
record. The final native reduction-root index is regenerated after all
required reduction sidecars commit. Live logging and profiling files are
identified as mutable operational artifacts and are not assigned checksums
that would become stale after publication.

Detailed native traces use a distinct opt-in diagnostic contract with an
explicit scan/network/detector/row selection and a hard record bound. They are
never emitted by default, are not required for canonical completion, and have
no canonical retention claim. A future checkpoint, cache, or external
sample-mask product requires a separately approved owner and contract; it
cannot reuse provenance as an implicit transport.

Scientific product identity does not come from filesystem position alone.
`validation/product_contracts.json` defines the required FITS, NetCDF, ECSV,
and CSV families for point, OOF, science, and Beammap. The contract checker
resolves configuration-controlled requirements in both directions: what was
requested must be delivered, and what was disabled must not appear.

The unactivated `apt-prod-001-canonical-baseline-apt-v1` artifact contract is a
separate producer/product seam. Its `contract_schema_version` describes the
executable contract object; its `schema_version` pins the embedded ECSV schema
`citlali-canonical-apt-v1`. It admits only the exact built-in structural,
required, and optional field catalogs documented in
[`CANONICAL_APT_V1.md`](CANONICAL_APT_V1.md). A general C++ strict-extension
seam does not authorize self-declared artifact fields. New registry members
require a successor accepted artifact contract.

The canonical APT uses three deliberately separate identities:

- order-independent semantic SHA-256 for schema, scientific context, raw
  relation, declarations, and values;
- envelope SHA-256 for semantic identity plus opaque occurrence/event and
  producer provenance; and
- byte-transport SHA-256 for exact canonical ECSV bytes.

`uid` in this artifact is only a unique nonnegative artifact-local row key in
the exact v1 range `0..2^53-1`; it is not persistent detector identity. The
embedded `uid -> (network, channel)` relation is complete against the raw
manifest. Persistent measured-detector and tune identities remain omitted.

### Canonical Observation APT v1 Candidate

APT-PROD-002 preserves the established APT-family ECSV product model while
removing row-position correspondence from the observation application
boundary. Its persisted result is exactly one observation-specific canonical
APT ECSV plus its envelope-bound receipt. The target manifest and generalized
match relation remain complete typed logical records and integrity-covered
provenance embedded in the final ECSV; neither is independently published in
v1. JSON is used only by the strict versioned machine request/response
protocol, never as an APT scientific-data representation.

Every target, relation, and output reference binds the verified parent schema,
semantic/envelope identities, opaque artifact occurrence, and a key meaningful
only inside that occurrence. The final output receives a new opaque
Citlali-issued occurrence and new output-local `uid` values. Baseline, target,
relation, and output keys do not establish a persistent detector identity, and
row or sequence position is never an identity. Target source order, target
application order, seed source order, and output presentation order are
separate complete permutations recorded only as nonidentity facts.

The embedded relation retains its complete accepted cardinality and
referential integrity: every target is exactly matched or unmatched, every
baseline seed is exactly matched or unused, and every pair is named
reciprocally by both endpoint dispositions. Unmatched or unused dispositions
have no fabricated endpoint. Pair and disposition keys share one
relation-occurrence-local namespace, so a collision fails closed. One-to-many
and many-to-one pair sets are valid contract shapes; Citlali validates their
representation but does not select or implement matcher policy. A caller that
starts from matcher ordinals must translate them back to occurrence-scoped
local references before invoking the protocol.

Citlali owns the schemas, closed field registries, canonical serialization and
digests, baseline reread and verification, output occurrence/event and
software-revision issuance, ECSV codec, receipt, and no-replace publication.
TolProj remains the legitimate value issuer for target/relation logical
occurrences and envelope context, selected observation/raw/KMP/network/channel
facts, match pairs and dispositions, matcher/network evidence, and associated
observation-specific provenance. Supplying those values does not transfer
contract, encoding, final-output issuance, publication, or matcher-policy
authority.

The target and relation retain their accepted logical semantic and envelope
preimages even though they are embedded rather than separately transported.
The final observation APT has its own semantic, envelope, and exact-byte
transport identities; embedding does not collapse any of those scopes.

The observation registry authorizes only `kids_fr`, `kids_f_out`, `kids_Qr`,
and optional `kids_flag`. Extra unregistered KMP diagnostics may remain in an
immutable source whose complete byte count and digest are bound, but their
presence grants no canonical meaning. They are not copied into output,
interpreted, assigned units, or accepted as identity, matching,
transformation, output, or authority facts. Adding another diagnostic requires
a separately accepted field-specific successor contract; there is no generic
column or diagnostic-bag seam.

Per output field, the embedded transformation evidence records exact typed
before and after values, source authority and row, relation pair where
applicable, and provenance. The only v1 operations preserve an authorized
target field or copy an exact verified baseline value for a selected pair,
using typed null for an unmatched target's baseline-derived field. Structural
and raw-relation fields cannot be issuer-declared transformations. The
immutable baseline bytes, its occurrence and receipt, every baseline quantity
admitted by the closed output catalog with its unit, and the complete lineage
remain explicitly bound. Target `kids_flag`, when present, is reserved against
the baseline field of the same name so the baseline copy cannot overwrite or
supply it.

This candidate boundary is unactivated: it is absent from validation profiles,
accepted runs, ingestion, CAL, ALIGN, and production/downstream dispatch. It
does not modify ordinary Beammap production, detector membership/order,
scientific values, TolProj matching policy, or any sibling repository.

Its accepted implementation limitations are deliberately retained. The
receipt-last protocol is not an `fsync`/crash-durable transaction before the
receipt becomes visible; an interruption can leave a receipt-absent incomplete
artifact. A stdout write can fail after successful receipt publication and
therefore report a false-negative acknowledgement; the protocol's `validate`
operation recovers the authoritative published state. The protocol has no
owner-specified absolute stdin size quota. These limitations do not weaken the
rule that only a valid ECSV-and-receipt pair is complete.

Provenance records the accepted config source, requested state, effective
plans, observation-resolved decisions, and realized execution where those
facts exist. Provenance is evidence about the run, not an alternative control
path. Writers must not infer execution by rereading provenance, and provenance
must not report inactive expert values as executed behavior.

The detailed scientific meaning of arrays, detectors, maps, Stokes slots,
frames, units, indexing, and missing values is defined in
[`SCIENTIFIC_CONVENTIONS.md`](SCIENTIFIC_CONVENTIONS.md).

## Source Organization

| Path | Architectural role |
| --- | --- |
| `src/citlali/cli` and `include/citlali/core/cli` | Native process/request adapter, concrete successor execution and shared input binding, result reporting, runtime environment and canonical-APT protocol dispatch |
| `tools/timestream_successor/configured_point_*` | Configured POINT application orchestration, preparation, publication, deployment membership and product adapters; native RTC/CAL/PTC/MAP execution remains in C++, with configured POINT source-feedback and diagnostics retained in Python |
| `include/citlali/core/session` | Reusable sequential run and structured result boundary |
| `include/citlali/core/config` | Typed configuration values, enums, validation, and runtime planning |
| `include/citlali/core/pipeline` | Reduction/iteration/observation orchestration, execution plans, cold-boundary validation, output policy, provenance, and compatibility adapters |
| `include/citlali/core/engine` | Active compatibility aggregate, mode processors, calibration/telescope/KIDs integration, and contextual implementation fragments |
| `include/citlali/core/timestream` | RTC/PTC data structures, contracts, diagnostics, and mature timestream algorithms |
| `include/citlali/core/mapmaking` | Map buffers, mapmakers, filtering, and hot map operations |
| `src/citlali/core` | Compiled implementation boundary enumerated by the shared core source manifest |
| `tests` | Focused C++ contract, safety, session, writer, header-isolation, and multi-translation-unit tests |
| `tools/config` | Config schema, authority, compact-translation, and preflight gates |
| `tools/baseline` | Run audit, product contract, numerical comparison, validation ledger, and performance evidence |
| `validation` | Versioned accepted snapshots, profiles, product contracts, and intended science changes |

`citlali::pipeline` remains broader than an ideal single-responsibility
namespace. New files should identify whether they are orchestration, policy,
validation, execution plan, output adapter, or provenance. Do not add another
generic helper merely because the namespace already contains many helpers.

## Header And Compiled-Code Policy

The current tree is header-dominant because established templates and
contextual engine implementations were extracted without broad algorithm
rewrites. The following rules prevent further textual decomposition:

1. A public boundary header compiles in isolation and does not depend on a
   prior include order.
2. Contextual `engine/detail` fragments are private implementation mechanics,
   even though the current header topology places them under `include/`.
3. Keep templates and measured hot loops in headers when compilation requires
   it. Move cold, non-template implementation to `.cpp` only when the change
   creates a coherent owner or reduces a demonstrated dependency cost.
4. Do not split a file solely to reduce line count. A split needs a named
   contract, owner, test seam, or dependency benefit.
5. Avoid new allocation, type erasure, or virtual dispatch in established hot
   loops without performance evidence.
6. A compiled-boundary change requires local header/link tests and mode
   validation proportionate to the touched behavior.

Compilation-side modernization follows the accepted Spack decision in ADR
0014. The dedicated build lane was integrated through exact merge
`4cf8db223cdfc7163bbac91972528d8c0c2dbe78`; its separate ownership and WIP
rules remain in force even though Spack is part of accepted application
history. Build work does not authorize numerical or scientific changes.
Scientific/application work does not opportunistically redesign the build
environment. The fallback build remains only until its compatibility,
rollback, and release-composition disposition is explicit.

## Active, Transitional, Legacy, And Deferred Paths

### Active And Supported

- `src/citlali/cli/main.cpp` and the `citlali_cli` target;
- `citlali_rtc_execution` and the existing concrete successor RTC owners,
  reached without an opt-in switch from the ordinary development invocation;
- canonical-APT protocol dispatch and explicitly selected RTC/CAL/PTC, saved MAP
  and bounded POINT-FRUIT terminals;
- the separately configured POINT Python application and its curated deployment
  boundary, within the development/qualification scope in current state.

### Retained Historical And Validation Paths

- `citlali::session::ReductionSession` and `ReductionResult`;
- the standard science, pointing/OOF, and Beammap processor variant;
- the reduction, iteration, observation, output, provenance, and profiling
  path reached from `standard_reduction_execution.h`;
- typed config and execution plans for all accepted low-level authority
  domains; and
- point, OOF, science, and Beammap validation profiles.

### Retained Transitional Implementation

- `Engine` and the mode classes that inherit it;
- one-way adapters from typed/effective plans to legacy numerical fields;
- contextual `engine/detail` and header-defined pipeline implementations; and
- Boolean stage completion paths that are converted to structured session
  failure when no more specific canonical error is available.

These paths may be narrowed through measured, validated changes. They are not
grounds for a replacement rewrite.

### Generated Artifacts

`citlali_config/config.h` and `citlali_config/default_config.h` are generated
under the build tree at configure time. `citlali_config/gitversion.h` is
initialized at configure time and refreshed from the current Git checkout by
an always-run, change-sensitive dependency before active targets compile. An
unchanged identity leaves the header timestamp untouched so a true no-op build
remains a no-op. These headers are generated inputs to the active targets, not
editable source modules. The checked-in
`config_leaf_schema_generated.h` is likewise generated from the resolved
low-level leaf contract, but is retained in source so startup validation can
compile without invoking Python; `generate_config_schema_header.py --check`
guards drift. Generated files do not define an independent architecture or
authority.

### Removed Legacy Or Placeholder Source

Bounded cleanup `aa85a2287` removed the four inactive historical mains, six
empty/commented engine sources, the one-include unbuilt Wiener placeholder,
and the empty utility and dummy sources identified by the Phase 5 census. It
also removed their stale commented CMake entries. A pre-delete static graph
proved that none was compiled or included by the eight library and three CLI
translation units.

This disposition applies only to those source files. Recursive include
analysis reached 733 repository headers, including every corresponding engine,
Wiener, and utility implementation header. Those header-defined
implementations remain active and must not be proposed for deletion merely
because they lack a direct CMake source entry. Git retains the removed files'
forensic history; they are not supported entry points or promised module
boundaries.

### Explicitly Deferred

- retirement of the established compatibility build until release-bundle and
  rollback policy receive an explicit owner disposition;
- portable Spack release locks, immutable release archives, and managed
  deployment acceptance until ADR 0015's remaining evidence is complete;
- production rollout of compact config;
- broad RTC, PTC, JINC, or Wiener numerical cleanup;
- enabled polarimetry until a supported scientific contract and validation
  reference exist;
- execution of the auxiliary measured R channel until its measured-data
  contract is approved;
- concurrent reductions in one process;
- redesign of fruit-loop reduction directory identity; and
- external-library install/export support unless it becomes an explicit user
  requirement.

## Change Routing

Use the smallest boundary that owns the requested change.

| Change | Primary location | Required evidence |
| --- | --- | --- |
| New or changed low-level config fact | Typed config, validator, execution plan, one-way adapter, provenance | Config preflight, focused C++ tests, affected mode validation |
| New required product | Product writer and `product_contracts.json` | Failure injection, schema/cardinality test, affected mode profile |
| New reduction mode | Mode processor plus standard selection and explicit product/config contracts | Unit/integration coverage and a new immutable validation profile |
| Observation-specific calibration rule | Observation-resolved plan and observation setup boundary | Multi-observation test and a mode exercising interpolation/replacement |
| Numerical algorithm change | Owning RTC/PTC/mapmaking implementation | Intended-science ledger entry, measured performance when hot, successor validation epoch |
| Output metadata correction | Product adapter plus scientific convention/contract | Exact schema audit and numerical non-regression unless values intentionally change |
| Performance optimization | Measured hot boundary | Before/after stage evidence, RSS when relevant, unchanged or explicitly accepted science |
| Downstream analysis channel | Explicit typed channel contract outside primary science state | Shape/unit/missing-data policy and independent validation before execution |

## Validation Architecture

Validation is layered according to blast radius:

1. **Compile and focused C++ tests:** interface, lifecycle, failure, and writer
   behavior.
2. **Config preflight:** schema, leaf authority, one-way adapter, compact
   compatibility, and provenance coverage.
3. **Standalone artifact contract:** exact canonical ECSV parsing and
   reserialization, fixed catalog and value-domain admission, raw-manifest
   bijection, complete embedded observation target/relation validation,
   independent digest recomputation, and envelope-bound receipt.
4. **Run audit:** completion, log severity, required provenance, and structural
   product contract.
5. **Numerical comparison:** profile-specific exact or scientific-tolerance
   comparison against an immutable accepted snapshot.
6. **Performance evidence:** naturally collected timing/RSS records, with a
   controlled campaign only when a defined trigger is present.

The canonical candidate command is `tools/baseline/validate_reduction.py` with
the appropriate active profile. It composes existing gates rather than
reimplementing scientific comparison. Accepted snapshots are immutable;
intentional algorithm/default/schema/product changes create a successor epoch
and an entry in `validation/intended_science_changes.json`.

## Architectural Invariants

Future work must preserve these invariants:

- YAML is parsed at the application or observation-resolution boundary, not
  throughout numerical code.
- Each migrated fact has one authority and at most one downstream legacy
  adapter.
- Requested, effective, observation-resolved, and realized state are distinct.
- A fresh session operation creates fresh reduction inputs and mode state.
- Mutable state has a reduction, iteration, observation, scan/chunk, or output
  owner; no new process-wide state is introduced.
- Required output failure fails the reduction and reaches the CLI.
- Library code never calls `exit()` and never chooses process policy.
- Scientific identity, units, frame, shape, indexing, and validity are checked
  at subsystem boundaries.
- An APT `uid` is treated only within its declared artifact scope; no code may
  infer persistent detector identity from an artifact-local row key.
- Observation APT joins use occurrence-scoped local references, never row or
  sequence position, and relation coverage remains complete for both target
  and baseline-seed domains.
- Mature hot algorithms change only from evidence and receive proportionate
  scientific and performance validation.
- A successful validation does not skip required products or tolerate
  unexpected error-level logs.

## Known Architectural Debt

The following debt remains visible and bounded:

- `Engine` is still a broad ambient compatibility aggregate.
- `pipeline` mixes orchestration, policy, output, and compatibility helpers.
- The physical build is still header-dominant, and many contextual fragments
  are not independently enforceable modules.
- Some generic stage paths return Boolean failure before session
  classification rather than a precise typed error.
- Some NetCDF and legacy ECSV products lack complete unit/fill metadata. The
  canonical APT v1 candidate instead carries exact unit, nullability,
  authority, and non-finite declarations.
- Build/dependency validation is operationally closed for the mixed-SHA V2
  generation by the accepted Spack realization. Reproducibility remains open
  for the missing exact V2 lock bytes, portable release artifacts, final
  release composition, and the separate same-SHA promotion matrix.
- External library consumption and concurrent in-process reductions are not
  accepted requirements.

These are not invitations for open-ended cleanup. Each item moves only through
a bounded project with an owner, completion criterion, and validation plan.

## Completion Boundary

This architecture document closes the missing canonical-map portion of the
external review. It does not by itself make the refactor complete.

Phase 4 remains complete only when its active validation, performance,
scientific-contract, and eventually reproducible-build gates are satisfied.
Phase 5 will use this map to consolidate integration documentation, mark or
remove legacy paths, preserve the exact validated snapshot, and decide whether
install/export support is required.

The structural stop rule is simple: if a proposed change does not strengthen
an owner, contract, dependency boundary, failure path, reproducibility gate, or
measured performance property, it is outside this refactor.
