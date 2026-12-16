# Citlali Scientific Conventions

The [current candidate and release scope](CURRENT_STATE.md) route October 29
engineering status separately from accepted scientific evidence. Engineering
cleanup preserves the scientific contracts below; no qualification is inferred
from resource ownership, packaging, CI, or branch ancestry.

Current bright-POINT development execution and ownership are documented in
[the consolidated pipeline](BRIGHT_POINT_PIPELINE.md). Its frozen ordinary MAP /
BASE-POINT route supersedes historical statements below that MAP or FRUIT is
unconnected. Other package unavailability and scientific boundaries remain.

## Native network time

On 2026-11-29 the scientific owner extended the timing rule to **all
citlali-refactor work**. It applies to BEAM, POINT,
SCIENCE and OOF, including one-off bridges, replay of saved products and
external diagnostics. Carry the observation, physical readout network, native
sample occurrence, reconstructed time and validity to the consumer. Evaluate
telescope pointing at that time. Whenever sampling changes,
carry the defined per-network output time and the contributing native support.
Mark missing or ambiguous associations unavailable. [ADR 0018](adr/0018-network-specific-timing-and-common-analysis-grid.md)

**Whole-second ambiguity.** Apply the [global reconciliation policy](GLOBAL_CLOCK_RECONCILIATION_2026-12-12.md)
at fresh observation ingestion. Resolve a network's UTC second before
constructing any overlap or projecting telescope coordinates. Keep the
decision, shift sign and supporting evidence with the observation. Preserve
native row identity, timing phase, counter gaps and validity. A later
pointing delay has its own sign and evidence. Saved times already contain
any applied UTC correction.

Only an operation whose estimate requires simultaneous measurements from
multiple networks may request a common analysis grid. Name that operation
(for example, array-wide PCA) and retain the source network, occurrence,
time, validity and assignment residual for each association. Downstream
sample-to-sky association must still use the applicable network time.

**Qualification.** Bind the executable or patched source, mode, and actual
sample-to-pointing and map paths to owner-run evidence. Exercise the affected
consumer through its normal entry point with moving pointing and distinct
network clock phases. For example, on a locally linear +100 arcsec/s scan
in tangent-plane Az,
give two networks samples at −2 ms and +3 ms relative to the same grid tick.
With identical detector offsets their expected Az displacements from the
tick are −0.20″ and +0.30″. Reversing the scan reverses both signs. Trace
the positions actually supplied to accumulation, or use a map grid and kernel
that distinguish both displacements from the tick position. A naïve grid with
0.10″ pixels centered on that tick resolves all three positions. A missing occurrence
on one network must contribute zero weight there while the valid network
retains its contribution. A test that reads the hardware timestamps but
places both samples at the grid-tick pointing must fail.

Before a new science run, cite qualification for the selected route or label
the run as an explicit timing qualification experiment. Record known
shared-grid products as historical comparison controls. A sky-measured
timing residual is diagnostic evidence. Applying a clock correction requires
a separate calibration decision.

For nominal 122 Hz BEAM data, see the [provisional telescope lookup offset
and paired on-sky cadence test](BEAM_TIMING_ON_SKY_2026-11-30.md).

For the separate telescope timestamp discontinuities during GPS/NTP work,
see [March 2025 telescope clock reversals](TELESCOPE_CLOCK_REVERSALS_2025-03.md).


## Canonical compact APT v2 governing rule

APT-PROD-003 compact v2 supersedes new canonical baseline and observation APT
v1 issuance. Historical v1 may be opened only by an explicit migration or
comparison operation. A normal guardian never silently accepts v1, a bare
ECSV, a migration-marked product, or a synthesized fallback.

Detector correspondence is always an occurrence-scoped local-row relation.
UIDs, raw/KMP row numbers, ranks, table order, filenames, paths, timestamps,
and digests alone are not persistent detector identity. A matched v2 product
contains one target row and one disposition record per target, one rule per
field, one source record per input, and only genuine exceptions. Exact
nonunique matches are exposed as ambiguous (or a typed correlation failure),
never resolved by row order. The exact four-field KMP authority and physical
rules are in [`CANONICAL_APT_V2.md`](CANONICAL_APT_V2.md).

## Bounded native provenance governing rule

Native detector/sample flags, eligibility, operation exclusions, revisions,
weights, and intermediate values are runtime scientific state. They remain
exact and fail-closed while an observation is processed, but canonical
provenance does not expand them into a detector-by-sample history. Under ADR
0013, deterministic consequences are regenerated from the bound raw inputs,
compact-v2 APT, complete configuration identity, source/build identity, and
policy versions.

Canonical native exclusions are recorded at their authoritative natural
scope. APT exclusions occur once per detector and retain the matched relation
authority plus typed-null or nonzero-flag cause. Raw-input flags,
RTC-generated processing flags, native operation exclusions, and additional
nonpositive detector-weight decisions retain distinct named authorities and
reconcile per scan. Duplicate tones use the explicit native duplicate-tone
policy and every affected detector receives zero scientific weight. The
sidecar records positive and zero detector-weight populations, the exact
zero-weight detector scope, and eligible contributing-sample counts. These
facts must reconcile with the runtime no-contribution contract; a finite value
alone never makes an excluded sample valid.

Detailed detector/sample tracing is diagnostic, explicit, selected, and hard
bounded. It is not canonical completion evidence. A sample-level persisted
mask or checkpoint requires a separately named scientific or operational
product, consumer, owner, and retention policy.

## Status And Scope

This is the canonical human-readable statement of scientific identity, units,
coordinate frames, indexing, validity, provenance state, and validation policy
for the current Citlali refactor tree. It describes validated behavior and
explicitly labeled accepted successor contracts; a successor that is pending
independent re-audit does not replace an active validated snapshot. This
document does not redesign the underlying algorithms or promise that historical
file formats already encode every convention completely.

The executable authorities are:

- `validation/product_contracts.json` for versioned product families and
  structural requirements;
- `tools/config/config_leaf_contract_resolved.json` for low-level configuration
  ownership, units, domains, modes, and resolution stages;
- `validation/validation_profiles.json` for active numerical acceptance policy;
- `validation/accepted_runs.json` for accepted evidence; and
- `validation/intended_science_changes.json` for intentional post-baseline
  scientific changes.

The separate machine-readable
`validation/wp7_timestream_successor_authority.json` binds the exact WP-7.1
scientific source/closure and accepted post-closure owner authority used by the
successor program. It is an authority router, not an accepted-run record or a
substitute for the product and validation ledgers above.

This document explains those contracts and records conventions that span more
than one file or subsystem. A disagreement between this document, executable
metadata, and actual writer behavior is a defect to resolve. It is not
permission to choose whichever representation is convenient.

Detailed derivations of reusable mathematical or statistical techniques do not
belong here. They are registered once in
[`doc/science/`](science/README.md), and every product or stage using the same
technique refers to that stable method ID. Team-facing descriptions of what
products measure and why they exist belong in [`doc/user/`](user/README.md).

The exact accepted but currently unactivated Citlali-produced baseline APT
semantics are specified in [`CANONICAL_APT_V1.md`](CANONICAL_APT_V1.md). Its
artifact contract is present in `validation/product_contracts.json` with
`activation_state: unactivated`; it is not yet part of an active validation
profile or downstream input contract.

The accepted observation-specific successor is specified in
[`CANONICAL_APT_OBSERVATION_V1.md`](CANONICAL_APT_OBSERVATION_V1.md). Its three
registry entries are likewise `unactivated`: the complete target and relation
are embedded logical records, while exactly one canonical APT-family ECSV and
its receipt form the persisted output.

## WP-7.1 Scientific Authority Boundary

The WP-7.1 Timestream Contract Baseline is exact successor source
`170ecea9de1ee810da7d7e45a489a4545ccd623d` plus exact scientific closure
`20ba6ae5dcf0b90a24ac3e778a75eff0a1bbe2aa`. It is contract-closed for the
approved bounded ordinary native-paired-readout-to-PTC route and RTC-only
terminal route. Its ready tiers are `TS-A`, `TS-S`, and `TS-C`.

Seven limitation groups remain intentional scope boundaries: conditional
observation-instance coordinate parents; the source/beam response seed; the
numerical covariance seed and stronger covariance authority; a stronger named
scientific claim; external-consumer acceptance; generic usable exposure; and
runtime realization through implementation conformance, observational
validation, achieved performance, readiness, and production. They are not
open WP-7 findings and must not be promoted into repair requirements merely
because a stronger implementation could be built.

Canonical ADRs 0017--0023 and their bound owner packets add the accepted
post-closure application-facing authority for network-native time axes,
explicit common analysis grids, scan/array RTC planning, a pre-certified
filter bank under mapped-response and broadband-alias budgets,
occurrence-local upper-speed admission, and AST scan-motion/route-family
membership. These decisions constrain future conformance work; they do not
assert that the current application has implemented them.

The Native Integration Baseline at
`f0f423827ab321640e0cbcb003f7bf015368f694` is explicitly not
WP-7.1-conformant. Current WP-7 application implementation remains held while
canonical governance is reconciled. Contract closure, implementation
conformance, validation evidence, and production authorization remain separate
facts.

## Capability Boundary

| Reduction intent | Current execution status | Validated contract |
| --- | --- | --- |
| Pointing | Supported | Point profile and product contract |
| Out-of-focus holography (OOF) | Supported as a distinct reduction identity using the shared Pointing numerical execution path | OOF profile and product contract |
| Science | Supported | Science profile and product contract |
| Beammap | Supported | Beammap profile and product contract |
| Enabled polarimetry | Planned but unavailable; rejected before execution | No enabled reference contract |
| Auxiliary measured R-channel analysis | Structure only; execution deferred | No execution or product contract |

The KIDs input selector accepts `xs`, `rs`, `is`, and `qs` as primary stream
types. `xs` is the ordinary science-stream default. Support for selecting all
four types does not mean that the active Phase 4 fixtures prove their physical
equivalence or establish identical calibration meaning for every type.

## Scientific Identity

Raw integers are not interchangeable scientific identities. Convert and
validate identity at subsystem boundaries, then use dense indices only inside
bounded numerical loops.

### Arrays

The current TolTEC array identity mapping is:

| Array ID | Array name | Nominal wavelength |
| ---: | --- | ---: |
| 0 | `a1100` | 1.1 mm |
| 1 | `a1400` | 1.4 mm |
| 2 | `a2000` | 2.0 mm |

An **array ID** is the value carried by calibration/APT data. An **array name**
is the stable string used by configuration and product naming. An **array
index** is a zero-based position in a run-local container such as
`calib.arrays`. The three values currently often coincide numerically, but code
must not rely on that coincidence. Per-array configuration is keyed by array
name or validated array ID. A map index or detector index is never an array ID.

### Networks

Network ID is the `nw` identity carried by detector calibration data. The
current instrument mapping is networks 0-6 to `a1100`, 7-10 to `a1400`, and
11-12 to `a2000`. A network index is a dense position in the networks present
for one observation or intermediate object. Products carry the network ID when
the identity must survive ordering or subset changes. New code must not infer a
network ID from a container position.

### Detectors

In canonical baseline APT v1, `uid` is an exact nonnegative `int64`
artifact-local row key only. It is unique within that artifact, may be sparse,
and is constrained to `0..2^53-1`; it is never a persistent measured-detector
identity. `apt_uid` and `ptc_diag_uid` in legacy or other versioned products
retain only the scope declared by their own product contract. Their shared
integer spelling does not prove equality across observations, APT occurrences,
calibration tables, or campaigns.

A detector index is a zero-based row or column position in the current APT,
timestream matrix, map group, or fit workspace. Row order is not an external
detector identity. Cross-product joins require an explicitly shared occurrence,
raw-channel relation, or other product-declared namespace; UID equality alone
is insufficient. No persistent measured-detector namespace is currently
authoritative.

For canonical observation APT v1, every cross-occurrence reference binds its
verified parent schema and semantic/envelope identities, then names the opaque
parent occurrence and that parent's locally meaningful row key. Target-row,
relation, pair/disposition, baseline-seed, and output `uid` values are each
scoped to their own artifact occurrence. Equal local integers, matching
ordinals, or equal row positions across those scopes do not identify a
detector. The output has a new opaque occurrence and new output-local UIDs; no
persistent detector identifier is invented.

Beammap `det_N` FITS extension labels identify detector-map slots and are linked
to detector UID fields in the Beammap APT/QC products. `N` is not itself a
detector UID, and such within-output linkage does not grant UID persistence.

### Canonical Baseline APT v1

The canonical Beammap baseline APT embeds the complete relation
`uid -> (nw, kids_tone)` and a manifest with exactly one canonical `toltecN`
interface and positive channel count per present network. Rows are a complete
bijection over declared `(network, channel)` pairs; the same channel number may
appear in different networks. Networks 0--6 map to array 0, 7--10 to array 1,
and 11--12 to array 2. A duplicate/split input for one network fails closed in
v1, and no tune identity is reconstructed.

All registered fields have exact type, unit, nullability, authority reference,
non-finite policy, and registry declarations. Every registered declaration and
value is semantic content, even though its `identity_role` is `nonidentity`.
In particular, required `fg`, `pg`, `ori`, and `loc` preserve current values
under nullable `unavailable` authority; they remain outside detector identity
and are never silently reconstructed. `responsivity` likewise has unresolved
physical authority.

Optional `kids_flag` is the exact signed `int64` KIDs fit-report flag under
copied-declared `kids:fit-report-v1` authority. It admits nonbinary values and
is distinct from baseline `flag` and Beammap quality-mask `flag2`. It is omitted
when no KIDs fit report exists, including simulation.

Semantic SHA-256 is independent of row, raw-input, and registered-declaration
presentation order. A separate envelope SHA-256 binds semantic content to an
opaque occurrence/event and producer provenance. A third SHA-256 covers exact
ECSV transport bytes. None of those scopes promotes UID to persistent identity.

### Canonical Observation APT v1

The observation-specific successor has the simple scientific-product flow

```text
verified immutable canonical Beammap baseline APT
  + selected observation raw/KMP facts and complete match relation
  -> one observation-specific canonical APT ECSV + completion receipt
```

The baseline APT remains immutable and is reread and revalidated from its
exact ECSV and receipt. For each target, the relation uses occurrence-scoped
references rather than baseline or target row position. It covers every target
as matched or unmatched and every baseline seed as matched or unused. Pair
sets may be one-to-one, one-to-many, or many-to-one; every pair is reciprocally
named by both endpoint dispositions, and unmatched/unused records contain no
fabricated endpoint. Pair and disposition keys occupy one relation-local
namespace and cannot collide. Matcher and per-network evidence are retained as
nonidentity provenance. This contract validates supplied matching facts but
does not define or execute matching policy.

Source, application, and presentation order are separate facts. The complete
`target_source_sequence`, `target_application_sequence`,
`seed_source_sequence`, and `output_presentation_sequence` are validated
permutations of their respective local keys. They neither alter semantic
membership nor define identity.

Only these observation-specific KMP quantities have v1 authority:

| Canonical field | Type | Unit | Source authority | Authorized semantic use |
| --- | --- | --- | --- | --- |
| `kids_fr` | finite `float64` | Hz | copied-declared `fr` from `kids:model-params-v1` | matching and output |
| `kids_f_out` | finite `float64` | Hz | copied-declared `f_out` from `kids:model-params-v1` | application and output |
| `kids_Qr` | finite `float64` | `N/A` | copied-declared `Qr` from `kids:model-params-v1` | matching and output |
| `kids_flag` | exact signed `int64` | `N/A` | optional artifact-level copied-declared `flag` from `kids:fit-report-v1` | output |

All four are nonidentity values. An otherwise valid immutable KMP source may
contain additional `kids_*` diagnostics. Its complete source bytes and digest
remain bound, but an unregistered diagnostic does not enter typed semantic or
output objects and acquires no unit or authority. Requesting one for identity,
matching evidence, transformation, output, or authoritative provenance fails
closed. Adding a field requires separately reviewed exact type, unit,
nullability, source, cardinality, identity role, mutation rule, and vectors;
there is no arbitrary diagnostic payload.

Each selected raw/KMP source binding retains its artifact-local source key,
diagnostic locator, exact content SHA-256 and byte count, source-header
observation tuple, and network/interface/channel cardinality. Thus an ignored
diagnostic can change the bound source identity without acquiring a typed
field meaning or changing any registered field's typed value.

Each output row preserves every authorized target value and records the
complete set of relation pairs for that target. A baseline-derived field is
copied exactly, with its declared type, unit, authority, and source seed/pair,
or is typed null when the target is unmatched. Transformation records carry
explicit typed before/after values, value source, source row and pair where
applicable, authority reference, and lineage. Structural and raw-relation
fields are not mutable, and v1 admits no issuer-declared field transformation.
The baseline occurrence, semantic/envelope/transport and receipt identities,
target and relation parent identities, and output lineage remain embedded and
integrity-covered. A target `kids_flag`, when present, is authoritative for the
output name; the optional baseline field of the same name is excluded from the
derived baseline catalog and cannot overwrite or supply it.

Embedding does not merge identity scopes: target and relation retain their
accepted logical semantic and envelope preimages, while the final APT has its
own semantic, envelope, and exact-byte transport identities.

Citlali owns the canonical schemas and registries, scalar encoding and digest
preimages, baseline verification, final ECSV codec, output occurrence/event
and software-revision issuance, receipt, and publication protocol. TolProj
owns the legitimate target/relation logical occurrences and envelope context,
observation-specific selection, raw/KMP/network/channel values, match pairs
and dispositions, matcher/network evidence, and associated configuration/time
and transformation provenance. That value-issuer role does not grant schema,
encoding, final-output issuance, publication, persistent detector-identity, or
matching-policy authority.

The strict JSON interface is only a machine request/response protocol. The
scientific product remains canonical ECSV; target and relation have no
separate published v1 files. Every registry entry remains unactivated and
absent from profiles, accepted runs, ingestion, CAL, ALIGN, and production
dispatch. The accepted candidate does not change the canonical Beammap
baseline bytes, detector set/order, or scientific values.

### Maps And Component Labels

A map index is a zero-based position in a reduction-local map collection. Its
grouping and legacy transport identity are carried by the explicit
`maps_to_arrays` and `maps_to_stokes` mappings, the persisted `map_stokes`
label where present, and the configured grouping. Those transport identifiers
do not by themselves establish a formal Stokes quantity:

- array grouping: one map group per present array;
- network grouping: one map group per present network;
- frequency-group grouping: frequency group within array;
- detector grouping: one map group per detector row.

The current ordinary nonpolarimetric capability has one component: index `0`,
with legacy label `I`. That index, label, a FITS/WCS STOKES-axis slot, or the
unit `mJy/beam` does not establish formal Stokes I. The SCI-MAP v0.1/r0.7.1
quantity is nonpolarimetric total-intensity-equivalent signal in the inherited
top-of-atmosphere, point-source-equivalent `mJy/beam` convention with its exact
fixed-nominal-beam lineage. Indices `1` and `2` are reserved by the legacy
adapter for `Q` and `U`; enabled polarimetry is rejected, and no formal Stokes
product is authorized by this convention.

### Observations, Scans, Iterations, And Pixels

- `obsnum` is the external observation identity. An observation index is a
  zero-based position within one reduction request.
- Internal scan indices are zero-based.
- NetCDF `output_scan_index` is the one-based original scan number from the
  full observation. The variable metadata states this explicitly.
- Learning CSV `scan` fields are zero-based. Log messages commonly present
  scans as one-based human-facing numbers; consumers must use the named field,
  not infer its base from a log line.
- Sample bounds, detector rows, Beammap source-crossing slots, and diagnostic
  row/column indices are zero-based unless a product contract says otherwise.
- Fruit-loop iteration identifiers and learning-diagnostic filename iteration
  values are zero-based and absolute across an exact restart. A checkpoint
  completed at iteration `N` resumes at `N + 1`; the new job does not relabel
  that iteration as zero.
- Learning-housekeeping QA `scan_zero_based` and filename iteration values are
  zero-based. `event_time_unix_sec` is the midpoint of the first and last
  finite PTC `TelTime` values in the processed chunk. Housekeeping matches use
  the nearest recorded Unix timestamp and publish both signed
  `sample_offset_sec` (`sample - event`) and absolute `sample_age_sec`; no
  interpolation is implied.
- FITS/WCS pixel coordinates are one-based. In-memory map rows/columns and
  diagnostic peak row/column values are zero-based.

## Shape And Ordering

The primary RTC/PTC detector timestream is a matrix with samples on rows and
detectors on columns. Sample flags have the corresponding sample-by-detector
shape. PTC detector weights and detector metadata are joined by detector row
within the object. A join across persisted products is valid only when the
products explicitly share the same scoped UID namespace or carry another
authoritative relation; an equal artifact-local UID is not enough.

Telescope streams align with the timestream sample axis after the configured
interface synchronization, gap handling, filtering, edge-guard, and
downsampling policy has been resolved. Any auxiliary measured stream must state
its alignment and must not be treated as a synthetic kernel.

The `learning_housekeeping_iter_*.csv` sidecar is correlation evidence only.
It records kelvin-valued TolTEC thermometry and dilution-fridge channels near
busy-network pathology events, including explicit missing/invalid status and
neighbor differences. It neither changes sample flags nor establishes causal
timing. Current housekeeping cadence can be approximately 60 seconds, so the
published sample age is part of the scientific interpretation and must not be
discarded by downstream QA.

Raw TolTEC KIDs files carry the ADC snapshot variable
`Header.Toltec.AdcSnapData` with shape `[2, 4096]`. The first axis is the
producer-confirmed file-boundary axis: index `0` is the beginning of the data
file and index `1` is the end. The second axis contains 4096 raw ADC samples.
It is not an ADC-channel axis. Values are signed 12-bit ADC counts stored in an
`int16`/NetCDF `short` container, with valid count domain `[-2048, 2047]`;
no division by 16 is part of this input contract. The schema constants and
boundary enum live in
`include/citlali/core/pipeline/rawobs_adc_snap.h`.

The fruit-loop restart checkpoint stores operational state, not QA history.
Its sample masks are the canonical disjoint interval union keyed by
observation, zero-based scan, application stage, and the exact restart's scoped
detector UID. This does not extend UID beyond the unchanged input/reduction
scope. Detector penalties retain that scoped association and effective value.
Schema v2 also stores accumulated/finalized PTC weight-validation sums, counts,
detector
factors, and validity flags, and rejects a changed processed-timestream policy.
Bounded event vectors, housekeeping matches, summaries, and
dropped-diagnostic counters do not affect later flags or weights and are
intentionally not restored. Exact continuation requires unchanged inputs and
science configuration; schema v1 is rejected because it omitted retained
weight-validation state.

Map products are collections of two-dimensional spatial planes. Array and
frequency identity and the legacy component slot are represented by product
grouping, FITS extensions, WCS spectral/`STOKES`-axis serialization, the
`maps_to_stokes` mapping, and the persisted `map_stokes` label where present.
Scientific quantity identity must not be reconstructed from vector position or
those legacy transport identifiers alone. A `STOKES`-axis code or `I` label is
an index/transport fact unless a separate scientific authority establishes a
formal Stokes quantity. Exact FITS extension and NetCDF dimension requirements
live in
`validation/product_contracts.json`.

### Science-Map Bundle Identity And Coaddition

The frozen SCI-MAP v0.1/r0.7.1 contract applies to ordinary naive,
array-grouped observation and coadd maps of the nonpolarimetric
total-intensity-equivalent quantity defined above. It does not promote the
legacy component label `I` to formal Stokes I. This section states the accepted
scientific meaning and makes no implementation-conformance claim.

The controlling product-specific authorities are the frozen
[`SCI-PTC_TO_SCI-MAP` boundary](scientific_contracts/packages/SCI-MAP/v0.1/SCI-PTC_TO_SCI-MAP_BOUNDARY.md),
[`SCI-AST_TO_SCI-MAP` original-footprint-coordinate boundary](scientific_contracts/packages/SCI-MAP/v0.1/SCI-AST_TO_SCI-MAP_ORIGINAL_FOOTPRINT_COORDINATE_BOUNDARY.md),
[`SCI-MAP` coadd profiles](scientific_contracts/packages/SCI-MAP/v0.1/SCI-MAP_COADD_PROFILES_R0.7.md),
and the exact r0.7 authority bound by
[`SOURCE_MANIFEST_R0.7.md`](scientific_contracts/packages/SCI-MAP/v0.1/SOURCE_MANIFEST_R0.7.md)
and
[`SCIENTIFIC_OWNER_FREEZE_R0.7.1.md`](scientific_contracts/packages/SCI-MAP/v0.1/SCIENTIFIC_OWNER_FREEZE_R0.7.1.md).
The shared summary below does not widen those sources.

An observation enters a coadd as one immutable ordered bundle. Admission
includes grouping and slot identities, array/network/detector or group identity,
legacy component-slot and applicable frequency identity, signal unit, estimator,
response and required companions, full-precision WCS, shapes, and the versioned
coefficient, contribution, support, validity, and non-finite policies. Identity
is formed from authoritative full-precision inputs. The legacy float-valued map
WCS is a one-way output/compatibility projection and cannot establish equality.

For coadd shape `(R_c, C_c)` and observation shape `(R_o, C_o)`, the only
permitted placement is centered integer common-grid embedding:

```text
R_c >= R_o, C_c >= C_o
(R_c - R_o) and (C_c - C_o) are even
delta_row = (R_c - R_o) / 2
delta_col = (C_c - C_o) / 2
```

The full-precision observation WCS must identify the same world coordinate
after this offset. Shape and the corresponding reference-pixel offset are the
only permitted WCS differences. Any identity, unit, response, frame,
projection, center, scale, orientation, map-order, shape, or policy mismatch
rejects the complete observation before any coadd numerical, identity,
membership, exposure/count, inventory, or provenance state changes. General
reprojection, interpolation, fractional shifts, and implicit recentering are
not part of this contract. The signal-centering operator is `L = I`; coaddition
does not subtract a mean or null mode.

For each atomically admitted observation-output row `(o,p)`, the ordinary
SCI-MAP coadd arithmetic is `Q += u_op`, `N += u_op * signal`, and, when the
exact compatible response companion is available, `K += u_op * kernel`,
followed by division on finite positive `Q`. The frozen coefficient is exactly
`u_op = 1`, dimensionless: it defines equal-observation arithmetic averaging
over the admitted rows. It is not `weight_I`, empirical weight, exposure,
inverse variance, precision, covariance, equal-noise evidence, or scientific
significance. This observation-level rule does not replace or flatten
authorized sample-, pixel-, numerator-, denominator-, validity-, coverage-,
response-, or covariance-level information. It authorizes neither GLS nor a
JINC coadd; base SCI-JINC v0.1 authorizes no cross-observation combination.

Sequential and OpenMP execution must apply a declared deterministic or bounded
equivalence policy without unsynchronized shared-pixel mutation. For the fully
compatible, authoritative-valid control, observation order, centered offsets,
and the existing arithmetic operation order remain unchanged.

The declared policy is
`within-scan-exact-scan-farm-2gamma-n-sumabs-v1`. Sequential and
requested-parallel accumulation within one scan share the same
detector/sample-ordered primitive and are exact. Mutex-protected scan-farm
commits may arrive in different orders; each binary64 plane is bounded against
the long-double sum of per-scan planes by
`2 * gamma_n * sum(abs(scan_value))`, with
`gamma_n = n * epsilon / (1 - n * epsilon)`. Integer fact planes remain exact.

An explicitly invalid signal-route contribution is skipped before its numerical
payload is evaluated. A declared ordinary contribution requires finite signal,
finite positive coefficient, and finite declared companions; an unexpected
violation is a required pre-mutation failure. Signal, an available compatible
response companion, and matching noise realizations share the exact admitted
signal-route membership and integer embedding. Observation count follows
atomic coadd admission and row placement. Physical original-footprint exposure
does not share descendant signal membership: it follows the separate
unique-original construction below.

Finite floating-point and signed count aggregates that overflow their storage
domain are required pre-mutation failures. A finite projected coordinate that
cannot be rounded and converted within the representable integer/index domain
is likewise rejected before any live map, product, realization, diagnostic, or
coadd state changes. These guards do not reorder or otherwise change accepted
finite-domain accumulation.

The version-one F010 product hierarchy is:

| Product | Storage and unit | Distinct meaning |
| --- | --- | --- |
| `geometric_hits_I` | `int64`, count | Finite in-bounds sample/detector projections before upstream eligibility and estimator selection |
| `contributing_hits_I` | `int64`, count | Terms admitted by the named estimator contribution predicate |
| `coadd_observation_count_I` | `int64`, count | Admitted observation maps contributing to each coadd pixel |
| `upstream_eligible_original_footprint_exposure` | `float64`, detector s | Unique upstream-eligible original acquisition footprints, each placed once at that original's own AST ALIGN-grid coordinate in the target MAP WCS |
| `retained_original_footprint_exposure` | `float64`, detector s | The ancestor-population-restricted unique-original footprint exposure, using the same own-coordinate placement and exact original identity |
| `normalization_support_I` | `uint8`, dimensionless | Numerical division/population support under the normalization rule |
| `science_policy_support_I` | `uint8`, dimensionless | Separate full-cut science-policy support |
| `science_valid_I` | `uint8`, dimensionless | The only authoritative raw science-validity mask |

`coadd_observation_count_I` is not applicable to observation maps. The two
original-footprint exposure products are geometric accounting products. MAP
deduplicates by exact observation, detector occurrence/UID, stable
original/native occurrence, stable ALIGN slot, and ALIGN mapping generation,
then places each positive valid-original exposure exactly once at that
original's own AST ALIGN-grid coordinate in the target MAP WCS. Descendant RTC
or PTC coordinates, signal/contribution membership, filtering or interpolation
footprints, operator or response support, normalized influence, and statistical
weight do not define or relocate physical exposure. Synthesis, replacement,
donor reuse, overlapping filters, and decimation create no exposure.

The shorter prose names "upstream-eligible exposure" and "retained exposure"
are aliases only for the two exact original-footprint product names above.
Legacy `coverage_I` or `coverage_bool_I` spellings do not establish those
products, physical exposure, standalone support, or science validity under the
frozen contract. `science_valid_I` remains the only authoritative raw
science-validity mask for the ordinary SCI-MAP successor bundle.

The ordinary MAP F010 hierarchy and positive-coefficient predicate do not apply
to SCI-JINC. Base SCI-JINC v0.1 neither synthesizes an F010 plane nor inherits
ordinary MAP coaddition.

Within ordinary SCI-MAP only, numerical-normalization support and
science-policy support are separate versioned predicates over an exact declared
MAP support-policy population. For finite strictly positive MAP normalization
coefficients `Q_p`, let `N` be the population count. When `N > 0`, sort the
values in ascending order, use the zero-based index
`k = floor((floor(0.75 * N) + N) / 2)`, and let `Q_star` be the selected value;
for an empty population, `Q_star = 0`. The effective support policy must
explicitly admit the exact numerical state of the dimensionless scalar
`c = coverage_cut` before support is resolved. This shared convention asserts
no general numerical domain for `c`; a state not authorized by the effective
policy fails closed before an output-row set is constructed.

After that admission, MAP numerical-normalization support requires finite
positive `Q_p >= Q_star * c / 10`, while MAP science-policy support independently
requires finite positive `Q_p >= Q_star * c`. IEEE
`!(Q_p < threshold)` is not equivalent to either explicit predicate. These are
MAP output-row support rules, not coadd weighting rules: they neither alter nor
derive the observation-row coefficient `u_op = 1`, and they do not establish
final validity, precision, or any SCI-JINC support/product role.

The accepted MAP request resolves one way through requested, effective,
observation-resolved, and realized states. Realized provenance retains the
exact support-policy population and identity, admitted `c` state, selected
order-statistic index and value, both thresholds and predicates, output-row
sets, lifecycle generation, required companions, and immutable parent joins.
Downstream operators preserve raw `science_valid_I` and raw-parent identity
separately from local numerical support, response, covariance, and output
validity. A finite downstream value cannot promote a raw-invalid input.

### SCI-JINC Base Estimator And Five-Role Bundle

The frozen SCI-JINC v0.1/r0.3 contract retains every finite signed lobe and the
established equations `N = sum(q_i c_i d_i)`, `C = sum(q_i c_i)`, and
`Q = sum(q_i c_i^2)`. Finalized signal is `N/C` on its local authorized
support. Conditional expressions such as `C^2/Q` remain nonproduct mathematics
unless a future authority establishes their statistical meaning; base v0.1
publishes no formal-weight product and makes no variance, precision, covariance,
or significance claim from that expression.

The controlling product-specific authority is the exact SCI-JINC v0.1/r0.3
shared core bound by
[`FREEZE_AUTHORITY_MANIFEST_R0.3.md`](scientific_contracts/packages/SCI-JINC/v0.1/FREEZE_AUTHORITY_MANIFEST_R0.3.md),
including its required five-role closure and explicit unavailable-product
states. This shared summary creates no successor role or compatibility alias.

For selected array `a`, `(r_max)_a` fixes the exact first zero of the second
JINC factor. The distinct square-cache half-width is
`h_a = ceil(s_a * (r_max)_a / Delta)`. Every cell in the integer-offset square
`{-h_a, ..., h_a}^2` is evaluated, including corners whose radius exceeds
`(r_max)_a`; map edges crop only the rectangle and apply no radial predicate.
Residual sample phase is rounded-center, quantized point sampling. `subpixel_n`
refines phase bins and never denotes pixel-area integration.

Admission requires stable selected-array identity and finite-positive `a`,
`b`, `c`, `r_max`, pixel size, and array scale before deposition. Algebraic
local support requires finite accumulators, `Q > 0`, and nonzero `C`. The
dimensionless cancellation ratio
`rho = abs(C) / sum(abs(q_i c_i))` is retained as an indicator and does not
itself promote numerical support. Unit-bearing absolute `C` or `Q` gates,
ambient universal `rho` cutoffs, contributor-count/machine-epsilon formulas,
prescribed summation algorithms, approximate-fidelity phrases, and
implementation defaults are not scientific authority. Base r0.3 admits no
owner-approved numerical-adequacy profile or matching certificate, so certified
finite-precision numerical support remains explicitly unavailable.

Every produced base-v0.1 JINC bundle contains exactly five numerical map-plane
roles:

1. `jinc_signal_numerator` (`N`);
2. `jinc_signed_normalization` (`C`);
3. `jinc_quadratic_accumulator` (`Q`);
4. derived `jinc_map` (`N/C`) with its local support/validity; and
5. `jinc_coefficient_squared_time`, exactly the method-specific
   coefficient-squared temporal accounting product.

The fifth role is neither physical exposure nor complete temporal support,
hits, normalized influence, white-noise-equivalent time, precision, validity,
confidence, or significance. Local support and validity are part of the
`jinc_map` role, not standalone product roles. The compact bundle-level
generative record is information state at the plan/bundle provenance
granularity, not a sixth numerical role or generalized-provenance product.

Base SCI-JINC v0.1 publishes no response, variance, formal-weight, covariance,
empirical-noise, significance, physical-exposure, standalone-support,
availability, diagnostic, or generalized-provenance numerical product. It also
authorizes no cross-observation coaddition. Conditional mathematics, local
conditioning facts, similar legacy names, or downstream need do not create any
of those roles. A consumer requiring an excluded role must retain the
appropriate `NOT_AUTHORIZED`, `UNAVAILABLE`, or `NOT_APPLICABLE` state; it must
not infer the role from `N`, `C`, `Q`, `N/C`, coefficient-squared time, or the
generative record.

One compact atomic forward-only generative record accompanies each coherent
observation/array bundle. It binds requested, effective, observation-resolved,
and realized JINC identity, exact plan, summation and conditioning policy,
target WCS, array, lifecycle generation, output roles, and immutable joins. It
is never emitted per sample, detector, or pixel and does not alter the five-role
numerical closure. One observation may produce independent bundles for its
admitted arrays; a missing array creates no placeholder and does not invalidate
a valid sibling bundle.

### Historical SCI-MAP-001/002 Implementation-Evidence Boundary

The following implementation-evidence conventions retain their own historical
SCI-MAP-001/F009/F010 product identities. They do not add a base SCI-JINC
product, change the frozen SCI-MAP/JINC meanings above, or establish present
implementation conformity.

Historical SCI-MAP-002 implementation evidence used the two-level binary64
policy `naive-binary64-two-level-2gamma-n-sumabs-v1`, with a recorded bound
`2 * gamma_n` and `gamma_n = n * epsilon / (1 - n * epsilon)` derived from a
realized contributor count. That implementation-specific policy is not an
owner-approved SCI-JINC r0.3 numerical-adequacy profile or certificate, does not
authorize a numerical-support result, and does not make the frozen unavailable
numerical-adequacy route available.

Historical integrated SCI-MAP-001/SCI-NOI-002 evidence used one compact atomic
forward-only record per coherent observation or declared processing segment.
It recorded requested, effective, observation-resolved, and realized identity;
summation and conditioning policy; contributor and support summaries; and
immutable output-file, HDU, and content-digest joins. The record was not
per-sample, per-detector, or per-pixel. Its historical owner, writer/finalizer,
publication, and provenance seams remain evidence only and do not replace the
frozen package authorities above.

That historical evidence used a one-way requested-to-effective-to-
observation-resolved-to-realized lifecycle and kept raw `science_valid_I` and
`raw-parent/product` digests separate from downstream numerical support,
response, covariance, and output validity. Its closed coefficient-stage
vocabulary distinguished
`pre-observation-normalization-accumulated-coefficient` and
`pre-coadd-normalization-sum-of-admitted-observation-coefficients` from the
published `post-observation-normalization-*` and
`post-coadd-normalization-*` states. Empirical refresh did not rewrite admitted
observation state. These names document the historical implementation route;
they do not change the frozen MAP support predicates, the dimensionless
`u_op = 1` coadd rule, or the base JINC five-role closure.

Filtering first freezes the validated raw F010 bundle. Filtered signal,
coefficient, F010, and compatibility-alias HDUs identify that immutable input
with `RAWSTATE=immutable_input` and one identical lossless `RAWPDGST`; filtered
empirical calculations cannot mutate the raw snapshot or digest. Profiles for
which the complete v1 bundle is unavailable retain their established legacy
coadd arithmetic and carry explicit absence reasons, without claiming F009 or
F010 successor coverage.

The binary64 typed/sidecar WCS is the lossless admission and provenance
authority. Physical FITS WCS serialization must remain within `0.1 arcsec`
maximum sky separation of that authority while preserving exact axis sign,
handedness, orientation, and centered integer observation/coadd shape and
reference-pixel relationships. No WCS tolerance authorizes a fractional shift,
reprojection, interpolation, or implicit recentering. The typed component index
for the validated nonpolarimetric lane is `0`, with legacy label `I`; neither
that index nor its FITS serialization establishes formal Stokes I.

The binary64 sidecar is also the exact realized-threshold authority. FITS
threshold cards must be finite, identify the correct policy and unit, preserve
exact policy/alias consistency, and agree with the sidecar at `rtol=1e-12`.
They are not a second exact binary64 authority, and this persistence rule does
not change threshold selection or support arithmetic.

When observation realization products are enabled together with coaddition,
the required observation realization files are serialized as well as the
coadd files. Both inventories preserve their own ownership, admitted operator,
component/shape identity, support/validity, cardinality, and provenance;
required-output failures propagate.

F009 and F010 remain `addressed_pending_reaudit`. F012 is owner-accepted only
for the bounded external product/execution/SEQ-OMP claims stated in
`SCI-MAP-001_OWNER_SCOPE_EVIDENCE_AMENDMENT_2026-08-05.md`; every absent
operational or internal-reconstruction lane remains an explicit limitation,
and no Unity rerun is required solely for those absences.
Calibration/unit/response, projection/WCS, coefficient/covariance, and upstream
eligibility conclusions remain conditioned on `SCI-ALIGN-001`, `SCI-CAL-001`,
`SCI-AST-001`, `SCI-PTC-001`, and `SCI-VAL-001`. Historical accepted map
products retain their original product-contract identities and are not
retroactively relabeled as carrying this successor bundle. See
[ADR 0009](adr/0009-science-map-bundle-admission-and-validity.md).

## Coordinate Frames And Astrometry

### Map Frames

| Product family | Frame | Spatial axis units |
| --- | --- | --- |
| Point and OOF maps | Delta-source AltAz tangent-plane azimuth/elevation offsets around the telescope source | arcsec |
| Beammap detector maps | AltAz tangent-plane azimuth/elevation offsets around the Beammap source | arcsec |
| Science maps | Equatorial J2000 TAN projection centered on the configured field | deg |

Owner workflow clarification, 2026-11-03: run POINT on individual observations
in delta-source Alt/Az. Reduce observations intended for coadding as SCIENCE in
RA/Dec, and use that celestial frame to check applied pointing corrections
against the source's known coordinates. This does not authorize POINT coadds
as an observing workflow. Defensive invalid-fit handling for unfitted
POINT/OOF coadds remains in place. The [qualification plan](POINT_SCIENCE_QUALIFICATION_PLAN_2026-11-03.md)
separates configured successor POINT from retained-standard SCIENCE evidence
and records the pending connected successor SCIENCE route. No new offset sign,
calibration policy or numerical tolerance follows from this clarification.

Owner direction 2026-10-02 makes delta-source AltAz mandatory for new POINT
and OOF maps. At exact assigned sample times, source-relative offsets are
`az = cos(TelElAct - TelElCor) * (TelAzAct - SourceAz) - TelAzCor` and
`el = TelElAct - SourceEl - TelElCor`, using the existing telescope azimuth
unwrap convention. APT detector offsets rotate by corrected elevation; selected
pointing offsets are then added in tangent azimuth/elevation. The published
reference is zero, not absolute telescope azimuth/elevation. Existing frozen
FK5 products retain their historical identity. This does not alter CAL's
already-published elevation, reproject a finished image, or reopen POINT runs.

**Comparing offset-pointing reductions.** A POINT centroid measures the source
relative to the focal-plane geometry supplied by that reduction's array
property table (APT). Changing the detector offsets or their reference origin
can move all three band centroids together. Such a shift is expected in
offset pointing and, by itself, is compatible with a usable pointing table.
Record the observation-matched APT and its parent beammap calibration for each
reduction. The same beammap observation number can have several reductions
with different detector coordinates. To interpret a centroid difference as
an absolute pointing discrepancy, first compare on common detector geometry
or propagate the APT coordinate differences into the observed Az/El frame.
For a matched BEAM comparison, use the same bracketing pointing corrections
in both reductions.

The validated AltAz FITS axes are `AZOFFSET` and `ELOFFSET`. Science products
use their recorded equatorial WCS. FITS WCS is authoritative for persisted map
pixel-to-coordinate conversion; callers must not infer axis sign, handedness,
or wrapping from array memory order.

Telescope and detector angular variables in NetCDF use each variable's units.
Current TOD detector longitude/latitude and RA/Dec variables are recorded in
radians, while pointing-offset variables are recorded in arcseconds.

### Pointing Corrections

TolTECA owns selection of pointing-support calibration records. Citlali owns
validation and application of the supplied azimuth/altitude offsets:

- one finite az/alt pair is constant throughout the observation, including
  exact native detector samples outside the legacy common-slot bounds but
  still inside measured raw telescope support;
- two finite pairs with two positive, increasing MJD support values are
  linearly interpolated in MJD, require observation bracketing, and are not
  extrapolated;
- two finite pairs without a positive MJD support pair use the established
  linear interpolation across the observation span; and
- when no pointing observations are selected upstream, the finite offset
  values supplied in the low-level configuration are the correction request.

Offsets are in arcseconds and MJD support values are in days. Requested,
effective, and realized astrometry are recorded per observation. A later
observation cannot inherit a prior observation's calibration availability or
offset state.

For exact native detector-sample evaluation, a supplied positive, increasing
MJD pair is the interpolation-support authority. The narrower common telescope
grid must not replace that explicit calibration bracket. When no explicit MJD
pair is supplied, the common observation span remains the interpolation
support. Both paths reject targets outside their applicable support.

Raw telescope samples, telescope headers, and derived tangent-plane series are
likewise observation-owned. Loading an observation replaces those containers
before reading its telescope file; a missing optional field or a derived series
from an earlier observation is never inherited by the later observation.

### Beammap Photometry

TolProj determines the Beammap calibrator and estimates its per-array flux;
TolTECA supplies that calibration to Citlali. Citlali does not select the
calibrator or estimate its catalog flux. Each configured array flux is finite
and positive in mJy, with finite nonnegative uncertainty. Observation setup
replaces the complete per-array flux state rather than merging with state from
a previous observation.

## Units

Units belong to values and products, not to variable names alone.

| Quantity | Current convention |
| --- | --- |
| Accepted ordinary SCI-MAP signal and an available compatible response companion | inherited top-of-atmosphere, point-source-equivalent `mJy/beam`, with exact fixed-nominal-beam lineage; neither the unit nor legacy label `I` establishes formal Stokes I |
| PTC-to-MAP sample analysis/gridding coefficient | the exact PTC-owner-selected family's declared unit and meaning; no family is selected by the frozen contracts, and MAP infers neither unity nor precision |
| SCI-MAP observation coadd coefficient | exactly `u_op = 1`, dimensionless, for each admitted observation-output row; not empirical weight, inverse variance, exposure, or a JINC rule |
| Map noise variance | square of the associated signal unit |
| `upstream_eligible_original_footprint_exposure` and `retained_original_footprint_exposure` | detector-seconds from unique-original, own-AST-coordinate geometric accounting; not complete temporal support, normalized influence, precision, or unique wall-clock integration time |
| Hit/count products | integer counts with the product-specific sample/detector or admitted-observation meaning |
| Ordinary SCI-MAP support/validity masks, standardized signal, and signal-to-noise | dimensionless; only `science_valid_I` is authoritative raw map validity under that successor contract; this row creates no SCI-JINC role |
| Base SCI-JINC numerical roles | exact source-bound units in the SCI-JINC notation table; `jinc_coefficient_squared_time` is seconds, while no extra response, weight, covariance, exposure, standalone-support, diagnostic, or coadd role is implied |
| TOD signal | the recorded `signal_unit`/`BUNIT` |
| Raw ADC snapshots | signed 12-bit ADC counts, `[-2048, 2047]` |
| PTC weights | inverse square of the recorded signal unit as a dimensional statement; precision/covariance meaning remains conditional on `SCI-PTC-001` |
| Flags, IDs, counts, categories | dimensionless or `N/A` metadata |
| Frequencies | Hz |
| Pointing and Beammap fitted offsets | arcsec |
| MJD support | days |
| HWPR/telescope angular streams where emitted | rad unless the variable states otherwise |

The mapmaking boundary accepts the established unit tokens `mJy/beam`,
`MJy/sr`, `uK`, and `Jy/pixel`, and records conversion metadata. The active
Phase 4 product snapshots use `mJy/beam`; accepting the other tokens does not
erase the need to validate their conversion factors and downstream products.

For configuration, the `unit` field in
`tools/config/config_leaf_contract_resolved.json` is authoritative. A bare
number must not acquire an inferred unit in processor code. Unit conversions
belong at checked cold boundaries and their output metadata must name the
resulting unit.

### Standardized Map Products

The name `sig2noise` is reserved for an estimator intended to have an empirical
noise calibration. For the existing map products its arithmetic is the
jackknife-calibrated pixel quantity `signal * sqrt(empirical_weight)`; the
filtered point-source form is point-source flux divided by point-source
uncertainty. Its FITS metadata names the estimator. The
`SCI-MAP-001` successor does not by itself establish statistical significance:
that interpretation remains conditional on the applicable `SCI-PTC-001` and
`SCI-NOI-001/002` covariance, realization, and calibration evidence.

When empirical noise products are unavailable, Citlali may still publish
`signal * sqrt(formal_mapmaker_weight)`, but it is named
`formal_standardized_signal`, carries estimator type
`formal_weight_standardized`, and explicitly states that it is not a
statistical-significance map. The phase-4 v1 product snapshots predate this
truthfulness rule and are retained as historical contract debt rather than
silently reinterpreted.

### Pointing-Fit Significance And Dynamic Range

The SCI-POINT contract keeps three formerly conflated quantities explicit:

- `fitted_amplitude_over_full_map_rms` is the canonical descriptive name for
  fitted amplitude divided by the RMS of the complete map. Because a bright
  recovered source can contribute to that denominator, this is a dynamic-range
  diagnostic and is not statistical significance. Its exact value remains
  unavailable until the applicable full-map-RMS method is approved.
- `sig2noise` is retained only as a legacy alias for that dynamic-range
  diagnostic.
- `peak_over_full_map_rms` is a recovered implementation label, not an admitted
  scientific alias, unless the approved compatibility method establishes that
  fitted amplitude is the relevant positive peak for the exact source model
  and parent route.
- `fit_sig2noise` is the fitted amplitude divided by the fitted
  amplitude uncertainty. When the applicable formal-error method is available,
  it is a formal fit-standardization diagnostic; it does not by itself
  establish an empirical uncertainty in the presence of correlated map noise.

Population fruit-loop analysis calibrates a separate empirical point-source
significance by applying one fixed-PSF amplitude estimator to the source and
source-free blank-sky positions. The normal-scaled MAD of blank fitted
amplitudes, standardized by their formal weight uncertainties, calibrates the
source amplitude uncertainty. The estimator version, source-free region,
minimum blank-fit count, units, and validity are recorded in the analysis
manifest. Neither the legacy dynamic range nor a point-source S/N value is a
fruit-loop convergence criterion: convergence keeps amplitude, shape,
centroid, map change, and noise health as separate facts.

### Source Morphology In Pointing Convergence

An unresolved calibrator is assessed against the realized point-source kernel
for its array and iteration. A resolved planetary calibrator is not assigned
that point-source identity. Population convergence analysis convolves the
realized kernel with an observation-epoch, observer-specific uniform disk and
fits the resulting template after recentering its measured kernel centroid.
The disk angular diameter and ephemeris provenance are retained with the
analysis. This construction is a shape and within-observation convergence
model, not an absolute planetary brightness or flux-calibration model.

Planet and unresolved-source yields remain separate. A fitted width censored
at the pointing fitter's upper bound is not made interpretable by stable
iteration-to-iteration motion or by disk normalization; it remains a
measurement-limited PSF result.

## Validity, Missing Data, And Non-Finite Values

Required configuration scalars and vector elements are finite unless the
typed domain explicitly models another state. Missing, disabled, automatic,
and unavailable are semantic states; new code must not invent NaN, zero, or a
negative value as an undocumented replacement for one of them.

Runtime reproducibility does not require retaining a narrative record for
every deterministic detector-sample operation. Exact numerical matrices and
compact validity/exclusion masks remain authoritative at their processing
stage; native identity is retained at row/network and detector scope, and a
bounded scan/stage gate commits only a completely validated result. Inputs,
compact-v2 APT, effective configuration, source/build identity, policy,
bounded natural-scope provenance, and verified outputs supply the information
needed to reproduce and audit the process. See ADR 0016.

Persisted scientific products use these current validity rules:

- Timestream flags identify invalid samples. Detector/APT flags identify
  unusable detectors.
- Map signal-like pixels may be non-finite outside valid support. For the
  `SCI-MAP-001` successor ordinary-naive bundle, `science_valid_I` is the only
  authoritative raw validity mask: it requires normalization support,
  science-policy support, finite signal and every declared companion, and
  admitted identity. `weight_I`, exposure, finite population,
  `coverage_I`, and `coverage_bool_I` are not substitutes. Historical products
  without this successor bundle retain their versioned historical contract and
  cannot be retroactively promoted to the successor validity state.
- Fit-table numerical values may be non-finite when the corresponding fit is
  invalid. `flag`, `flag2`, `good_fit`, `converged`, and fit-quality fields are
  the validity authority for their respective tables.
- Beammap detector-TOD slots are padded; `detector_tod_n_samples` bounds valid
  samples and flags retain per-sample validity.
- Integer identities and required cardinalities must remain present even when
  a related floating-point diagnostic is unavailable.

Several diagnostic NetCDF families do not yet have complete `_FillValue` or
`missing_value` attributes. Some legacy ECSV units also live only in table
metadata rather than column unit declarations. These are recorded schema
debts. Canonical baseline APT v1 does not inherit that ambiguity: it emits
physical units in ECSV column declarations and carries the complete exact
unit/nullability/authority/non-finite registry in metadata. For each historical
schema, current flags, finite-value rules, and existing metadata remain
authoritative; callers must not silently assign a new sentinel interpretation.

Canonical observation APT v1 also uses the declared typed null for an
unmatched target's baseline-derived fields. It never fabricates a seed endpoint
or substitutes a numeric sentinel. Its four authorized KMP fields are
nonnullable when present; `kids_flag` is optional only at the complete target
artifact level.

Canonical observation APT v2 likewise declares every copied baseline field
nullable with operation `copy-seed-or-null` and missing policy `typed-null`.
A matched target carries the exact selected-seed value when that value is
present. A baseline null or permitted baseline `nan-token` is normalized to
the typed null, and an unmatched or ambiguous target likewise carries the
typed null. Publication verification and typed detector-relation admission
both enforce this rule.

The flux-calibrated observation-v2 profile changes only `flxscale` under
typed exception authority. Null scales stay null, finite zero scales stay
bitwise unchanged, and every positive finite scale is the exact binary64
product of its matched-parent value and the declared array factor. The
immutable evidence binds the matched parent, TolProj request, fluxscale report,
cohort brackets, and all three array factors; factor reconstruction by output
division is not authoritative.

## Configuration And Provenance States

TolTECA owns discovery, ordering, and merge behavior for numbered `NN*.yaml`
authoring files. The generated low-level Citlali YAML is Citlali's immutable
input boundary. Citlali records exact source identity supplied at that boundary
and does not reconstruct missing upstream merge history.

Scientific configuration proceeds in one direction:

1. **Requested:** what the accepted low-level YAML asks for, including expert
   values under disabled sections.
2. **Effective:** context-free normalization and activation decisions, such as
   whether a requested filter is active.
3. **Observation-resolved:** choices requiring sample rate, calibration,
   observation identity, MJD coverage, source context, or hardware
   availability.
4. **Realized:** what execution actually applied or produced, including counts,
   selected fallbacks, and product cardinality.

Disabling a feature does not rewrite its requested expert values. Effective
state records that it is inactive. Observation availability and processor
results do not mutate the request. A one-way adapter may populate a legacy
processor from typed state; no processor may synchronize changes back into the
request.

Provenance labels must identify which state they contain. A configured value
must not be called effective merely because it was copied into an output
header, and an effective intent must not be called realized before execution.

## Product And Failure Policy

The generated low-level YAML determines which configuration-controlled product
families were requested. The product contract then applies both directions:
requested products must exist, and explicitly disabled products must not be
emitted. Required companion diagnostics remain required even when they have no
separate output switch.

A required or enabled output write failure fails the reduction. Optional
diagnostics may be absent only when their contract classifies them as optional;
their absence must not masquerade as a complete requested product. Completion
markers do not override missing products or error-level log records.

For canonical baseline APT v1, the exact adjacent `.ecsv.sha256` receipt is an
envelope-bound publication completion marker. The artifact is staged, parsed,
and independently recomputed; the final artifact is published and revalidated
before the receipt is made visible last. The receipt does not substitute for
embedded semantic identity or the raw-channel relation. A missing receipt means
an incomplete publication, while a post-hoc valid pair cannot by itself prove
the historical order of directory-entry visibility.

Canonical observation APT v1 publishes one final `.apt.ecsv` without replacing
an existing artifact or receipt, rereads and revalidates it, and exposes its
envelope-bound receipt last. The embedded target and relation are provenance,
not independent completion sidecars. This is not an `fsync`/crash-durable
transaction before receipt visibility: interruption can leave a receipt-absent
incomplete artifact. A stdout failure after successful receipt publication can
produce a false-negative acknowledgement; the strict protocol's `validate`
operation recovers the authoritative state. No owner-specified absolute stdin
size quota exists. These are accepted unactivated limitations, not permission
to weaken ECSV/receipt validation or publication completeness.

## Determinism And Numerical Acceptance

Every accepted candidate must match the exact low-level configuration of its
active profile, produce the required product inventory, report zero unexpected
errors, and compare all required records without silent skips.

The active structural-closeout policies are:

| Profile | Numerical policy |
| --- | --- |
| Point | Zero tolerance across complete products and RTC/PTC timestreams, excluding only the volatile profiling sidecar |
| OOF | Zero tolerance across complete products and requested timestreams, excluding only the volatile profiling sidecar |
| Beammap | Zero tolerance across complete products and detector TOD, excluding only the volatile profiling sidecar |
| Science | Exact product sets and integer diagnostics; map RMS relative difference at most `1e-8`, PTC-weight RMS relative difference at most `1e-9`, detector-median absolute/fractional bounds `5e-5`/`1e-3`, and other diagnostic RMS relative difference at most `1e-7` |

These are behavior-preserving successor-run gates against the accepted refactor
snapshots. Historical OG/refactor comparisons may have separately approved
scientific tolerances, including the 1.5% filtered-science-map allowance; those
historical allowances do not widen the active successor profile.

Parallel execution is expected to be reproducible under the validated
comparison policy after the imported diagnostic-snapshot determinism fix. This
is not a universal promise of bitwise identity for every unvalidated mode,
thread count, library, or future algorithm. Determinism claims must name the
runtime policy and evidence.

An intentional algorithm, default, schema, or product change requires an entry
in `validation/intended_science_changes.json`, comparison with the predecessor,
scientific-owner approval, and a successor validation epoch when the expected
products or numerics change. Existing profiles are not loosened to make a new
result pass.

## Deferred Channels

Only the ordinary nonpolarimetric total-intensity-equivalent component is
validated. Its legacy label `I` does not establish formal Stokes I. Enabled
polarimetry remains a future capability, not a permanently closed design
direction. Its exit condition is an approved polarimetry/HWPR contract plus an
enabled reference dataset and product gate. Until then, an enabled request
fails before scientific execution.

The R/quadrature stream is measured detector data, not a synthetic kernel. Its
execution remains deferred. Before activation, its channel identity, sample
alignment, units, calibration and extinction policy, transfer of linear
operations, flags, learning use, map role, and provenance must be approved.
Plain R-derived modes must not clean the primary science stream by convenience.

## Known Debt And Decisions Still Requiring Scientific Ownership

The following are not silently resolved by this document:

- an authoritative persistent measured-detector namespace and lifecycle;
  canonical baseline and observation APT v1 resolve this negatively by keeping
  every UID/local key occurrence-scoped only, so persistence requires separate
  proof and a successor contract;
- whether future instrument changes preserve the current network-ID mapping and
  ordering;
- complete units and standardized missing-value metadata for diagnostic NetCDF
  and legacy ECSV products;
- an explicit canonical RA wrapping/sign/epoch policy beyond the current
  recorded J2000 WCS behavior;
- scientifically acceptable fallback policy for future missing calibration,
  Beammap prior/flux, or source-protection inputs;
- the enabled polarimetry and HWPR scientific contract;
- the measured R-channel contract; and
- the action policy for raw ADC saturation or low headroom (detection,
  severity, persistence, network exclusion, and reduction failure), tracked as
  retained debt D17; and
- the native product and kernel-support contracts required before Pointing or
  OOF may activate native numerical consumers; their distinct public
  identities currently share the established Pointing numerical processor.

Each decision must name its owner, accepted behavior, provenance, failure
policy, and validation dataset before implementation relies on it.

## Validation Routing For Changes

| Touched behavior | Minimum validation |
| --- | --- |
| RTC/PTC values, flags, detector identity, or TOD schema | Complete point TOD and metadata comparison; add affected long-mode runs when shared behavior changes |
| Pointing fit or AltAz map behavior | Point profile |
| OOF-specific products or multi-observation pointing state | OOF profile |
| Coadds, fruit loops, celestial WCS, or science post-processing | Science profile |
| Beammap calibration, detector maps/TOD, fits, QC, or split outputs | Beammap profile |
| Canonical baseline APT schema, field registry, raw relation, digests, ECSV bytes, or publication receipt | Focused C++ producer/codec tests plus the standalone executable artifact contract; any science or detector/order drift also requires the Beammap numerical profile and is a package stop |
| Canonical observation APT target/relation coverage, KMP registry, occurrence-scoped references, transformations, ECSV bytes, strict protocol, or publication receipt | Focused C++ and independent Python contract/codec vectors, strict protocol cases, public-header isolation, publication failure injection, and retained canonical baseline tests; any Beammap science or detector/order drift is a package stop |
| Product inventory, units, frames, indexing, or missing-data semantics | Product contract plus mode numerical profile; intentional changes require a successor contract |
| Provenance state | Full relevant provenance audit and exact low-level config comparison |
| Enabled polarimetry or R execution | No ordinary refactor gate is sufficient; approve the scientific contract and reference dataset first |

All accepted reductions must finish cleanly with zero unexpected error-level
messages. Validation follows the behavior touched; a fast point run does not
substitute for a long-mode gate when the changed behavior is specific to that
mode.
