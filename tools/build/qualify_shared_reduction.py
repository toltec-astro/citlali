"""Check one incremental Spack build for simultaneous POINT, BEAM and SCIENCE support.

Run 'qualify' in the source checkout. The portable 'verify' step needs only
this file, the pinned Git SHA, the receipt and the executable. No science data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

SCHEMA = "citlali-shared-cli-v1"
# These cases require no saved observations. The full suite adds archival controls.
CASES = {
    "citlali_test": (
        "config_scaffold.writes_observation_tod_output_provenance",
        "ConfiguredPointScope.AcquisitionIsDataAndOtherModesStayExcluded",
        "ConfiguredScienceScope.ResidentCalSelectsOnlyRequestedSciencePostNotchDiagnostic",
        "ConfiguredScienceFrame.CelestialDegreesAndPointArcsecondsStayDistinct",
    ),
    "citlali_sci_align_test": (
        "SciAlignNativePublication.ScanDiagnosticsAreExplicitAndRespectNativeRoute",
        "SciAlignNativePublication.ParallelIndexMatchesSerialAndRehashesReplacements",
        "SciAlignNativePublication.RequiredProductsGateAtomicDeterministicIndexReplacement",
        "SciAlignNativePublication.ProductIndexTreatsCompactAptV2BundleAsOpaque",
        "SciAlignNativePublication.IterationIndexIsDeferredUntilNativeCanonicalPublication",
        "NativeEpoch.BothSignsPreservePhaseGapAndPointingInBothDirections",
        "NativeEpoch.GenuineLateStartBufferedHostAndMissingPeersDoNotMove",
        "NativeEpoch.RejectsInconsistentEvidenceAndRespectsExplicitOffsets",
    ),
    "citlali_successor_input_bindings_test": (
        "SuccessorInputBindings.TimestampSliceUsesFirstRepeatedHeaderValues",
        "SuccessorInputBindings.NetcdfFirstValueRejectsEmptyAndMissingHeaders",
        "SuccessorInputBindings.NativeEpochUsesReceiveAxisBeforeOverlap",
        "SuccessorInputBindings.NativeEpochIgnoresMissingOrUnrelatedReceiveAxis",
    ),
    "citlali_forward_map_test": (
        "ForwardMap.WeightedPointMapsNativePhasesBothSlewsAndLeavesGap",
        "ForwardMap.WeightedScienceMapsNativePhasesBothSlewsAndLeavesGap",
        "ForwardMap.WeightedPointPreservesRelativeNetworkPhaseAtMovingSourceMask",
        "ForwardMap.WeightedSciencePreservesRelativeNetworkPhaseAtMovingPointing",
        "PointBright.ProtectionUsesNetworkTimeOnBothSlews",
        "PointBright.PreserveIndependentVetoesAndControl",
    ),
    "citlali_point_weighted_bindings_test": (
        "PointMixedWindow.KeepsGuardOnSurvivingRosterAndCountsWholeNetworkOnce",
        "PointPartialWindow.DefaultOnlyForOrdinaryTwoMillimeterPoint",
        "PointBandSupport.StrictThresholdAndUnclassifiedFaultsAreIndependent",
    ),
    "citlali_ptc_numerics_test": (
        "PtcNumerics.DetectorLeadingModesPreserveMaskedSignalAndKernel",
        "PtcNumerics.DetectorCutoffTiesAndEmptyPowerUseOriginalSolver",
        "PtcNumerics.DetectorLeadingModesUseAlgebraicOrderWithIndefiniteOverlap",
    ),
    "citlali_ptc_inverse_noise_test": (
        "SharedProcessing.MaskedDetectorProjectionMatchesIndependentCovariance",
        "SharedProcessing.CompleteDataAgreeAcrossProjectionPolicies",
        "SharedProcessing.InitialMapAndFeedbackBudgetsAgree",
        "SharedProcessing.ProtectionUnitsEdgesAndSecondCenter",
        "SharedProcessing.ReferenceAndMapWeightsMatchWeightedPipeline",
        "SharedProcessing.FeedbackUsesOnlyOriginalAndSurvivingSupport",
        "PtcInverseNoise.CompleteWeightedCleaningMatchesIndependentWhitenedSvd",
        "PtcInverseNoise.FruitLearnsFromExactResidualAndRestoresOnlyOwnedOperand",
        "PtcInverseNoise.FailedSolverCannotPublishMapWeightsOrSilentlyChangeMethod",
    ),
    "citlali_science_map_fits_products_test": (
        "IndependentBeamInputs.RejectsWrongAcquisitionAndKeepsNativeGaps",
        "BeamNativeProcessing.NetworkPcaProtectsNativeDiskCrossings",
        "BeamNativeProcessing.ConcurrentLineAuditsMatchSerialScans",
        "BeamNativeProcessing.FrozenMapsKeepLiveFeedbackWithoutOldSnapshots",
        "BeamNativeProcessing.CleaningOwnsOneSummaryPerScan",
        "BeamNativeProcessing.NativeAndHistoricalGroupProjectionAgree",
        "BeamNativeProcessing.FullWeightsUseNativeDiskCrossings",
        "BeamNativeProcessing.FeedbackDoesNotRestoreNewlyFlaggedOrForeignSamples",
        "BeamNativeProcessing.SavedMeasurementPassesProtectInjectedModelAcrossNotches",
        "BeamNativeProcessing.FruitForwardProjectsAndRestoresAtNativeOccurrences",
        "BeamNativeProcessing.FruitReverseProjectsAndRestoresAtNativeOccurrences",
        "BeamNativeTime.ForwardSlewUsesNativePhaseAndPreservesGap",
        "BeamNativeTime.ReverseSlewUsesNativePhaseAndPreservesGap",
        "BeamNativeTime.ParallelMapsMatchBothSlewsAndCommitAtomically",
        "BeamNativeTime.ParallelMapBudgetRequiresExplicitConcurrentRuntime",
        "BeamSparseNetwork.CorrectedEpochThenLookupReachesPixelsOnBothSlews",
        "BeamPointingOffset.ShiftedLookupRespectsTrajectoryAndPointingOffsetSupport",
        "BeamPointingOffset.PcaAndFullWeightExcludeShiftedDisk",
        "BeamPointingOffset.ReferenceUsesOnlyOwnNetworkAndOffSourceSamples",
        "BeamPointingOffset.ExplicitCentersDistinguishUnknownFromOrigin",
        "BeamPointingOffset.FruitSubtractsAndRestoresAtShiftedCrossings",
        "BeamPointingOffset.DetectorTodRecordsShiftAndUnmodifiedNativeClock",
        "BeamNativePrior.ForwardLocatorUsesShiftedNetworkCrossing",
        "BeamNativePrior.ReverseLocatorUsesShiftedNetworkCrossing",
        "BeamNativeApt.CrossingsUseNetworkPointingAndEncoderElevation",
        "BeamInterpolation.SupportedCornersUseGeometryAndKeepRealZeros",
        "BeamInterpolation.SparseRowsKeepBackgroundPeakAndDetectorAmplitude",
    ),
}
PROBES = ["point-usage", "successor-no-fallback", "beam-wrong-mode", "beam-needs-packets"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_report(report, names):
    ran = sorted(s["name"] + "." + t["name"] for s in report["testsuites"]
                 for t in s["testsuite"] if t["status"] == "RUN" and
                 t["result"] == "COMPLETED" and not t.get("failures"))
    require(ran == sorted(names) and report["tests"] == len(names) and
            not any(report.get(k) for k in ("disabled", "errors", "skipped", "failures")),
            f"Incomplete shared tests. Missing {sorted(set(names) - set(ran))}")
    return ran


def verify(receipt, revision, cli=None):
    require(re.fullmatch("[a-f0-9]{40}", revision) and
            receipt.get("schema") == SCHEMA and receipt.get("revision") == revision and
            receipt.get("checker_sha256") == digest(__file__), "Wrong shared build or checker")
    require(receipt.get("probes") == PROBES and receipt.get("cases") ==
            {name: sorted(cases) for name, cases in CASES.items()}, "Incomplete cross-mode checks")
    require(receipt.get("spack_dag") and set(receipt["binaries"]) == {"citlali", *CASES}
            and all(re.fullmatch("[a-f0-9]{64}", v) for v in receipt["binaries"].values()),
            "Build identity missing")
    if cli is not None:
        require(os.access(cli, os.X_OK) and digest(cli) == receipt["binaries"]["citlali"],
                "Stale or missing executable")


def probe(cli, tmp):
    env = {k: v for k, v in os.environ.items() if not k.startswith("BEAM_V3_")}
    config = tmp / "request.yaml"
    for name, mode, args, expected in (
        ("point-usage", "pointing", ["--point"], "usage: citlali --point"),
        ("successor-no-fallback", "beammap", [str(config)], "successor.input_binding_unavailable"),
        ("beam-wrong-mode", "pointing", ["--beam-v3", str(config)], "requires runtime.reduction_type=beammap"),
        ("beam-needs-packets", "beammap", ["--beam-v3", "-l", "info", str(config)], "BEAM input: BEAM_V3_PACKETS"),
    ):
        config.write_text("runtime:\n  reduction_type: " + mode + "\n")
        result = subprocess.run([cli, *args], env=env, cwd=tmp, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, timeout=30)
        require(result.returncode > 0 and expected in result.stdout, f"{name}: {result.stdout[-1200:]}")


def qualify(build, revision, jobs):
    root = Path(__file__).resolve().parents[2]

    def git(*args):
        return subprocess.check_output(["git", "-C", root, *args], text=True).strip()

    def clean():
        require(git("rev-parse", "HEAD") == revision and not git("status", "--porcelain"),
                "Expected exact clean source checkout")

    clean()
    cache = (build / "CMakeCache.txt").read_text().splitlines()
    require(f"CMAKE_HOME_DIRECTORY:INTERNAL={root}/cmake/spack" in cache, "Wrong CMake source")
    dag, = [s.split("=", 1)[1] for s in cache if s.startswith("CITLALI_SPACK_DAG_HASH:STRING=")]
    subprocess.run(["cmake", "--build", build, "-j", str(jobs), "--target", "citlali_cli", *CASES],
                   check=True)
    cli = build / "citlali"
    version = subprocess.check_output([cli, "--version"], text=True, stderr=subprocess.STDOUT)
    require(git("rev-parse", "--short", "HEAD") in version and "-dirty" not in version
            and f"build spack dag={dag} " in version, f"CLI source/environment mismatch: {version}")
    files = {"citlali": cli, **{name: build / "tests" / name for name in CASES}}
    binaries = {k: digest(v) for k, v in files.items()}
    ran = {}
    with tempfile.TemporaryDirectory(dir=build) as work:
        tmp = Path(work)
        probe(cli, tmp)
        for target, names in CASES.items():
            out = tmp / (target + ".json")
            subprocess.run([files[target], "--gtest_filter=" + ":".join(names),
                            "--gtest_output=json:" + str(out)], cwd=root / "tests", check=True)
            ran[target] = check_report(json.loads(out.read_bytes()), names)
    clean()
    require(all(digest(path) == binaries[k] for k, path in files.items()), "Build changed during checks")
    return dict(schema=SCHEMA, revision=revision, tree=git("rev-parse", "HEAD^{tree}"),
                checker_sha256=digest(__file__), spack_dag=dag, binaries=binaries,
                probes=PROBES, cases=ran)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["qualify", "verify", "inspect"])
    parser.add_argument("receipt", type=Path)
    parser.add_argument("revision")
    parser.add_argument("--build", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.action != "inspect" and not args.build:
        parser.error("--build is required")
    build = args.build.resolve() if args.build else None
    if args.action == "qualify":
        result = qualify(build, args.revision, args.jobs)
        verify(result, args.revision, build / "citlali")
        with args.receipt.open("x") as fp:
            json.dump(result, fp, indent=2, sort_keys=True)
            fp.write("\n")
    else:
        result = json.loads(args.receipt.read_bytes())
        verify(result, args.revision, build / "citlali" if build else None)
    print(args.action, args.revision, sum(map(len, result["cases"].values())), "shared checks")


if __name__ == "__main__":
    main()
