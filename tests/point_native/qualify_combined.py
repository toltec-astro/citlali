"""Exercise the Mac POINT comparison paths. No production qualification."""
from pathlib import Path
import json
import subprocess
import sys

from bench_loop import digest

REV = "fe3b36a40f2f09f5e102da6175cba327c555d354"
CASES = {
    "point_weighted_bindings": (
        "PointBandSupport.*:PointLocalWindow.*:PointWindowReplay.*:PointPartialWindow.*:"
        "PointReentry.*:PointMixedWindow.*:PointRtcOptions.*"
    ),
    "forward_map": (
        "ForwardMap.WeightedPointPreservesRelativeNetworkPhaseAtMovingSourceMask:"
        "ForwardMap.WeightedPointMapsNativePhasesBothSlewsAndLeavesGap:PointBright.*"
    ),
    "ptc_inverse_noise": "*",
    "timestream_successor_rtc_event_assessment": "rtc_event_assessment.*",
    "rtc_notch_recovery": "rtc_window_support.*",
    "sci_align": "NativeEpoch.*",
    "successor_input_bindings": "SuccessorInputBindings.NativeEpoch*",
}


def main(build, native, pilot, out):
    out.mkdir()
    binary = build / "citlali"
    version = subprocess.check_output([binary, "--version"], stderr=subprocess.STDOUT, text=True)
    print(version)
    if "g" + REV[:9] not in version:
        raise ValueError("unexpected Mac binary version")
    subprocess.run(["ctest", "--test-dir", native, "--no-tests=error", "--output-on-failure",
                    "-R", "^point_(fit|table)_controls$"], check=True)
    counts = {}
    for stem, selected in CASES.items():
        result = out / (stem + ".json")
        subprocess.run([build / "tests" / f"citlali_{stem}_test", "--gtest_filter=" + selected,
                        "--gtest_output=json:" + str(result)], check=True)
        data = json.loads(result.read_bytes())
        tests = [t for s in data["testsuites"] for t in s["testsuite"]]
        if (not tests or len(tests) != data["tests"] or data["failures"] or data["errors"]
                or any(t["result"] != "COMPLETED" or t["status"] != "RUN" for t in tests)):
            raise ValueError(stem)
        counts[stem] = len(tests)
    receipt = dict(revision=REV, version=version, binary=digest(binary),
                   driver=digest(native / "point_live_loop"), table=digest(native / "point_saved_table"),
                   launcher_root=str(pilot), counts=counts, checks_total=sum(counts.values()))
    (out / "qualification.json").write_text(json.dumps(receipt, indent=2))
    print(receipt)


if __name__ == "__main__":
    main(*(Path(p).resolve() for p in sys.argv[1:]))
