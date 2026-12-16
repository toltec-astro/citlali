"""Three-way Mac comparison. Run after all timed arms for an observation finish."""

import json
from pathlib import Path
import sys

from compare_loop import BANDS, digest, load, main as compare, read, require


def upstream(directory, obs, arm, identity):
    timing = read(directory / "timing.json")
    reduction = directory / "reduced/redu00"
    run = read(reduction / "RUN.json")
    products = reduction / ".point-work/upstream/products"
    receipt = load(products / "observation-receipt.yaml")
    optimized = arm != "old"
    if arm == "standalone":
        require(run["schema"] == "citlali-native-point-run-v1" and
                run["source_revision"] == receipt["source_revision"] and
                timing["controller"] == "standalone" and timing["children"] == [], arm)
    else:
        require(timing["binary"] == run["executable"]["sha256"]
                and timing["controller"] == (identity["driver"] if arm == "native" else "reference"),
                directory)
    require(timing["obs"] == obs and receipt["observation"] == int(obs), directory)
    require(timing["revision"] == identity["revision"]
            and receipt["source_revision"] == identity["revision"][:9]
            and timing["binary"] == identity["binary"]
            and timing["rtc"] == ("defaults" if optimized else "repeat-full"), directory)
    stages = run["stages"]
    require(len(stages) == 12 and stages[0]["terminal"] == "cal"
            and all(s["return_code"] == 0 and not s["unexpected_error_lines"] for s in stages),
            "native stages")
    execution = receipt["execution"]
    require(execution["requested_workers"] == execution["effective_workers"] == 6
            and receipt["observed_Eigen_threads"] == 1, "worker budget")
    config = load(directory / "point.yaml")
    require(config["runtime"]["n_threads"] == 6 and not config["runtime"]["verbose"]
            and not config["successor"]["products"]["retain_intermediates"], "run mode")
    acquisition = products / "acquisition-window-support.yaml"
    require(digest(acquisition) == receipt["acquisition_window_support"]["sha256"], acquisition)
    bands = load(acquisition)["bands"]
    hashes = {}
    for name in BANDS:
        for item in bands[name]["networks"]:
            nw = item["network"]
            require(nw not in hashes, nw)
            hashes[nw] = item.pop("receipt_sha256")
    networks = {}
    for r in receipt["networks"]:
        nw = r["network"]
        root = products / f"network{nw}"
        require(r["exit_code"] == 0 and nw not in networks, root)
        if obs == "123426":
            epoch = dict(field.split("=", 1) for field in r["native_epoch"].split()[1:])
            require(int(epoch["applied_sec"]) == (-1 if nw in (9, 11, 12) else 0), nw)
        trace = [json.loads(line).get("stage") for line in
                 (root / "performance.jsonl").read_text().splitlines()]
        require(trace.count("POINT_stable_screen_continued") == int(optimized)
                and trace.count("RTC_apply_complete") == 1 and trace[-1] == "point_handoff_sealed",
                root)
        path = root / "window-support.yaml"
        support = load(path)
        require(digest(path) == hashes[nw] and support["network"] == nw
                and support["roster_state"] == "stable"
                and support["native_time_sha256"] == r["native_time_sha256"]
                and support.pop("input_sha256") == r["input"]["sha256"]
                and support.pop("effective_config_sha256") == digest(
                    reduction / ".point-work/inputs/effective-point.yaml"), path)
        drops = load(root / "detector-drops.yaml")
        # Generation changes with each arm's output directory. Compare the decisions.
        drops.pop("jump_evidence_sha256")
        fields = ("native_epoch", "native_time_sha256", "channels", "selected_child_APT",
                  "original_parent", "cal_payload_inventory_sha256")
        networks[nw] = (support, drops, {k:r[k] for k in fields})
    expected = (set(range(10)) | {11, 12}) - ({6} if obs == "143121" else set())
    require(set(networks) == set(hashes) == expected, "network roster")
    metrics = dict(total=timing["elapsed"], preparation=stages[0]["seconds"],
                   health=stages[1]["seconds"], weighted=timing["weighted"],
                   passes=sum(s["seconds"] for s in stages[2:]), cpu=timing["cpu"],
                   peak_gib=timing["sampled_sum_rss"] / 2**30,
                   largest_gib=timing["sampled_largest_rss"] / 2**30)
    print(obs, arm, {k:round(v, 3) for k,v in metrics.items() if v is not None}, flush=True)
    return (bands, networks), metrics


def main(root, obs, publisher, output):
    identity = read(root / "checks/qualification.json")
    require(digest(publisher) == identity["table"], publisher)
    output.mkdir()
    stats = {}
    reference = None
    for arm in ("old", "defaults", "native"):
        result, stats[arm] = upstream(root / f"{obs}-{arm}", obs, arm, identity)
        if reference is None:
            reference = result
        require(result[0] == reference[0], "acquisition")
        for nw, values in result[1].items():
            for i, label in enumerate(("support", "drops", "calibration")):
                require(values[i] == reference[1][nw][i], (obs, arm, nw, label))
    for a, b in (("old", "defaults"), ("defaults", "native"), ("old", "native")):
        compare(root / f"{obs}-{a}", root / f"{obs}-{b}", output / f"{a}-{b}.json", publisher)
    (output / "metrics.json").write_text(json.dumps(stats, indent=2, allow_nan=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]))
