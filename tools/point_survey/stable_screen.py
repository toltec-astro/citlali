"""Read two owner-produced POINT survey attempts. No reduction or refitting."""
import hashlib
import json
from pathlib import Path

import yaml
from astropy.io import fits

BANDS = ("a1100", "a1400", "a2000")
NETWORKS = set(range(10)) | {11, 12}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def load(path):
    return yaml.load(path.read_bytes(), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))


def sha(path):
    with path.open("rb") as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(1024**2), b""):
            digest.update(block)
        return digest.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def images(path):
    """Compare every plane including weights, the grid and the missing-pixel pattern."""
    out = []
    with fits.open(path, memmap=False) as hdus:
        for h in hdus:
            if h.data is None:
                continue
            grid = {k: h.header[k] for k in h.header if k.startswith(
                ("CUNIT", "CTYPE", "CRPIX", "CRVAL", "CDELT", "CD1_", "CD2_", "PC1_", "PC2_", "BUNIT"))}
            out.append([h.name, grid, str(h.data.dtype), list(h.data.shape),
                        hashlib.sha256(h.data.tobytes()).hexdigest()])
    require(out, f"No map planes in {path}")
    return out


def trace(path):
    return [r for line in path.read_text().splitlines() if "stage" in (r := json.loads(line))]


def inspect(work, obs, optimized, revision, binary):
    review = work / "review"
    products = work / "reduced/redu00/.point-work/upstream/products"
    run = read(review / "run-summary.json")
    result = read(review / "result.json")
    receipt = load(products / "observation-receipt.yaml")
    source = str(receipt["source_revision"])
    require(len(source) >= 7 and revision.startswith(source) and run["executable"]["sha256"] == binary,
            "Source or binary differs")
    require(receipt["observation"] == result["obsnum"] == obs and result["status"] == "completed"
            and result["table_eligible"] and set(result["bands"]) == set(BANDS), "No three-band result")
    require(run["stages"] and all(s["return_code"] == 0 and not s["unexpected_error_lines"]
                                  for s in run["stages"]), "Native stage failed")
    execution = receipt["execution"]
    require(execution["requested_workers"] == execution["effective_workers"] == 3
            and receipt["observed_Eigen_threads"] == 1, "Unmatched worker budget")
    cfg = load(work / "point.yaml")
    cfg["runtime"].pop("output_dir")
    cfg["kids"]["solver"].pop("fitreportdir")
    facts = dict(config=yaml.safe_dump(cfg), result=result, binary=binary, revision=revision,
                 binding=read(work / "binding.json"), recipe=read(work / "survey-inputs/recipe.json"))
    acquisition = products / "acquisition-window-support.yaml"
    require(sha(acquisition) == receipt["acquisition_window_support"]["sha256"], "Acquisition digest")
    bands = load(acquisition)["bands"]
    support_hash = {}
    for band in BANDS:
        for entry in bands[band]["networks"]:
            nw = entry["network"]
            require(nw not in support_hash, "Duplicate acquisition network")
            support_hash[nw] = entry.pop("receipt_sha256")
    facts["acquisition"] = bands
    counts = {}
    for n in receipt["networks"]:
        nw = n["network"]
        key = f"NW{nw}"
        root = products / f"network{nw}"
        path = root / "window-support.yaml"
        require(nw not in counts and sha(path) == support_hash[nw] and n["exit_code"] == 0, key)
        if obs == 123426:
            epoch = dict(field.split("=", 1) for field in n["native_epoch"].split()[1:])
            require(int(epoch["applied_sec"]) == (-1 if nw in (9, 11, 12) else 0),
                    f"{key} November epoch correction differs")
        support = load(path)
        require(support["roster_state"] == "stable" and support["network"] == nw
                and support["input_sha256"] == n["input"]["sha256"]
                and support["native_time_sha256"] == n["native_time_sha256"]
                and n["selected_child_APT"] == "sha256:" + facts["binding"]["matched_manifest_sha256"],
                f"{key} support provenance")
        # Each attempt owns distinct file paths, hence distinct requests.
        for field in ("input_sha256", "effective_config_sha256"):
            support.pop(field)
        facts[key + "/support"] = fingerprint(support)
        check = load(root / "screen-comparison.yaml")
        require(check.pop("continued") is optimized and set(check) == {"x", "r", "scans", "jumps"}, key)
        facts[key + "/native"] = check
        drops = load(root / "detector-drops.yaml")
        drops.pop("jump_evidence_sha256")  # compared above without path-dependent processing generation
        facts[key + "/drops"] = fingerprint(drops)
        for field in ("native_epoch", "native_time_sha256", "original_parent", "channels",
                      "cal_payload_inventory_sha256", "selected_child_APT"):
            facts[key + "/" + field] = n[field]
        rounds = len(support["screening_rounds"])
        require(rounds > 0 and not support["screening_rounds"][-1]["newly_excluded_channels"],
                f"{key} missing stable pass")
        completed = trace(root / "performance.jsonl")
        stages = [r["stage"] for r in completed]
        require(stages.count("POINT_stable_screen_continued") == int(optimized)
                and stages[-1] == "point_handoff_sealed" and stages.count("RTC_apply_complete") == 1, key)
        for i in range(1, rounds + 1):
            screen = root / f"support-screening-{i}"
            require((screen / "screened-support.yaml").is_file(), f"{key} missing screen {i}")
            perf = screen / "performance.jsonl"
            if optimized and i == rounds:
                require(not perf.exists(), f"{key} duplicate final trace")
            else:
                require(sum(r["stage"] == "RTC_apply_complete" for r in trace(perf)) == 1, key)
        counts[nw] = rounds
    require(set(counts) == set(support_hash) == NETWORKS, "Incomplete network roster")
    for cycle in range(result["final_cycle"] + 1):
        folder = products.parent.parent / f"weighted-{cycle:02d}"
        for band in BANDS:
            window = load(folder / f"window-support-{band}.yaml")
            # Normalise only the path-dependent part of each segment identity.
            request = window.pop("request_sha256")
            for seg in window["segments"]:
                seg["identity"] = seg["identity"].removeprefix(f"sha256:{request}:")
            for row in window["network_rosters"]:
                require(row.pop("rtc_support_sha256") == support_hash[row["network"]], "RTC parent differs")
            facts[f"M{cycle}/{band}/windows"] = fingerprint(window)
    table = read(review / "point-table.json")
    facts["pointing_rows"] = [line for line in (review / table["table"]).read_text().splitlines()
                              if not line.startswith("#")]
    for band in BANDS:
        fit = read(review / f"point-fit-{band}.json")
        require(fit.pop("map_sha256") == sha(review / fit["map"]), f"{band} map identity")
        facts[band + "/fit"] = fit
        facts[band + "/M0"] = images(review / f"M0-{band}.fits")
        facts[band + "/final"] = images(review / fit["map"])
    perf = trace(products / "performance.jsonl")
    require(perf[-1]["stage"] == "observation_receipt_written", "Missing end of timing trace")
    start, end = perf[0], perf[-1]
    cal, = [s for s in run["stages"] if s["terminal"] == "cal"]
    timing = dict(preparation_s=cal["seconds"], pipeline_s=run["seconds"],
                  elapsed_s=read(work / "elapsed.json")["seconds"],
                  preparation_cpu_s=sum(end[k]-start[k] for k in ("process_user_seconds", "process_system_seconds")),
                  peak_rss_mib=end["peak_rss_bytes"]/2**20, rounds=counts,
                  passes=sum(counts.values()) + (0 if optimized else len(counts)))
    return facts, timing


def compare(pair, obs, revision, binary):
    a, ref = inspect(pair / "standard", obs, False, revision, binary)
    b, opt = inspect(pair / "continue", obs, True, revision, binary)
    differences = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
    report = dict(observation=obs, revision=revision, binary=binary, standard=ref, continued=opt,
                  differences=differences, equal=not differences, fingerprint=[fingerprint(a), fingerprint(b)],
                  saved_percent={k: 100*(1-opt[k]/ref[k]) for k in ("preparation_s", "elapsed_s")})
    (pair / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"{obs}   RTC passes {ref['passes']} -> {opt['passes']}   "
          f"preparation {ref['preparation_s']:.1f} -> {opt['preparation_s']:.1f} s   "
          f"full POINT {ref['elapsed_s']:.1f} -> {opt['elapsed_s']:.1f} s")
    print(pair / "comparison.json")
    require(not differences, f"Not equivalent. Differences in {differences}")
    print("Matched all 12 networks, sample and flag inventories, windows, M0 and final maps, fits and table rows.")
    return report
