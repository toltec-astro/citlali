"""External stopwatch and parity checks for the single-process configured POINT CLI."""
from pathlib import Path
import json
import resource
import subprocess
import sys
import time

import psutil
from compare_saved import BANDS, digest, read, require

OBS = ("131228", "143121", "123426")


def run(previous, root, cli, checks, profiles):
    identity = read(checks)
    require(digest(cli) == identity["binary"] and identity["checks_total"] >= 90, checks)
    root.mkdir()
    empty = root / "empty-path"
    empty.mkdir()
    for obs in OBS:
        before = previous / f"{obs}-defaults"
        dest = root / obs
        (dest / "reduced").mkdir(parents=True)
        config = (before / "point.yaml").read_text()
        require(config.count(str(before / "reduced")) == 1, before)
        received = dest / "point.yaml"
        received.write_text(config.replace(str(before / "reduced"), str(dest / "reduced")))
        env = dict(PATH=str(empty), HOME=str(dest), TMPDIR=str(dest), OMP_NUM_THREADS="6",
                   OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
        print("Starting", dest, flush=True)
        start = resource.getrusage(resource.RUSAGE_CHILDREN)
        wall = time.monotonic()
        peak = samples = 0
        children = set()
        with (dest / "run.log").open("xb") as log:
            with subprocess.Popen([cli, "--point", received, profiles], cwd=dest, env=env,
                                  stdout=log, stderr=subprocess.STDOUT) as proc:
                while proc.poll() is None:
                    try:
                        handle = psutil.Process(proc.pid)
                        peak = max(peak, handle.memory_info().rss)
                        children.update(p.pid for p in handle.children(recursive=True))
                        samples += 1
                    except psutil.NoSuchProcess:
                        pass
                    time.sleep(0.1)
        elapsed = time.monotonic() - wall
        end = resource.getrusage(resource.RUSAGE_CHILDREN)
        output = (dest / "run.log").read_text()
        require(proc.returncode == 0 and not any(k in output.lower() for k in
                ("[critical]", "[error]", "unhandled_exception")), output[-1800:])
        require(not children and samples and peak and digest(cli) == identity["binary"], dest)
        result = read(dest / "reduced/redu00/RUN.json")
        require(result["status"] == "completed" and result["observation"] == int(obs)
                and result["source_revision"] == identity["revision"][:9]
                and result["received_config"] == {"path": str(received), "sha256": digest(received)},
                dest)
        info = dict(obs=obs, revision=identity["revision"], rtc="defaults", binary=identity["binary"],
                    config_sha=digest(received), controller="standalone", elapsed=elapsed,
                    cpu=end.ru_utime + end.ru_stime - start.ru_utime - start.ru_stime,
                    samples=samples, sampled_sum_rss=peak, sampled_largest_rss=peak,
                    children=sorted(children), weighted=None)
        (dest / "timing.json").write_text(json.dumps(info, indent=2))
        print(obs, elapsed, "seconds", peak / 2**30, "GiB", flush=True)


def controls(previous, root, cli, checks, profiles):
    """Exercise the production entry point with malformed inputs in fresh directories."""
    require(digest(cli) == read(checks)["binary"], cli)
    root.mkdir()
    before = previous / "131228-defaults"
    source = (before / "point.yaml").read_text()
    require(source.count(str(before / "reduced")) == 1, before)
    cases = [
        ("workers", "n_threads: 6", "n_threads: 0", "1–12 workers"),
        ("network", "interface: toltec1\n", "interface: toltec0\n", "duplicate stream"),
        ("policy", "per-band-33-percent-v1", "unknown-policy", "unknown POINT RTC policy"),
        ("diagnostics", "retain_intermediates: false", "retain_intermediates: true", "ordinary POINT"),
        ("profile", "n_threads: 6", "n_threads: 6", "unexpected RTC profile"),
    ]
    for case, old, new, expected in cases:
        require(source.count(old) == 1, old)
        dest = root / case
        dest.mkdir()
        config = dest / "point.yaml"
        config.write_text(source.replace(str(before / "reduced"), str(dest / "reduced")).replace(old, new))
        directory = profiles
        if case == "profile":
            directory = dest
            (dest / "a1100-rtc.json").write_text("{}")
        result = subprocess.run([cli, "--point", config, directory], cwd=dest,
                                env=dict(PATH="", HOME=str(dest), TMPDIR=str(dest)),
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        (dest / "run.log").write_text(result.stdout)
        require(result.returncode > 0 and expected in result.stdout and
                not any(dest.rglob("RUN.json")) and not any(dest.rglob("*.fits")) and
                not any(dest.rglob("*.ecsv")), (case, result.returncode, result.stdout[-500:]))
        print(case, "correctly rejected")


def qualify(build, native, pilot, output, revision):
    import qualify_combined
    require(len(revision) == 40 and all(x in "0123456789abcdef" for x in revision), revision)
    qualify_combined.REV = revision
    qualify_combined.main(build, native, pilot, output)


def products(reduction, obs, run_info):
    from compare_loop import load
    work = reduction / ".point-work"
    raw = reduction / obs / "raw"
    seal = load(work / "final-originals.yaml")
    require(seal["observation_request_sha256"] == digest(work / "inputs/observation.json")
            and seal["health_request_sha256"] == digest(work / "health-request.json")
            and seal["last_cycle_index"] == run_info["final_cycle"] == 9, seal)
    table = read(raw / "point-table.json")
    require(table == run_info["pointing_table"] and table["pointing_eligible"], raw)
    for band in BANDS:
        product = read(raw / f"point-product-{band}.json")
        assessment = product["assessment"]
        require(product["pointing_eligible"] and product["pointing_table"] == table["table"]
                and product["native_cycle_index"] == 9 and product["array"] == band
                and digest(raw / assessment["file"]) == assessment["sha256"]
                and digest(raw / product["map"]) == product["sha256"]
                and product["sha256"] == read(raw / product["fit"])["map_sha256"]
                and product["native_bundle_sha256"] ==
                digest(work / "weighted-09/products" / band / "bundle.yaml"), band)


def score(previous, root, publisher, checks, output):
    from compare_combined import upstream
    from compare_loop import main as compare
    output.mkdir()
    identity = read(checks)
    control = read(previous / "checks/qualification.json")
    require(identity["table"] == digest(publisher), publisher)
    stats = {}
    for obs in OBS:
        left = previous / f"{obs}-defaults"
        right = root / obs
        reduction = right / "reduced/redu00"
        run_info = read(reduction / "RUN.json")
        products(reduction, obs, run_info)
        require(run_info["planet_protection"] == (obs != "131228"), "planet protection")
        for field in ("detector_health", "detector_drops"):
            record = reduction / (field.replace("_", "-") + ".json")
            require(run_info[field] == dict(path=str(record), sha256=digest(record)), record)
        drops = read(reduction / "detector-drops.json")
        baseline = read(left / "reduced/redu00/detector-drops.json")
        for summary in (drops, baseline):
            for network in summary["networks"]:
                link = network.pop("source")
                require(digest(Path(link["path"])) == link["sha256"], link)
                network.pop("jump_evidence_sha256")
        require(drops == baseline, "detector drop summary")
        reference, before = upstream(left, obs, "defaults", control)
        loop = previous / f"{obs}-native"
        prior, hybrid = upstream(loop, obs, "native", control)
        require(reference == prior, "control calibration")
        result, after = upstream(right, obs, "standalone", identity)
        require(result[0] == reference[0], "acquisition")
        for nw, values in result[1].items():
            for i, label in enumerate(("support", "drops", "calibration")):
                require(values[i] == reference[1][nw][i], (obs, nw, label))
        compare(left, right, output / f"{obs}.json", publisher)
        compare(loop, right, output / f"{obs}-loop.json", publisher, prior_driver=control["driver"])
        stats[obs] = dict(previous=before, hybrid=hybrid, standalone=after)
    (output / "metrics.json").write_text(json.dumps(stats, indent=2, allow_nan=False))
    for suffix in ("", "-loop"):
        reports = [read(output / f"{obs}{suffix}.json") for obs in OBS]
        rows = [row for report in reports for row in report["rows"]]
        fits = [fit for report in reports for fit in report["fit"]]
        for plane in ("PRIMARY", "NORMALIZATION", "NUMERATOR"):
            errors = [row["maps"][plane] for row in rows]
            print(suffix or "defaults", plane, len(errors), "maps, changed",
                  sum(bool(x["changed"]) for x in errors), "worst fraction",
                  max(x["fraction"] for x in errors))
        print("Maximum differences", {k:max(x[k] for x in fits) for k in fits[0] if k != "band"})
    for arm in ("previous", "hybrid", "standalone"):
        print(arm, "means", {k:sum(stats[o][arm][k] for o in OBS) / len(OBS) for k in
                             ("total", "peak_gib", "preparation", "health", "passes", "cpu")})


if __name__ == "__main__":
    if sys.argv[1] == "qualify":
        qualify(*(Path(x).resolve() for x in sys.argv[2:6]), sys.argv[6])
    else:
        action = {"score": score, "controls": controls}.get(sys.argv[1], run)
        action(*(Path(x).resolve() for x in sys.argv[1 if action is run else 2:]))
