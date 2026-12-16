"""Local paired POINT trial. Every arm gets a fresh output tree and native session."""

import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

import psutil
import yaml


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def child(launcher, binary, driver):
    sys.path.insert(0, str(launcher))
    import configured_point_cli as cli
    import configured_point_weighted as weighted

    original = weighted.execute
    if driver != "reference":
        from functools import partial
        from loop_adapter import execute

        original = partial(execute, driver=driver)

    def timed(*args, **kwargs):
        begin = time.monotonic()
        products = original(*args, **kwargs)
        Path("weighted.seconds").write_text(str(time.monotonic() - begin))
        return products

    weighted.execute = timed
    cli.execute(Path("point.yaml").absolute(), binary)


def bench(source, binary, out, driver, qualification=None, repeat=False):
    # Confirm permission to enumerate children before starting the reduction.
    psutil.Process().children(recursive=True)
    if driver != "reference":
        driver = str(Path(driver).resolve(strict=True))
    config = yaml.safe_load((source / "point.yaml").read_text())
    if qualification:
        identity = json.loads(qualification.read_text())
        root = Path(identity["launcher_root"])
        if (identity["revision"] != "fe3b36a40f2f09f5e102da6175cba327c555d354"
                or identity["binary"] != digest(binary)
                or identity["checks_total"] != 90
                or (driver != "reference" and digest(Path(driver)) != identity["driver"])):
            raise ValueError("combined POINT trial differs from qualified build")
        if repeat and driver != "reference":
            raise ValueError("repeat control requires reference controller")
        config["runtime"]["n_threads"] = 6
    else:
        root = next(p for p in source.parents if (p / "combined-qualified.json").is_file())
        identity = json.loads((root / "combined-qualified.json").read_text())
    launcher = root / "launcher/tools/timestream_successor"
    pilot = json.loads((root / "combined-qualified.json").read_text())
    if (
        digest(binary) != identity["binary"]
        or pilot["checks_total"] != 52
        or pilot["revision"] != "f97bb43bfa499e135d28b56577922219cfb6fcb9"
        or digest(launcher / "configured_point_weighted.py")
        != "9db2fa282fddc11924a100c2694705cb9e2dd7d8b74086dfe7b81ec47610d05d"
    ):
        raise ValueError("local pilot executable differs")
    out.mkdir()
    (out / "first-pass").mkdir()
    (out / "reduced").mkdir()
    if config["runtime"]["verbose"] or config["successor"]["products"]["retain_intermediates"]:
        raise ValueError("unexpected diagnostics")
    config["runtime"]["output_dir"] = str(out / "reduced")
    (out / "point.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(
            (
                "SLURM_",
                "TOLTECA_SPACK_",
                "TOLTECA_CPP_",
                "POINT_",
                "NEPTUNE_",
                "CITLALI_POINT_",
                "BEAM_POINTING_",
            )
        )
    }
    obs = source.name.split("-")[0]
    if qualification:
        obs = str(yaml.safe_load((source / "reduced/redu00/.point-work/upstream/products"
                                 / "observation-receipt.yaml").read_bytes())["observation"])
        if obs not in ("131228", "143121", "123426"):
            raise ValueError(obs)
        if repeat:
            env.update(CITLALI_POINT_STABLE_SCREEN="repeat-v1", CITLALI_POINT_TRANSIENT_TRIAL="full")
    env.update(
        POINT_A2000_TRIAL="combined",
        POINT_CROSS_BAND_AUDIT="0",
        CITLALI_POINT_REENTRY="paired-v1",
        OMP_NUM_THREADS="6",
        POINT_TRIAL_FIRST_MAP_DIR=str(out / "first-pass"),
        MPLBACKEND="Agg",
        MPLCONFIGDIR=str(out.parent / "mpl"),
        XDG_CACHE_HOME=str(out.parent / "cache"),
    )
    if obs in ("143121", "143139", "143441", "143459") or (qualification and obs == "123426"):
        env.update(CITLALI_POINT_BRIGHT_TRIAL="optical", CITLALI_POINT_BRIGHT_OBS=obs)
    elif obs != "131228":
        raise ValueError("outside local comparison cohort")
    wall = time.monotonic()
    rss = peak = samples = 0
    cmd = [sys.executable, "-B", Path(__file__).resolve(), "child", launcher, binary, driver]
    with (out / "run.log").open("x") as log:
        proc = subprocess.Popen(cmd, cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT)
        root_process = psutil.Process(proc.pid)
        while proc.poll() is None:
            try:
                tree = [root_process, *root_process.children(recursive=True)]
                sizes = [p.memory_info().rss for p in tree]
                rss = max(rss, sum(sizes))
                peak = max(peak, max(sizes))
                samples += 1
            except psutil.NoSuchProcess:
                pass
            time.sleep(0.1)
    elapsed = time.monotonic() - wall
    cpu = resource.getrusage(resource.RUSAGE_CHILDREN)
    if proc.returncode or not samples:
        raise RuntimeError((out / "run.log").read_text()[-1800:])
    info = dict(
        obs=obs,
        revision=identity["revision"],
        rtc=("repeat-full" if repeat else "defaults") if qualification else "historical",
        binary=identity["binary"],
        source=str(source),
        launcher=digest(launcher / "configured_point_weighted.py"),
        config_sha=digest(source / "point.yaml"),
        controller=driver if driver == "reference" else digest(Path(driver)),
        elapsed=elapsed,
        cpu=cpu.ru_utime + cpu.ru_stime,
        samples=samples,
        weighted=float((out / "weighted.seconds").read_text()),
        sampled_sum_rss=rss,
        sampled_largest_rss=peak,
    )
    (out / "timing.json").write_text(json.dumps(info, indent=2))
    print(info, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "child":
        child(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4])
    elif len(sys.argv) == 7 and sys.argv[5] in ("--defaults", "--repeat-full"):
        bench(*(Path(p).resolve() for p in sys.argv[1:4]), sys.argv[4],
              Path(sys.argv[6]), sys.argv[5] == "--repeat-full")
    elif len(sys.argv) != 5:
        raise SystemExit("SOURCE CLI OUTPUT CONTROLLER [--defaults|--repeat-full QUALIFICATION]")
    else:
        bench(*(Path(p).resolve() for p in sys.argv[1:4]), sys.argv[4])
