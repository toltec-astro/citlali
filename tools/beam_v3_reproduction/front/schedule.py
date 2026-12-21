"""One process per active network. Only the parent publishes the observation."""
import json
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed


def fit_all(fit, plans, jobs, out, reference=None):
    cpus = min(int(os.environ.get("SLURM_CPUS_PER_TASK", "16")),
               len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else 16)
    if not plans or jobs < 1 or jobs > 4 or jobs*4 > cpus:
        raise ValueError(f"Expected 1-4 networks at 4 CPUs each, got {jobs} on {cpus} CPUs")
    # Previously measured durations are used only for scheduling.
    costs = json.loads(reference.read_bytes())["network_fit_wall_seconds"] if reference else {}
    order = sorted(plans, key=lambda n: (-costs.get(str(n),0), n))
    start = time.monotonic()
    results = {}
    # Spawn so no process inherits a live HDF5 handle. No nested task pools in the
    # parent. Each child runs the unmodified fit and handoff commands sequentially.
    with ProcessPoolExecutor(max_workers=jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {pool.submit(fit,*plans[n]):n for n in order}
        try:
            for f in as_completed(futures):
                n = futures[f]
                rec = f.result()
                if rec["inputs"]["nw"] != n:
                    raise ValueError(f"Wrong worker identity NW{n}")
                results[n] = rec
                print(f"Finished NW{n} after {time.monotonic()-start:.1f}s ({len(results)}/{len(plans)})",flush=True)
        except BaseException:
            for f in futures:
                f.cancel()
            raise
    elapsed = time.monotonic()-start
    (out/"schedule.json").write_text(json.dumps(dict(network_jobs=jobs,cpus=cpus,
        order=order,completion=list(results),seconds=elapsed),indent=2))
    return {n:results[n] for n in sorted(plans)}
