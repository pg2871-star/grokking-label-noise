"""Experiment runner: every run in the report, grouped, with skip/rerun logic and
several runs in parallel on one GPU (the model is tiny, so one run leaves the GPU
mostly idle).

    python experiments.py core                   # everything the main report needs
    python experiments.py long                   # 100k-step runs (about 2.3 h)
    python experiments.py seeds                  # seeds 3-4 for the noise sweep (about 1.3 h, optional)
    python experiments.py val                    # baseline with a separate validation split (about 10 min)
    python experiments.py all --dry              # list what would run, with a time bound

A run is skipped if its result file exists and already logged what its group
needs (for example the Fourier metric). Older files that lack it are re-run.
"""
import argparse, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed

from grok import run_name

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = dict(p=97, frac=0.3, wd=1.0, noise=0.0, split="random", val_frac=0.0, steps=30000)
FOURIER = "emb_fourier_conc"          # log key that only the current grok.py writes
SEEDS = [0, 1, 2]
MS_PER_STEP = 16.0                     # measured on a Colab T4 (incl. Fourier logging), per run-step of throughput


def job(seed, need=None, **kw):
    """One run: the base config with these overrides, its result-file name, and the metric it must have logged (need)."""
    cfg = dict(BASE, seed=seed, **kw)
    return {"name": run_name(cfg), "cfg": cfg, "need": need}


def groups():
    """Every run in the report, by group name. Bundles: core, extra, all."""
    g = {}
    # Studies 1 and 2 + paired split. Plain timing only, so old result files are fine.
    g["sweeps"] = ([job(s, wd=wd) for s in SEEDS for wd in [0.0, 0.1, 0.3, 1.0, 3.0]] +
                   [job(s, frac=f) for s in SEEDS for f in [0.2, 0.25, 0.4, 0.5, 0.7]] +
                   [job(s, frac=f, split="paired") for s in SEEDS for f in [0.3, 0.4, 0.5, 0.6, 0.7]])
    # Label noise + reference runs, with Fourier logging for the mechanism analysis.
    g["noise"] = ([job(s, FOURIER, noise=n) for s in SEEDS for n in [0.0, 0.05, 0.1, 0.2, 0.3]] +
                  [job(s, FOURIER, wd=0.0) for s in SEEDS])          # a model that only memorizes
    # Rescue: can more weight decay and/or more data restore generalization under noise?
    # (10% noise already generalizes, so the rescue targets the levels that fail.)
    g["rescue"] = [job(s, FOURIER, noise=n, wd=wd, frac=f)
                   for s in SEEDS for n in [0.2, 0.3] for wd, f in [(3.0, 0.3), (1.0, 0.5), (3.0, 0.5)]]
    # Is "not within 30k steps" really "never"? 20% noise with 30% data is stuck at 0% on twin-free
    # test pairs; with 50% data and wd 3 it was still climbing at 30k. (2 seeds each: 100k steps is slow.)
    g["long"] = ([job(s, FOURIER, noise=0.2, steps=100000) for s in [0, 1]] +
                 [job(s, FOURIER, noise=0.2, wd=3.0, frac=0.5, steps=100000) for s in [0, 1]])
    # Two more seeds for the headline noise sweep.
    g["seeds"] = [job(s, FOURIER, noise=n) for s in [3, 4] for n in [0.0, 0.05, 0.1, 0.2, 0.3]]
    # Separate validation split: grok step and early stopping use validation accuracy, test is
    # reported on the remaining pairs. The training set is identical to the baseline runs.
    g["val"] = [job(s, FOURIER, val_frac=0.1) for s in SEEDS]
    g["core"] = g["sweeps"] + g["noise"] + g["rescue"]
    g["extra"] = g["long"] + g["seeds"]
    g["all"] = g["core"] + g["extra"] + g["val"]
    return g


def select(names):
    """Jobs in the requested groups, without duplicates."""
    g = groups()
    jobs = {}
    for n in names:
        if n not in g:
            sys.exit(f"unknown group {n!r}; choose from {', '.join(g)}")
        for j in g[n]:
            old = jobs.get(j["name"])
            if old is None or (j["need"] and not old["need"]):   # keep the stricter requirement
                jobs[j["name"]] = j
    return list(jobs.values())


def status(j, out):
    """'done', 'missing', or 'stale' (exists but lacks the log key this group needs)."""
    path = os.path.join(out, j["name"] + ".json")
    if not os.path.exists(path):
        return "missing"
    if j["need"]:
        try:
            log = json.load(open(path))["log"]
        except (json.JSONDecodeError, KeyError):
            return "stale"            # half-written file from an interrupted run
        if not any(v is not None for v in log.get(j["need"], [])):
            return "stale"
    return "done"


def command(j, out):
    """Command line that runs grok.py for job j and writes its result to directory out."""
    c = j["cfg"]
    args = [sys.executable, os.path.join(HERE, "grok.py"), "--out", out]
    for k in ["p", "frac", "wd", "noise", "seed", "steps", "split", "val_frac"]:
        args += [f"--{k}", str(c[k])]
    return args


def run_one(j, out, logdir):
    """Run one job, sending its output to logdir/<name>.log. Returns (job, exit code, seconds)."""
    t0 = time.time()
    with open(os.path.join(logdir, j["name"] + ".log"), "w") as f:
        rc = subprocess.run(command(j, out), stdout=f, stderr=subprocess.STDOUT, cwd=HERE).returncode
    return j, rc, time.time() - t0


def main():
    """Command-line entry point: show what is done or missing, then run the missing jobs."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("groups", nargs="+", help="core, extra, all, or any of: sweeps noise rescue long seeds val")
    ap.add_argument("--jobs", type=int, default=1,
                    help="runs at the same time. On a Colab T4 two jobs gave no speedup (each run is "
                         "limited by Python overhead on a shared CPU), and one job means a disconnect "
                         "loses at most one partial run.")
    ap.add_argument("--out", default="results")
    ap.add_argument("--dry", action="store_true", help="only list what would run")
    a = ap.parse_args()
    out = os.path.join(HERE, a.out) if not os.path.isabs(a.out) else a.out
    logdir = os.path.join(HERE, "logs")
    os.makedirs(out, exist_ok=True); os.makedirs(logdir, exist_ok=True)

    jobs = select(a.groups)
    todo = [(j, status(j, out)) for j in jobs]
    todo = [(j, s) for j, s in todo if s != "done"]
    todo.sort(key=lambda js: -js[0]["cfg"]["steps"])          # longest first balances the workers
    bound_h = sum(j["cfg"]["steps"] * (j["cfg"]["frac"] / 0.3) ** 0.8 for j, _ in todo) * MS_PER_STEP / 1000 / 3600
    print(f"{len(jobs)} runs selected, {len(jobs) - len(todo)} done, {len(todo)} to run "
          f"(at most ~{bound_h:.1f} h on a Colab T4; runs that grok stop early)")
    for j, s in todo:
        print(f"  {s:8s} {j['name']}")
    if a.dry or not todo:
        return

    failed, t_start = [], time.time()
    with ThreadPoolExecutor(max_workers=a.jobs) as pool:
        futs = [pool.submit(run_one, j, out, logdir) for j, _ in todo]
        for i, fut in enumerate(as_completed(futs), 1):
            j, rc, secs = fut.result()
            tag = "ok  " if rc == 0 else "FAIL"
            print(f"[{i}/{len(todo)}] {tag} {j['name']} ({secs / 60:.1f} min, "
                  f"{(time.time() - t_start) / 60:.0f} min elapsed)", flush=True)
            if rc != 0:
                failed.append(j["name"])
    if failed:
        print("failed (see logs/<name>.log):", *failed, sep="\n  ")
        sys.exit(1)


if __name__ == "__main__":
    main()
