#!/usr/bin/env python3
"""Behaviour baseline for the solver, run through the `solve` example
(`cargo build --release -p schlandals-io --example solve`, then `target/release/examples/solve`).

Runs the solver on every instance under tests/instances with every branching
heuristic and records the exact value and the deterministic search statistics
(number of OR / AND nodes). Node counts are deterministic, so a change in them
means the search itself changed, which a refactor must not do.

    scripts/baseline.py record  <solve example> baseline.json
    scripts/baseline.py check   [--nodes] <solve example> baseline.json

The statistics are read from the `search` event of the data log of each run.

`check` always fails if a recorded run changes status (finishes, crashes, times out) or gives
other bounds. With `--nodes` it also fails if the number of search nodes changes; without it the
node differences are only counted. A commit that must not change the search (a refactor) is
checked with `--nodes`; a commit that fixes a bug may change the search on purpose, and then
records the baseline again so that the diff of the JSON file shows what moved.

Wall-clock time is printed for information but never compared.
"""
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

RECORD_TIMEOUT = 2  # seconds; `record` keeps only runs that finish within it
CHECK_TIMEOUT = 120  # seconds; generous, a refactor must not make a recorded run time out
HEURISTICS = ["min-in-degree", "min-out-degree", "min-domain", "min-max-occurrences"]


def search_event(log):
    """The `search` event of a data log, or None if the run did not search"""
    with open(log) as f:
        events = [json.loads(line) for line in f if line.strip()]
    found = [e for e in events if e["event"] == "search"]
    return found[-1] if found else None


def instances(root):
    base = os.path.join(root, "tests", "instances")
    for d in sorted(os.listdir(base)):
        for f in sorted(os.listdir(os.path.join(base, d))):
            if f.endswith(".cnf"):
                yield f"{d}/{f}", os.path.join(base, d, f)


def run(binary, path, heuristic, timeout):
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        log = os.path.join(tmp, "log.jsonl")
        try:
            out = subprocess.run(
                [binary, "-i", path, "-b", heuristic, "--data-log", log],
                capture_output=True, text=True, timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return {"status": "timeout"}, time.time() - t0
        if out.returncode != 0:
            return {"status": "crash"}, time.time() - t0
        e = search_event(log)
    if e is None:
        # solved by preprocessing alone: no search event is recorded
        return {"status": "no-search"}, time.time() - t0
    return {"status": "ok", "lb": e["lower_bound"], "ub": e["upper_bound"],
            "or_nodes": e["or_nodes"], "and_nodes": e["and_nodes"]}, time.time() - t0


def main():
    args = [a for a in sys.argv[1:] if a != "--nodes"]
    strict_nodes = "--nodes" in sys.argv[1:]
    mode, binary, ref = args
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    paths = dict(instances(root))
    if mode == "record":
        jobs = [(n, h) for n in paths for h in HEURISTICS]
        timeout = RECORD_TIMEOUT
    else:
        expected = json.load(open(ref))
        jobs = [tuple(k.split("|")) for k in sorted(expected)]
        timeout = CHECK_TIMEOUT
    results, total = {}, 0.0
    with ThreadPoolExecutor(max_workers=os.cpu_count() or 1) as pool:
        for (n, h), (r, dt) in zip(jobs, pool.map(lambda j: run(binary, paths[j[0]], j[1], timeout), jobs)):
            results[f"{n}|{h}"] = r
            total += dt
    if mode == "record":
        kept = {k: v for k, v in results.items() if v["status"] in ("ok", "no-search")}
        with open(ref, "w") as f:
            json.dump(kept, f, indent=1, sort_keys=True)
        print(f"recorded {len(kept)} of {len(results)} runs (others exceeded {RECORD_TIMEOUT}s) in {total:.1f}s")
        return
    bad, node_changes = [], []
    for k, r in results.items():
        e = expected[k]
        if r["status"] != e["status"]:
            bad.append((k, "status", e, r))
            continue
        if r["status"] != "ok":
            continue
        if abs(r["lb"] - e["lb"]) > 1e-9 * max(1.0, abs(e["lb"])) or abs(r["ub"] - e["ub"]) > 1e-9 * max(1.0, abs(e["ub"])):
            bad.append((k, "bounds", e, r))
        elif r["or_nodes"] != e["or_nodes"] or r["and_nodes"] != e["and_nodes"]:
            node_changes.append((k, "nodes", e, r))
    if strict_nodes:
        bad += node_changes
    print(f"{len(results)} runs, {len(bad)} differences, {len(node_changes)} with other node counts"
          f"{' (counted as differences)' if strict_nodes else ' (not blocking, use --nodes)'}, {total:.1f}s")
    for b in bad[:20]:
        print("  ", b)
    sys.exit(1 if bad else 0)


main()
