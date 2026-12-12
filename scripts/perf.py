#!/usr/bin/env python3
"""Performance reference: time, search size and memory on a few instances.

    scripts/perf.py run     <solve example> <out.json> [--repeat N] [--instructions]
    scripts/perf.py compare <before.json> <after.json>

`run` solves each instance of `INSTANCES` N times (default 5) and records the median wall-clock
time, the bounds, the number of OR and AND nodes, the solver's peak allocation and the peak
resident memory of the process. With `--instructions` it also counts the instructions executed,
once per instance, under valgrind (about 40 times slower). On a shared or virtual machine the
wall-clock time varies by 20% or more from run to run; the instruction count does not, so it is
the number to compare there. The compilation instance also benchmarks its circuit (the `solve`
option `--circuit-repeat`): the mean times of an evaluation and of the outside values, and with
`--instructions` the instructions of each part (`PARTS`), read from the callgrind profile.
`compare` prints the change between two runs and fails if a probability changed. Node counts may change on purpose (for example when the propagation order
changes); the probabilities may not. Only compare runs made on the same machine.

The binary is the `solve` example of `schlandals-io` (`cargo build --release -p schlandals-io --example solve`, then
`target/release/examples/solve`); the statistics are read from the `search` event of its data log.
"""
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INSTANCES = {
    "insurance_14": ["tests/instances/bayesian_networks/insurance_14.cnf"],
    "pathfinder_19": ["tests/instances/bayesian_networks/pathfinder_19.cnf"],
    "hungary_58_61": ["tests/perf/Hungary.graph", "--query", "58 61"],
    "serbia_58_61": ["tests/perf/Serbia.graph", "--query", "58 61"],
    "hungary_compile": ["tests/perf/Hungary.graph", "--query", "58 61", "--compile",
                        "--circuit-repeat", "5"],
}
# Functions of the `solve` example whose inclusive instruction counts are recorded on their own,
# with the name of the record. Each one runs `--circuit-repeat` times.
PARTS = {
    "evaluate": "solve::repeat_evaluate",
    "outside": "solve::repeat_outside",
}
TIME_LIMIT = 5  # percent, slowdown above which `compare` flags an instance
VALUE_TOLERANCE = 1e-9


def run_once(binary, args):
    with tempfile.TemporaryDirectory() as tmp:
        log = os.path.join(tmp, "log.jsonl")
        command = [binary, "-i", os.path.join(ROOT, args[0]), *args[1:], "--data-log", log]
        start = time.perf_counter()
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        _, status, usage = os.wait4(process.pid, 0)
        elapsed = time.perf_counter() - start
        out = process.stdout.read() + process.stderr.read()
        process.stdout.close()
        process.stderr.close()
        with open(log) as f:
            events = [json.loads(line) for line in f if line.strip()]
    search = [e for e in events if e["event"] == "search"]
    if status != 0 or not search:
        raise SystemExit(f"{' '.join(command)} failed (status {status})\n{out}")
    e = search[-1]
    record = {
        "lb": e["lower_bound"],
        "ub": e["upper_bound"],
        "or_nodes": e["or_nodes"],
        "and_nodes": e["and_nodes"],
        "peak_alloc_mb": e["peak_memory_mb"],
        "max_rss_mb": usage.ru_maxrss / 1024,  # kilobytes on Linux
    }
    for part in PARTS:
        m = re.search(part + r" ([0-9.]+)s", out)
        if m:
            record[part + "_s"] = float(m.group(1))
    return elapsed, record


def count_instructions(binary, args):
    """The instructions of the whole run, and the inclusive ones of each part of `PARTS` it runs"""
    with tempfile.TemporaryDirectory() as tmp:
        profile = os.path.join(tmp, "callgrind.out")
        command = ["valgrind", "--tool=callgrind", f"--callgrind-out-file={profile}",
                   binary, "-i", os.path.join(ROOT, args[0]), *args[1:]]
        err = subprocess.run(command, capture_output=True, text=True, check=True).stderr
        total = int(re.search(r"refs:\s+([0-9,]+)", err).group(1).replace(",", ""))
        annotate = ["callgrind_annotate", "--inclusive=yes", "--threshold=100", profile]
        annotated = subprocess.run(annotate, capture_output=True, text=True, check=True).stdout
    parts = {}
    for part, function in PARTS.items():
        counts = [int(m.group(1).replace(",", ""))
                  for m in re.finditer(r"^\s*([0-9,]+) .*:" + re.escape(function) + r"\b",
                                       annotated, re.MULTILINE)]
        if counts:
            parts[part] = max(counts)
    return total, parts


def run(binary, out, repeat, instructions):
    results = {}
    for name, args in INSTANCES.items():
        times, record = [], None
        for _ in range(repeat):
            elapsed, record = run_once(binary, args)
            times.append(elapsed)
        record["time_s"] = statistics.median(times)
        record["time_spread_s"] = max(times) - min(times)
        if instructions:
            record["instructions"], parts = count_instructions(binary, args)
            for part, count in parts.items():
                record[part + "_instructions"] = count
        results[name] = record
        print(f"{name:15} {record['time_s']:7.3f}s  OR {record['or_nodes']:>8}  "
              f"AND {record['and_nodes']:>6}  alloc {record['peak_alloc_mb']:8.1f} MB  "
              f"rss {record['max_rss_mb']:8.1f} MB"
              + (f"  instr {record['instructions']:.3e}" if instructions else ""), flush=True)
        for part in PARTS:
            if part + "_s" in record:
                count = record.get(part + "_instructions")
                print(f"  {part:13} {record[part + '_s']:7.4f}s"
                      + (f"  instr {count:.3e}" if count else ""), flush=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=1, sort_keys=True)


def change(before, after):
    return 100.0 * (after - before) / before if before else 0.0


def compare(before_path, after_path):
    before, after = json.load(open(before_path)), json.load(open(after_path))
    failed = False
    print(f"{'instance':15} {'time':>16} {'OR nodes':>18} {'AND nodes':>16} {'peak alloc':>14} "
          f"{'max rss':>12} {'instructions':>14}")
    for name in sorted(set(before) & set(after)):
        b, a = before[name], after[name]
        for key in ("lb", "ub"):
            if abs(a[key] - b[key]) > VALUE_TOLERANCE * max(1.0, abs(b[key])):
                print(f"{name}: {key} changed from {b[key]} to {a[key]}")
                failed = True
        slow = time_change = change(b["time_s"], a["time_s"])
        instr = ""
        if "instructions" in a and "instructions" in b:
            more = change(b["instructions"], a["instructions"])
            instr = f"{more:+13.1f}%"
            slow = more  # the instruction count is the reliable measure when both runs have it
        flag = "  <- slower" if slow > TIME_LIMIT else ""
        print(f"{name:15} {a['time_s']:7.3f}s ({time_change:+5.1f}%) "
              f"{a['or_nodes']:>9} ({change(b['or_nodes'], a['or_nodes']):+5.1f}%) "
              f"{a['and_nodes']:>7} ({change(b['and_nodes'], a['and_nodes']):+5.1f}%) "
              f"{change(b['peak_alloc_mb'], a['peak_alloc_mb']):+12.1f}% "
              f"{change(b['max_rss_mb'], a['max_rss_mb']):+10.1f}% {instr}{flag}")
        for part in PARTS:
            if part + "_s" not in a or part + "_s" not in b:
                continue
            time_change = change(b[part + "_s"], a[part + "_s"])
            instr, slow = "", time_change
            if part + "_instructions" in a and part + "_instructions" in b:
                slow = change(b[part + "_instructions"], a[part + "_instructions"])
                instr = f"{slow:+13.1f}%"
            flag = "  <- slower" if slow > TIME_LIMIT else ""
            print(f"  {part:13} {a[part + '_s']:7.4f}s ({time_change:+5.1f}%) {'':>83}{instr}{flag}")
    sys.exit(1 if failed else 0)


def main():
    if len(sys.argv) >= 4 and sys.argv[1] == "run":
        repeat = int(sys.argv[sys.argv.index("--repeat") + 1]) if "--repeat" in sys.argv else 5
        run(sys.argv[2], sys.argv[3], repeat, "--instructions" in sys.argv)
    elif len(sys.argv) == 4 and sys.argv[1] == "compare":
        compare(sys.argv[2], sys.argv[3])
    else:
        raise SystemExit(__doc__)


main()
