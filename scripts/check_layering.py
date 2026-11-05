#!/usr/bin/env python3
"""Check that the crate's module dependencies respect the layering.

Modules are grouped in layers, lowest first. Non-test code of a module may only
import (`use crate::...`, `super::...`) from its own layer or a lower one, and
modules must not form import cycles. This mirrors the layering check of Aicad.

The two tables KNOWN_UPWARD and KNOWN_CYCLES list violations that exist today.
They may only shrink: a new violation fails the check, and so does a listed
violation that no longer exists (delete the entry in the commit that fixes it).

    scripts/check_layering.py [--graph]      # --graph prints the module edges
"""
import collections
import os
import re
import sys

# Lowest layer first. A group may import from itself and from everything above it in this list.
LAYERS = [
    ["common"],
    ["core", "args", "parameters"],
    ["caching"],
    ["parsers", "propagator", "ac", "logger"],
    ["branching", "preprocess"],
    ["solver"],
    ["learner"],
    ["lib", "main"],  # crate root: the entry points; items re-exported at the root count as `lib`
]

# (importer, imported) pairs that violate the order today. Remove entries as they are fixed.
KNOWN_UPWARD = {
    ("core", "caching"),     # core/components.rs uses the cache key builders
    ("args", "lib"),         # reaches common types through the root re-exports
    ("parameters", "lib"),
    ("solver", "lib"),
    ("learner", "lib"),
}

# Import cycles between files of one module, as sets of file module paths. Remove entries as they are fixed.
KNOWN_CYCLES = {
    frozenset({"core/problem", "core/clause", "core/distribution", "core/literal", "core/variable"}),
}

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
LAYER = {m: i for i, group in enumerate(LAYERS) for m in group}


def rust_files():
    for d, _, fs in os.walk(SRC):
        for f in sorted(fs):
            if f.endswith(".rs"):
                yield os.path.join(d, f)


def mod_of(path):
    parts = os.path.relpath(path, SRC)[:-3].split(os.sep)
    if parts[-1] in ("mod", "lib", "main"):
        parts = parts[:-1] or [os.path.basename(path)[:-3]]
    return tuple(parts)


def non_test_code(text):
    text = re.sub(r"//[^\n]*", "", text)
    cut = text.find("#[cfg(test)]")
    return text if cut < 0 else text[:cut]


PATH = re.compile(r"(?<![\w:])(crate|super|self)::((?:\{[^;]*?\}|\w+|\*)(?:::(?:\{[^;]*?\}|[\w*]+))*)")


def edges():
    files = {mod_of(p): p for p in rust_files()}
    known = set(files)
    out = collections.defaultdict(set)  # file-module -> file-modules (or ("lib",) for root items)
    for cur, path in files.items():
        code = non_test_code(open(path).read())
        for m in PATH.finditer(code):
            kind, rest = m.groups()
            first = rest.split("::")[0]
            base = [] if kind == "crate" else list(cur[:-1]) if kind == "super" else list(cur)
            if first.startswith("{"):
                names = [x.strip().split("::")[0] for x in first.strip("{}").split(",") if x.strip()]
                targets = [base + [n] for n in names]
            else:
                targets = [base + rest.split("::")]
            for t in targets:
                t = [s for s in t if re.fullmatch(r"\w+", s)]
                dst = next((tuple(t[:n]) for n in range(len(t), 0, -1) if tuple(t[:n]) in known), None)
                if dst is None and kind == "crate":
                    dst = ("lib",)  # an item defined or re-exported in lib.rs
                if dst and dst != cur and cur[: len(dst)] != dst:
                    out[cur].add(dst)
    return out


def sccs(graph):
    index, low, stack, on, res, counter = {}, {}, [], set(), [], [0]

    def visit(v):
        index[v] = low[v] = counter[0]
        counter[0] += 1
        stack.append(v)
        on.add(v)
        for w in graph.get(v, ()):
            if w not in index:
                visit(w)
                low[v] = min(low[v], low[w])
            elif w in on:
                low[v] = min(low[v], index[w])
        if low[v] == index[v]:
            comp = []
            while True:
                w = stack.pop()
                on.discard(w)
                comp.append(w)
                if w == v:
                    break
            if len(comp) > 1:
                res.append(comp)

    for v in list(graph):
        if v not in index:
            visit(v)
    return res


def main():
    graph = edges()
    if "--graph" in sys.argv:
        for k in sorted(graph):
            print("/".join(k), "->", ", ".join("/".join(x) for x in sorted(graph[k])))
    problems = []
    upward = set()
    for src, dsts in graph.items():
        for dst in dsts:
            a, b = src[0], dst[0]
            if a == b:
                continue
            if a not in LAYER or b not in LAYER:
                problems.append(f"module not in LAYERS: {a if a not in LAYER else b}")
            elif LAYER[b] > LAYER[a]:
                upward.add((a, b))
    for a, b in sorted(upward - KNOWN_UPWARD):
        problems.append(f"new upward import: {a} (layer {LAYER[a]}) uses {b} (layer {LAYER[b]})")
    for a, b in sorted(KNOWN_UPWARD - upward):
        problems.append(f"stale entry in KNOWN_UPWARD (fixed?): {a} -> {b}")
    cycles = {frozenset("/".join(x) for x in c) for c in sccs(graph)}
    for c in cycles - KNOWN_CYCLES:
        problems.append(f"new import cycle: {sorted(c)}")
    for c in KNOWN_CYCLES - cycles:
        problems.append(f"stale entry in KNOWN_CYCLES (fixed?): {sorted(c)}")
    if problems:
        print("\n".join(problems))
        sys.exit(1)
    print(f"layering ok ({len(KNOWN_UPWARD)} known upward imports, {len(KNOWN_CYCLES)} known cycles)")


main()
