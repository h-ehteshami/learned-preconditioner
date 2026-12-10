"""Temperature and switching-function study."""

import json
import os
from collections import defaultdict

import numpy as np

import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from analyze import its, load, paired
from common import RES

TEMPS = (0.03, 0.01, 0.003)
METHODS = ("kerker:0.5", "ldos", "ldos_diel", "ldos_diel_sw", "ldos_diel_sw:2.0", "learned", "learned_lowT")
SEEDS = {"learned": tuple(f"learned:full_s{k}" for k in range(3)),
         "learned_lowT": tuple(f"learned:lowT_s{k}" for k in range(3))}
PAIRS = (("learned", "ldos"), ("ldos_diel", "ldos"), ("ldos_diel_sw", "ldos"), ("ldos_diel_sw:2.0", "ldos"),
         ("ldos_diel_sw", "ldos_diel"), ("learned", "ldos_diel_sw"),
         ("learned_lowT", "ldos"), ("learned_lowT", "ldos_diel"), ("learned_lowT", "learned"))


def collect():
    t, kind = defaultdict(lambda: defaultdict(dict)), {}
    for r in (load("temp_fl") or []) + load("fresh_fl"):
        if (r["beta"], r["depth"]) != (0.8, 8):
            continue
        t[r.get("kT", 0.03)][r["method"]][r["cell"]] = its(r)
        kind[r["cell"]] = r["kind"]
    for T in t:
        for name, seeds in SEEDS.items():
            if all(m in t[T] for m in seeds):
                t[T][name] = {c: float(np.mean([t[T][m][c] for m in seeds])) for c in t[T][seeds[0]]}
    return t, kind


def main():
    t, kind = collect()
    out = {}
    for T in TEMPS:
        row = {}
        for m in METHODS:
            v = t[T].get(m, {})
            if len(v) < 48:
                continue
            ins = [x for c, x in v.items() if kind[c] != "metal_vac"]
            row[m] = dict(mean=float(np.mean(list(v.values()))), insulator_cells=float(np.mean(ins)),
                          metal_vac=float(np.mean([x for c, x in v.items() if kind[c] == "metal_vac"])),
                          fails=int(sum(x >= 100 for x in v.values())), max=float(max(v.values())))
        pr = {f"{a} - {b}": paired(t[T][a], t[T][b]) for a, b in PAIRS if a in row and b in row}
        out[str(T)] = dict(methods=row, paired=pr)
    json.dump(out, open(os.path.join(RES, "temp_summary.json"), "w"), indent=1)
    for T, v in out.items():
        print(f"=== k_B T = {T} Ha   (mean | cells with insulator | MV | fails)")
        for m, r in v["methods"].items():
            print(f"  {m:18s} {r['mean']:6.2f} | {r['insulator_cells']:6.2f} | {r['metal_vac']:6.2f} | {r['fails']}")
        for k, p in v["paired"].items():
            print(f"  {k:34s} {p['mean_diff']:+.2f} [{p['ci95'][0]:+.2f}, {p['ci95'][1]:+.2f}] "
                  f"{p['better']}/{p['worse']}/{p['equal']}  pW={p['wilcoxon_p']:.2g}")


if __name__ == "__main__":
    main()
