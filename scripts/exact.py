"""Effect of solving the preconditioner equation to 1e-8 instead of 1e-4."""

import json
import os

import numpy as np

import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from analyze import its, load, paired
from common import RES

SEEDS = ("full_s0", "full_s1", "full_s2")


def by_key(rows, strip=False):
    out = {}
    for r in rows:
        m = r["method"][:-len(":exact")] if strip else r["method"]
        s = "default" if (r["beta"], r["depth"]) == (0.8, 8) else "hl" if r["depth"] == 10 and r["beta"] != 0.8 else None
        if s:
            out.setdefault((m, s), {})[r["cell"]] = its(r)
    return out


def main():
    ex_rows = load("exact_fl")
    ex = by_key(ex_rows, strip=True)
    ref = by_key(load("fresh_fl"))
    ref.update({k: v for k, v in by_key(load("hlstep_fl")).items() if k[1] == "hl"})
    out = {"exact_vs_default": {}, "learned_vs_ldos": {}, "cg": {}}
    for (m, s), a in sorted(ex.items()):
        b = ref[(m, s)]
        out["exact_vs_default"][f"{m} [{s}]"] = dict(exact_mean=float(np.mean(list(a.values()))),
                                                     default_mean=float(np.mean([b[c] for c in a])), **paired(a, b))
    for s in ("default", "hl"):
        learned = [m for m in (f"learned:{t}" for t in SEEDS) if (m, s) in ex]
        seedmean = {c: float(np.mean([ex[(m, s)][c] for m in learned])) for c in ex[(learned[0], s)]}
        for base in ("ldos", "ldos_diel"):
            out["learned_vs_ldos"][f"learned ({len(learned)} seeds) - {base} [{s}, both exact]"] = paired(seedmean, ex[(base, s)])
    for r in ex_rows:
        c = out["cg"].setdefault(r["method"], [0, 0, 0])
        c[0] += r["cg_calls"]; c[1] += r["cg_iters"]; c[2] += r["cg_capped"]
    out["cg"] = {m: dict(calls=v[0], iters_per_call=v[1] / max(v[0], 1), capped=v[2]) for m, v in out["cg"].items()}
    json.dump(out, open(os.path.join(RES, "exact_summary.json"), "w"), indent=1)
    for sec in ("exact_vs_default", "learned_vs_ldos"):
        print(f"--- {sec}")
        for k, v in out[sec].items():
            extra = f"exact {v['exact_mean']:.2f} vs default {v['default_mean']:.2f}  " if "exact_mean" in v else ""
            print(f"{k:55s} {extra}diff {v['mean_diff']:+.2f} [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}]  "
                  f"{v['better']}/{v['worse']}/{v['equal']}  pW={v['wilcoxon_p']:.2g}")
    print("--- CG per application (exact):", {m: round(v["iters_per_call"], 1) for m, v in out["cg"].items()},
          "capped:", sum(v["capped"] for v in out["cg"].values()))


if __name__ == "__main__":
    main()
