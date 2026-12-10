"""Clipped LDOS, Kerker fragment start, HL's optimal step and condition-number summaries."""

import json
import os
from collections import defaultdict

import numpy as np

import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from analyze import load, its, table, per_cell, paired
from common import RES

from common import KINDS


def kind_means(t, method, cells):
    by = defaultdict(list)
    for c, r in t[method].items():
        if c in cells:
            by[r["kind"]].append(its(r))
    return {k: float(np.mean(v)) for k, v in by.items()}


def summ(t, method, cells):
    v = [its(r) for c, r in t[method].items() if c in cells]
    return dict(mean=float(np.mean(v)), median=float(np.median(v)), max=int(max(v)), fails=int(sum(x >= 100 for x in v)),
                n=len(v), by_kind=kind_means(t, method, cells))


def hlstep(out, hl, base, test, tag):
    ref, star, betas = defaultdict(dict), defaultdict(dict), defaultdict(dict)
    for r in hl:
        (ref if r["beta"] == 0.8 else star)[r["method"]][r["cell"]] = r
        if r["beta"] != 0.8:
            betas[r["method"]][r["cell"]] = r["beta"]
    for m in star:
        out[f"{tag}/{m}"] = dict(star=summ(star, m, test), m10=summ(ref, m, test), default=summ(base, m, test),
                              beta_range=[min(betas[m].values()), max(betas[m].values())],
                              star_vs_m10=paired(per_cell(star, m), per_cell(ref, m)),
                              star_vs_default=paired(per_cell(star, m), per_cell(base, m)))


def main():
    fresh, extra, hl = load("fresh"), load("extra"), load("hlstep")
    tf = table(fresh)
    test = set(tf["ldos"])
    out = {}

    te = table([r for r in extra if r.get("start") is None])
    for name, base, cells in (("fresh", tf, test),):
        for m in ("ldos_clip", "ho:ldos_clip"):
            ref = m.replace("_clip", "")
            out[f"clip/{name}/{m}"] = dict(summ(te, m, cells), vs=paired(per_cell(te, m), {c: v for c, v in per_cell(base, ref).items() if c in cells}))

    tg = table([r for r in extra if r.get("start") == "frag"])
    for m in tg:
        base = tf[m] if m in tf else te[m]
        out[f"frag/{m}"] = dict(summ(tg, m, test), default=summ({m: base}, m, test),
                                vs=paired(per_cell(tg, m), per_cell({m: base}, m)))

    hlstep(out, hl, tf, test, "hl")

    cond = load("condition_fresh")
    by = defaultdict(list)
    for r in cond:
        by[r["prec"]].append(r)
    out["kappa"] = {p: dict(range=[min(r["kappa"] for r in rs), max(r["kappa"] for r in rs)],
                            by_kind={k: [min(r["kappa"] for r in rs if r["kind"] == k),
                                         max(r["kappa"] for r in rs if r["kind"] == k)] for k in KINDS},
                            long=sorted((round(r["Lz"], 1), r["kind"], round(r["kappa"], 2)) for r in rs if r["Lz"] > 100),
                            corr_Lz=float(np.corrcoef([r["Lz"] for r in rs], [r["kappa"] for r in rs])[0, 1]))
                    for p, rs in by.items()}

    tfl = table(load("fresh_fl"))
    hlstep(out, load("hlstep_fl"), tfl, test, "hl_fl")
    fi = {r["cell"]: r["frag_info"] for r in load("fresh_fl") if r.get("frag_info")}
    tot = [sum(f["iters"] for f in v) for c, v in fi.items() if c in test]
    out["frag_cost_fl"] = dict(n=len(tot), mean=float(np.mean(tot)), max=int(max(tot)),
                               by_fragment={n: float(np.mean([f["iters"] for c, v in fi.items() if c in test for f in v
                                                               if f["fragment"] == n])) for n in ("jellium", "ions")},
                               by_kind=kind_means({"x": {c: dict(kind=tfl["ldos"][c]["kind"], iters=sum(f["iters"] for f in v),
                                                                 converged=True) for c, v in fi.items() if c in test}}, "x", test))

    json.dump(out, open(os.path.join(RES, "extra_summary.json"), "w"), indent=1)
    for k, v in out.items():
        print(k, json.dumps(v)[:600])


if __name__ == "__main__":
    main()
