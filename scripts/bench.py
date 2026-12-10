"""SCF benchmark suites: python scripts/bench.py <suite>[_fl] [nproc]."""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from common import RES, cells, run_suite

SEEDS = range(5)
LEARNED = [f"{v}_s{s}" for v in ("full", "aonly", "polonly", "iso") for s in SEEDS]
TEMPS = (0.01, 0.003)
MAIN = ["kerker:0.5", "ldos", "ldos_scaled", "ldos_diel", "learned:full_s0", "ho:ldos", "ho:learned:full_s0"]


def all_methods():
    m = ["kerker:0.3", "kerker:0.5", "kerker:0.8", "kerker:1.1", "ldos", "ldos_scaled", "ldos_diel", "oracle_ldos"]
    m += [f"learned:{t}" for t in LEARNED + ["full_e8_s0", "full_e8_s1", "full_e8_s2"]]
    m += ["ho:ldos", "ho:ldos_scaled", "ho:ldos_diel", "ho:ldos:reset", "ho:learned:full_s0:reset"]
    m += [f"ho:learned:{t}" for t in LEARNED + ["full_e8_s0", "full_e8_s1", "full_e8_s2"]]
    m += ["learned:full_s0:200"]
    return m


def jobs(suite, tuned="tuned.json"):
    if suite.endswith("_fl"):
        return [dict(j, start="fragl") for j in jobs(suite[:-3], "tuned_fl.json")]
    if suite == "sweep":
        out = [dict(cell=c, method=m, beta=b, depth=d) for c in cells("tune_") for m in MAIN
               for b in (0.3, 0.5, 0.8, 1.0) for d in (4, 8, 12)]
        out += [dict(cell=c, method=f"kerker:{k}", beta=0.8, depth=8) for c in cells("tune_") for k in (0.3, 0.8, 1.1)]
        return out
    if suite == "rule":
        rules = ["n3:d-1", "n5:d-1", "n7:d-1", "n10:d0.3", "n10:d0.1", "n10:d0.05"]
        return [dict(cell=c, method=f"ho:{late}:{r}", beta=0.8, depth=8) for c in cells("tune_")
                for late in ("ldos", "learned:full_s0") for r in rules]
    if suite == "fresh":
        out = [dict(cell=c, method=m, beta=0.8, depth=8) for c in cells("test_") for m in all_methods()]
        tp = os.path.join(RES, tuned)
        if os.path.exists(tp):
            tuned = json.load(open(tp))
            base = set(all_methods())
            out += [dict(cell=c, method=m, beta=v["beta"], depth=v["depth"]) for c in cells("test_")
                    for m, v in tuned["settings"].items() if m not in base or (v["beta"], v["depth"]) != (0.8, 8)]
        return out
    if suite == "extra":
        out = [dict(cell=c, method=m, beta=0.8, depth=8) for c in cells("test_")
               for m in ("ldos_clip", "ho:ldos_clip")]
        out += [dict(cell=c, method=m, beta=0.8, depth=8, start="frag") for c in cells("test_")
                for m in ("kerker:0.5", "ldos", "ldos_diel", "ldos_clip", "learned:full_s0", "ho:ldos",
                          "ho:learned:full_s0")]
        return out
    if suite == "hp":
        from common import HP
        tags = [f"hp_{h}_s{k}" for h in HP for k in range(3)] + [f"full{e}_s{k}" for e in ("", "_e8") for k in range(3)]
        return [dict(cell=c, method=f"learned:{t}", beta=0.8, depth=8) for c in cells("tune_") for t in tags]
    if suite == "hptest":
        best = json.load(open(os.path.join(RES, "hp_best.json")))
        return [dict(cell=c, method=f"learned:{t}", beta=0.8, depth=8) for c in cells("test_") for t in best["tags"]
                if not t.startswith("full_s")]
    if suite == "hlstep":
        cond = json.load(open(os.path.join(RES, "condition_fresh.json")))
        lam = {(r["cell"], r["prec"]): (r["lmin"], r["lmax"]) for r in cond}
        out = []
        for c in cells("test_"):
            for late in ("ldos", "ldos_diel", "learned:full_s0"):
                lmin, lmax = lam[(c, late)]
                b = round(2.0 / (lmin + lmax), 4)
                for m in (late, f"ho:{late}"):
                    out += [dict(cell=c, method=m, beta=b, depth=10), dict(cell=c, method=m, beta=0.8, depth=10)]
        return out
    if suite == "temp":
        sw = ("ldos_diel_sw", "ldos_diel_sw:2.0")
        out = [dict(cell=c, method=m, beta=0.8, depth=8) for c in cells("test_") for m in sw]
        out += [dict(cell=c, method=m, beta=0.8, depth=8, kT=T) for T in TEMPS for c in cells("test_")
                for m in ("kerker:0.5", "ldos", "ldos_diel") + sw + tuple(f"learned:full_s{k}" for k in range(3))]
        out += [dict(cell=c, method=f"learned:lowT_s{k}", beta=0.8, depth=8, kT=0.003) for c in cells("test_")
                for k in range(3)]
        return out
    if suite == "exact":
        out = [dict(cell=c, method=f"{m}:exact", beta=0.8, depth=8) for c in cells("test_")
               for m in ("ldos", "ldos_scaled", "ldos_diel", "oracle_ldos",
                         "learned:full_s0", "learned:full_s1", "learned:full_s2")]
        out += [dict(j, method=j["method"] + ":exact") for j in jobs("hlstep")
                if not j["method"].startswith("ho:") and j["beta"] != 0.8]
        return out
    raise ValueError(suite)


def _frag(arg):
    import common as C
    C.frag_density(*arg)
    return arg


if __name__ == "__main__":
    suite = sys.argv[1]
    nproc = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    if suite in ("frag", "frag_fl", "frag_temp"):
        from multiprocessing import get_context
        todo = {"frag": [(c, "frag") for c in cells("test_")], "frag_fl": [(c, "fragl") for c in cells("tune_") + cells("test_")],
                "frag_temp": [(c, "fragl", T) for T in TEMPS for c in cells("test_")]}[suite]
        with get_context("spawn").Pool(nproc) as pool:
            for c in pool.imap_unordered(_frag, todo):
                print("fragments", *c, flush=True)
        sys.exit(0)
    run_suite(suite, jobs(suite), nproc)
