"""Compare DFTK and our iteration counts and densities."""

import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
from analyze import paired

cells = sorted(os.path.basename(p)[5:-5] for p in glob.glob(os.path.join(HERE, "cells", "dftk_*.json")))
ours = {c: json.load(open(os.path.join(HERE, "cells", f"ours_{c}.json"))) for c in cells}
dftk = {c: json.load(open(os.path.join(HERE, "cells", f"dftk_{c}.json"))) for c in cells}
drho = {}
for c in cells:
    d = np.load(os.path.join(HERE, "cells", f"{c}.npz"))
    drho[c] = float(np.abs(np.load(os.path.join(HERE, "cells", f"{c}_rho_dftk.npy")) - d["rho_ours"]).max() / d["rho_ours"].max())

it_o = lambda m: {c: ours[c][m]["iters"] for c in cells}
it_d = lambda m: {c: dftk[c][m]["iters"] for c in cells}
out = dict(n_cells=len(cells), drho_max=max(drho.values()), drho_median=float(np.median(list(drho.values()))),
           mean={}, dftk_minus_ours={}, ranking={}, by_kind={})
for m in ("kerker:0.5", "ldos", "ldos_diel"):
    out["mean"][f"ours {m}"] = float(np.mean(list(it_o(m).values())))
for m in ("kerker:0.5", "ldos", "ldos_diel", "ldos_dftk_default", "kerker:0.5+tight", "ldos+tight", "ldos_diel+tight"):
    out["mean"][f"DFTK {m}"] = float(np.mean(list(it_d(m).values())))
out["fails"] = {f"DFTK {m}": sum(v >= 100 for v in it_d(m).values()) for m in dftk[cells[0]]}
for m in ("kerker:0.5", "ldos", "ldos_diel"):
    out["dftk_minus_ours"][m] = paired(it_d(m), it_o(m))
    out["dftk_minus_ours"][m + "+tight"] = paired(it_d(m + "+tight"), it_o(m))
for who, f, sfx in (("ours", it_o, ""), ("DFTK", it_d, ""), ("DFTK tight", it_d, "+tight")):
    out["ranking"][f"{who}: ldos - kerker"] = paired(f("ldos" + sfx), f("kerker:0.5" + sfx))
    out["ranking"][f"{who}: ldos_diel - ldos"] = paired(f("ldos_diel" + sfx), f("ldos" + sfx))
kinds = sorted({ours[c]["kind"] for c in cells})
for k in kinds:
    cs = [c for c in cells if ours[c]["kind"] == k]
    out["by_kind"][k] = {f"{who} {m}": float(np.mean([src[c][m]["iters"] for c in cs]))
                         for who, src in (("ours", ours), ("DFTK", dftk)) for m in ("kerker:0.5", "ldos", "ldos_diel")}
json.dump(out, open(os.path.join(HERE, "compare.json"), "w"), indent=1)

print(f"{len(cells)} cells; densities max|Δρ|/max ρ: median {out['drho_median']:.1e}, max {out['drho_max']:.1e}")
for k, v in out["mean"].items():
    print(f"  mean {k:28s} {v:6.2f}")
print("  failures (100):", {k: v for k, v in out["fails"].items() if v})
for sec in ("dftk_minus_ours", "ranking"):
    print(f"--- {sec}")
    for k, v in out[sec].items():
        print(f"  {k:30s} {v['mean_diff']:+6.2f} [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}]  "
              f"{v['better']}/{v['worse']}/{v['equal']}  pW={v['wilcoxon_p']:.2g}")
print("--- by kind (mean iterations)")
for k, v in out["by_kind"].items():
    print(f"  {k:14s}", "  ".join(f"{n.replace('kerker:0.5', 'K').replace('ldos_diel', 'LD').replace('ldos', 'L')} {x:5.1f}"
                                    for n, x in v.items()))
