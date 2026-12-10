"""Choose the Anderson settings and the hand-over rule on the tuning cells."""

import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from common import RES, save_json


def mean_iters(rows):
    return float(np.mean([r["iters"] if r["converged"] else 100 for r in rows]))


def main(sfx=""):
    sweep = json.load(open(os.path.join(RES, f"sweep{sfx}.json")))
    rule = json.load(open(os.path.join(RES, "rule.json"))) if not sfx else []
    by = defaultdict(list)
    for r in sweep:
        by[(r["method"], r["beta"], r["depth"])].append(r)
    table = {f"{m}|{b}|{d}": dict(mean=mean_iters(v), n=len(v)) for (m, b, d), v in by.items()}
    settings = {}
    for m in sorted({k[0] for k in by if not k[0].startswith("kerker") or k[0] == "kerker:0.5"}):
        cands = [(mean_iters(v), (b, d) != (0.8, 8), b, d) for (mm, b, d), v in by.items() if mm == m]
        _, _, b, d = min(cands)
        settings[m] = dict(beta=b, depth=d)
    kk = min((mean_iters(v), m) for (m, b, d), v in by.items() if m.startswith("kerker") and (b, d) == (0.8, 8))
    byr = defaultdict(list)
    for r in rule:
        byr[r["method"]].append(r)
    rules = {m: mean_iters(v) for m, v in byr.items()}
    best_rule = {}
    for late in ("ho:ldos:", "ho:learned:full_s0:"):
        cands = [(v, not m.endswith("n10:d0.1"), m) for m, v in rules.items() if m.startswith(late)]
        if cands:
            best_rule[late.rstrip(":")] = min(cands)[2]
    for m in best_rule.values():
        settings.setdefault(m, dict(beta=0.8, depth=8))
    out = dict(settings=settings, kerker_k0=kk[1], kerker_mean=kk[0], hand_over_rule=best_rule, rule_means=rules,
               sweep_means=table, note="chosen on tuning cells only (seeds 7000+, 8000+)")
    save_json(out, os.path.join(RES, f"tuned{sfx}.json"))
    print(json.dumps({k: out[k] for k in ("settings", "kerker_k0", "hand_over_rule")}, indent=1))


if __name__ == "__main__":
    main("_fl" if sys.argv[1:] == ["fl"] else "")
