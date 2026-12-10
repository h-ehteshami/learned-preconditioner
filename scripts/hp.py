"""Hyperparameter study on the tuning cells."""

import json
import os
from collections import defaultdict

import numpy as np

import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from analyze import its, load, paired, per_cell, table
from common import HP, RES
from precond import PrecondNet, hp_config

CONFIGS = {"default (c24, d6, lr 1e-3, 4 ep)": [f"full_s{k}" for k in range(3)],
           "8 epochs": [f"full_e8_s{k}" for k in range(3)]}
CONFIGS.update({h: [f"hp_{h}_s{k}" for k in range(3)] for h in HP})


def main():
    tune, st = table(load("hp_fl")), json.load(open(os.path.join(RES, "newton_stats.json")))
    out = {}
    for name, tags in CONFIGS.items():
        h = hp_config(tags[0])
        n = sum(p.numel() for p in PrecondNet(ch=h["ch"], dilations=h["dilations"]).parameters())
        it = [np.mean([its(r) for r in tune[f"learned:{t}"].values()]) for t in tags]
        val = [st[f"learned:{t}"]["val"] for t in tags]
        out[name] = dict(tags=tags, params=n, receptive_field_z=1 + 2 * sum(h["dilations"]),
                         tune_mean=float(np.mean(it)), tune_sd=float(np.std(it, ddof=1)),
                         val_median=float(np.mean([v["median"] for v in val])),
                         val_clamped=float(np.mean([v["mean_clamped"] for v in val])))
    best = min(out, key=lambda k: (round(out[k]["tune_mean"], 2), out[k]["val_clamped"]))
    json.dump(dict(config=best, tags=out[best]["tags"]), open(os.path.join(RES, "hp_best.json"), "w"), indent=1)

    test = load("fresh_fl") + (load("hptest_fl") or [])
    if test and any(r["method"] == f"learned:{out[best]['tags'][0]}" for r in test):
        t = table(test)
        seedmean = lambda tags: {c: float(np.mean([its(t[f"learned:{g}"][c]) for g in tags])) for c in t["ldos"]}
        b, d = seedmean(out[best]["tags"]), seedmean(CONFIGS["default (c24, d6, lr 1e-3, 4 ep)"])
        out["test"] = dict(best=best, best_mean=float(np.mean(list(b.values()))), default_mean=float(np.mean(list(d.values()))),
                           best_vs_default=paired(b, d), best_vs_ldos=paired(b, per_cell(t, "ldos")))
    json.dump(out, open(os.path.join(RES, "hp_summary.json"), "w"), indent=1)
    for k, v in out.items():
        print(k, json.dumps(v)[:300])
    print("chosen:", best)


if __name__ == "__main__":
    main()
