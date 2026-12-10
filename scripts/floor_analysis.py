"""Learned step against the linear-response step, by distance from the solution."""

import json
import os

import numpy as np

import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from common import RES
from newton import load_split


def med(x):
    return float(np.median(x)) if len(x) else None


def main():
    val = load_split("val")
    floor = {(r["file"], r["idx"]): r for r in json.load(open(os.path.join(RES, "newton_floor.json")))}
    st = json.load(open(os.path.join(RES, "newton_stats.json")))
    seeds = [st[f"learned:full_s{s}"]["val_per_sample"] for s in range(5)]
    rows = []
    for k, it in enumerate(val):
        f = floor[(it["file"], it["idx"])]
        d = float((it["rho"] - it["rho_star"]).pow(2).mean().sqrt() / it["rho_star"].max())
        rows.append(dict(file=it["file"], idx=it["idx"], run=it["run"], dist=d, lr_n=f["err_n"], lr_star=f["err_star"],
                         conv_n=f["info_n"] == 0, conv_star=f["info_star"] == 0, learned=seeds[0][k],
                         learned_seedmean=float(np.mean([s[k] for s in seeds])), ldos=st["ldos"]["val_per_sample"][k]))

    def block(sel):
        r = [x for x in rows if sel(x)]
        if not r:
            return dict(n=0)
        a = lambda key: np.array([x[key] for x in r])
        return dict(n=len(r), lr_n=med(a("lr_n")), lr_star=med(a("lr_star")), learned=med(a("learned")),
                    learned_seedmean=med(a("learned_seedmean")), ldos=med(a("ldos")),
                    learned_better_than_lr_n=float((a("learned") < a("lr_n")).mean()),
                    learned_better_than_lr_star=float((a("learned") < a("lr_star")).mean()))

    out = dict(
        all=block(lambda x: True),
        gmres_converged_n=block(lambda x: x["conv_n"]),
        gmres_not_converged_n=block(lambda x: not x["conv_n"]),
        near=block(lambda x: x["dist"] < 1e-3),
        mid=block(lambda x: 1e-3 <= x["dist"] < 1e-2),
        far=block(lambda x: x["dist"] >= 1e-2),
        first5=block(lambda x: x["idx"] < 5),
        later=block(lambda x: x["idx"] >= 5),
        by_run={r: block(lambda x, r=r: x["run"] == r) for r in sorted({x["run"] for x in rows})},
        samples=rows)
    json.dump(out, open(os.path.join(RES, "floor_analysis.json"), "w"), indent=1)
    for k, v in out.items():
        if k != "samples":
            print(k, json.dumps(v))


if __name__ == "__main__":
    main()
