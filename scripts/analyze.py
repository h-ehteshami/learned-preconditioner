"""Benchmark statistics, paired tests and the benchmark and band-gap figures."""

import json
import os
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import binomtest, wilcoxon

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from common import RES, ROOT, SHORT

FIG = os.path.join(ROOT, "figures")
VARIANTS = {"full": "full", "aonly": r"$a_\theta$ only", "polonly": r"$A_\theta$ only", "iso": r"$a_\theta$ + isotropic"}
SEEDS = range(5)


def load(name):
    p = os.path.join(RES, f"{name}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def its(r, tol=None):
    if tol is None:
        return r["iters"] if r["converged"] else 100
    for k, v in enumerate(r["norms"]):
        if v < tol:
            return k + 1
    return 100


def table(rows, beta=0.8, depth=8):
    t = defaultdict(dict)
    for r in rows:
        if r.get("beta", 0.8) == beta and r.get("depth", 8) == depth:
            t[r["method"]][r["cell"]] = r
    return t


def stats(v):
    v = np.asarray(v, float)
    return dict(mean=float(v.mean()), median=float(np.median(v)), max=float(v.max()), n=len(v),
                fails=int((v >= 100).sum()))


def paired(a, b, rng=None):
    rng = np.random.default_rng(0) if rng is None else rng
    cells = sorted(set(a) & set(b))
    d = np.array([a[c] - b[c] for c in cells], float)
    nz = d[d != 0]
    w = wilcoxon(nz).pvalue if len(nz) > 0 else 1.0
    s = binomtest(int((nz < 0).sum()), len(nz)).pvalue if len(nz) > 0 else 1.0
    boot = [rng.choice(d, len(d)).mean() for _ in range(10000)]
    return dict(n=len(d), mean_diff=float(d.mean()), ci95=[float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
                better=int((d < 0).sum()), worse=int((d > 0).sum()), equal=int((d == 0).sum()),
                wilcoxon_p=float(w), sign_p=float(s))


def holm(pr, alpha=0.05):
    keys = sorted(pr, key=lambda k: pr[k]["wilcoxon_p"])
    ok = True
    for i, k in enumerate(keys):
        ok = ok and pr[k]["wilcoxon_p"] <= alpha / (len(keys) - i)
        pr[k]["holm_reject"] = bool(ok)


def per_cell(t, method, tol=None):
    return {c: its(r, tol) for c, r in t.get(method, {}).items()}


def seed_mean(t, variant, ho=False, tol=None):
    acc = defaultdict(list)
    for s in SEEDS:
        m = f"{'ho:' if ho else ''}learned:{variant}_s{s}"
        for c, v in per_cell(t, m, tol).items():
            acc[c].append(v)
    return {c: float(np.mean(v)) for c, v in acc.items() if len(v) == len(SEEDS)}


def bench_summary(rows, cell_filter=lambda c: True):
    t = table(rows)
    out = {}
    for m, cells in t.items():
        v = [its(r) for c, r in cells.items() if cell_filter(c)]
        if v:
            out[m] = stats(v)
            out[m]["cg_capped_frac"] = float(sum(r["cg_capped"] for c, r in cells.items() if cell_filter(c)) /
                                             max(1, sum(r["cg_calls"] for c, r in cells.items() if cell_filter(c))))
            out[m]["time_per_iter"] = float(np.mean([r["time"] / r["iters"] for c, r in cells.items() if cell_filter(c)]))
    return out


def ablation(rows):
    t = table(rows)
    res = {}
    for ho in (False, True):
        for v in VARIANTS:
            per_seed = []
            for s in SEEDS:
                m = f"{'ho:' if ho else ''}learned:{v}_s{s}"
                if m in t:
                    per_seed.append(np.mean([its(r) for r in t[m].values()]))
            if per_seed:
                res[f"{'ho:' if ho else ''}{v}"] = dict(seed_means=[float(x) for x in per_seed],
                                                       mean=float(np.mean(per_seed)), sd=float(np.std(per_seed, ddof=1))
                                                       if len(per_seed) > 1 else None)
    return res


def main():
    S = {}
    for suite in ("fresh", "fresh_fl"):
        rows = load(suite)
        if not rows:
            continue
        t = table(rows)
        S[suite] = dict(all=bench_summary(rows), ablation=ablation(rows))
        if suite.startswith("fresh"):
            for k in ("MV", "MI", "MIV", "FIV"):
                S[suite][f"kind_{k}"] = bench_summary(rows, lambda c, k=k: f"_{k}_" in c)
            S[suite]["in_dist"] = bench_summary(rows, lambda c: not c.startswith("test_long"))
            S[suite]["long"] = bench_summary(rows, lambda c: c.startswith("test_long"))
            tuned = load("tuned_fl" if suite.endswith("_fl") else "tuned")
            if tuned:
                tt = {}
                for m, v in tuned["settings"].items():
                    vals = [its(r) for r in rows if r["method"] == m and r["beta"] == v["beta"] and r["depth"] == v["depth"]]
                    if vals:
                        tt[m] = dict(stats(vals), beta=v["beta"], depth=v["depth"])
                S[suite]["tuned"] = tt
        pairs = {}
        P = lambda m, tol=None: per_cell(t, m, tol)
        for tol in (1e-2, 1e-4, None):
            key = "1e-6" if tol is None else f"{tol:g}"
            pr = {}
            for a, b in [("learned:full_s0", "ldos"), ("ho:learned:full_s0", "ho:ldos"), ("ho:ldos", "ldos"),
                         ("ho:learned:full_s0", "learned:full_s0"), ("ldos_scaled", "ldos"), ("ldos_diel", "ldos"),
                         ("learned:full_s0", "ldos_scaled"), ("learned:full_s0", "ldos_diel"),
                         ("ho:learned:full_s0", "ho:ldos_scaled"), ("ho:learned:full_s0", "ho:ldos_diel"),
                         ("learned:full_s0", "kerker:0.5"), ("ho:learned:full_s0", "kerker:0.5"),
                         ("oracle_ldos", "ldos"), ("ho:ldos:reset", "ho:ldos"),
                         ("ho:learned:full_s0:reset", "ho:learned:full_s0"), ("ho:learned:full_s0:reset", "ho:ldos"),
                         ("ldos_clip", "ldos"), ("learned:full_s0", "ho:learned:full_s0"),
                         ("learned:full_s0:200", "learned:full_s0")]:
                if a in t and b in t:
                    pr[f"{a} vs {b}"] = paired(P(a, tol), P(b, tol))
            sm = {v: seed_mean(t, v, False, tol) for v in VARIANTS}
            smh = {v: seed_mean(t, v, True, tol) for v in VARIANTS}
            for a, b in [("aonly", "full"), ("polonly", "full"), ("iso", "full"), ("aonly", "polonly")]:
                if sm[a] and sm[b]:
                    pr[f"seedmean {a} vs {b}"] = paired(sm[a], sm[b])
                if smh[a] and smh[b]:
                    pr[f"seedmean ho:{a} vs ho:{b}"] = paired(smh[a], smh[b])
            if sm["full"]:
                pr["seedmean full vs ldos"] = paired(sm["full"], P("ldos", tol))
            if smh["full"]:
                pr["seedmean ho:full vs ho:ldos"] = paired(smh["full"], P("ho:ldos", tol))
            for ho in ("", "ho:"):
                e8 = {c: np.mean([P(f"{ho}learned:full_e8_s{k}", tol)[c] for k in range(3)])
                      for c in P(f"{ho}learned:full_e8_s0", tol)} if f"{ho}learned:full_e8_s0" in t else {}
                e4 = {c: np.mean([P(f"{ho}learned:full_s{k}", tol)[c] for k in range(3)])
                      for c in P(f"{ho}learned:full_s0", tol)} if f"{ho}learned:full_s2" in t else {}
                if e8 and e4:
                    pr[f"seedmean {ho}e8 vs {ho}e4"] = paired(e8, e4)
            holm(pr)
            pairs[key] = pr
        S[suite]["paired"] = pairs
    for name in ("tuned", "baselines_fit", "timing", "gap", "kmesh"):
        S[name] = load(name)
    eps = load("insulator_eps")
    if eps:
        S["gap"] = [dict(dz=r["dz"], V0=r["V0"], gap=r["gap"]) for r in eps["rows"]]
    lf = load("ldosfrac")
    if lf:
        r = [x["ratio"] for x in lf if x.get("ratio") is not None]
        S["ldosfrac"] = dict(per_cell=lf, ratio_median=float(np.median(r)), ratio_q90=float(np.quantile(r, 0.9)),
                             ratio_max=float(np.max(r)), n=len(r))
    fl = load("newton_floor")
    if fl:
        S["newton_floor"] = {w: dict(median=float(np.median([x[f"err_{w}"] for x in fl])),
                                     mean_clamped=float(np.mean([min(x[f"err_{w}"], 4) for x in fl])),
                                     frac_gmres_converged=float(np.mean([x[f"info_{w}"] == 0 for x in fl])), n=len(fl))
                             for w in ("n", "star")}
    ns = load("newton_stats")
    if ns:
        S["newton_stats"] = {m: {k: v for k, v in d.items() if not k.endswith("per_sample")} for m, d in ns.items()}
        for v in VARIANTS:
            for split in ("val", "test"):
                vals = [ns[f"learned:{v}_s{s}"][split] for s in SEEDS if f"learned:{v}_s{s}" in ns]
                if vals:
                    S["newton_stats"][f"seeds:{v}:{split}"] = {
                        k: [float(np.mean([x[k] for x in vals])), float(np.std([x[k] for x in vals], ddof=1))]
                        for k in ("median", "mean_clamped", "mean", "frac_gt1")}
    json.dump(S, open(os.path.join(RES, "summary.json"), "w"), indent=1)
    figures(S)
    print("written", os.path.join(RES, "summary.json"))


def figures(S):
    os.makedirs(FIG, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "legend.fontsize": 7, "savefig.dpi": 300, "axes.spines.top": True,
                         "axes.spines.right": True, "mathtext.fontset": "cm"})
    okabe_ito = ("#0072B2", "#D55E00", "#009E73")

    suites = [x for x in ("fresh_fl", "fresh") if S.get(x)]
    if suites:
        methods = ["kerker:0.5", "ldos", "ldos_diel", "learned:full_s0", "ho:ldos", "ho:learned:full_s0"]
        labs = ["Kerker 0.5", "LDOS", "LDOS+diel.", "learned", r"K$\to$LDOS", r"K$\to$learned"]
        kinds = ["MV", "MI", "MIV", "FIV"]
        start = {"fresh_fl": "fragment start", "fresh": "positive-charge start"}
        fig, axs = plt.subplots(len(suites), 4, figsize=(7.0, 2.2 * len(suites) + 0.4), sharey=True, squeeze=False)
        for i, (row, suite) in enumerate(zip(axs, suites)):
            t = table(load(suite))
            for ax, k in zip(row, kinds):
                data = [[its(r) for c, r in t[m].items() if f"_{k}_" in c] for m in methods]
                ax.boxplot(data, showfliers=True, widths=0.6, flierprops=dict(ms=2), medianprops=dict(color=okabe_ito[1], lw=1.2))
                ax.set_xticks(range(1, len(methods) + 1))
                ax.set_xticklabels(labs if i == len(suites) - 1 else [], rotation=60, fontsize=6)
                ax.set_title(f"{k}, {start[suite]}", fontsize=7)
            row[0].set_ylabel("SCF iterations")
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "fig_rev_fresh.png"))
        plt.close(fig)
    g = S.get("gap")
    if g:
        fig, ax = plt.subplots(figsize=(3.4, 2.3))
        for dz, c in zip(sorted({x["dz"] for x in g}), okabe_ito):
            pts = sorted((x["V0"], x["gap"]) for x in g if x["dz"] == dz)
            ax.plot(*zip(*pts), "o-", ms=3, color=c, label=fr"$d_z={dz}$ bohr")
        ax.axhline(0.03, color="k", lw=0.6, ls=":")
        ax.text(1.25, 0.04, r"$k_BT$", fontsize=7)
        ax.set_xlabel(r"$V_0$ (Ha)")
        ax.set_ylabel("band gap (Ha)")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "fig_rev_gap.png"))
        plt.close(fig)


if __name__ == "__main__":
    main()
