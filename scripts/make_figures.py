"""Figures of the paper: python scripts/make_figures.py [name ...]."""

import json
import os
import sys
from math import pi

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))
from handover import HandOver
from precond import Kerker, LearnedPrecond, PrecondNet
from pwdft import System, ks_map, scf
from systems import random_system
from tests.lang_kohn_data import TABLE2, table1

OUT = os.path.join(ROOT, "figures")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "lines.linewidth": 1.1, "savefig.dpi": 300, "figure.dpi": 150,
                     "axes.spines.top": True, "axes.spines.right": True, "mathtext.fontset": "cm"})
KIND = {"metal_vac": "MV", "metal_ins": "MI", "metal_ins_vac": "MIV", "ins_vac": "FIV"}


OKABE_ITO = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#000000")


def zavg(f):
    f = f.numpy() if torch.is_tensor(f) else f
    return f.mean((0, 1))


def zgrid(s):
    return np.arange(s.shape[2]) * s.L[2] / s.shape[2]


def load_cell(path):
    d = torch.load(path, weights_only=False)
    sp = d["spec"]
    return System(sp["L"], jellium=sp["jellium"], ions=sp["ions"]), d, sp["meta"]


def shade(ax, s):
    for z1, z2, _ in s.jellium:
        ax.axvspan(z1, z2, color="#fde9c9", lw=0, zorder=0)
    for (_, _, z), *_ in s.ions:
        ax.axvline(z, color="#9ecae1", lw=0.6, zorder=0)


def learned_net(tag="full_s0", mode="full"):
    net = PrecondNet(mode=mode)
    net.load_state_dict(torch.load(os.path.join(ROOT, "checkpoints", f"{tag}.pt")))
    return net.eval()


def fig_cells():
    cells = json.load(open(os.path.join(ROOT, "data", "cells.json")))
    pick = {}
    for c in cells:
        if c["split"] == "train" and c["kind"] not in pick:
            pick[c["kind"]] = c["seed"]
    fig, axs = plt.subplots(4, 1, figsize=(3.4, 4.6), sharex=False)
    for ax, kind in zip(axs, ["metal_vac", "metal_ins", "metal_ins_vac", "ins_vac"]):
        s, d, meta = load_cell(os.path.join(ROOT, "data", f"train_{pick[kind]}.pt"))
        _, L, mu = ks_map(s, d["rho_star"])
        z = zgrid(s)
        shade(ax, s)
        ax.plot(z, zavg(s.rho_plus), color=OKABE_ITO[1], lw=0.8, label=r"$\rho_+$")
        ax.plot(z, zavg(d["rho_star"]), color="k", label=r"$\rho^\ast$")
        ax2 = ax.twinx()
        ax2.plot(z, zavg(L), color=OKABE_ITO[0], ls="--", lw=0.9, label=r"$\bar D_{\rm loc}^\ast$")
        ax2.set_ylim(bottom=0)
        ax2.set_ylabel(r"$\bar D_{\rm loc}$ (Ha$^{-1}$bohr$^{-3}$)", color=OKABE_ITO[0], fontsize=6)
        ax2.tick_params(labelsize=6, colors=OKABE_ITO[0])
        ax.set_xlim(0, s.L[2])
        ax.set_ylim(bottom=0)
        ax.set_ylabel(r"density (bohr$^{-3}$)")
        ax.set_title(f"{KIND[kind]} (training cell {pick[kind]})", loc="left", fontsize=7, pad=2)
        if kind == "metal_vac":
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, loc="center right", frameon=False, ncol=1)
    axs[-1].set_xlabel(r"$z$ (bohr)")
    fig.tight_layout(h_pad=0.4)
    fig.savefig(os.path.join(OUT, "fig_cells.png"))
    plt.close(fig)
    return pick


def fig_ldos_early(seed=1002):
    s, d, meta = load_cell(os.path.join(ROOT, "data", f"train_{seed}.pt"))
    _, Lstar, _ = ks_map(s, d["rho_star"])
    z = zgrid(s)
    hist = [x for x in d["samples"] if x["run"] == "kerker"]
    probe = json.load(open(os.path.join(ROOT, "results", "handover_probe.json")))
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.3), gridspec_kw=dict(width_ratios=[1.6, 1]))
    shade(a, s)
    for n, c in zip(range(4), ["#fdae6b", "#f16913", "#a63603", "#7f2704"]):
        a.plot(z, zavg(hist[n]["ldos"]), color=c, lw=0.9, label=fr"$D_{{\rm loc,{n + 1}}}$")
    a.plot(z, zavg(Lstar), color="k", lw=1.3, ls="--", label=r"$D_{\rm loc}^\ast$")
    a.set_xlim(0, s.L[2])
    a.set_ylim(bottom=0)
    a.set_xlabel(r"$z$ (bohr)")
    a.set_ylabel(r"$\bar D_{\rm loc}(z)$ (Ha$^{-1}$bohr$^{-3}$)")
    a.legend(frameon=False, ncol=1, loc="center right")
    a.set_title(f"(a) {KIND[meta['kind']]} training cell {seed}, Kerker run", loc="left", fontsize=7)
    cols = iter(OKABE_ITO[:4] + ("#E69F00", "#56B4E9", "#7F7F7F"))
    for r in probe:
        if r["method"] == "kerker":
            b.semilogy(np.arange(2, len(r["dL"]) + 2), r["dL"], marker="o", ms=2, lw=0.8, color=next(cols), label=r["cell"])
    b.axhline(0.1, color="k", lw=0.6, ls=":")
    b.text(13.5, 0.115, r"$\Delta_{\rm tol}=0.1$", fontsize=6, ha="right")
    b.set_xlim(1.5, 14)
    b.set_xlabel("SCF iteration $n$")
    b.set_ylabel(r"$\Delta_n$")
    b.legend(frameon=False, fontsize=6, ncol=2, loc="lower left")
    b.set_title(r"(b) Kerker $k_{\rm TF}=0.5$ throughout", loc="left", fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_ldos_early.png"))
    plt.close(fig)


def fig_fields(seed=3005):
    sc = random_system(np.random.default_rng(seed), (40, 90))
    net = learned_net()
    r = scf(sc, HandOver(Kerker(0.5), LearnedPrecond(net)), tol=1e-8, maxiter=100)
    rho = r["rho"]
    _, L, _ = ks_map(sc, rho)
    with torch.no_grad():
        a, A = net(rho, L)
    z = zgrid(sc)
    fig, (u, v) = plt.subplots(1, 2, figsize=(7.0, 1.9))
    for ax in (u, v):
        shade(ax, sc)
    u.plot(z, zavg(rho), color="k", lw=0.9, label=r"$\bar\rho_*$")
    u.plot(z, zavg(L), color=OKABE_ITO[1], label=r"$\bar D_{\rm loc}$ (input)")
    u.plot(z, zavg(L * torch.exp(a)), color=OKABE_ITO[0], label=r"$\bar D^\theta_{\rm loc}=\overline{D_{\rm loc}e^{a^\theta}}$ (output)")
    u.set_yscale("log")
    u.set_ylim(1e-8, 3)
    u.set_xlim(0, sc.L[2])
    u.set_xlabel(r"$z$ (bohr)")
    u.legend(frameon=False, fontsize=7, loc="lower left")
    v.plot(z, 4 * pi * zavg(A[..., 2, 2]), color=OKABE_ITO[2], label=r"$4\pi\bar\sigma^\theta_{zz}$ (output)")
    v.plot(z, 4 * pi * zavg(A[..., 0, 0]), color=OKABE_ITO[3], ls="--", label=r"$4\pi\bar\sigma^\theta_{xx}$")
    v.set_xlim(0, sc.L[2])
    v.set_xlabel(r"$z$ (bohr)")
    v.legend(frameon=False, fontsize=7, loc="upper right")
    fig.tight_layout(w_pad=1.5)
    fig.savefig(os.path.join(OUT, "fig_fields.png"))
    plt.close(fig)
    ins = np.zeros(sc.shape[2], bool)
    for (_, _, zi), *_ in sc.ions:
        ins |= np.abs(z - zi) < 2.0
    szz = 4 * pi * zavg(A[..., 2, 2])
    return dict(params=sum(p.numel() for p in net.parameters()), szz_max=float(szz.max()), szz_mean_ins=float(szz[ins].mean()))


def lk():
    return json.load(open(os.path.join(ROOT, "tests", "results", "lang_kohn.json")))


def lk_get(data, rs, nl=8):
    return next(r for r in data if r["rs"] == rs and r["n_lambda"] == nl and not r["variant"])


RING = dict(ls="none", marker="o", ms=2.6, mfc="white", mew=0.6, zorder=2)


def fig_lang_kohn():
    data = lk()
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.6))
    for k, (rs, c) in enumerate(zip((2, 3, 4, 5, 6), OKABE_ITO)):
        r = lk_get(data, float(rs))
        x, n, veff, phi = table1(rs)
        off = 0.6 * k
        axs[0].plot(x, n + off, mec=c, **RING)
        axs[0].plot(r["x"], np.array(r["profile"]["right"]["n"]) + off, color=c, lw=0.8, zorder=3)
        axs[0].text(1.08, off + 0.02, fr"$r_s={rs}$", fontsize=6.5, color=c, va="bottom")
        diff = np.array(r["profile"]["right"]["n"]) - n
        axs[1].plot(x, diff, color=c, lw=0.9, label=fr"$r_s={rs}$")
    axs[0].set_xlim(-1.25, 1.05)
    axs[0].set_xlabel(r"$x/\lambda_F$")
    axs[0].set_ylabel(r"$\rho(x)/\bar n$ (offset 0.6 per $r_s$)")
    axs[0].set_title("(a) lines: this work; circles: LK Table I", loc="left", fontsize=7)
    axs[1].axhline(0, color="k", lw=0.4)
    axs[1].set_xlabel(r"$x/\lambda_F$")
    axs[1].set_ylabel(r"$[\rho(x)-\rho_{\rm LK}(x)]/\bar n$")
    axs[1].legend(frameon=False, fontsize=6, ncol=1)
    axs[1].set_title("(b) difference, slab of $8\\lambda_F$", loc="left", fontsize=7)
    r = lk_get(data, 5.0)
    x, n, veff, phi = table1(5)
    for key, ref, c, lab in (("veff", veff, OKABE_ITO[0], r"$v_{\rm eff}$"), ("phi", phi, OKABE_ITO[1], r"$\varphi$")):
        axs[2].plot(x, ref, mec=c, **RING)
        axs[2].plot(r["x"], r["profile"]["right"][key], color=c, lw=0.9, label=lab, zorder=3)
    axs[2].set_xlabel(r"$x/\lambda_F$")
    axs[2].set_ylabel(r"potential $/E_F$ ($\mu=0$)")
    axs[2].legend(frameon=False, loc="lower right")
    axs[2].set_title(r"(c) $r_s=5$", loc="left", fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_lang_kohn.png"))
    plt.close(fig)


def fig_lk_sigma():
    data = lk()
    rss = sorted(TABLE2)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.5))
    parts = [("s", 0, r"$\sigma_s$", OKABE_ITO[3]), ("x", 1, r"$\sigma_x$", OKABE_ITO[0]),
             ("c", 2, r"$\sigma_c$", OKABE_ITO[2]), ("es", 3, r"$\sigma_{es}$", OKABE_ITO[1]),
             ("u", 4, r"$\sigma_u$", OKABE_ITO[4])]
    for key, i, lab, c in parts:
        a.plot(rss, [TABLE2[rs][i] for rs in rss], mec=c, **dict(RING, ms=3.2))
        a.plot(rss, [lk_get(data, rs)["sigma"][key] for rs in rss], color=c, lw=1.3 if key == "u" else 0.9, label=lab,
               zorder=3)
    a.set_yscale("symlog", linthresh=100)
    a.set_xlabel(r"$r_s$ (bohr)")
    a.set_ylabel(r"surface energy (erg/cm$^2$)")
    a.legend(frameon=False, ncol=3, fontsize=6, loc="lower right")
    a.set_title("(a) lines: this work; circles: LK Table II", loc="left", fontsize=7)
    for (nl, mk), c in zip(((4, "s"), (6, "^"), (8, "o")), OKABE_ITO):
        d = [lk_get(data, rs, nl)["sigma"]["u"] - TABLE2[rs][4] for rs in rss]
        b.plot(rss, d, mk + "-", ms=3, lw=0.7, color=c, label=fr"slab ${nl}\lambda_F$")
    b.axhline(0, color="k", lw=0.4)
    b.fill_between([1.8, 6.2], -5, 5, color="0.9", lw=0, zorder=0)
    b.set_xlim(1.8, 6.2)
    b.set_xlabel(r"$r_s$ (bohr)")
    b.set_ylabel(r"$\sigma_u-\sigma_u^{\rm LK}$ (erg/cm$^2$)")
    b.legend(frameon=False, fontsize=6)
    b.set_title(r"(b) shaded: $\pm5$ erg/cm$^2$ (LK rounding)", loc="left", fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_lk_sigma.png"))
    plt.close(fig)


def fig_validation():
    from matplotlib.lines import Line2D
    data = lk()
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.4, 2.6))
    ring = RING
    for k, (rs, c) in enumerate(zip((2, 3, 4, 5, 6), OKABE_ITO)):
        r = lk_get(data, float(rs))
        x, n, _, _ = table1(rs)
        off = 0.6 * k
        a.plot(x, n + off, mec=c, **ring)
        a.plot(r["x"], np.array(r["profile"]["right"]["n"]) + off, color=c, lw=0.8, zorder=3)
        a.text(1.08, off + 0.02, fr"$r_s={rs}$", fontsize=6.5, color=c, va="bottom")
    a.set_xlim(-1.25, 1.05)
    a.set_ylim(-0.15, 3.65)
    a.set_xlabel(r"$x/\lambda_F$")
    a.set_ylabel(r"$\rho/\bar n$ (offset 0.6 per $r_s$)")
    a.set_title("(a) density", loc="left", fontsize=7)
    rss = sorted(TABLE2)
    parts = (("s", 0, r"$\sigma_s$", OKABE_ITO[3]), ("x", 1, r"$\sigma_x$", OKABE_ITO[0]), ("c", 2, r"$\sigma_c$", OKABE_ITO[2]),
             ("es", 3, r"$\sigma_{es}$", OKABE_ITO[1]), ("u", 4, r"$\sigma_u$", OKABE_ITO[4]))
    for key, i, lab, c in parts:
        b.plot(rss, [TABLE2[rs][i] for rs in rss], mec=c, **dict(ring, ms=3.2))
        b.plot(rss, [lk_get(data, rs)["sigma"][key] for rs in rss], color=c, lw=1.3 if key == "u" else 0.8, label=lab,
               zorder=3)
    b.set_yscale("symlog", linthresh=100)
    b.set_xlabel(r"$r_s$ (bohr)")
    b.set_ylabel(r"erg/cm$^2$")
    key = b.legend([Line2D([], [], color="0.2", lw=0.8), Line2D([], [], mec="0.2", **ring)], ["this work", "LK"],
                   frameon=False, fontsize=6, loc="upper right", handlelength=1.5, borderaxespad=0.2)
    b.add_artist(key)
    b.legend(frameon=False, ncol=2, fontsize=6, loc="lower right", handlelength=1.3, columnspacing=0.8)
    b.set_xticks((2, 3, 4, 5, 6))
    b.set_title("(b) surface energy", loc="left", fontsize=7)
    fig.tight_layout(w_pad=1.6)
    fig.savefig(os.path.join(OUT, "fig_validation.png"))
    plt.close(fig)


if __name__ == "__main__":
    torch.set_num_threads(4)
    if len(sys.argv) > 1:
        for name in sys.argv[1:]:
            globals()[f"fig_{name}"]()
        sys.exit(0)
    pick = fig_cells()
    print("cells:", pick)
    fig_ldos_early(pick["metal_ins_vac"])
    fig_lang_kohn()
    fig_lk_sigma()
    print("model figure, fields:", fig_fields())
    fig_validation()
