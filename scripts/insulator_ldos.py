"""Origin of the LDOS at the Fermi level in the ion layers."""

import os
import sys

import numpy as np
import scipy.linalg as sla
import torch
from scipy.special import expit

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import common as C
from cellprops import _regions
from common import RES, save_json
from precond import Kerker
from pwdft import System, ks_map, lda_vxc, scf
from systems import LXY

CELLS = ("test_MI_4", "test_FIV_3", "orig_3001", "orig_3008", "test_MIV_1")
FAR = 6.0


def potential(s, rho):
    return s.hartree(rho - torch.as_tensor(s.rho_plus)).numpy() + lda_vxc(rho.numpy()) + s.v_loc


def states(s, rho, emax):
    Vg = np.fft.fftn(potential(s, rho)).ravel() / s.N
    E, W, P = [], [], []
    for pw, w in zip(s.pw, s.kw):
        H = Vg[pw["diff"]]
        H[np.diag_indices_from(H)] += pw["kin"]
        e, c = sla.eigh(H, subset_by_value=(-np.inf, emax))
        arr = np.zeros((s.N, len(e)), complex)
        arr[pw["idx"]] = c
        psi = np.fft.ifftn(arr.reshape(*s.shape, -1), axes=(0, 1, 2)) * s.N / np.sqrt(s.vol)
        E.append(e), W.append(np.full(len(e), w)), P.append((np.abs(psi) ** 2).mean((0, 1)).T * s.L[0] * s.L[1])
    return np.concatenate(E), np.concatenate(W), np.concatenate(P)


def bulk_edges(V0, dz, n=20):
    b = System((LXY, LXY, n * dz), ions=[((LXY / 2, LXY / 2, (i + 0.5) * dz), 2.0, 1.0, V0) for i in range(n)])
    r = scf(b, Kerker(0.5), tol=1e-10, maxiter=300)
    _, _, _, eps = ks_map(b, r["rho"], return_eps=True)
    no, vbar = int(round(b.n_elec / 2)), potential(b, r["rho"]).mean()
    return max(e[no - 1] for e in eps) - vbar, min(e[no] for e in eps) - vbar


def analyse(name, net):
    s = C.make_cell(name)
    r = scf(s, Kerker(0.5), tol=1e-9, maxiter=300)
    assert r["converged"], name
    rho = r["rho"]
    _, L, mu = ks_map(s, rho)
    E, W, P = states(s, rho, mu + 0.6)
    occ = 2 * W * expit(-(E - mu) / s.kT)
    nz, m = s.shape[2], s.meta
    z, dzg = np.arange(nz) * s.L[2] / nz, s.L[2] / nz
    dist = np.full(nz, np.inf)
    for z1, z2, _ in s.jellium:
        for sh in (-s.L[2], 0.0, s.L[2]):
            dist = np.minimum(dist, np.maximum(np.maximum(z1 + sh - z, z - z2 - sh), 0))
    met, ins = _regions(s, z)
    far = ins & (dist > FAR)
    zion = np.array([i[0][2] for i in s.ions])
    span = (z > zion.min() - m["dz"] / 2) & (z < zion.max() + m["dz"] / 2)
    ion_like = P[:, span].sum(1) * dzg >= 0.5
    vz = potential(s, rho).mean((0, 1))
    vbm, cbm = bulk_edges(m["V0"], m["dz"])
    excess = (rho.numpy() - s.rho_plus).mean((0, 1)) * s.L[0] * s.L[1] * dzg
    Lz = L.numpy().mean((0, 1))

    layers = []
    for zi in zion:
        win = np.abs(z - zi) < m["dz"] / 2
        v = vz[win].mean()
        mid = v + 0.5 * (vbm + cbm)
        layers.append(dict(z=float(zi), d_metal=float(dist[win].min()), VBM_minus_EF=float(v + vbm - mu),
                           CBM_minus_EF=float(v + cbm - mu), n_cond=float((occ * P[:, win].sum(1) * dzg)[E > mid].sum()),
                           excess=float(excess[win].sum()), L_EF_over_metal=float(Lz[win].mean() / Lz[met].mean())))
    farl = [x for x in layers if x["d_metal"] > FAR]
    mid_far = np.mean([x["CBM_minus_EF"] + x["VBM_minus_EF"] for x in farl]) / 2 + mu
    cb_states = E[ion_like & (E > mid_far)]

    df = expit(-(E - mu) / s.kT) * expit((E - mu) / s.kT) / s.kT
    Lfar = 2 * W * df * P[:, far].mean(1) / (s.L[0] * s.L[1])
    kT_scan = {}
    for kT in (0.03, 0.01, 0.003):
        s.kT = kT
        Lk = ks_map(s, rho)[1].numpy().mean((0, 1))
        kT_scan[str(kT)] = dict(ratio_ldosfrac_region=float(Lk[ins].mean() / Lk[met].mean()),
                                ratio_far=float(Lk[far].mean() / Lk[met].mean()))
    s.kT = 0.03
    with torch.no_grad():
        A = net(rho, L)[1][..., 2, 2].numpy().mean((0, 1)) * 4 * np.pi
    deep = np.abs(z - zion[np.argmax([x["d_metal"] for x in layers])]) < m["dz"] / 2
    near = (E - mu > -0.3) & (E - mu < 0.3)
    return dict(cell=name, kind=m["kind"], V0=m["V0"], dz=m["dz"], rs=m["rs"], E_F=float(mu), scf_iters=r["iters"],
                bulk_gap=float(cbm - vbm), layers=layers,
                CBM_minus_EF_far_aligned=float(np.mean([x["CBM_minus_EF"] for x in farl])),
                CBM_minus_EF_far_direct=float(cb_states.min() - mu) if cb_states.size else None,
                n_cond_far_per_layer=float(np.mean([x["n_cond"] for x in farl])),
                ratio_far=float(Lz[far].mean() / Lz[met].mean()),
                ldos_far_from_ion_like_states=float(Lfar[ion_like].sum() / Lfar.sum()),
                ldos_far_check=float(Lfar.sum() / Lz[far].mean()),
                kT_scan=kT_scan,
                fourpiA_zz=dict(far=float(A[far].mean()), ins=float(A[ins].mean()), metal=float(A[met].mean())),
                deep_layer_states=[[round(float(e - mu), 4), round(float(P[i, deep].mean() * s.L[2]), 4),
                                    round(float(P[i, met].mean() * s.L[2]), 4)] for i, e in enumerate(E) if near[i]])


def main():
    torch.set_num_threads(int(os.environ.get("JOB_THREADS", 4)))
    net = C.load_net("full_s0", "full")
    out = []
    for name in CELLS:
        out.append(analyse(name, net))
        print({k: v for k, v in out[-1].items() if k not in ("layers", "deep_layer_states")}, flush=True)
        for x in out[-1]["layers"]:
            print("   ", {k: round(v, 3) for k, v in x.items()}, flush=True)
    save_json(dict(note="per cell: band edges of each ion layer relative to E_F (bulk edges aligned by the macroscopic "
                        "average potential), d_metal = closest approach of the layer's d_z window to the jellium, n_cond = electrons in states above the aligned mid-gap, LDOS ratio "
                        "(region / metal interior) far (> 6 bohr) from the metal, the share of it carried by ion-like "
                        "states, a non-self-consistent k_B T scan, 4 pi A_zz of the learned model; deep_layer_states = "
                        "[E - E_F, weight per bohr x L_z in the deepest ion layer, same in the metal]", cells=out),
              os.path.join(RES, "insulator_ldos.json"))


if __name__ == "__main__":
    main()
