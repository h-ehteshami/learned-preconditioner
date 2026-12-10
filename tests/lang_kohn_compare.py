"""Jellium surfaces computed with this code for the Lang-Kohn comparison."""

import json
import os
import sys
import time
from math import pi

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
import pwdft
from pwdft import System, ks_map, scf
from precond import Kerker, LDOSPrecond
from handover import HandOver
from tests.lang_kohn_data import table1, TABLE2

HA_PER_BOHR2_IN_ERG_PER_CM2 = 1.556893e6


def _rs(n):
    return (3 / (4 * pi * np.maximum(n, 1e-14))) ** (1 / 3)


def eps_x(n):
    return -0.458 / _rs(n)


def eps_c(n):
    return -0.44 / (_rs(n) + 7.8)


def wigner_vxc(n):
    rs = _rs(n)
    return -(4 / 3) * 0.458 / rs - 0.44 / (rs + 7.8) - rs / 3 * 0.44 / (rs + 7.8) ** 2


def radial_kpoints(s, e_max, dE):
    E = (np.arange(int(np.ceil(e_max / dE))) + 0.5) * dE
    s.kpts = [np.array([np.sqrt(2 * e), 0.0, 0.0]) for e in E]
    s.kw = np.full(len(E), s.L[0] * s.L[1] * dE / (2 * pi))
    nx, ny, nz = s.shape
    Gflat = s.Gvec.reshape(-1, 3)
    s.pw = []
    for k in s.kpts:
        kin = 0.5 * ((Gflat + k) ** 2).sum(-1)
        sel = np.nonzero(kin < s.ecut)[0]
        mm = s.m[sel]
        d = mm[:, None, :] - mm[None, :, :]
        flat = ((d[..., 0] % nx) * ny + (d[..., 1] % ny)) * nz + (d[..., 2] % nz)
        s.pw.append(dict(idx=sel, kin=kin[sel], diff=flat))


def default_ecut(rs):
    return max(3.0, 48.0 / rs ** 2)


def lk_system(rs, n_lambda, vac_lambda=2.0, h=None, ecut=None, kT_frac=0.02):
    kF = (9 * pi / 4) ** (1 / 3) / rs
    lamF, EF = 2 * pi / kF, kF ** 2 / 2
    ecut = default_ecut(rs) if ecut is None else ecut
    h = 0.6 * np.sqrt(3.0 / ecut) if h is None else h
    q_max = np.sqrt(2 * (1.3 * EF + 20 * kT_frac * EF))
    Lp = 0.95 * 2 * pi / (np.sqrt(2 * ecut) + q_max)
    Lz = (n_lambda + 2 * vac_lambda) * lamF
    nz = int(np.ceil(Lz / h))
    df = Lz / (2 * nz)
    z1 = (np.floor(vac_lambda * lamF / df) + 0.5) * df
    z2 = z1 + round(n_lambda * lamF / df) * df
    s = System((Lp, Lp, Lz), jellium=[(z1, z2, rs)], h=h, ecut=ecut, kmesh=(1, 1), kT=kT_frac * EF)
    assert s.shape[2] == nz
    radial_kpoints(s, e_max=1.3 * EF + 20 * s.kT, dE=s.kT / 4)
    return s, dict(rs=rs, kF=kF, lamF=lamF, EF=EF, z1=z1, z2=z2, nbar=3 / (4 * pi * rs ** 3))


def fourier_eval(f, L, z):
    n = len(f)
    F = np.fft.rfft(f) / n
    m = np.arange(len(F))
    w = np.where((m == 0) | ((n % 2 == 0) & (m == n // 2)), 1.0, 2.0)
    ph = 2j * pi * np.outer(z, m) / L
    return (np.exp(ph) * (w * F)).real.sum(1)


def run(rs, n_lambda, **kw):
    saved = pwdft.lda_vxc
    pwdft.lda_vxc = wigner_vxc
    try:
        return _run(rs, n_lambda, **kw)
    finally:
        pwdft.lda_vxc = saved


def _run(rs, n_lambda, **kw):
    s, p = lk_system(rs, n_lambda, **kw)
    t = time.time()
    tol = 1e-7 * p["nbar"] * np.sqrt(s.vol)
    r = scf(s, HandOver(Kerker(0.5), LDOSPrecond()), tol=tol, maxiter=200)
    assert r["converged"], f"rs={rs} n_lambda={n_lambda}: SCF did not converge"
    rho = r["rho"]
    rho_out, _, mu, eps = ks_map(s, rho, return_eps=True)
    rp = torch.as_tensor(s.rho_plus)
    phi = s.hartree(rho - rp).numpy()
    v = phi + wigner_vxc(rho.numpy())
    n = rho_out.numpy()
    dV, A = s.dV, s.L[0] * s.L[1]

    band = sum(2 * w * (e * pwdft.expit(-(e - mu) / s.kT)).sum() for e, w in zip(eps, s.kw))
    ent = 0.0
    for e, w in zip(eps, s.kw):
        f = np.clip(pwdft.expit(-(e - mu) / s.kT), 1e-300, 1 - 1e-16)
        ent -= 2 * w * (f * np.log(f) + (1 - f) * np.log1p(-f)).sum()
    Ts = band - (v * n).sum() * dV - s.kT * ent / 2
    phi_out = s.hartree(rho_out - rp).numpy()
    Ees = 0.5 * (phi_out * (n - s.rho_plus)).sum() * dV
    Ex, Ec = (eps_x(n) * n).sum() * dV, (eps_c(n) * n).sum() * dV
    N, nb = s.n_elec, p["nbar"]
    sig = {k: val / (2 * A) * HA_PER_BOHR2_IN_ERG_PER_CM2 for k, val in
           dict(s=Ts - N * 0.3 * p["kF"] ** 2, x=Ex - N * eps_x(nb), c=Ec - N * eps_c(nb), es=Ees).items()}
    sig["u"] = sum(sig.values())

    x = table1(int(rs))[0] if float(rs).is_integer() else np.linspace(-1.2, 1.0, 45)
    prof = {}
    for side, z in (("right", p["z2"] + x * p["lamF"]), ("left", p["z1"] - x * p["lamF"])):
        prof[side] = dict(n=(fourier_eval(n.mean((0, 1)), s.L[2], z) / nb).tolist(),
                          veff=(fourier_eval(v.mean((0, 1)), s.L[2], z) - mu).tolist(),
                          phi=(fourier_eval(phi.mean((0, 1)), s.L[2], z) - mu).tolist())
        for k in ("veff", "phi"):
            prof[side][k] = (np.array(prof[side][k]) / p["EF"]).tolist()
    zc = 0.5 * (p["z1"] + p["z2"])
    mid = dict(n=float(fourier_eval(n.mean((0, 1)), s.L[2], [zc])[0] / nb),
               veff=float((fourier_eval(v.mean((0, 1)), s.L[2], [zc])[0] - mu) / p["EF"]))
    charge = float((n.sum() * dV - N) / N)
    return dict(rs=rs, n_lambda=n_lambda, variant=kw, settings=dict(h=s.h, ecut=s.ecut, Lp=float(s.L[0]), Lz=float(s.L[2]), nz=s.shape[2],
                n_k=len(s.kpts), kT=s.kT, n_elec=N), iters=r["iters"], time=time.time() - t, x=x.tolist(),
                profile=prof, sigma=sig, middle=mid, charge_error=charge, mu_over_EF=float(mu / p["EF"]))


if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    out_path = os.path.join(HERE, "results", "lang_kohn.json")
    jobs = [(rs, nl, {}) for rs in (2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0) for nl in (4, 6, 8)]
    jobs += [(rs, 6, dict(ecut=2 * default_ecut(rs))) for rs in (2.0, 4.0, 6.0)]
    jobs += [(rs, 6, dict(kT_frac=0.01)) for rs in (2.0, 4.0, 6.0)]
    jobs += [(rs, 6, dict(vac_lambda=3.0)) for rs in (2.0, 6.0)]
    results = []
    for rs, nl, kw in jobs:
        res = run(rs, nl, **kw)
        results.append(res)
        json.dump(results, open(out_path, "w"))
        ref = TABLE2.get(rs)
        print(f"rs={rs} slab={nl} lamF {kw or ''}: {res['iters']} SCF iters, {res['time']:.0f}s, sigma_u = "
              f"{res['sigma']['u']:.1f} (LK {ref[4] if ref else '-'}) erg/cm2, middle n/nbar = "
              f"{res['middle']['n']:.4f}, charge error {res['charge_error']:.1e}", flush=True)
