"""Test-bed properties: band gap, insulator LDOS fraction, k-point check, timing."""

import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import common as C
from common import RES, save_json
from precond import Kerker, LDOSPrecond
from pwdft import System, ks_map, scf

LXY = 5.0


def gap():
    torch.set_num_threads(4)
    out = []
    for dz in (3.5, 4.0, 4.5):
        for V0 in (1.2, 1.5, 2.0, 2.5, 3.0):
            n = 5
            s = System((LXY, LXY, n * dz), ions=[((LXY / 2, LXY / 2, (i + 0.5) * dz), 2.0, 1.0, V0) for i in range(n)])
            r = scf(s, Kerker(0.5), tol=1e-9, maxiter=300)
            _, _, mu, eps = ks_map(s, r["rho"], return_eps=True)
            nocc = int(round(s.n_elec / 2))
            vb = max(e[nocc - 1] for e in eps)
            cb = min(e[nocc] for e in eps)
            out.append(dict(dz=dz, V0=V0, gap=float(cb - vb), iters=r["iters"], kT=s.kT))
            print(out[-1], flush=True)
    save_json(out, os.path.join(RES, "gap.json"))


def _regions(s, z):
    met = np.zeros(len(z), bool)
    for z1, z2, _ in s.jellium:
        met |= (z > z1 + 2.0) & (z < z2 - 2.0)
    ins = np.zeros(len(z), bool)
    for (_, _, zi), *_ in s.ions:
        ins |= np.abs(z - zi) < 1.5
    for z1, z2, _ in s.jellium:
        ins &= ~((z > z1 - 3.0) & (z < z2 + 3.0))
    return met, ins


def ldosfrac():
    out = []
    for name in C.cells("orig_") + C.cells("test_"):
        s = C.make_cell(name)
        cv = C.converged(name)
        L = cv["ldos"].numpy().mean((0, 1))
        z = np.arange(s.shape[2]) * s.L[2] / s.shape[2]
        met, ins = _regions(s, z)
        rec = dict(cell=name, kind=s.meta["kind"], V0=s.meta["V0"], dos_EF=float(cv["ldos"].sum() * s.dV),
                   L_metal=float(L[met].mean()) if met.any() else None, L_ins=float(L[ins].mean()) if ins.any() else None)
        if rec["L_metal"] and rec["L_ins"] is not None:
            rec["ratio"] = rec["L_ins"] / rec["L_metal"]
        out.append(rec)
        print(rec, flush=True)
    save_json(out, os.path.join(RES, "ldosfrac.json"))


def kmesh():
    torch.set_num_threads(8)
    out = []
    for name in ("orig_3000", "orig_3005", "orig_3009", "orig_3006"):
        base = C.make_cell(name)
        ref = None
        for km in ((3, 3), (5, 5), (7, 7)):
            s = System(tuple(base.L), jellium=base.jellium, ions=base.ions, kmesh=km)
            r = scf(s, Kerker(0.5), tol=1e-9, maxiter=300)
            _, L, mu = ks_map(s, r["rho"])
            it_ldos = scf(s, LDOSPrecond(), tol=1e-6, maxiter=100)["iters"]
            rec = dict(cell=name, kmesh=list(km), dos_EF=float(L.sum() * s.dV), mu=float(mu), iters_ldos=it_ldos)
            if ref is None:
                ref = (r["rho"], L)
            else:
                rec["max_drho_rel"] = float((r["rho"] - ref[0]).abs().max() / ref[0].abs().max())
                Lz, Lz0 = L.mean((0, 1)), ref[1].mean((0, 1))
                rec["ldos_profile_l1_rel"] = float((Lz - Lz0).abs().sum() / Lz0.abs().sum())
            out.append(rec)
            print(rec, flush=True)
    save_json(out, os.path.join(RES, "kmesh.json"))


def timing():
    torch.set_num_threads(1)
    out = []
    for name in ("orig_3006", "orig_3005", "orig_4000"):
        s = C.make_cell(name)
        cv = C.converged(name)
        rho = s.initial_density()
        t = time.perf_counter(); rho_out, L, _ = ks_map(s, rho); t_ks = time.perf_counter() - t
        R = rho_out - rho
        st = dict(sys=s, rho=rho, ldos=L)
        rec = dict(cell=name, Lz=float(s.L[2]), grid=list(s.shape), t_ksmap=t_ks)
        for m in ("kerker:0.5", "ldos", "learned:full_s0"):
            P = C.make_precond(m, name)
            P(R, st)
            C.Counter.calls = C.Counter.iters = 0
            t = time.perf_counter()
            for _ in range(5):
                P(R, st)
            rec[f"t_{m}"] = (time.perf_counter() - t) / 5
            rec[f"cg_{m}"] = C.Counter.iters / max(C.Counter.calls, 1)
        net = C.load_net("full_s0", "full")
        t = time.perf_counter()
        with torch.no_grad():
            for _ in range(5):
                net(rho, L)
        rec["t_network"] = (time.perf_counter() - t) / 5
        out.append(rec)
        print(rec, flush=True)
    save_json(out, os.path.join(RES, "timing.json"))


if __name__ == "__main__":
    C.install_counting_cg()
    {"gap": gap, "ldosfrac": ldosfrac, "kmesh": kmesh, "timing": timing}[sys.argv[1]]()
