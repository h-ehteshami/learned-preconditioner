"""Export the test cells and our SCF results for the DFTK comparison."""

import json
import os
import sys
from multiprocessing import get_context

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
import common as C

METHODS = ["kerker:0.5", "ldos", "ldos_diel"]


def export(name):
    torch.set_num_threads(1)
    s = C.make_cell(name)
    f = round(s.n_elec) / s.n_elec
    s.rho_plus, s.n_elec = s.rho_plus * f, float(round(s.n_elec))
    vext = -s.hartree(torch.as_tensor(s.rho_plus)).numpy() + s.v_loc
    rho0 = C.frag_density(name, "fragl")["rho"] * f
    assert abs(float(rho0.sum() * s.dV) - s.n_elec) < 1e-8 * s.n_elec
    out = dict(kind=s.meta["kind"], Lz=float(s.L[2]), scale=f, eps_r=C.fitted()["eps_r"])
    for m in METHODS:
        r = C.pwdft.scf(s, C.make_precond(m, name), tol=1e-6, maxiter=100, beta=0.8, depth=8, rho0=rho0)
        out[m] = dict(iters=r["iters"] if r["converged"] else 100, norms=r["norms"])
    r = C.pwdft.scf(s, C.make_precond("ldos", name), tol=1e-9, maxiter=200, rho0=rho0)
    assert r["converged"], name
    np.savez(os.path.join(HERE, "cells", f"{name}.npz"), L=s.L, shape=np.array(s.shape), vext=vext, rho0=rho0.numpy(),
             n_elec=s.n_elec, kT=s.kT, ecut=s.ecut, kmesh=np.array(s.kmesh), rho_ours=r["rho"].numpy())
    json.dump(out, open(os.path.join(HERE, "cells", f"ours_{name}.json"), "w"))
    return name, {m: out[m]["iters"] for m in METHODS}


if __name__ == "__main__":
    os.makedirs(os.path.join(HERE, "cells"), exist_ok=True)
    with get_context("spawn").Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as pool:
        for name, its in pool.imap_unordered(export, C.cells("test_")):
            print(name, its, flush=True)
