"""Extreme eigenvalues and condition number of the preconditioned dielectric operator on the test cells."""

import os
import sys

import numpy as np
import torch
from scipy.sparse.linalg import LinearOperator, eigs

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import common as C
from common import RES, save_json
from newton import _jac
from precond import Kerker, LDOSPrecond, LearnedPrecond

PRECS = ["ldos", "ldos_diel", "learned:full_s0", "none", "kerker:0.5"]
CELLS = C.cells("test_")


def apply_P(name, s, rho, L):
    state = dict(sys=s, rho=rho, ldos=L)
    if name == "none":
        return lambda R: R
    if name.startswith("kerker"):
        k = Kerker(float(name.split(":")[1]))
        return lambda R: k(R, state)
    if name == "ldos":
        p = LDOSPrecond(n_iter=2000, tol=1e-10)
        return lambda R: p(R, state)
    if name == "ldos_diel":
        p = C.LDOSDielectric(C.fitted()["eps_r"], n_iter=2000, tol=1e-10)
        return lambda R: p(R, state)
    tag = name.split(":")[1]
    p = LearnedPrecond(C.load_net(tag, C.MODEL_MODE[tag]), n_iter=2000, tol=1e-10)
    with torch.no_grad():
        return lambda R: p.apply(R, rho, L, s)


def job(args):
    cell, prec = args
    torch.set_num_threads(1)
    s = C.make_cell(cell)
    cv = C.converged(cell)
    rho, L = cv["rho"], cv["ldos"].double()
    J, n = _jac(s, rho)
    Pinv = apply_P(prec, s, rho, L)
    shape = rho.shape
    count = [0]

    def A(v, shift=None, const=0.0):
        count[0] += 1
        m = v.mean()
        w = v - m
        y = w - J(w)
        y = y - y.mean()
        with torch.no_grad():
            z = Pinv(torch.as_tensor(y.reshape(shape))).numpy().ravel()
        z = z - z.mean() + const * m
        return z if shift is None else shift * v - z
    rng = np.random.default_rng(0)
    v0 = rng.standard_normal(n)
    v0 -= v0.mean()
    lmax = eigs(LinearOperator((n, n), matvec=lambda v: A(v, const=0.0), dtype=float), k=1, which="LR", v0=v0,
                ncv=24, tol=1e-4, maxiter=400, return_eigenvectors=False)[0]
    n1 = count[0]
    sh = float(lmax.real)
    mu = eigs(LinearOperator((n, n), matvec=lambda v: A(v, shift=sh, const=sh), dtype=float), k=1, which="LR", v0=v0,
              ncv=24, tol=1e-4, maxiter=400, return_eigenvectors=False)[0]
    lmin = sh - float(mu.real)
    return dict(cell=cell, prec=prec, Lz=float(s.L[2]), kind=s.meta["kind"], lmax=float(lmax.real),
                lmax_imag=float(lmax.imag), lmin=lmin, kappa=float(lmax.real) / lmin, matvecs=[n1, count[0] - n1])


if __name__ == "__main__":
    from multiprocessing import get_context
    import json
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    path = os.path.join(RES, "condition_fresh.json")
    done = json.load(open(path)) if os.path.exists(path) else []
    have = {(r["cell"], r["prec"]) for r in done}
    for c in CELLS:
        C.converged(c)
    todo = [(c, p) for c in CELLS for p in PRECS if (c, p) not in have]
    with get_context("spawn").Pool(nproc) as pool:
        for r in pool.imap_unordered(job, todo):
            done.append(r)
            save_json(done, path)
            print(r, flush=True)
