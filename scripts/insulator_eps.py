"""Electronic dielectric constant of the bulk model insulator."""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from common import RES, save_json
from precond import Kerker
from pwdft import System, ks_map, scf

LXY, NLAY, AMP, MODES = 5.0, 20, 1e-3, (1, 2, 3)


def eps_bulk(V0, dz, kT):
    s = System((LXY, LXY, NLAY * dz), ions=[((LXY / 2, LXY / 2, (i + 0.5) * dz), 2.0, 1.0, V0) for i in range(NLAY)], kT=kT)
    r0 = scf(s, Kerker(0.5), tol=3e-9, maxiter=300)
    assert r0["converged"]
    _, L, _, eps = ks_map(s, r0["rho"], return_eps=True)
    nocc = int(round(s.n_elec / 2))
    rp0 = s.rho_plus.copy()
    z = np.arange(s.shape[2]) * s.L[2] / s.shape[2]
    q = 2 * np.pi / s.L[2] * np.array(MODES)
    d = AMP * rp0.mean()
    pert = d * np.cos(np.outer(q, z)).sum(0)
    out = []
    for sg in (+1, -1):
        s.rho_plus = rp0 + sg * pert[None, None, :]
        r = scf(s, Kerker(0.5), tol=3e-9, maxiter=300, rho0=r0["rho"])
        assert r["converged"]
        out.append(r["rho"].numpy().mean((0, 1)))
    drho = (out[0] - out[1]) / 2
    ratio = np.array([2 * (drho * np.cos(qi * z)).mean() / d for qi in q])
    return dict(q=q.tolist(), eps=(1 / (1 - ratio)).tolist(), D_ldos=float(L.mean()), scf_iters=r0["iters"],
                gap=float(min(x[nocc] for x in eps) - max(x[nocc - 1] for x in eps)))


def main():
    torch.set_num_threads(int(os.environ.get("JOB_THREADS", 4)))
    rows = []
    for dz in (3.5, 4.0, 4.5):
        for V0 in (1.2, 1.6, 2.0, 2.5, 3.0):
            hot, cold = eps_bulk(V0, dz, 0.03), eps_bulk(V0, dz, 0.003)
            q2, e = np.array(hot["q"]) ** 2, np.array(cold["eps"])
            rows.append(dict(V0=V0, dz=dz, Lz=NLAY * dz, q=hot["q"], gap=hot["gap"], eps_kT003=hot["eps"],
                             eps_kT0003=cold["eps"], eps_inf=float((q2[1] * e[0] - q2[0] * e[1]) / (q2[1] - q2[0])),
                             thermal=(np.array(hot["eps"]) - e).tolist(), tf_ldos=(4 * np.pi * hot["D_ldos"] / q2).tolist(),
                             D_ldos=hot["D_ldos"], scf_iters=[hot["scf_iters"], cold["scf_iters"]]))
            print({k: np.round(v, 3).tolist() for k, v in rows[-1].items()}, flush=True)
    save_json(dict(note="eps_zz of the bulk soft-ion insulator from the SCF response to a cos(q z) background perturbation; "
                        "eps_kT0003 = interband eps(q) (no thermal carriers), eps_inf = its q -> 0 limit (linear in q^2 "
                        "from q1, q2); thermal = eps_kT003 - eps_kT0003 (paper's kT = 0.03 Ha), tf_ldos = 4 pi D_ldos / q^2 "
                        "with D_ldos = mean LDOS at E_F", n_layers=NLAY, rows=rows),
              os.path.join(RES, "insulator_eps.json"))


if __name__ == "__main__":
    main()
