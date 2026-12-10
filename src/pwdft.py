"""Plane-wave Kohn-Sham solver for layered cells and the Anderson-accelerated SCF loop."""

from dataclasses import dataclass, field
from math import pi

import numpy as np
import scipy.linalg as sla
import torch
from scipy.special import erf, expit

torch.set_default_dtype(torch.float64)
BOHR_IN_ANGSTROM = 0.5291772105638411


@dataclass
class System:
    L: tuple
    jellium: list = field(default_factory=list)
    ions: list = field(default_factory=list)
    h: float = 0.6
    ecut: float = 3.0
    kmesh: tuple = (3, 3)
    kT: float = 0.03
    jellium_model: str = "gpaw"
    edge: float = 0.7

    def __post_init__(self):
        self.L = np.asarray(self.L, float)
        self.shape = tuple(int(np.ceil(l / self.h)) for l in self.L)
        self.N = int(np.prod(self.shape))
        self.vol = float(np.prod(self.L))
        self.dV = self.vol / self.N

        m = [np.fft.fftfreq(n, 1.0 / n).round().astype(int) for n in self.shape]
        g = [2 * pi * mi / l for mi, l in zip(m, self.L)]
        self.Gvec = np.stack(np.meshgrid(*g, indexing="ij"), -1)
        self.G2 = (self.Gvec ** 2).sum(-1)
        self.m = np.stack(np.meshgrid(*m, indexing="ij"), -1).reshape(-1, 3)

        self.rho_plus = self._positive_charge()
        self.v_loc = self._ion_wells()
        self.n_elec = float(self.rho_plus.sum() * self.dV)
        self._setup_kpoints()

        G2t = torch.as_tensor(self.G2)
        self.K = torch.where(G2t > 0, 4 * pi / G2t.clamp_min(1e-30), torch.zeros_like(G2t))
        self.G2t = G2t
        self.Gt = torch.as_tensor(self.Gvec)

    def _positive_charge(self):
        nx, ny, nz = self.shape
        z = np.arange(nz) * self.L[2] / nz
        prof = np.zeros(nz)
        for z1, z2, rs in self.jellium:
            n0 = 3.0 / (4 * pi * rs ** 3)
            if self.jellium_model == "gpaw":
                if not 0.0 <= z1 < z2 <= self.L[2]:
                    raise ValueError(f"jellium slab ({z1}, {z2}) must lie inside the cell [0, {self.L[2]}] "
                                     "(no periodic wrap, as in GPAW)")
                nf = 2 * nz
                zf = np.arange(nf) * self.L[2] / nf
                shift = 1e-4 / BOHR_IN_ANGSTROM
                mask = (zf > z1 - shift) & (zf < z2 - shift)
                if not mask.any():
                    raise ValueError(f"jellium slab ({z1}, {z2}) covers no point of the fine z grid; make it thicker")
                charge = n0 * self.L[0] * self.L[1] * (z2 - z1)
                fine = mask * charge / (self.L[0] * self.L[1] * mask.sum() * self.L[2] / nf)
                prof += _fourier_restrict(fine, nz)
            elif self.jellium_model == "erf":
                for s in (-self.L[2], 0.0, self.L[2]):
                    prof += 0.5 * n0 * (erf((z - z1 - s) / self.edge) - erf((z - z2 - s) / self.edge))
            else:
                raise ValueError(f"unknown jellium_model {self.jellium_model!r}")
        rho = np.broadcast_to(prof, self.shape).copy()

        if self.ions:
            rg = np.zeros(self.shape, complex)
            for R, Z, sig, _ in self.ions:
                phase = np.exp(-1j * (self.Gvec @ np.asarray(R, float)))
                rg += Z * np.exp(-0.5 * self.G2 * sig ** 2) * phase / self.vol
            rho += np.fft.ifftn(rg).real * self.N
        return rho

    def _ion_wells(self):
        vg = np.zeros(self.shape, complex)
        for R, _, sig, V0 in self.ions:
            phase = np.exp(-1j * (self.Gvec @ np.asarray(R, float)))
            vg += -V0 * (2 * pi * sig ** 2) ** 1.5 * np.exp(-0.5 * self.G2 * sig ** 2) * phase / self.vol
        return np.fft.ifftn(vg).real * self.N

    def _setup_kpoints(self):
        n1, n2 = self.kmesh
        fold = lambda x: round((x + 0.5) % 1 - 0.5, 10)
        weights = {}
        for k in [(fold(i / n1), fold(j / n2)) for i in range(n1) for j in range(n2)]:
            mk = (fold(-k[0]), fold(-k[1]))
            key = mk if mk in weights else k
            weights[key] = weights.get(key, 0) + 1
        self.kpts = [np.array([2 * pi * a / self.L[0], 2 * pi * b / self.L[1], 0.0]) for a, b in weights]
        self.kw = np.array(list(weights.values()), float) / sum(weights.values())

        nx, ny, nz = self.shape
        Gflat = self.Gvec.reshape(-1, 3)
        self.pw = []
        for k in self.kpts:
            kin = 0.5 * ((Gflat + k) ** 2).sum(-1)
            sel = np.nonzero(kin < self.ecut)[0]
            mm = self.m[sel]
            d = mm[:, None, :] - mm[None, :, :]
            flat = ((d[..., 0] % nx) * ny + (d[..., 1] % ny)) * nz + (d[..., 2] % nz)
            self.pw.append(dict(idx=sel, kin=kin[sel], diff=flat))

    def hartree(self, rho):
        return torch.fft.ifftn(self.K * torch.fft.fftn(rho)).real

    def initial_density(self, blur=1.2):
        rg = np.fft.fftn(self.rho_plus) * np.exp(-0.5 * self.G2 * blur ** 2)
        rho = np.fft.ifftn(rg).real.clip(min=1e-10)
        return torch.as_tensor(rho * (self.n_elec / (rho.sum() * self.dV)))


def _fourier_restrict(f, n):
    F = np.fft.fft(f) / len(f)
    m = np.fft.fftfreq(n, 1.0 / n).round().astype(int)
    if n % 2 == 0:
        F[n // 2] = 0.5 * (F[n // 2] + F[-(n // 2)])
    return np.fft.ifft(F[m] * n).real


def lda_vxc(n):
    n = np.maximum(n, 1e-14)
    rs = (3 / (4 * pi * n)) ** (1 / 3)
    vx = -(3 * n / pi) ** (1 / 3)
    a, b = (np.log(2) - 1) / (2 * pi ** 2), 20.4562557
    x = 1 + b / rs + b / rs ** 2
    ec = a * np.log(x)
    dec = a * (-b / rs ** 2 - 2 * b / rs ** 3) / x
    return vx + ec - rs / 3 * dec


def ks_map(sys: System, rho: torch.Tensor, return_eps=False):
    v = sys.hartree(rho - torch.as_tensor(sys.rho_plus)).numpy() + lda_vxc(rho.numpy()) + sys.v_loc
    Vg = np.fft.fftn(v).ravel() / sys.N

    nb = int(np.ceil(sys.n_elec / 2)) + 12
    while True:
        eps, vecs = [], []
        for pw in sys.pw:
            H = Vg[pw["diff"]]
            H[np.diag_indices_from(H)] += pw["kin"]
            nbk = min(nb, len(pw["kin"]))
            e, c = sla.eigh(H, subset_by_index=[0, nbk - 1], driver="evr")
            eps.append(e)
            vecs.append(c)
        mu = _fermi_level(eps, sys.kw, sys.n_elec, sys.kT)
        if min(e[-1] for e in eps) > mu + 15 * sys.kT or nb >= min(len(p["kin"]) for p in sys.pw):
            break
        nb += 10

    rho_out = np.zeros(sys.shape)
    ldos = np.zeros(sys.shape)
    for e, c, pw, w in zip(eps, vecs, sys.pw, sys.kw):
        f = expit(-(e - mu) / sys.kT)
        df = f * (1 - f) / sys.kT
        keep = (f > 1e-12) | (df > 1e-12)
        arr = np.zeros((sys.N, keep.sum()), complex)
        arr[pw["idx"]] = c[:, keep]
        psi = np.fft.ifftn(arr.reshape(*sys.shape, -1), axes=(0, 1, 2)) * sys.N / np.sqrt(sys.vol)
        dens = np.abs(psi) ** 2
        rho_out += 2 * w * (dens @ f[keep])
        ldos += 2 * w * (dens @ df[keep])
    if return_eps:
        return torch.as_tensor(rho_out), torch.as_tensor(ldos), mu, eps
    return torch.as_tensor(rho_out), torch.as_tensor(ldos), mu


def _fermi_level(eps, kw, n_elec, kT):
    allE = np.concatenate(eps)
    lo, hi = allE.min() - 1.0, allE.max() + 1.0
    for _ in range(100):
        mu = 0.5 * (lo + hi)
        n = sum(2 * w * expit(-(e - mu) / kT).sum() for e, w in zip(eps, kw))
        lo, hi = (mu, hi) if n < n_elec else (lo, mu)
    return 0.5 * (lo + hi)


class Anderson:
    def __init__(self, depth=8, beta=0.8):
        self.depth, self.beta = depth, beta
        self.rhos, self.res = [], []

    def step(self, rho, R, precond):
        self.rhos.append(rho)
        self.res.append(R)
        self.rhos, self.res = self.rhos[-(self.depth + 1):], self.res[-(self.depth + 1):]
        rho_bar, R_bar = rho, R
        if len(self.res) > 1:
            dR = torch.stack([(a - b).ravel() for a, b in zip(self.res[1:], self.res[:-1])], 1)
            dX = torch.stack([(a - b).ravel() for a, b in zip(self.rhos[1:], self.rhos[:-1])], 1)
            A = dR.T @ dR
            reg = 1e-12 * A.diagonal().max() + 1e-300
            gamma = torch.linalg.solve(A + reg * torch.eye(len(A)), dR.T @ R.ravel())
            rho_bar = rho - (dX @ gamma).reshape(rho.shape)
            R_bar = R - (dR @ gamma).reshape(R.shape)
        return rho_bar + self.beta * precond(R_bar)


def scf(sys: System, precond, tol=1e-6, maxiter=100, beta=0.8, depth=8, record=False, rho0=None):
    rho = sys.initial_density() if rho0 is None else rho0.clone()
    mixer = Anderson(depth, beta)
    hist, norms = [], []
    for it in range(1, maxiter + 1):
        rho_out, ldos, mu = ks_map(sys, rho)
        R = rho_out - rho
        rn = float(torch.sqrt((R ** 2).sum() * sys.dV))
        norms.append(rn)
        if record:
            hist.append((rho.clone(), R.float(), ldos.float()))
        if not np.isfinite(rn):
            break
        if rn < tol:
            return dict(converged=True, iters=it, rho=rho_out, history=hist, norms=norms, mu=mu)
        state = dict(rho=rho, ldos=ldos, sys=sys)
        rho = mixer.step(rho, R, lambda r: precond(r, state))
    return dict(converged=False, iters=maxiter, rho=rho, history=hist, norms=norms, mu=None)
