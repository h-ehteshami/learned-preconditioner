"""Compute the GPAW reference data in tests/gpaw_ref (needs environment_gpaw.yml)."""

import os
import sys
import time

import numpy as np
from ase import Atoms
from ase.units import Bohr, Ha
from gpaw import GPAW, PW
from gpaw.external import ExternalPotential
from gpaw.jellium import Jellium, JelliumSlab

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jellium_cases import CASES

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "gpaw_ref")
KT = 0.03


def periodic_gaussian(gd, L, R, sig):
    r = gd.get_grid_point_coordinates().transpose((1, 2, 3, 0))
    out = np.zeros(r.shape[:3])
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            for k in (-1, 0, 1):
                d = r - (np.asarray(R) + np.array([i, j, k]) * L)
                out += np.exp(-(d ** 2).sum(-1) / (2 * sig ** 2))
    return out


class Background(Jellium):
    def __init__(self, L, jellium, ions):
        self.L, self.jel, self.ions = np.asarray(L), jellium, ions
        self.slab_charges = [3 / (4 * np.pi * rs ** 3) * L[0] * L[1] * (z2 - z1) for z1, z2, rs in jellium]
        super().__init__(sum(self.slab_charges) + sum(Z for _, Z, _, _ in ions))

    def get_mask(self):
        n = self.gd.zeros()
        for (z1, z2, _), q in zip(self.jel, self.slab_charges):
            slab = JelliumSlab(q, z1 * Bohr, z2 * Bohr)
            slab.set_grid_descriptor(self.gd)
            n += slab.mask_g * q / slab.volume
        for R, Z, sig, _ in self.ions:
            n += Z / (2 * np.pi * sig ** 2) ** 1.5 * periodic_gaussian(self.gd, self.L, R, sig)
        return n


class GaussianWells(ExternalPotential):
    def __init__(self, L, ions):
        self.L, self.ions = np.asarray(L), ions

    def calculate_potential(self, gd):
        self.vext_g = gd.zeros()
        for R, _, sig, V0 in self.ions:
            self.vext_g -= V0 * periodic_gaussian(gd, self.L, R, sig)

    def todict(self):
        return {"name": "GaussianWells"}


def run(name, ecut, h):
    c = CASES[name]
    L = np.asarray(c["L"])
    shape = tuple(int(np.ceil(l / h)) for l in L)
    if not c["jellium"] and not c["ions"]:
        return dict(skipped="empty cell: no electrons, nothing for GPAW to solve")
    jel = c["jellium"]
    if len(jel) == 1 and not c["ions"] and jel[0][0] == 0.0 and jel[0][1] == L[2]:
        n0 = 3 / (4 * np.pi * jel[0][2] ** 3)
        bg = Jellium(n0 * L.prod())
    elif len(jel) == 1 and not c["ions"]:
        z1, z2, rs = jel[0]
        bg = JelliumSlab(3 / (4 * np.pi * rs ** 3) * L[0] * L[1] * (z2 - z1), z1 * Bohr, z2 * Bohr)
    else:
        bg = Background(L, jel, c["ions"])
    ne = bg.charge
    kw = dict(mode=PW(ecut * Ha), gpts=shape, kpts={"size": (3, 3, 1)}, xc="LDA_X+LDA_C_CHACHIYO",
              occupations={"name": "fermi-dirac", "width": KT * Ha}, background_charge=bg,
              nbands=int(np.ceil(ne / 2)) + 12, eigensolver="cg", convergence={"density": 1e-8, "eigenstates": 1e-10},
              maxiter=500, txt=os.path.join(OUT, f"{name}_ecut{ecut:g}.txt"))
    if c["ions"]:
        kw["external"] = GaussianWells(L, c["ions"])
    atoms = Atoms(cell=L * Bohr, pbc=True)
    atoms.calc = GPAW(**kw)
    t = time.time()
    atoms.get_potential_energy()
    calc = atoms.calc
    rho = calc.get_pseudo_density() * Bohr ** 3
    nk = len(calc.get_ibz_k_points())
    eps = [calc.get_eigenvalues(kpt=k) / Ha for k in range(nk)]
    return dict(rho=rho, mu=calc.get_fermi_level() / Ha, ne=ne, eps=np.array(eps, dtype=object),
                kpts=calc.get_ibz_k_points(), wk=calc.get_k_point_weights(), shape=np.array(shape),
                time=time.time() - t, iters=calc.get_number_of_iterations(),
                rho_plus_fine=bg.mask_g * (bg.charge / bg.volume))


if __name__ == "__main__":
    ecut, h = float(sys.argv[1]), float(sys.argv[2])
    names = sys.argv[3:] or list(CASES)
    os.makedirs(OUT, exist_ok=True)
    for name in names:
        r = run(name, ecut, h)
        np.savez(os.path.join(OUT, f"{name}_ecut{ecut:g}.npz"), **{k: v for k, v in r.items()}, allow_pickle=True)
        print(name, "skipped: " + r["skipped"] if "skipped" in r else
              f"mu = {r['mu']:.6f} Ha, N = {r['rho'].sum() * np.prod(CASES[name]['L']) / r['rho'].size:.6f}"
              f" (expected {r['ne']:.6f}), {r['time']:.0f} s", flush=True)
