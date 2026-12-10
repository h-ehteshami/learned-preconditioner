"""Checks against GPAW and basic physics: python -m unittest tests.test_jellium."""

import json
import os
import sys
import unittest
from functools import lru_cache
from math import pi

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
sys.path.insert(0, HERE)
from handover import HandOver
from jellium_cases import CASES, SYMMETRIC
from precond import Kerker, LDOSPrecond, LearnedPrecond, PrecondNet
from pwdft import System, ks_map, scf

MODEL = os.environ.get("JELLIUM_MODEL", "gpaw")
TOL_SCF = 1e-9
RESULTS = {}

TH = dict(charge=1e-9, n_cons=1e-8, positivity=-1e-10, uniform=1e-6, gap_dos=0.02, symmetry=1e-6, vac_decay=1e-2,
          vacuum_zero=1e-12, precond_rho=1e-6, precond_mu=1e-6, bg_gpaw=1e-6,
          gpaw_rho=1e-3, gpaw_mu=1e-4, gpaw_eps=1e-4)


def record(case, group, check, value, threshold, passed, note=""):
    RESULTS.setdefault(case, {}).setdefault(group, {})[check] = dict(
        value=None if value is None else float(value), threshold=threshold, passed=bool(passed), note=note)
    return passed


def system(name, ecut=3.0, h=0.6):
    return System(**CASES[name], ecut=ecut, h=h, jellium_model=MODEL)


def expected_charge(name):
    c = CASES[name]
    Lx, Ly, _ = c["L"]
    return (sum(3 / (4 * pi * rs ** 3) * Lx * Ly * (z2 - z1) for z1, z2, rs in c["jellium"])
            + sum(Z for _, Z, _, _ in c["ions"]))


def learned():
    net = PrecondNet()
    net.load_state_dict(torch.load(os.path.join(os.path.dirname(HERE), "checkpoints", "full_s0.pt")))
    return LearnedPrecond(net.eval())


PRECONDS = {"kerker 0.5": lambda: Kerker(0.5), "ldos": LDOSPrecond, "learned": learned,
            "handover learned": lambda: HandOver(Kerker(0.5), learned(), n_max=10, ldos_tol=0.1)}


@lru_cache(maxsize=None)
def solve(name, precond="kerker 0.5", ecut=3.0, h=0.6):
    s = system(name, ecut, h)
    r = scf(s, PRECONDS[precond](), tol=TOL_SCF, maxiter=300)
    _, ldos, mu, eps = ks_map(s, r["rho"], return_eps=True)
    return s, r, ldos.numpy(), mu, eps


def restrict3d(f, shape):
    F = np.fft.fftn(f) / f.size
    idx = [np.fft.fftfreq(n, 1.0 / n).round().astype(int) for n in shape]
    for ax, n in enumerate(shape):
        if n % 2 == 0:
            sl_p = [slice(None)] * 3
            sl_m = [slice(None)] * 3
            sl_p[ax], sl_m[ax] = n // 2, -(n // 2)
            F[tuple(sl_p)] = 0.5 * (F[tuple(sl_p)] + F[tuple(sl_m)])
    return np.fft.ifftn(F[np.ix_(*idx)] * np.prod(shape)).real


def gpaw_ref(name, ecut):
    f = os.path.join(HERE, "gpaw_ref", f"{name}_ecut{ecut:g}.npz")
    if not os.path.exists(f):
        return None
    d = np.load(f, allow_pickle=True)
    return None if "skipped" in d else d


def match_eigenvalues(s, eps, ref, nbands):
    worst = 0.0
    for k_ref, e_ref in zip(ref["kpts"], ref["eps"]):
        a = np.asarray(k_ref, float)[:2]
        for k, e in zip(s.kpts, eps):
            b = k[:2] * s.L[:2] / (2 * pi)
            if any(np.allclose(((sign * a - b) + 0.5) % 1 - 0.5, 0, atol=1e-8) for sign in (1, -1)):
                n = min(nbands, len(e), len(e_ref))
                worst = max(worst, np.abs(np.asarray(e[:n]) - np.asarray(e_ref[:n], float)).max())
                break
        else:
            raise AssertionError(f"k-point {k_ref} not found")
    return worst


class Background(unittest.TestCase):
    def test_charge(self):
        for name in CASES:
            with self.subTest(case=name):
                s = system(name)
                q, q0 = s.rho_plus.sum() * s.dV, expected_charge(name)
                self.assertTrue(record(name, "background", "integral of rho_plus = intended charge",
                                       abs(q - q0), TH["charge"], abs(q - q0) < TH["charge"]))

    def test_equals_gpaw_background(self):
        for name in CASES:
            ref = gpaw_ref(name, 3)
            if ref is None:
                record(name, "background", "rho_plus = GPAW background", None, TH["bg_gpaw"], True,
                       "no GPAW run (empty cell)")
                continue
            with self.subTest(case=name):
                s = system(name)
                ours, theirs = s.rho_plus, restrict3d(ref["rho_plus_fine"], s.shape)
                err = np.abs(ours - theirs).max() / np.abs(theirs).max()
                self.assertTrue(record(name, "background", "rho_plus = GPAW background", err, TH["bg_gpaw"],
                                       err < TH["bg_gpaw"]))


class SCF(unittest.TestCase):
    def test_converges_and_conserves(self):
        for name in CASES:
            with self.subTest(case=name):
                s, r, *_ = solve(name)
                record(name, "scf", "converged (Kerker 0.5, tol 1e-9)", r["iters"], 300, r["converged"],
                       "value = iterations")
                self.assertTrue(r["converged"])
                rho = r["rho"].numpy()
                dn = abs(rho.sum() * s.dV - s.n_elec)
                self.assertTrue(record(name, "scf", "integral of rho = N_e", dn, TH["n_cons"], dn < TH["n_cons"]))
                self.assertTrue(record(name, "scf", "min rho >= 0", rho.min(), TH["positivity"],
                                       rho.min() >= TH["positivity"]))


class Physics(unittest.TestCase):
    def test_bulk_metal_uniform(self):
        s, r, *_ = solve("M")
        n0 = 3 / (4 * pi * CASES["M"]["jellium"][0][2] ** 3)
        err = np.abs(r["rho"].numpy() - n0).max() / n0
        self.assertTrue(record("M", "physics", "bulk metal: rho = n0 everywhere", err, TH["uniform"], err < TH["uniform"]))

    def test_insulators_have_no_states_at_EF(self):
        sm, rm, Lm, *_ = solve("M")
        dos_metal = Lm.sum() * sm.dV / sm.n_elec
        for name in ("I", "I+V"):
            with self.subTest(case=name):
                s, r, L, *_ = solve(name)
                ratio = L.sum() * s.dV / s.n_elec / dos_metal
                self.assertTrue(record(name, "physics", "insulator: DOS(E_F) / DOS_metal(E_F), per electron", ratio,
                                       TH["gap_dos"], ratio < TH["gap_dos"]))

    def test_insulator_gap(self):
        for name in ("I", "I+V"):
            with self.subTest(case=name):
                s, r, L, mu, eps = solve(name)
                e = np.concatenate(eps)
                gap = e[e > mu].min() - e[e < mu].max()
                self.assertTrue(record(name, "physics", "insulator: band gap around E_F (Ha)", gap, 0.1, gap > 0.1,
                                       "threshold is a lower bound"))

    def test_metals_have_states_at_EF(self):
        for name in ("M", "M+V", "M+I", "M+I+V"):
            with self.subTest(case=name):
                s, r, L, *_ = solve(name)
                dos = L.sum() * s.dV
                self.assertTrue(record(name, "physics", "metal: DOS(E_F) > 0 (states/Ha)", dos, 0.0, dos > 1.0,
                                       "threshold is a lower bound (1 state/Ha)"))

    def test_vacuum_empty(self):
        s, r, L, mu, _ = solve("V")
        rho = r["rho"].numpy()
        ok = s.n_elec == 0 and np.abs(s.rho_plus).max() == 0 and rho.max() < TH["vacuum_zero"]
        self.assertTrue(record("V", "physics", "empty cell: no charge, rho = 0", rho.max(), TH["vacuum_zero"], ok))

    def test_mirror_symmetry(self):
        for name, c in SYMMETRIC.items():
            with self.subTest(case=name):
                s, r, *_ = solve(name)
                assert abs(2 * c - s.L[2]) < 1e-12
                p = r["rho"].numpy().mean((0, 1))
                err = np.abs(p - np.roll(p[::-1], 1)).max() / p.max()
                self.assertTrue(record(name, "physics", "mirror symmetry of rho(z)", err, TH["symmetry"],
                                       err < TH["symmetry"]))

    def test_vacuum_decay(self):
        for name in ("M+V", "I+V", "M+I+V"):
            with self.subTest(case=name):
                s, r, *_ = solve(name)
                p = r["rho"].numpy().mean((0, 1))
                z = np.arange(s.shape[2]) * s.L[2] / s.shape[2]
                far = {"M+V": 0.0, "I+V": 0.0, "M+I+V": 0.5 * (30.5 + 46.0 + 2.0)}[name]
                ratio = p[np.argmin(np.abs(z - far))] / p.max()
                self.assertTrue(record(name, "physics", "vacuum: rho(mid-vacuum) / max rho", ratio, TH["vac_decay"],
                                       ratio < TH["vac_decay"]))


class Preconditioners(unittest.TestCase):
    def test_same_fixed_point(self):
        for name in CASES:
            s0, r0, _, mu0, _ = solve(name, "kerker 0.5")
            for p in ("ldos", "learned", "handover learned"):
                with self.subTest(case=name, precond=p):
                    s, r, _, mu, _ = solve(name, p)
                    record(name, "precond", f"{p}: converged (iterations)", r["iters"], 300, r["converged"])
                    scale = max(r0["rho"].abs().max().item(), 1e-30)
                    d = (r["rho"] - r0["rho"]).abs().max().item() / scale if s.n_elec > 0 else r["rho"].abs().max().item()
                    self.assertTrue(r["converged"])
                    self.assertTrue(record(name, "precond", f"{p}: rho = rho(Kerker)", d, TH["precond_rho"],
                                           d < TH["precond_rho"]))
                    dmu = abs(mu - mu0) if s.n_elec > 0 else 0.0
                    self.assertTrue(record(name, "precond", f"{p}: mu = mu(Kerker)", dmu, TH["precond_mu"],
                                           dmu < TH["precond_mu"]))
            record(name, "precond", "kerker 0.5: converged (iterations)", r0["iters"], 300, r0["converged"])


class GPAWEquivalence(unittest.TestCase):
    def check(self, ecut, h):
        for name in CASES:
            ref = gpaw_ref(name, ecut)
            tag = f"E_cut {ecut:g} Ha"
            if ref is None:
                for k, th in [("max|rho - rho_GPAW| / max rho", "gpaw_rho"), ("|mu - mu_GPAW| (Ha)", "gpaw_mu"),
                              ("max|eps - eps_GPAW| (Ha), occupied + 2", "gpaw_eps")]:
                    record(name, "gpaw", f"{tag}: {k}", None, TH[th], True, "no GPAW run (empty cell)")
                continue
            with self.subTest(case=name, ecut=ecut):
                s, r, _, mu, eps = solve(name, "kerker 0.5", ecut, h)
                self.assertEqual(tuple(ref["shape"]), s.shape)
                rho = r["rho"].numpy()
                drho = np.abs(rho - ref["rho"]).max() / ref["rho"].max()
                dmu = abs(mu - float(ref["mu"]))
                nocc = int(np.ceil(s.n_elec / 2)) + 2
                deps = match_eigenvalues(s, eps, ref, nocc)
                ok = [record(name, "gpaw", f"{tag}: max|rho - rho_GPAW| / max rho", drho, TH["gpaw_rho"],
                             drho < TH["gpaw_rho"]),
                      record(name, "gpaw", f"{tag}: |mu - mu_GPAW| (Ha)", dmu, TH["gpaw_mu"], dmu < TH["gpaw_mu"]),
                      record(name, "gpaw", f"{tag}: max|eps - eps_GPAW| (Ha), occupied + 2", deps, TH["gpaw_eps"],
                             deps < TH["gpaw_eps"])]
                self.assertTrue(all(ok))

    def test_ecut3(self):
        self.check(3.0, 0.6)

    def test_ecut6(self):
        self.check(6.0, 0.42)


def tearDownModule():
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", f"{MODEL}.json"), "w") as f:
        json.dump(dict(model=MODEL, thresholds=TH, results=RESULTS), f, indent=1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
