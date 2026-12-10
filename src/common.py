"""Cell tables, preconditioners by name, starting densities and the SCF job runner; run directly for a self-test."""

import json
import os
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import precond as P
import pwdft
from handover import HandOver
from precond import Kerker, LDOSPrecond, LearnedPrecond, PrecondNet, S_local, hp_config, pcg_K, spectral
from pwdft import scf
from systems import random_system

RES = os.path.join(ROOT, "results")
KINDS = ("metal_vac", "metal_ins", "metal_ins_vac", "ins_vac")
SHORT = {"metal_vac": "MV", "metal_ins": "MI", "metal_ins_vac": "MIV", "ins_vac": "FIV"}
LZ_IN, LZ_LONG = (40, 90), (100, 140)


def _draw(seed, Lz):
    rng = np.random.default_rng(seed)
    kind = KINDS[rng.integers(len(KINDS))]
    L = float(rng.uniform(*Lz)); rng.uniform(2.0, 4.0)
    dz = float(rng.uniform(3.5, 4.5)); rng.uniform(1.2, 3.0)
    n = int(rng.integers(3, 8)); gap, z = 2.5, 2.0
    if kind != "ins_vac":
        z += L - (n - 1) * dz - 2 * gap - 4.0 if kind == "metal_ins" else float(rng.uniform(8, min(22, 0.45 * L)))
    if kind == "metal_vac":
        return kind, True
    last = z + gap + (n - 1) * dz
    end = last + gap + 6.0 if kind == "ins_vac" else last
    return kind, (last <= L - 2.0) and (end <= L)


def _pick(start, Lz, per_kind):
    out, seed, count = [], start, {k: 0 for k in KINDS}
    while min(count.values()) < per_kind:
        kind, ok = _draw(seed, Lz)
        if ok and count[kind] < per_kind:
            out.append((kind, count[kind], seed))
            count[kind] += 1
        seed += 1
    return out


def cell_table():
    t = {}
    for kind, i, seed in _pick(7000, LZ_IN, 3):
        t[f"tune_{SHORT[kind]}_{i}"] = (seed, LZ_IN, kind)
    for kind, i, seed in _pick(8000, LZ_LONG, 1):
        t[f"tune_long_{SHORT[kind]}"] = (seed, LZ_LONG, kind)
    for kind, i, seed in _pick(5000, LZ_IN, 8):
        t[f"test_{SHORT[kind]}_{i}"] = (seed, LZ_IN, kind)
    for kind, i, seed in _pick(6000, LZ_LONG, 4):
        t[f"test_long_{SHORT[kind]}_{i}"] = (seed, LZ_LONG, kind)
    for seed in list(range(3000, 3012)) + list(range(4000, 4006)):
        Lz = LZ_IN if seed < 4000 else LZ_LONG
        t[f"orig_{seed}"] = (seed, Lz, _draw(seed, Lz)[0])
    return t


CELLS = cell_table()


def cells(prefix):
    return [n for n in CELLS if n.startswith(prefix)]


def make_cell(name):
    seed, Lz, kind = CELLS[name]
    s = random_system(np.random.default_rng(seed), Lz)
    assert s.meta["kind"] == kind
    return s


class Counter:
    calls, iters, capped = 0, 0, 0


def _pcg_counting(apply_S, b, K, c, n_iter=40, tol=1e-4):
    shape = b.shape
    Kh = P.half(K, shape[-1])
    mults = torch.stack([1.0 / (1.0 + c * Kh), Kh / (1.0 + c * Kh)])

    def pre(r):
        zz = torch.fft.irfftn(mults * torch.fft.rfftn(r, dim=P._D3), s=shape, dim=P._D3)
        return zz[0], zz[1]
    x = torch.zeros_like(b)
    r = b.clone()
    z, Kz = pre(r)
    p, Kp = z, Kz
    rz = (r * Kz).sum()
    rz0 = rz
    done = False
    for it in range(n_iter):
        Mp = p + apply_S(Kp)
        alpha = rz / ((Kp * Mp).sum() + 1e-300)
        x = x + alpha * p
        r = r - alpha * Mp
        z, Kz = pre(r)
        rz_new = (r * Kz).sum()
        if tol > 0 and rz_new.abs() < tol ** 2 * rz0.abs():
            done = True
            break
        beta = rz_new / (rz + 1e-300)
        p, Kp = z + beta * p, Kz + beta * Kp
        rz = rz_new
    Counter.calls += 1
    Counter.iters += it + 1
    Counter.capped += (tol > 0 and not done)
    return x


def install_counting_cg():
    P.pcg_K = _pcg_counting


install_counting_cg()


class ResetAnderson(pwdft.Anderson):
    RESET = False

    def step(self, rho, R, precond):
        if ResetAnderson.RESET:
            self.rhos, self.res = [], []
            ResetAnderson.RESET = False
        return super().step(rho, R, precond)


pwdft.Anderson = ResetAnderson


class HandOverReset(HandOver):
    def __call__(self, R, state):
        before = self.switched_at
        out = super().__call__(R, state)
        if before is None and self.switched_at is not None:
            ResetAnderson.RESET = True
        return out


class LDOSScaled:
    def __init__(self, c, n_iter=60, tol=1e-4):
        self.c, self.n_iter, self.tol = c, n_iter, tol

    def __call__(self, R, state):
        L = self.c * state["ldos"].to(R.dtype)
        return P.pcg_K(S_local(L), R, state["sys"].K, c=float(L.mean()), n_iter=self.n_iter, tol=self.tol)


class LDOSDielectric:
    def __init__(self, eps_r, kTF=1.0, n_iter=60, tol=1e-4):
        self.eps, self.kTF, self.n_iter, self.tol = eps_r, kTF, n_iter, tol

    def __call__(self, R, state):
        sys_, L = state["sys"], state["ldos"].to(R.dtype)
        q2 = sys_.G2t
        sq = (self.eps - 1) * q2 / (4 * np.pi * (1 + (self.eps - 1) * q2 / self.kTF ** 2))
        SL = S_local(L)
        return P.pcg_K(lambda v: SL(v) + spectral(v, sq), R, sys_.K, c=float(L.mean()), n_iter=self.n_iter, tol=self.tol)


def switch_profile(s, margin=None, width=1.0):
    nz = s.shape[2]
    z = np.arange(nz) * s.L[2] / nz
    if not s.ions:
        return np.zeros(nz)
    zi = [R[2] for R, *_ in s.ions]
    m = 0.5 * s.meta["dz"] if margin is None else margin
    from scipy.special import erf
    return np.clip(0.5 * erf((z - (min(zi) - m)) / width) - 0.5 * erf((z - (max(zi) + m)) / width), 0.0, None)


_EPS = {}


def eps_inf(V0, dz):
    if "f" not in _EPS:
        from scipy.interpolate import RegularGridInterpolator
        rows = json.load(open(os.path.join(RES, "insulator_eps.json")))["rows"]
        V, D = sorted({r["V0"] for r in rows}), sorted({r["dz"] for r in rows})
        tab = {(r["V0"], r["dz"]): r["eps_inf"] for r in rows}
        _EPS["f"] = RegularGridInterpolator((V, D), np.array([[tab[(v, d)] for d in D] for v in V]))
    return float(_EPS["f"]([[V0, dz]])[0])


class LDOSDielectricSwitched(LDOSDielectric):
    def __init__(self, eps_r, sw, kTF=1.0, n_iter=60, tol=1e-4):
        super().__init__(eps_r, kTF, n_iter, tol)
        self.sw = torch.as_tensor(np.sqrt(sw))[None, None, :]

    def __call__(self, R, state):
        sys_, L = state["sys"], state["ldos"].to(R.dtype)
        q2 = sys_.G2t
        sq = (self.eps - 1) * q2 / (4 * np.pi * (1 + (self.eps - 1) * q2 / self.kTF ** 2))
        SL, sw = S_local(L), self.sw.to(R.dtype)

        def S(v):
            d = sw * spectral(sw * v, sq)
            return SL(v) + d - d.mean()
        return P.pcg_K(S, R, sys_.K, c=float(L.mean()), n_iter=self.n_iter, tol=self.tol)


class LDOSClipped:
    def __init__(self, eta, n_iter=60, tol=1e-4):
        self.eta, self.n_iter, self.tol = eta, n_iter, tol

    def __call__(self, R, state):
        L = state["ldos"].to(R.dtype)
        L = L * (L >= self.eta * L.max())
        return P.pcg_K(S_local(L), R, state["sys"].K, c=float(L.mean()), n_iter=self.n_iter, tol=self.tol)


class OracleLDOS:
    def __init__(self, Lstar, n_iter=60, tol=1e-4):
        self.L, self.n_iter, self.tol = Lstar, n_iter, tol

    def __call__(self, R, state):
        L = self.L.to(R.dtype)
        return P.pcg_K(S_local(L), R, state["sys"].K, c=float(L.mean()), n_iter=self.n_iter, tol=self.tol)


def load_net(tag, mode):
    hp = hp_config(tag)
    net = PrecondNet(ch=hp["ch"], dilations=hp["dilations"], mode=mode)
    net.load_state_dict(torch.load(os.path.join(ROOT, "checkpoints", f"{tag}.pt")))
    return net.eval()


MODEL_MODE = {}
for s in range(5):
    MODEL_MODE[f"full_s{s}"] = "full"
    MODEL_MODE[f"aonly_s{s}"] = "a_only"
    MODEL_MODE[f"polonly_s{s}"] = "A_only"
    MODEL_MODE[f"iso_s{s}"] = "iso"
for s in range(3):
    MODEL_MODE[f"full_e8_s{s}"] = "full"
for s in range(3):
    MODEL_MODE[f"lowT_s{s}"] = "full"
HP = ["c12_d6_lr1e-3", "c48_d6_lr1e-3", "c24_d4_lr1e-3", "c24_d8_lr1e-3", "c24_d6_lr3e-4", "c24_d6_lr3e-3"]
for h in HP:
    for s in range(3):
        MODEL_MODE[f"hp_{h}_s{s}"] = "full"


def fitted():
    p = os.path.join(RES, "baselines_fit.json")
    return json.load(open(p)) if os.path.exists(p) else {}


def make_precond(spec, cell_name=None):
    if spec.endswith(":exact"):
        p = make_precond(spec[:-len(":exact")], cell_name)
        p.n_iter, p.tol = 500, 1e-8
        return p
    if spec.startswith("ho:"):
        parts = spec.split(":")
        late_spec = parts[1] if not parts[1].startswith("learned") else ":".join(parts[1:3])
        rest = parts[2:] if not parts[1].startswith("learned") else parts[3:]
        n_max, tol, reset = 10, 0.1, False
        for p in rest:
            if p.startswith("n"):
                n_max = int(p[1:])
            elif p.startswith("d"):
                tol = float(p[1:])
            elif p == "reset":
                reset = True
        cls = HandOverReset if reset else HandOver
        return cls(Kerker(0.5), make_precond(late_spec, cell_name), n_max=n_max, ldos_tol=tol)
    if spec.startswith("kerker:"):
        return Kerker(float(spec.split(":")[1]))
    if spec == "ldos":
        return LDOSPrecond()
    if spec == "ldos_scaled":
        return LDOSScaled(fitted()["ldos_scale"])
    if spec == "ldos_diel":
        return LDOSDielectric(fitted()["eps_r"])
    if spec.startswith("ldos_diel_sw"):
        c = make_cell(cell_name)
        eps = float(spec.split(":")[1]) if ":" in spec else (eps_inf(c.meta["V0"], c.meta["dz"]) if c.ions else 1.0)
        return LDOSDielectricSwitched(eps, switch_profile(c))
    if spec == "ldos_clip":
        return LDOSClipped(fitted()["clip_eta"])
    if spec == "oracle_ldos":
        return OracleLDOS(converged(cell_name)["ldos"])
    if spec.startswith("learned:"):
        parts = spec.split(":")
        tag = parts[1]
        cap = int(parts[2]) if len(parts) > 2 else 40
        return LearnedPrecond(load_net(tag, MODEL_MODE[tag]), n_iter=cap)
    raise ValueError(spec)


_CONV = {}


def converged(cell_name):
    if cell_name in _CONV:
        return _CONV[cell_name]
    p = os.path.join(RES, "converged", f"{cell_name}.pt")
    if not os.path.exists(p):
        s = make_cell(cell_name)
        r = scf(s, Kerker(0.5), tol=1e-9, maxiter=300)
        assert r["converged"], cell_name
        _, L, mu = pwdft.ks_map(s, r["rho"])
        os.makedirs(os.path.dirname(p), exist_ok=True)
        torch.save(dict(rho=r["rho"], ldos=L, mu=mu), p + ".tmp")
        os.replace(p + ".tmp", p)
    _CONV[cell_name] = torch.load(p, weights_only=False)
    return _CONV[cell_name]


FRAG_MODES = {"frag": ("frag", "kerker:0.5", 1e-7),
              "fragl": ("frag_ldos", "ldos", 1e-3)}


def frag_density(cell_name, start="frag", kT=None):
    sub, spec, tol = FRAG_MODES[start]
    sub = sub if kT is None else f"{sub}_kT{kT}"
    p = os.path.join(RES, sub, f"{cell_name}.pt")
    if not os.path.exists(p):
        s = make_cell(cell_name)
        rho, info = torch.zeros(s.shape, dtype=torch.float64), []
        for name, kw in (("jellium", dict(jellium=s.jellium)), ("ions", dict(ions=s.ions))):
            if not next(iter(kw.values())):
                continue
            f = pwdft.System(tuple(s.L), **kw, **({} if kT is None else dict(kT=kT)))
            t = time.time()
            r = scf(f, make_precond(spec, cell_name), tol=tol, maxiter=200)
            rho = rho + r["rho"]
            info.append(dict(fragment=name, iters=r["iters"], converged=r["converged"], time=time.time() - t))
        assert abs(float(rho.sum() * s.dV) - s.n_elec) < 1e-6 * s.n_elec, cell_name
        os.makedirs(os.path.dirname(p), exist_ok=True)
        torch.save(dict(rho=rho, info=info), p + ".tmp")
        os.replace(p + ".tmp", p)
    return torch.load(p, weights_only=False)


def run_job(job):
    torch.set_num_threads(int(os.environ.get("JOB_THREADS", 1)))
    Counter.calls = Counter.iters = Counter.capped = 0
    s = make_cell(job["cell"])
    if job.get("kT") is not None:
        s.kT = job["kT"]
    Pc = make_precond(job["method"], job["cell"])
    fr = frag_density(job["cell"], job["start"], job.get("kT")) if job.get("start") else None
    rho0 = fr["rho"] if fr else None
    t = time.time()
    r = scf(s, Pc, tol=job.get("tol", 1e-6), maxiter=job.get("maxiter", 100), beta=job.get("beta", 0.8),
            depth=job.get("depth", 8), rho0=rho0)
    out = dict(job, kind=s.meta["kind"], Lz=float(s.L[2]), V0=s.meta["V0"], rs=s.meta["rs"], converged=r["converged"],
               iters=r["iters"], time=time.time() - t, norms=r["norms"], cg_calls=Counter.calls, cg_iters=Counter.iters,
               cg_capped=Counter.capped, switched_at=getattr(Pc, "switched_at", None))
    if fr:
        out["frag_info"] = fr["info"]
    return out


def job_key(j):
    return "|".join(f"{k}={j[k]}" for k in sorted(j) if k in ("cell", "method", "beta", "depth", "tol", "maxiter", "start", "kT"))


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f)
    os.replace(path + ".tmp", path)


def run_suite(name, jobs, nproc):
    from multiprocessing import get_context
    path = os.path.join(RES, f"{name}.json")
    done = json.load(open(path)) if os.path.exists(path) else []
    keys = {job_key(r) for r in done}
    todo = [j for j in jobs if job_key(j) not in keys]
    print(f"{name}: {len(jobs)} jobs, {len(todo)} to run", flush=True)
    with get_context("spawn").Pool(nproc) as pool:
        for r in pool.imap_unordered(run_job, todo):
            done.append(r)
            save_json(done, path)
            print(r["cell"], r["method"], r.get("beta"), r.get("depth"), r["iters"] if r["converged"] else "X",
                  f"{r['time']:.0f}s cg {r['cg_iters']}/{r['cg_calls']} capped {r['cg_capped']}", flush=True)
    return done


def selftest():
    s = make_cell("orig_3006")
    rho = s.initial_density()
    _, L, _ = pwdft.ks_map(s, rho)
    R = pwdft.ks_map(s, rho)[0] - rho
    a = pcg_K(S_local(L), R, s.K, c=float(L.mean()), n_iter=60, tol=1e-4)
    b = _pcg_counting(S_local(L), R, s.K, c=float(L.mean()), n_iter=60, tol=1e-4)
    assert torch.allclose(a, b, rtol=0, atol=1e-14), float((a - b).abs().max())
    r1 = scf(s, LDOSPrecond(), tol=1e-6)
    print(f"selftest ok (cell 3006, LDOS: {r1['iters']} iterations; 8 in the first benchmark)")


if __name__ == "__main__":
    for n, v in CELLS.items():
        print(n, v)
    selftest()
