"""Baseline fits, test trajectories, linear-response reference and step-error statistics."""

import glob
import os
import sys

import numpy as np
import torch
from scipy.sparse.linalg import LinearOperator, gmres

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import common as C
from common import RES, ROOT, save_json
from precond import Kerker, LDOSPrecond, LearnedPrecond, S_local, kdot
from pwdft import System, ks_map, scf

N_CG = 25


def load_split(split, data_dir="data"):
    items = []
    for f in sorted(glob.glob(os.path.join(ROOT, data_dir, f"{split}_*.pt"))):
        d = torch.load(f, weights_only=False)
        sp = d["spec"]
        s = System(sp["L"], jellium=sp["jellium"], ions=sp["ions"])
        for k, x in enumerate(d["samples"]):
            items.append(dict(file=os.path.basename(f), idx=k, run=x["run"], sys=s, rho=x["rho"], R=x["R"].double(),
                              L=x["ldos"].double(), rho_star=d["rho_star"]))
    return items


def rel_err(step, it):
    e, e0 = it["rho"] + step - it["rho_star"], it["rho"] - it["rho_star"]
    return float(kdot(e, e, it["sys"].K) / kdot(e0, e0, it["sys"].K))


def step_fn(name, fit=None):
    if name == "kerker":
        return lambda it: Kerker(0.5)(it["R"], dict(sys=it["sys"]))
    if name == "ldos":
        P = LDOSPrecond(n_iter=N_CG, tol=0)
        return lambda it: P(it["R"], dict(sys=it["sys"], ldos=it["L"]))
    if name.startswith("ldos_scaled"):
        c = float(name.split("=")[1]) if "=" in name else fit["ldos_scale"]
        P = C.LDOSScaled(c, n_iter=N_CG, tol=0)
        return lambda it: P(it["R"], dict(sys=it["sys"], ldos=it["L"]))
    if name.startswith("ldos_clip"):
        eta = float(name.split("=")[1]) if "=" in name else fit["clip_eta"]
        P = C.LDOSClipped(eta, n_iter=N_CG, tol=0)
        return lambda it: P(it["R"], dict(sys=it["sys"], ldos=it["L"]))
    if name.startswith("ldos_diel"):
        e = float(name.split("=")[1]) if "=" in name else fit["eps_r"]
        P = C.LDOSDielectric(e, n_iter=N_CG, tol=0)
        return lambda it: P(it["R"], dict(sys=it["sys"], ldos=it["L"]))
    tag = name.split(":")[1]
    net = C.load_net(tag, C.MODEL_MODE[tag])
    P = LearnedPrecond(net)
    return lambda it: P.apply(it["R"], it["rho"], it["L"], it["sys"], n_iter=N_CG, tol=0)


def summarize(errs):
    e = np.asarray(errs)
    return dict(n=len(e), mean_clamped=float(np.minimum(e, 4).mean()), mean=float(e.mean()), median=float(np.median(e)),
                q25=float(np.quantile(e, 0.25)), q75=float(np.quantile(e, 0.75)), q90=float(np.quantile(e, 0.9)),
                frac_gt1=float((e > 1).mean()), frac_gt4=float((e > 4).mean()), max=float(e.max()))


@torch.no_grad()
def fit():
    train = load_split("train")
    out = {"grid": {}}
    for name in [f"ldos_scaled={c}" for c in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.85, 1.0, 1.2, 1.5)] + \
                [f"ldos_diel={e}" for e in (1.02, 1.05, 1.1, 1.2, 1.35, 1.5, 2.0, 3.0)]:
        f = step_fn(name)
        out["grid"][name] = summarize([rel_err(f(it), it) for it in train])
        print(name, out["grid"][name]["mean_clamped"], out["grid"][name]["median"], flush=True)
    best = lambda pre: min((k for k in out["grid"] if k.startswith(pre)), key=lambda k: out["grid"][k]["mean_clamped"])
    out["ldos_scale"] = float(best("ldos_scaled=").split("=")[1])
    out["eps_r"] = float(best("ldos_diel=").split("=")[1])
    out["criterion"] = "clamped mean Newton-step error on the 1501 training samples (as the training loss)"
    save_json(out, os.path.join(RES, "baselines_fit.json"))
    print("chosen", out["ldos_scale"], out["eps_r"])


@torch.no_grad()
def fitclip():
    train = load_split("train")
    path = os.path.join(RES, "baselines_fit.json")
    out = __import__("json").load(open(path))
    for eta in (1e-4, 1e-3, 1e-2, 0.03, 0.1):
        name = f"ldos_clip={eta}"
        out["grid"][name] = summarize([rel_err(step_fn(name)(it), it) for it in train])
        print(name, out["grid"][name]["mean_clamped"], out["grid"][name]["median"], flush=True)
    out["clip_eta"] = float(min((k for k in out["grid"] if k.startswith("ldos_clip=")),
                                key=lambda k: out["grid"][k]["mean_clamped"]).split("=")[1])
    save_json(out, path)
    print("chosen eta", out["clip_eta"])


def _jac(sys_, rho):
    flat = rho.numel()
    shape = rho.shape
    scale = float(rho.abs().max())

    def J(v):
        v = torch.as_tensor(v.reshape(shape))
        v = v - v.mean()
        h = 1e-4 * scale / max(float(v.abs().max()), 1e-300)
        Fp = ks_map(sys_, rho + h * v)[0]
        Fm = ks_map(sys_, rho - h * v)[0]
        return ((Fp - Fm) / (2 * h)).numpy().ravel()
    return J, flat


def newton_linear(sys_, rho_lin, R, L_pre):
    J, n = _jac(sys_, rho_lin)
    shape = R.shape
    Mp = LDOSPrecond(n_iter=3000, tol=1e-11)
    st = dict(sys=sys_, ldos=L_pre)
    M = lambda v: Mp(torch.as_tensor(v.reshape(shape)), st).numpy().ravel()
    count = [0]

    def mv(v):
        count[0] += 1
        w = M(v - v.mean())
        w = w - w.mean()
        out = w - J(w)
        return out - out.mean()
    A = LinearOperator((n, n), matvec=mv, dtype=float)
    b = (R - R.mean()).numpy().ravel()
    y, info = gmres(A, b, rtol=1e-7, restart=80, maxiter=5)
    x = M(y - y.mean())
    return torch.as_tensor((x - x.mean()).reshape(shape)), count[0], info


def _floor_job(args):
    k, it = args
    torch.set_num_threads(1)
    out = dict(file=it["file"], idx=it["idx"], run=it["run"])
    L_star = ks_map(it["sys"], it["rho_star"])[1]
    for which, rho_lin, L_pre in (("n", it["rho"], it["L"]), ("star", it["rho_star"], L_star)):
        x, nmv, info = newton_linear(it["sys"], rho_lin, it["R"], L_pre)
        out[f"err_{which}"] = rel_err(x, it)
        out[f"matvecs_{which}"] = nmv
        out[f"info_{which}"] = int(info)
    return out


def floor(nproc):
    from multiprocessing import get_context
    val = load_split("val")
    path = os.path.join(RES, "newton_floor.json")
    done = __import__("json").load(open(path)) if os.path.exists(path) else []
    have = {(r["file"], r["idx"]) for r in done}
    todo = [(k, it) for k, it in enumerate(val) if (it["file"], it["idx"]) not in have]
    with get_context("fork").Pool(nproc) as pool:
        for r in pool.imap_unordered(_floor_job, todo):
            done.append(r)
            save_json(done, path)
            print(r, flush=True)


def _traj_job(name):
    torch.set_num_threads(1)
    s = C.make_cell(name)
    r = scf(s, Kerker(0.5), tol=1e-7, maxiter=150, record=True)
    rho_star = C.converged(name)["rho"]
    samples = [dict(rho=rho, R=R, ldos=L, run="kerker") for rho, R, L in r["history"][:30]]
    p = os.path.join(RES, "test_traj", f"{name}.pt")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    torch.save(dict(cell=name, rho_star=rho_star, samples=samples), p + ".tmp")
    os.replace(p + ".tmp", p)
    return name, r["iters"], len(samples)


def testtraj(nproc):
    from multiprocessing import get_context
    todo = [c for c in C.cells("test_") if not os.path.exists(os.path.join(RES, "test_traj", f"{c}.pt"))]
    with get_context("spawn").Pool(nproc) as pool:
        for r in pool.imap_unordered(_traj_job, todo):
            print(r, flush=True)


def load_test():
    items = []
    for f in sorted(glob.glob(os.path.join(RES, "test_traj", "*.pt"))):
        d = torch.load(f, weights_only=False)
        s = C.make_cell(d["cell"])
        for k, x in enumerate(d["samples"]):
            items.append(dict(file=d["cell"], idx=k, run=x["run"], sys=s, rho=x["rho"], R=x["R"].double(),
                              L=x["ldos"].double(), rho_star=d["rho_star"]))
    return items


@torch.no_grad()
def _stats_job(name):
    torch.set_num_threads(2)
    fitp = C.fitted()
    f = step_fn(name, fitp)
    out = {}
    for split, items in (("val", load_split("val")), ("test", load_test())):
        errs = [rel_err(f(it), it) for it in items]
        out[split] = summarize(errs)
        out[split + "_per_sample"] = errs
    return name, out


def stats(nproc):
    from multiprocessing import get_context
    names = ["kerker", "ldos", "ldos_scaled", "ldos_diel", "ldos_clip"] + [f"learned:{t}" for t in C.MODEL_MODE]
    path = os.path.join(RES, "newton_stats.json")
    res = __import__("json").load(open(path)) if os.path.exists(path) else {}
    todo = [n for n in names if n not in res]
    with get_context("spawn").Pool(nproc) as pool:
        for name, out in pool.imap_unordered(_stats_job, todo):
            res[name] = out
            save_json(res, path)
            print(name, {k: (v["median"], v["mean_clamped"], v["mean"]) for k, v in out.items() if isinstance(v, dict)},
                  flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    nproc = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    {"fit": lambda: fit(), "fitclip": lambda: fitclip(), "floor": lambda: floor(nproc), "testtraj": lambda: testtraj(nproc),
     "stats": lambda: stats(nproc)}[cmd]()
