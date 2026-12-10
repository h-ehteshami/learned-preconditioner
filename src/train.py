"""Train the learned preconditioner on stored SCF iterates: python src/train.py [epochs] [mode] [seed] [tag] [data]."""

import glob
import os
import random
import sys
import time

import torch

from precond import Kerker, LDOSPrecond, LearnedPrecond, PrecondNet, hp_config, kdot
from pwdft import System

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N_CG = 25


def load(split, data="all"):
    items = []
    dirs = ["data"] if data == "all" else [os.path.join("data", data)]
    for dname in dirs:
        for f in sorted(glob.glob(os.path.join(ROOT, dname, f"{split}_*.pt"))):
            d = torch.load(f, weights_only=False)
            sp = d["spec"]
            sys_ = System(sp["L"], jellium=sp["jellium"], ions=sp["ions"], kT=sp.get("kT", 0.03))
            samples = d["samples"]
            for s in samples:
                items.append((sys_, s["rho"], s["R"].double(), s["ldos"].double(), d["rho_star"]))
    return items


def rel_err(step, rho, rho_star, sys_):
    err, e0 = rho + step - rho_star, rho - rho_star
    return kdot(err, err, sys_.K) / kdot(e0, e0, sys_.K)


@torch.no_grad()
def evaluate(items, fn):
    return sum(float(rel_err(fn(R, rho, L, s), rho, rs, s).clamp(max=4)) for s, rho, R, L, rs in items) / len(items)


def main(epochs=6, lr=1e-3, seed=0, mode="full", tag="full_s0", data="all"):
    torch.manual_seed(seed)
    random.seed(seed)
    train, val = load("train", data), load("val", data)
    print(f"{len(train)} train / {len(val)} val samples", flush=True)

    ldos = LDOSPrecond(n_iter=N_CG, tol=0)
    for name, fn in [("kerker k0=0.5", lambda R, rho, L, s: Kerker(0.5)(R, dict(sys=s))),
                     ("ldos", lambda R, rho, L, s: ldos(R, dict(sys=s, ldos=L)))]:
        print(f"val rel. Newton-step error, {name}: {evaluate(val, fn):.4f}", flush=True)

    hp = hp_config(tag)
    net = PrecondNet(ch=hp["ch"], dilations=hp["dilations"], mode=mode)
    lr = hp["lr"] if tag.startswith("hp_") else lr
    print(f"{sum(p.numel() for p in net.parameters())} parameters, {hp}", flush=True)
    P = LearnedPrecond(net)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * len(train))
    learned = lambda R, rho, L, s: P.apply(R, rho, L, s, n_iter=N_CG, tol=0)
    best = evaluate(val, learned)
    print(f"val, learned at init (= LDOS + tiny A): {best:.4f}", flush=True)
    os.makedirs(os.path.join(ROOT, "checkpoints"), exist_ok=True)

    for ep in range(epochs):
        random.shuffle(train)
        t0, run = time.time(), 0.0
        net.train()
        for i, (s, rho, R, L, rs) in enumerate(train):
            loss = rel_err(learned(R, rho, L, s), rho, rs, s).clamp(max=4)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            run += float(loss)
            if (i + 1) % 200 == 0:
                print(f"  ep {ep} step {i + 1}: train {run / 200:.4f} ({time.time() - t0:.0f}s)", flush=True)
                run = 0.0
        net.eval()
        v = evaluate(val, learned)
        print(f"epoch {ep}: val {v:.4f}", flush=True)
        if v < best:
            best = v
            torch.save(net.state_dict(), os.path.join(ROOT, "checkpoints", f"{tag}.pt"))
    print(f"best val {best:.4f}")


if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("TRAIN_THREADS", 8)))
    args = sys.argv[1:]
    main(epochs=int(args[0]) if args else 6, mode=args[1] if len(args) > 1 else "full",
         seed=int(args[2]) if len(args) > 2 else 0, tag=args[3] if len(args) > 3 else "full_s0",
         data=args[4] if len(args) > 4 else "all")
