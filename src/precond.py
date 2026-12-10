"""Kerker, LDOS and learned preconditioners and the network that predicts the learned fields."""

from math import pi

import torch
import torch.nn as nn
import torch.nn.functional as F
import re

_D3 = (-3, -2, -1)


def half(M, n):
    return M[..., : n // 2 + 1] if M.shape[-1] == n else M


def spectral(v, M):
    return torch.fft.irfftn(half(M, v.shape[-1]) * torch.fft.rfftn(v, dim=_D3), s=v.shape[-3:], dim=_D3)


def apply_K(v, K):
    return spectral(v, K)


def kdot(u, v, K):
    return (u * apply_K(v, K)).sum()


def pcg_K(apply_S, b, K, c, n_iter=40, tol=1e-4):
    shape = b.shape
    Kh = half(K, shape[-1])
    mults = torch.stack([1.0 / (1.0 + c * Kh), Kh / (1.0 + c * Kh)])

    def precond(r):
        zz = torch.fft.irfftn(mults * torch.fft.rfftn(r, dim=_D3), s=shape, dim=_D3)
        return zz[0], zz[1]

    x = torch.zeros_like(b)
    r = b.clone()
    z, Kz = precond(r)
    p, Kp = z, Kz
    rz = (r * Kz).sum()
    rz0 = rz
    for _ in range(n_iter):
        Mp = p + apply_S(Kp)
        alpha = rz / ((Kp * Mp).sum() + 1e-300)
        x = x + alpha * p
        r = r - alpha * Mp
        z, Kz = precond(r)
        rz_new = (r * Kz).sum()
        if tol > 0 and rz_new.abs() < tol ** 2 * rz0.abs():
            break
        beta = rz_new / (rz + 1e-300)
        p, Kp = z + beta * p, Kz + beta * Kp
        rz = rz_new
    return x


def S_local(D):
    Dsum = D.sum() + 1e-300
    return lambda v: D * v - D * (D * v).sum() / Dsum


def deriv_G(G, shape):
    G = G.clone()
    for ax, n in enumerate(shape):
        if n % 2 == 0:
            idx = [slice(None)] * 3
            idx[ax] = n // 2
            G[tuple(idx) + (ax,)] = 0.0
    return G


def S_aniso(A, G):
    shape = A.shape[:3]
    iG = 1j * G[..., : shape[-1] // 2 + 1, :].permute(3, 0, 1, 2)
    Ac = A.permute(3, 4, 0, 1, 2)

    def apply(v):
        grad = torch.fft.irfftn(iG * torch.fft.rfftn(v, dim=_D3), s=shape, dim=_D3)
        flux = (Ac * grad.unsqueeze(0)).sum(1)
        return -torch.fft.irfftn((iG * torch.fft.rfftn(flux, dim=_D3)).sum(0), s=shape, dim=_D3)
    return apply


class SimpleMixing:
    def __init__(self, alpha=0.1):
        self.alpha = alpha

    def __call__(self, R, state):
        return self.alpha * R


class Kerker:
    def __init__(self, k0=0.8):
        self.k0 = k0

    def __call__(self, R, state):
        G2 = state["sys"].G2t
        return spectral(R, G2 / (G2 + self.k0 ** 2))


class LDOSPrecond:
    def __init__(self, n_iter=60, tol=1e-4):
        self.n_iter, self.tol = n_iter, tol

    def __call__(self, R, state):
        sys, L = state["sys"], state["ldos"].to(R.dtype)
        return pcg_K(S_local(L), R, sys.K, c=float(L.mean()), n_iter=self.n_iter, tol=self.tol)


def features(rho, ldos):
    return torch.stack([torch.log10(rho.clamp_min(0) + 1e-6) / 3 + 1,
                        torch.log10(ldos.clamp_min(0) + 1e-6) / 3 + 1])


class SepBlock(nn.Module):
    def __init__(self, cin, c, d):
        super().__init__()
        self.xy = nn.Conv2d(cin, c, 3, padding=1, padding_mode="circular")
        self.z = nn.Conv1d(c, c, 3, padding=d, dilation=d, padding_mode="circular")

    def forward(self, x):
        _, nx, ny, nz = x.shape
        y = F.silu(self.xy(x.permute(3, 0, 1, 2)))
        c = y.shape[1]
        y = F.silu(self.z(y.permute(2, 3, 1, 0).reshape(nx * ny, c, nz)))
        return y.reshape(nx, ny, c, nz).permute(2, 0, 1, 3)


class PrecondNet(nn.Module):
    MODES = ("full", "a_only", "A_only", "iso")

    def __init__(self, ch=24, dilations=(1, 2, 4, 8, 16, 1), mode="full"):
        super().__init__()
        assert mode in self.MODES
        self.mode = mode
        self.body = nn.Sequential(*[SepBlock(2 if i == 0 else ch, ch, d) for i, d in enumerate(dilations)])
        self.out = nn.Linear(ch, 7)
        nn.init.zeros_(self.out.weight)
        with torch.no_grad():
            self.out.bias.copy_(torch.tensor([0.0, -6, -6, -6, 0, 0, 0]))
        self.float()

    def forward(self, rho, ldos):
        h = self.body(features(rho, ldos).float())
        y = self.out(h.permute(1, 2, 3, 0)).permute(3, 0, 1, 2).to(rho.dtype)
        a = y[0].clamp(-6, 6) if self.mode != "A_only" else torch.zeros_like(y[0])
        if self.mode == "a_only":
            return a, None
        diag = F.softplus(y[1:4])
        if self.mode == "iso":
            return a, (diag[0] ** 2)[..., None, None] * torch.eye(3, dtype=rho.dtype)
        off = 0.1 * y[4:7]
        Lc = torch.zeros(*rho.shape, 3, 3, dtype=rho.dtype)
        Lc[..., 0, 0], Lc[..., 1, 1], Lc[..., 2, 2] = diag[0], diag[1], diag[2]
        Lc[..., 1, 0], Lc[..., 2, 0], Lc[..., 2, 1] = off[0], off[1], off[2]
        A = Lc @ Lc.transpose(-1, -2)
        return a, A


def hp_config(tag):
    m = re.match(r"hp_c(\d+)_d(\d+)_lr([0-9.e-]+)_s\d+$", tag)
    ch, depth, lr = (int(m[1]), int(m[2]), float(m[3])) if m else (24, 6, 1e-3)
    return dict(ch=ch, dilations=tuple(min(2 ** i, 16) for i in range(depth - 1)) + (1,), lr=lr)


class LearnedPrecond:
    def __init__(self, net, n_iter=40, tol=1e-4):
        self.net, self.n_iter, self.tol = net, n_iter, tol

    def apply(self, R, rho, ldos, sys, n_iter=None, tol=None):
        a, A = self.net(rho, ldos)
        D = ldos.to(R.dtype) * torch.exp(a)
        if not hasattr(sys, "Gd"):
            sys.Gd = deriv_G(sys.Gt, sys.shape)
        SD = S_local(D)
        SA = S_aniso(A, sys.Gd) if A is not None else (lambda kv: 0.0)
        return pcg_K(lambda kv: SD(kv) + SA(kv), R, sys.K, c=float(D.mean().detach()), n_iter=n_iter or self.n_iter,
                     tol=self.tol if tol is None else tol)

    @torch.no_grad()
    def __call__(self, R, state):
        return self.apply(R, state["rho"], state["ldos"], state["sys"])
