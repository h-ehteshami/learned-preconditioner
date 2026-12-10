"""Kerker-to-LDOS hand-over for a poor starting density."""

import torch


class HandOver:
    def __init__(self, early, late, n_max=10, ldos_tol=0.1):
        self.early, self.late, self.n_max, self.ldos_tol = early, late, n_max, ldos_tol
        self.it, self.switched_at, self.prev, self.dL = 0, None, None, []

    def __call__(self, R, state):
        self.it += 1
        L = state["ldos"]
        if self.prev is not None:
            self.dL.append(float((L - self.prev).abs().sum() / L.abs().sum().clamp_min(1e-30)))
        self.prev = L.clone()
        if self.switched_at is None and (self.it > self.n_max or (self.dL and self.dL[-1] < self.ldos_tol)):
            self.switched_at = self.it
        return (self.early if self.switched_at is None else self.late)(R, state)
