"""Random generator of jellium, ion-layer and vacuum cells."""

import numpy as np

from pwdft import System

LXY = 5.0


def random_system(rng, Lz_range=(40, 70), kinds=("metal_vac", "metal_ins", "metal_ins_vac", "ins_vac")):
    kind = kinds[rng.integers(len(kinds))]
    Lz = float(rng.uniform(*Lz_range))
    rs = float(rng.uniform(2.0, 4.0))
    dz = float(rng.uniform(3.5, 4.5))
    V0 = float(rng.uniform(1.2, 3.0))
    n_ins = int(rng.integers(3, 8))
    gap = 2.5

    jel, ions = [], []
    z = 2.0
    if kind != "ins_vac":
        if kind == "metal_ins":
            d_metal = Lz - (n_ins - 1) * dz - 2 * gap - 4.0
        else:
            d_metal = float(rng.uniform(8, min(22, 0.45 * Lz)))
        jel.append((z, z + d_metal, rs))
        z += d_metal
    if kind != "metal_vac":
        z += gap
        for i in range(n_ins):
            ions.append(((LXY / 2, LXY / 2, z + i * dz), 2.0, 1.0, V0))
        z += (n_ins - 1) * dz
    if kind == "ins_vac":
        jel.append((z + gap, z + gap + 6.0, rs))
    if ions and ions[-1][0][2] > Lz - 2.0:
        raise ValueError(f"ion layers reach z = {ions[-1][0][2]:.1f} > L_z - 2 = {Lz - 2:.1f}; choose another seed")
    sys = System((LXY, LXY, Lz), jellium=jel, ions=ions)
    sys.meta = dict(kind=kind, Lz=Lz, rs=rs, dz=dz, V0=V0, n_ins=n_ins if ions else 0)
    return sys
