import logging

import numpy as np

logger = logging.getLogger(__name__)


# (Eq. 26): dQ/dsigma on the computational grid
def link1_grid(grid):
    nw = grid["node_weight"]  # 0.5*(w[s-1]+w[s]) per node
    sp = grid["sp_edge"]
    out = np.zeros_like(nw)
    np.divide(nw * 1e-24, sp, out=out, where=sp > 1e-30)
    return out


# (Eq 38 analog): dQ/d(eps_composite) at grid nodes.
# Same node_weight as link1_grid; integrand derivative is -sigma/eps^2.
def link1_sp_grid(grid):
    nw = grid["node_weight"]
    sp = grid["sp_edge"]
    cs = grid["cs_edge"]  # already cm^2, no 1e-24 here
    out = np.zeros_like(nw)
    np.divide(-nw * cs, sp * sp, out=out, where=sp > 1e-30)
    return out


# generalize the collapse to either table (backwards compatible)
def link3_collapse(grid, dQ_grid, table="cs"):
    ee = grid["ee_cs"] if table == "cs" else grid["ee_sp"]
    ref = grid["cx_cs"] if table == "cs" else grid["sp_vals"]
    out = np.zeros_like(ref)
    E = grid["e_grid"]
    inside = (E >= ee[0]) & (E <= ee[-1])
    Em, g1 = E[inside], dQ_grid[inside]
    p = np.clip(np.searchsorted(ee, Em, "right") - 1, 0, len(ee) - 2)
    d = ee[p + 1] - ee[p]
    np.add.at(out, p, g1 * (ee[p + 1] - Em) / d)
    np.add.at(out, p + 1, g1 * (Em - ee[p]) / d)
    return out


S4C_TO_PHYS = 1e-21  # matches get_sources_stopping_power: dcx/1e15/1e6


# Favorite Eqs 68-72. E in MeV, c = array-like, c[0..4] = c1..c5 (raw tape2 units).
# Returns (len(E), 5) in tape2 stopping units, eV/(1e15 atoms/cm^2).
# Divide by 1e21 to get MeV cm^2 per c-unit (matches parser's dcx/1e15/1e6).
def deps_dc_electronic(E, c):
    E = np.asarray(E, dtype=float)
    c1, c2, c3, c4, c5 = c[:5]
    slow = c1 * (1e3 * E) ** c2
    arg = 1.0 + c4 / E + c5 * E
    shigh = (c3 / E) * np.log(arg)
    eps = slow * shigh / (slow + shigh)
    d = np.empty((E.size, 5))
    d[:, 0] = eps**2 / (slow * c1)  # Eq 68
    d[:, 1] = eps**2 / slow * np.log(1e3 * E)  # Eq 69
    d[:, 2] = eps**2 / (shigh * c3)  # Eq 70
    d[:, 3] = eps**2 / shigh**2 * (c3 / E**2) / arg  # Eq 71
    d[:, 4] = eps**2 / shigh**2 * c3 / arg  # Eq 72
    d[(E <= 0) | (E > 30.0)] = 0.0  # Eqs 73-76 branch: zero here
    return d
