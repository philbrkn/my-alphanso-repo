from pathlib import Path

import numpy as np

from alphanso.atomic_data_loader import atomic_data
from alphanso.constants import AVOGADRO_NUM
from alphanso.parsers import get_decay_spectrum
from alphanso.tendl import read_mf33_mt4
from alphanso.transport import Transport
from alphanso.uq import forward_rel_variance

o17_path = Path("~/Documents/tendl_data/alpha_s30/a-O017.tendl").expanduser()
Gcov_eV, C = read_mf33_mt4(o17_path)
edges = Gcov_eV / 1e6  # eV -> MeV, once

MATDEF = {94239: 8.42143e-1, 94240: 3.98484e-2, 8016: 1.17958e-1, 8017: 5.02911e-5}


# DONT NEED TO USE SOURCES DIR BUT WE DONT KNOW YET WHAT EXAMPLE WE DO YET
SOURCES_DIR = "/home/philip/Documents/alphan-project/alphanso/sources_tapes"
TENDL_DIR = "/home/philip/Documents/TENDL-2025-GNDS"
# TENDL_DIR = "/home/philip/.local/share/alphanso/data-v1.0.0/an_xs/TENDL"


def emitter_energies(zaid):
    wt = MATDEF[zaid]
    apg = AVOGADRO_NUM / atomic_data.get_atomic_mass(zaid) * wt
    lam, spec = get_decay_spectrum(zaid, data_dir=SOURCES_DIR, decay_mode="alpha")
    return [[e, i * lam * apg] for (e, i) in spec]


ZAID_emitter = 94239
r = Transport.beam_problem_group_sensitivity(
    emitter_energies(ZAID_emitter), MATDEF, edges, an_xs_data_dir=TENDL_DIR
)

sens_obj = r["sens"][8017]  # GroupSensitivity carrying the covariance mesh
numer = sens_obj.on_mesh(edges)  # bare per-group vector (mesh asserted)
print("closure:", numer.sum() / r["Q_zaid"][8017])  # must be 1.0
print("closure total:", numer.sum() / r["Q_total"])  # must be 1.0

var, S = forward_rel_variance(sens_obj, r["Q_total"], C, edges)
print("S_tilde:", S)
print("sigma_Q/Q:", np.sqrt(var))

print("\nSYNTHETIC C")
S = numer / r["Q_total"]
n = len(S)

# 1. identity C -> var = sum of squares
var_I = forward_rel_variance(sens_obj, r["Q_total"], np.eye(n), edges)[0]
assert np.isclose(var_I, (S**2).sum()), (var_I, (S**2).sum())

# 2. all-ones C (perfect correlation, unit var) -> var = (sum S)^2
var_J = forward_rel_variance(sens_obj, r["Q_total"], np.ones((n, n)), edges)[0]
assert np.isclose(var_J, S.sum() ** 2), (var_J, S.sum() ** 2)

# 3. linearity: scale C by k -> var scales by k
k = 3.7
var_k = forward_rel_variance(sens_obj, r["Q_total"], k * np.eye(n), edges)[0]
assert np.isclose(var_k, k * var_I), (var_k, k * var_I)

print("all pass")

print("\nDIAGONAL vs PIGNI")
d = np.sqrt(np.diag(C))  # relative std per group
mid = 0.5 * (edges[:-1] + edges[1:])  # group midpoints, MeV
print("per-group rel unc:", d)

for lo, hi, tag in [
    (1.0, 5.0, "1-5 MeV (Pigni window)"),
    (edges[0], edges[-1], "full mesh"),
]:
    m = (mid >= lo) & (mid < hi)
    print(f"{tag}: flat mean = {d[m].mean():.4f}  ({m.sum()} groups)")


print("\nWHERE THE VARIANCE LIVES")
S = numer / r["Q_total"]
d = np.sqrt(np.diag(C))
contrib = (S * d) ** 2  # diagonal-only variance per group
for g in range(len(S)):
    print(
        f"g={g} [{edges[g]:.2f},{edges[g + 1]:.2f})  S={S[g]:+.4f}  d={d[g]:.3f}  diag_var={contrib[g]:.3e}"
    )
print("diag-only sigma_Q/Q:", np.sqrt(contrib.sum()))
print("full sigma_Q/Q:", np.sqrt(var))

print("\nMONTE CARLO vs SANDWICH")
S = numer / r["Q_total"]
rng = np.random.default_rng(0)
N = 200_000

# PSD-safe sampler (your C has a near-zero g=0 row; plain cholesky may choke)
w, V = np.linalg.eigh(C)
print("min eigenvalue of C:", w.min())  # want >= ~0; large negative = bad C
A = V @ np.diag(np.sqrt(np.clip(w, 0, None)))  # A @ A.T = C
delta = (A @ rng.standard_normal((len(S), N))).T  # (N, ngroups) ~ N(0, C)

q_ratio = 1.0 + delta @ S  # exact, since Q is linear in sigma
print("MC       sigma_Q/Q:", q_ratio.std(ddof=1))
print("sandwich sigma_Q/Q:", np.sqrt(var))
print("mean Q/Qbase:", q_ratio.mean(), "(want ~1.0)")
print(
    "skew:",
    (((q_ratio - q_ratio.mean()) ** 3).mean()) / q_ratio.std() ** 3,
    "(want ~0)",
)

print("\nXML vs ENDF sigma")
from alphanso.tendl import read_mf3_mt4
from alphanso.transport import get_an_xs

E_endf, xs_endf = read_mf3_mt4(o17_path)  # eV, barns
d_xml = get_an_xs(8017, TENDL_DIR)  # {MeV: barns}
E_xml = np.array(sorted(d_xml))
xs_xml = np.array([d_xml[e] for e in E_xml])

E_endf_MeV = E_endf / 1e6
idx = np.abs(E_xml[:, None] - E_endf_MeV[None, :]).argmin(
    axis=1
)  # nearest ENDF node per XML node
gap = np.abs(E_xml - E_endf_MeV[idx])  # how far the match is
same = gap < 1e-6  # nodes that truly coincide
xa = xs_xml[same]
xb = xs_endf[idx[same]]
rel = np.abs(xa - xb) / np.where(xa > 0, xa, 1)
band = (E_xml[same] >= 1.0) & (E_xml[same] <= 8.0)
print("max rel diff, 1-8 MeV:", rel[band].max())
