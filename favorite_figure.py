"""
Table 5/6 figure: dQ/dsigma_hat vs alpha energy.
Three series on a shared energy axis:
  - Alphanso analytic  (line)
  - Alphanso CD        (markers, relative step)
  - SOURCES4C          (line, from a file you assemble)
"""

import matplotlib.pyplot as plt
import numpy as np

from test_compare_S4D import EMAX, EMIN, RHO, build_binned, sens_of, yield_total

Z = 94239  # 94239 -> Table 5, 94240 -> Table 6
UNIT = RHO  # RHO -> n/cm^3/s per barn (match Favorite)
# use 1.0 for n/s/g per barn (Alphanso-native)
S4C_FILE = "s4c_pu239_dqdsig.txt"  # 2 cols: energy[MeV]  dQ/dsig  (SAME units as UNIT)

# --- series 1: Alphanso analytic (the 101-node grid derivative) ---
E_a, dQ_a = sens_of(Z)
E_a = np.asarray(E_a)
dQ_a = np.asarray(dQ_a) * UNIT

# --- series 2: Alphanso central difference at a subset of nodes ---
sp, t, energies = build_binned(Z)
keys = sorted(t["binned"].keys())
nz = np.where(np.abs(dQ_a) > 1e-12)[0]
pts = nz[::5]  # every 5th nonzero node
E_cd, dQ_cd = [], []
for p in pts:
    k = keys[p]
    base = t["binned"][k]
    d = min(0.010, 0.1 * base) if base > 0 else 0.010  # relative step, stays >0
    t["binned"][k] = base + d
    Qp = yield_total(sp, t, energies)
    t["binned"][k] = base - d
    Qm = yield_total(sp, t, energies)
    t["binned"][k] = base
    E_cd.append(k)
    dQ_cd.append((Qp - Qm) / (2 * d) * UNIT)
E_cd = np.array(E_cd)
dQ_cd = np.array(dQ_cd)

# --- series 3: SOURCES4C, from your assembled file ---
s = np.loadtxt(S4C_FILE)
print(s[0], s[5], s[-1])
E_s, dQ_s = s[:, 0], s[:, 1]

# --- plot: overlay + residual ---
fig, (ax, axr) = plt.subplots(
    2, 1, sharex=True, figsize=(6.5, 5.2), gridspec_kw={"height_ratios": [3, 1]}
)
ax.plot(E_a, dQ_a, "-", color="C0", lw=1.6, label="Alphanso analytic")
ax.plot(E_cd, dQ_cd, "o", color="C1", mfc="none", ms=5, label="Alphanso CD")
ax.plot(E_s, dQ_s, "-", color="C2", lw=1.6, label="SOURCES4C")
ax.set_ylabel(r"$\partial Q/\partial\hat{\sigma}$  [n cm$^{-3}$s$^{-1}$ barn$^{-1}$]")
ax.set_xlim(EMIN, EMAX)
ax.legend(frameon=False)

# residual: CD vs analytic (same grid, interp is exact)
dQ_a_at_cd = np.interp(E_cd, E_a, dQ_a)
rel = 100 * (dQ_cd - dQ_a_at_cd) / dQ_a_at_cd
axr.axhspan(-0.01, 0.01, color="0.8", alpha=0.6)
axr.plot(E_cd, rel, "o", color="C1", mfc="none", ms=5)
axr.set_ylabel("CD - analytic [%]")
axr.set_xlabel(r"$\alpha$ energy [MeV]")

plt.tight_layout()
plt.savefig("favorite_fig.png", dpi=350)
print("wrote favorite_fig.png")
