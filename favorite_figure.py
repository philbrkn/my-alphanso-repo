"""
Table 5/6 figure: dQ/dsigma_hat vs alpha energy.
Three series on a shared energy axis:
  - Alphanso analytic  (line)
  - Alphanso CD        (markers, relative step)
  - SOURCES4C          (line, from a file you assemble)
"""

import matplotlib.pyplot as plt
import numpy as np

from test_compare_S4D import RHO, build_binned, sens_of, yield_total

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "lines.linewidth": 1.2,
        "axes.linewidth": 0.8,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "xtick.minor.size": 2.0,
        "ytick.minor.size": 2.0,
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "mathtext.fontset": "custom",
        "mathtext.rm": "serif",
        "mathtext.it": "serif:italic",
        "mathtext.bf": "serif:bold",
        "figure.dpi": 300,
    }
)
ENDF_COLOR = "#2E5090"
TENDL_COLOR = "#C1403D"

Z = 94239  # 94239 -> Table 5, 94240 -> Table 6
UNIT = RHO  # RHO -> n/cm^3/s per barn (match Favorite)
# use 1.0 for n/s/g per barn (Alphanso-native)
S4C_FILE = "s4c_pu239_dqdsig.txt"  # 2 cols: energy[MeV]  dQ/dsig  (SAME units as UNIT)

# --- series 1: Alphanso analytic (the 101-node grid derivative) ---
E_a, dQ_a = sens_of(Z)
E_a = np.asarray(E_a)
dQ_a = np.asarray(dQ_a) * UNIT

# --- series 3: SOURCES4C, from your assembled file ---
s = np.loadtxt(S4C_FILE)
print(s[0], s[5], s[-1])
E_s, dQ_s = s[:, 0], s[:, 1]

# --- series 2: Alphanso central difference at a subset of nodes ---
sp, t, energies = build_binned(Z)
keys = sorted(t["binned"].keys())
# nz = np.where(np.abs(dQ_a) > 1e-12)[0]
# pts = nz[::5]  # every 5th nonzero node
cutoff = E_s[-1]
valid_idx = np.where((np.abs(dQ_a) > 1e-12) & (E_a <= cutoff))[0]
pts = list(valid_idx[:-1:5])
pts.append(valid_idx[-1])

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


# --- plot: overlay + residual ---
# fig, (ax, axr) = plt.subplots(2, 1, sharex=True, figsize=(5, 3.5))
fig, ax = plt.subplots(1, 1, sharex=True, figsize=(5, 3.5))
ax.set_ylabel(r"$\partial Q/\partial\hat{\sigma}$  [n cm$^{-3}$s$^{-1}$ barn$^{-1}$]")
ax.set_xlabel(r"$\alpha$ energy [MeV]")

# ax.plot(E_a, dQ_a, "-", color=ENDF_COLOR, lw=1.6, label="ALPHANSO analytic")
# ax.plot(E_cd, dQ_cd, "o", color="black", mfc="none", ms=5, label="ALPHANSO CD")
# ax.plot(E_s, dQ_s, "--", color=TENDL_COLOR, lw=1.6, label="SOURCES4D")

cutoff = E_s[-1]
mask = E_a <= cutoff
# Interpolate the exact endpoint value at 5.1566 so the line completes cleanly
E_a_plot = np.append(E_a[mask], cutoff)
dQ_a_plot = np.append(dQ_a[mask], np.interp(cutoff, E_a, dQ_a))
# Plot both to the exact same physical endpoint
ax.plot(E_a_plot, dQ_a_plot, "-", color=ENDF_COLOR, lw=1.6, label="ALPHANSO analytic")
ax.plot(E_cd, dQ_cd, "o", color="black", mfc="none", ms=5, label="ALPHANSO CD")
ax.plot(E_s, dQ_s, "--", color=TENDL_COLOR, lw=1.6, dashes=(4, 2.5), label="SOURCES4D")
# Set x-limits with clean breathing room past the shared endpoint
x_min = E_s[0]
x_max = cutoff
pad = (x_max - x_min) * 0.02
ax.set_xlim(x_min, x_max + pad)

ax.legend(frameon=False)

# residual: CD vs analytic (same grid, interp is exact)
# dQ_s_at_a = np.interp(E_a, E_s, dQ_a)
# rel = 100 * (dQ_a - dQ_s_at_a) / dQ_s_at_a
# E_a = E_a[np.abs(rel) < 2]
# rel = rel[np.abs(rel) < 2]
# axr.axhspan(-0.01, 0.01, color="0.8", alpha=0.6)
# axr.plot(E_a, rel, "o", color="C1", mfc="none", ms=5)
# axr.set_ylabel("analytic - SOURCES4C [%]")
# axr.set_xlabel(r"$\alpha$ energy [MeV]")

plt.tight_layout()
plt.savefig("CDvsAnalvsS4D_1plot.pdf", dpi=500)
# plt.savefig("favorite_fig.pdf", dpi=500)
print("wrote favorite_fig.png")
