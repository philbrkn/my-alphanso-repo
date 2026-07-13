import numpy as np

from alphanso.atomic_data_loader import atomic_data
from alphanso.constants import ANEUT_MASS
from alphanso.parsers import get_an_xs, get_branching_info
from alphanso.transport import Transport
from alphanso.utils import get_composite_stopping, matdef_to_zaids, rebin_xs

# ---------------- config (match your run) ----------------
matdef = {"Be-9": 1.0}
energies = [[5.0, 1.0]]  # [E_MeV, intensity] per line
nbins = np.linspace(15.0, 0.0, 101)  # must cover full range
num_alpha_groups = 15000
min_e, max_e = 1e-11, 15.0
TARGET_ZAID = 4009  # Be-9
# ---------------------------------------------------------

ebins = np.linspace(min_e, max_e, num_alpha_groups + 1)


def build_binned():
    mf, af = matdef_to_zaids(matdef)
    sp = rebin_xs(get_composite_stopping(mf, None), ebins, extrapolate=True)
    tdata = {}
    for zaid, afrac in af.items():
        an = get_an_xs(zaid, None)
        if an is None:
            continue
        q, lvl, br = get_branching_info(zaid, None)
        if not q or not lvl or not br:
            continue
        z, a = zaid // 1000, zaid % 1000
        pmass = atomic_data.get_atomic_mass((z + 2) * 1000 + (a + 3))
        tmass = atomic_data.get_atomic_mass(zaid)
        if pmass is None or tmass is None:
            continue
        tdata[zaid] = dict(
            afrac=afrac,
            binned=rebin_xs(an, ebins),
            q=q,
            lvl=lvl,
            br=br,
            keys=sorted(br.keys()),
            tmass=tmass,
            pmass=pmass,
        )
    return sp, tdata


def yield_total(sp, tdata):
    """Alphanso total yield, same path/filter as beam_problem's worker."""
    Q = 0.0
    for zaid, t in tdata.items():
        for e, inten in energies:
            if inten == 0 or e < min(t["keys"]):
                continue
            vl = []
            for L in t["lvl"]:
                q_eff = t["q"] - L
                thr = (
                    -q_eff * (ANEUT_MASS + t["pmass"]) / t["tmass"]
                    if q_eff < 0
                    else 0.0
                )
                if e >= thr and 0 <= L < 50:
                    vl.append(L)
            if not vl:
                continue
            y, *_ = Transport._integrate_over_ebins(
                e,
                nbins,
                t["binned"],
                sp,
                t["br"],
                vl,
                t["q"],
                t["pmass"],
                t["tmass"],
                t["keys"],
                quadrature="trapezoid",
            )
            Q += y * t["afrac"] * inten
    return Q


# ---- analytic (your function) ----
sens = Transport.beam_problem_xs_sensitivity(
    energies,
    matdef,
    neutron_energy_bins=nbins,
    num_alpha_groups=num_alpha_groups,
    min_alpha_energy=min_e,
    max_alpha_energy=max_e,
)
ana = sens[TARGET_ZAID]["dQ_dsigma_hat"]

# ---- shared binned tables for CD ----
sp, tdata = build_binned()
keys = sorted(tdata[TARGET_ZAID]["binned"].keys())  # index p -> energy
assert np.allclose(keys, sens[TARGET_ZAID]["energies"]), "grid mismatch!"

# pick test points: spread across the nonzero-derivative range
nz = np.where(np.abs(ana) > 1e-12)[0]
test_p = nz[np.linspace(0, len(nz) - 1, 12).astype(int)]  # 12 points

delta = 0.010  # 10 mb in barns (Favorite's value)
print(f"{'p':>5} {'E(MeV)':>9} {'analytic':>13} {'central':>13} {'rel_diff':>11}")
for p in test_p:
    k = keys[p]
    base = tdata[TARGET_ZAID]["binned"][k]
    tdata[TARGET_ZAID]["binned"][k] = base + delta
    Qp = yield_total(sp, tdata)
    tdata[TARGET_ZAID]["binned"][k] = base - delta
    Qm = yield_total(sp, tdata)
    tdata[TARGET_ZAID]["binned"][k] = base  # restore
    cd = (Qp - Qm) / (2 * delta)
    a = ana[p]
    rel = (a - cd) / cd if cd != 0 else 0.0
    print(f"{p:5d} {keys[p]:9.3f} {a:13.5e} {cd:13.5e} {rel:11.2e}")
