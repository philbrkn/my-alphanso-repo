"""
Favorite (2020) PuO2: Table 4 (Q per source-target) and Tables 5/6
(dQ/dsigma_hat for O-17, per emitter), with a central-difference spot-check.
Same SOURCES/per-emitter setup as favorite_split_driver.py.
"""

import numpy as np

from alphanso.atomic_data_loader import atomic_data
from alphanso.constants import ANEUT_MASS, AVOGADRO_NUM
from alphanso.parsers import (
    get_an_xs,
    get_branching_info,
    get_decay_spectrum,
    get_tape2_coeffs,
)
from alphanso.transport import Transport
from alphanso.utils import get_composite_stopping, matdef_to_zaids, rebin_xs

# ---------------- config ----------------
SOURCES_DIR = "/home/philip/Documents/alphan-project/alphanso/sources_tapes"
# SOURCES_DIR = None
RHO = 10.0
NAG = 100
EMAX = 5.1682
NBINS = np.linspace(15.0, 0.0, 101)  # neutron grid, must cover full range
TARGET = 8017  # O-17
MATDEF = {94239: 8.42143e-1, 94240: 3.98484e-2, 8016: 1.17958e-1, 8017: 5.02911e-5}
AMU = {94239: 239.0521636, 94240: 240.0538118}
FAV_Q = {94239: 2.7534206e1, 94240: 4.7938064e0}
delta = 0.010  # 10 mb in barns
# ----------------------------------------

# _an0 = get_an_xs(TARGET, None)
_an0 = get_an_xs(TARGET, SOURCES_DIR)
EMIN = min(e for e, s in _an0.items() if s > 0)
ebins = np.linspace(EMIN, EMAX, NAG + 1)


def emitter_energies(zaid):
    wt = MATDEF[zaid]
    apg = AVOGADRO_NUM / atomic_data.get_atomic_mass(zaid) * wt
    lam, spec = get_decay_spectrum(zaid, data_dir=SOURCES_DIR, decay_mode="alpha")
    return [[e, i * lam * apg] for (e, i) in spec]


def Q_of(zaid):
    res = Transport.beam_problem(
        emitter_energies(zaid),
        MATDEF,
        num_alpha_groups=NAG,
        min_alpha_energy=EMIN,
        max_alpha_energy=EMAX,
        an_xs_data_dir=SOURCES_DIR,
        stopping_power_data_dir=SOURCES_DIR,
    )
    return res["neutron_yield"] * RHO


def sens_of(zaid):
    s = Transport.beam_problem_xs_sensitivity(
        emitter_energies(zaid),
        MATDEF,
        neutron_energy_bins=NBINS,
        num_alpha_groups=NAG,
        min_alpha_energy=EMIN,
        max_alpha_energy=EMAX,
        an_xs_data_dir=SOURCES_DIR,
        stopping_power_data_dir=SOURCES_DIR,
    )
    return s[TARGET]["energies"], s[TARGET]["dQ_dsigma_hat"]


# ---- shared binned tables for the CD spot-check ----
def build_binned(emitter, coefs_override=None, elem=None):
    mf, af = matdef_to_zaids(MATDEF)
    if coefs_override is not None:
        sp = rebin_xs(
            get_composite_stopping(mf, SOURCES_DIR, coefs_override, elem=elem),
            ebins,
            extrapolate=True,
        )
    else:
        sp = rebin_xs(get_composite_stopping(mf, SOURCES_DIR), ebins, extrapolate=True)
    z, a = TARGET // 1000, TARGET % 1000
    an = get_an_xs(TARGET, SOURCES_DIR)

    q, lvl, br = get_branching_info(TARGET, SOURCES_DIR)
    t = dict(
        afrac=af[TARGET],
        binned=rebin_xs(an, ebins),
        q=q,
        lvl=lvl,
        br=br,
        keys=sorted(br.keys()),
        tmass=atomic_data.get_atomic_mass(TARGET),
        pmass=atomic_data.get_atomic_mass((z + 2) * 1000 + (a + 3)),
    )
    return sp, t, emitter_energies(emitter)


def yield_total(sp, t, energies):
    Q = 0.0
    for e, inten in energies:
        if inten == 0 or e < min(t["keys"]):
            continue
        vl = [
            L
            for L in t["lvl"]
            if 0 <= L < 50
            and e
            >= (
                -(t["q"] - L) * (ANEUT_MASS + t["pmass"]) / t["tmass"]
                if (t["q"] - L) < 0
                else 0.0
            )
        ]
        if not vl:
            continue
        y, *_ = Transport._integrate_over_ebins(
            e,
            NBINS,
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


if __name__ == "__main__":
    # # ===================== TABLE 4 =====================
    # print("TABLE 4  (n/cm^3/s)")
    # print(f"{'combo':>4} {'alphanso':>18} {'Favorite':>13} {'rel':>9}")
    # tot = ftot = 0.0
    # for z in (94239, 94240):
    #     q = Q_of(z)
    #     f = FAV_Q[z]
    #     tot += q
    #     ftot += f
    #     print(f"Pu-{z % 1000}/O-17 {q:13.5e} {f:13.5e} {(q - f) / f:9.2e}")
    # print(f"{'total':>11} {tot:13.5e} {ftot:13.5e} {(tot - ftot) / ftot:9.2e}\n")

    # ================== TABLES 5 / 6 ===================
    for z, tbl in ((94239, 5), (94240, 6)):
        E, dQ = sens_of(z)
        E, dQ = np.asarray(E), np.asarray(dQ) * RHO  # -> n/cm^3/s per barn
        nz = np.where(np.abs(dQ) > 1e-12)[0]
        print(f"TABLE {tbl}  Pu-{z % 1000}/O-17   dQ/dsigma_hat  ({len(nz)} nonzero)")
        print(f"{'p':>5} {'E(MeV)':>9} {'dQ/dsig_hat':>14}")
        for p in nz:
            print(f"{p:5d} {E[p]:9.4f} {dQ[p]:14.5e}")
        print()

    # ============ central-difference spot-check ============
    print("CD spot-check (n/s/g per barn, pre-RHO)")
    for z in (94239, 94240):
        E, dQ = sens_of(z)
        keys = sorted(E)
        sp, t, energies = build_binned(z)
        assert np.allclose(sorted(t["binned"].keys()), keys), "grid mismatch"
        nz = np.where(np.abs(np.asarray(dQ)) > 1e-12)[0]
        pts = nz[np.linspace(0, len(nz) - 1, 6).astype(int)]
        print(f"Pu-{z % 1000}/O-17")
        print(
            f"{'p':>5}{'E':>9}{'sigma':>13}{'analytic':>13}{'central':>13}{'rel':>10}"
        )
        for i, p in enumerate(pts):
            k = keys[p]
            sigma_p = t["binned"][k]
            # delta = min(0.010, 0.1 * sigma_p)
            t["binned"][k] = sigma_p + delta
            Qp = yield_total(sp, t, energies)
            t["binned"][k] = sigma_p - delta
            Qm = yield_total(sp, t, energies)
            t["binned"][k] = sigma_p
            cd = (Qp - Qm) / (2 * delta)
            a = dQ[p]
            print(
                f"{p:5d}{keys[p]:9.4f}{sigma_p * 1e3:13.3e}{a:13.5e}{cd:13.5e}{(a - cd) / cd if cd else 0:10.2e}"
            )

    FAV_T8 = {
        (94239, 8): [
            -7.48786211e-1,
            -1.09384661e1,
            -1.92204207e-1,
            -3.92736904e-2,
            -6.40404344e-1,
        ],
        (94239, 94): [
            -5.64573169e-1,
            -2.40524120e1,
            -5.49305305e-2,
            -5.29237449e-1,
            -8.58552265e0,
        ],
        (94240, 8): [
            -1.30185142e-1,
            -1.90203857e0,
            -3.34681682e-2,
            -6.82687107e-3,
            -1.11552551e-1,
        ],
        (94240, 94): [
            -9.81767774e-2,
            -4.18318319e0,
            -9.56612732e-3,
            -9.19899717e-2,
            -1.49545407e0,
        ],
    }
    print("\nTABLE 8  dQ/dc (RHO-scaled)")
    for z in (94239, 94240):
        res = Transport.beam_problem_stopping_sensitivity(
            emitter_energies(z),
            MATDEF,
            num_alpha_groups=NAG,
            min_alpha_energy=EMIN,
            max_alpha_energy=EMAX,
            neutron_energy_bins=NBINS,
            an_xs_data_dir=SOURCES_DIR,
            stopping_power_data_dir=SOURCES_DIR,
        )
        for elem in (94, 8):
            # for CD
            c0 = get_tape2_coeffs(elem, SOURCES_DIR).copy()
            # for analytical
            got, fav = res[elem]["dQ_dc"] * RHO, FAV_T8[(z, elem)]
            print(f"Pu-{z % 1000} {'Pu' if elem == 94 else 'O':>2}")
            print(
                f"{'analytic':>17}{'fav':>14}{'rel_fav':>10}{'central':>15}{'rel_c':>10}"
            )
            for n in range(5):
                fav_err = (got[n] - fav[n]) / fav[n]

                dc = 0.001 * c0[n]
                cp, cm = c0.copy(), c0.copy()
                cp[n] += dc
                cm[n] -= dc
                sp_p, t_p, energies_p = build_binned(z, coefs_override=cp, elem=elem)
                sp_m, t_m, energies_m = build_binned(z, coefs_override=cm, elem=elem)
                Qp = yield_total(sp_p, t_p, energies_p)
                Qm = yield_total(sp_m, t_m, energies_m)
                # Q = yield_total(*build_binned(z))
                # print(Qp, Qm, Q)
                cd = (Qp - Qm) / (2 * dc) * RHO
                cd_err = (got[n] - cd) / cd

                print(
                    f"c{n + 1}: {got[n]:13.5e} {fav[n]:13.5e} {fav_err:9.2e} {cd:14.5e} {cd_err:9.2e}"
                )
