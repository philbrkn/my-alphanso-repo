"""
Regression test freezing the verified Table 5/6 cross-section sensitivity
results (dQ/dsigma_hat vs alpha energy, RHO-scaled) for the PuO2 problem,
prior to refactoring.

Mirrors the manual driver behind ``favorite_figure.py`` (which pulls
``sens_of`` / ``build_binned`` / ``yield_total`` from ``test_compare_S4D.py``):
  - emitters Pu-239 (94239, Table 5) and Pu-240 (94240, Table 6)
  - target O-17 (8017), an-xs sensitivity per alpha-energy node
  - identical MATDEF / NAG / EMIN / EMAX / NBINS / SOURCES_DIR

Two tests:
  * ``test_analytic_dQ_dsigma_matches_golden`` (fast) asserts the analytic
    energy grid and ``dQ_dsigma_hat * RHO`` match golden values to
    rtol=1e-6. Golden values are generated from the current code on the
    first run, committed to a JSON fixture, and loaded (not recomputed)
    on every subsequent run.
  * ``test_analytic_vs_central_difference`` (@pytest.mark.slow) recomputes
    central differences at every 5th nonzero node with the relative
    cross-section step used in the figure and asserts analytic vs CD agree
    to rtol=1e-4.

Both are deterministic and use the repo-local ``sources_tapes`` data dir.
Nothing is printed on pass.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from alphanso.atomic_data_loader import atomic_data
from alphanso.constants import ANEUT_MASS, AVOGADRO_NUM
from alphanso.parsers import (
    get_an_xs,
    get_branching_info,
    get_decay_spectrum,
)
from alphanso.transport import Transport
from alphanso.utils import get_composite_stopping, matdef_to_zaids, rebin_xs

# ---------------- config (frozen, matches test_compare_S4D.py) ----------------
REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCES_DIR = str(REPO_ROOT / "sources_tapes")

RHO = 10.0
NAG = 100
EMAX = 5.1682
NBINS = np.linspace(15.0, 0.0, 101)  # neutron grid, must cover full range
TARGET = 8017  # O-17
MATDEF = {94239: 8.42143e-1, 94240: 3.98484e-2, 8016: 1.17958e-1, 8017: 5.02911e-5}

EMITTERS = (94239, 94240)
RTOL_GOLDEN = 1e-6
RTOL_CD = 1e-4
CD_NODE_STRIDE = 5  # every 5th nonzero node, as in favorite_figure.py

GOLDEN_PATH = (
    Path(__file__).resolve().parents[1]
    / "ground_truth"
    / "results"
    / "xs_sensitivity_table56.json"
)

# EMIN derived from the an-xs grid exactly as the driver does.
_an0 = get_an_xs(TARGET, SOURCES_DIR)
EMIN = min(e for e, s in _an0.items() if s > 0)
ebins = np.linspace(EMIN, EMAX, NAG + 1)


# ---------------- helpers (lifted verbatim from test_compare_S4D.py) ----------
def emitter_energies(zaid):
    wt = MATDEF[zaid]
    apg = AVOGADRO_NUM / atomic_data.get_atomic_mass(zaid) * wt
    lam, spec = get_decay_spectrum(zaid, data_dir=SOURCES_DIR, decay_mode="alpha")
    return [[e, i * lam * apg] for (e, i) in spec]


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


def _analytic_sens(zaid):
    """Analytic (energies, dQ_dsigma_hat * RHO) for one emitter."""
    E, dQ = sens_of(zaid)
    return np.asarray(E, dtype=float), np.asarray(dQ, dtype=float) * RHO


# --------------------------------- fixtures ----------------------------------
@pytest.fixture(scope="session")
def analytic_results():
    """Fresh analytic (energies, dQ_dsigma_hat*RHO) for every emitter."""
    return {z: _analytic_sens(z) for z in EMITTERS}


@pytest.fixture(scope="session")
def golden(analytic_results):
    """
    Golden Table 5/6 values. Generated from the current code and committed
    on first run; loaded verbatim from the fixture thereafter.
    """
    if not GOLDEN_PATH.exists():
        data = {
            str(z): {
                "energies": analytic_results[z][0].tolist(),
                "dQ_dsigma_hat": analytic_results[z][1].tolist(),
            }
            for z in EMITTERS
        }
        GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN_PATH.write_text(
            json.dumps(
                {
                    "description": "Frozen Table 5/6 dQ/dsigma_hat (RHO-scaled) for "
                    "PuO2/O-17; see test_xs_sensitivity_regression.py",
                    "rho": RHO,
                    "rtol": RTOL_GOLDEN,
                    "results": data,
                },
                indent=2,
            )
        )
    return json.loads(GOLDEN_PATH.read_text())["results"]


# ---------------------------------- tests ------------------------------------
class TestXsSensitivityRegression:
    @pytest.mark.integration
    @pytest.mark.parametrize("zaid", EMITTERS)
    def test_analytic_dQ_dsigma_matches_golden(self, zaid, analytic_results, golden):
        """Analytic energy grid and dQ/dsigma_hat*RHO must match frozen goldens."""
        E, dQ = analytic_results[zaid]
        expected = golden[str(zaid)]
        E_exp = np.asarray(expected["energies"])
        dQ_exp = np.asarray(expected["dQ_dsigma_hat"])

        assert E.shape == E_exp.shape
        assert dQ.shape == dQ_exp.shape
        np.testing.assert_allclose(
            E, E_exp, rtol=RTOL_GOLDEN, err_msg=f"energy grid drift for emitter {zaid}"
        )
        np.testing.assert_allclose(
            dQ,
            dQ_exp,
            rtol=RTOL_GOLDEN,
            err_msg=f"dQ_dsigma_hat regression for emitter {zaid}",
        )

    @pytest.mark.slow
    @pytest.mark.integration
    @pytest.mark.parametrize("zaid", EMITTERS)
    def test_analytic_vs_central_difference(self, zaid, analytic_results):
        """
        Recompute dQ/dsigma_hat via central differences at every 5th nonzero
        node (relative cross-section step, as in favorite_figure.py) and
        confirm agreement with the analytic sensitivity to rtol=1e-4.
        """
        E_a, dQ_a = analytic_results[zaid]

        sp, t, energies = build_binned(zaid)
        keys = sorted(t["binned"].keys())
        assert np.allclose(keys, np.sort(E_a)), "an-xs grid mismatch vs sensitivity"

        nz = np.where(np.abs(dQ_a) > 1e-12)[0]
        pts = nz[::CD_NODE_STRIDE]
        assert len(pts) > 0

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
            dQ_cd.append((Qp - Qm) / (2 * d) * RHO)

        E_cd = np.asarray(E_cd)
        dQ_cd = np.asarray(dQ_cd)

        # analytic sampled at the CD nodes (grids coincide, interp is exact)
        dQ_a_at_cd = np.interp(E_cd, E_a, dQ_a)
        np.testing.assert_allclose(
            dQ_cd,
            dQ_a_at_cd,
            rtol=RTOL_CD,
            err_msg=f"analytic vs central-difference for emitter {zaid}",
        )
