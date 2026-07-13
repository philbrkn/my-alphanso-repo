"""
Regression test freezing the verified Table 8 stopping-power sensitivity
results (dQ/dc, RHO-scaled) for the PuO2 problem, prior to refactoring.

Mirrors the manual driver in ``test_compare_S4D.py``:
  - emitters Pu-239 (94239) and Pu-240 (94240)
  - stopping-power elements Pu (94) and O (8)
  - identical MATDEF / NAG / EMIN / EMAX / NBINS / SOURCES_DIR

Two tests:
  * ``test_analytic_dQ_dc_matches_golden`` (fast) asserts the analytic
    ``dQ_dc * RHO`` for coefficients c1..c5 matches golden values to
    rtol=1e-6. Golden values are generated from the current code on the
    first run, committed to a JSON fixture, and loaded (not recomputed)
    on every subsequent run.
  * ``test_analytic_vs_central_difference`` (@pytest.mark.slow) recomputes
    central differences with a 0.1% coefficient step and asserts analytic
    vs CD agree to rtol=1e-4.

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
    get_tape2_coeffs,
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
ELEMENTS = (94, 8)
NUM_COEFFS = 5
RTOL_GOLDEN = 1e-6
RTOL_CD = 1e-4
CD_STEP = 0.001  # 0.1% coefficient step for the central difference

GOLDEN_PATH = (
    Path(__file__).resolve().parents[1]
    / "ground_truth"
    / "results"
    / "stopping_sensitivity_table8.json"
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


def _analytic_dQ_dc(zaid):
    """Analytic dQ/dc * RHO for both elements, for one emitter."""
    res = Transport.beam_problem_stopping_sensitivity(
        emitter_energies(zaid),
        MATDEF,
        num_alpha_groups=NAG,
        min_alpha_energy=EMIN,
        max_alpha_energy=EMAX,
        neutron_energy_bins=NBINS,
        an_xs_data_dir=SOURCES_DIR,
        stopping_power_data_dir=SOURCES_DIR,
    )
    return {elem: np.asarray(res[elem]["dQ_dc"]) * RHO for elem in ELEMENTS}


def _key(zaid, elem):
    return f"{zaid}_{elem}"


# --------------------------------- fixtures ----------------------------------
@pytest.fixture(scope="session")
def analytic_results():
    """Fresh analytic dQ_dc*RHO for every (emitter, element) combo."""
    return {z: _analytic_dQ_dc(z) for z in EMITTERS}


@pytest.fixture(scope="session")
def golden(analytic_results):
    """
    Golden Table 8 values. Generated from the current code and committed
    on first run; loaded verbatim from the fixture thereafter.
    """
    if not GOLDEN_PATH.exists():
        data = {
            _key(z, elem): analytic_results[z][elem].tolist()
            for z in EMITTERS
            for elem in ELEMENTS
        }
        GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN_PATH.write_text(
            json.dumps(
                {
                    "description": "Frozen Table 8 dQ/dc (RHO-scaled) for PuO2; "
                    "see test_stopping_sensitivity_regression.py",
                    "rho": RHO,
                    "rtol": RTOL_GOLDEN,
                    "results": data,
                },
                indent=2,
            )
        )
    return json.loads(GOLDEN_PATH.read_text())["results"]


# ---------------------------------- tests ------------------------------------
class TestStoppingSensitivityRegression:
    @pytest.mark.integration
    @pytest.mark.parametrize("zaid", EMITTERS)
    @pytest.mark.parametrize("elem", ELEMENTS)
    def test_analytic_dQ_dc_matches_golden(self, zaid, elem, analytic_results, golden):
        """Analytic dQ/dc*RHO for c1..c5 must match the frozen goldens."""
        got = analytic_results[zaid][elem]
        expected = np.asarray(golden[_key(zaid, elem)])

        assert got.shape == expected.shape == (NUM_COEFFS,)
        np.testing.assert_allclose(
            got,
            expected,
            rtol=RTOL_GOLDEN,
            err_msg=f"dQ_dc regression for emitter {zaid}, element {elem}",
        )

    @pytest.mark.slow
    @pytest.mark.integration
    @pytest.mark.parametrize("zaid", EMITTERS)
    @pytest.mark.parametrize("elem", ELEMENTS)
    def test_analytic_vs_central_difference(self, zaid, elem, analytic_results):
        """
        Recompute dQ/dc via central differences (0.1% coefficient step) and
        confirm it agrees with the analytic sensitivity to rtol=1e-4.
        """
        got = analytic_results[zaid][elem]
        c0 = get_tape2_coeffs(elem, SOURCES_DIR).copy()

        cd = np.empty(NUM_COEFFS)
        for n in range(NUM_COEFFS):
            dc = CD_STEP * c0[n]
            cp, cm = c0.copy(), c0.copy()
            cp[n] += dc
            cm[n] -= dc
            sp_p, t_p, energies_p = build_binned(zaid, coefs_override=cp, elem=elem)
            sp_m, t_m, energies_m = build_binned(zaid, coefs_override=cm, elem=elem)
            Qp = yield_total(sp_p, t_p, energies_p)
            Qm = yield_total(sp_m, t_m, energies_m)
            cd[n] = (Qp - Qm) / (2 * dc) * RHO

        np.testing.assert_allclose(
            got,
            cd,
            rtol=RTOL_CD,
            err_msg=f"analytic vs central-difference for emitter {zaid}, element {elem}",
        )
