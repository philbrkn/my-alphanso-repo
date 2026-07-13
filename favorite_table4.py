"""
Reproduce Favorite (2020) PuO2 Table 4 per source-target combination, then 5/6.
Calls beam_problem directly: source (one emitter) is separate from the
stopping/target mixture, so stopping stays full PuO2 on every run.
Source intensities are pulled from get_decay_spectrum so they match exactly
what homogeneous_problem would build internally.
"""

from alphanso.atomic_data_loader import atomic_data
from alphanso.constants import AVOGADRO_NUM
from alphanso.parsers import get_decay_spectrum
from alphanso.transport import Transport

# Directory holding tape2, tape3, tape4, tape5 (EXACT names, no .txt).
# Path MUST contain the substring "sources" (decay/branching loaders guard on it).
SOURCES_DIR = "/home/philip/Documents/alphan-project/alphanso/sources_tapes"

RHO = 10.0  # g/cm^3 (Favorite Table 3)
NAG = 100  # 100 groups -> 101 boundaries
EMAX = 5.1566  # shared grid top = problem max alpha line (Pu-240)
EMIN = 1.3117  # shared grid bottom = O-17 (a,n) threshold (first sigma>0)
# confirmed: gives 101 nodes above thr -> ~201 nonzero derivs

# Full mixture (Favorite Table 3) -> drives stopping AND targets, every run
MATDEF = {94239: 8.42143e-1, 94240: 3.98484e-2, 8016: 1.17958e-1, 8017: 5.02911e-5}
EMITTERS = [94239, 94240]


def emitter_energies(zaid):
    """One emitter's alpha emission rate per gram, exactly as homogeneous_problem."""
    wtfrac = MATDEF[zaid]
    amass = atomic_data.get_atomic_mass(zaid)
    atoms_per_gram = AVOGADRO_NUM / amass * wtfrac
    # tape5:
    a_per_sec_per_atom, alpha_spectrum = get_decay_spectrum(
        zaid, data_dir=SOURCES_DIR, decay_mode="alpha"
    )
    return [
        [e, inten * a_per_sec_per_atom * atoms_per_gram]
        for (e, inten) in alpha_spectrum
    ]


def run_combo(zaid):
    energies = emitter_energies(zaid)
    res = Transport.beam_problem(
        energies,
        MATDEF,  # source separate from mixture
        num_alpha_groups=NAG,
        min_alpha_energy=EMIN,
        max_alpha_energy=EMAX,  # identical grid for both runs
        an_xs_data_dir=SOURCES_DIR,  # tape3 xs + tape4 branching
        stopping_power_data_dir=SOURCES_DIR,  # tape2 Ziegler coeffs
    )
    return res["neutron_yield"] * RHO  # n/s/g -> n/cm^3/s


if __name__ == "__main__":
    q239 = run_combo(94239)
    q240 = run_combo(94240)
    print(f"Pu-239/O-17 : {q239:.7e}   (Favorite 2.7534206e+01)")
    print(f"Pu-240/O-17 : {q240:.7e}   (Favorite 4.7938064e+00)")
    print(f"total       : {q239 + q240:.7e}   (Favorite 3.2328e+01)")
