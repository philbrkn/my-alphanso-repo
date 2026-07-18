from pathlib import Path

import numpy as np

from alphanso.atomic_data_loader import atomic_data
from alphanso.constants import AVOGADRO_NUM
from alphanso.parsers import (
    get_decay_spectrum,
)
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


def emitter_energies(zaid):
    wt = MATDEF[zaid]
    apg = AVOGADRO_NUM / atomic_data.get_atomic_mass(zaid) * wt
    lam, spec = get_decay_spectrum(zaid, data_dir=SOURCES_DIR, decay_mode="alpha")
    return [[e, i * lam * apg] for (e, i) in spec]


ZAID = 94239
r = Transport.beam_problem_group_sensitivity(
    emitter_energies(ZAID), MATDEF, edges, an_xs_data_dir=TENDL_DIR
)

numer = r["sens"][8017]
print("closure:", numer.sum() / r["Q_zaid"][8017])  # must be 1.0

var, S = forward_rel_variance(numer, r["Q_total"], C)
print("S_tilde:", S)
print("sigma_Q/Q:", np.sqrt(var))
