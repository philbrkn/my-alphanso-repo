"""
Miscellaneous utility functions for ALPHANSO.
"""

from typing import List, Tuple

import numpy as np
from scipy.interpolate import interp1d
from scipy.sparse import csr_matrix

from .atomic_data_loader import (
    get_atomic_mass,
    get_atomic_number,
    get_natural_abundance,
    get_natural_isotopes,
)
from .parsers import get_stopping_power


def matdef_to_zaids(matdef_input):
    """
    Convert material definition to ZAID format and calculate atom fractions.

    Args:
        matdef_input: Dict with isotope names/ZAIDs as keys and mass fractions as values
                     Examples: {'Al-27': 1.0}, {13027: 1.0}, {'C': 1.0} (natural element)
                     Natural elements can be specified as 'C', 'O', or as ZAIDs like 6000, 8000

    Returns:
        tuple: (mass_fractions_dict, atom_fractions_dict) with ZAIDs as keys
    """
    zaid_fractions = {}
    for key, value in matdef_input.items():
        if isinstance(key, str):
            parts = key.split("-")
            z = get_atomic_number(parts[0])
            if z is not None:
                if len(parts) == 2:
                    zaid = z * 1000 + int(parts[1])
                else:
                    zaid = z * 1000
                zaid_fractions[zaid] = float(value)
        else:
            zaid_fractions[int(key)] = float(value)

    mass_fractions = {}
    for zaid, value in zaid_fractions.items():
        a = zaid % 1000
        if a == 0:
            z = zaid // 1000
            natural_isos = get_natural_isotopes(z)
            if natural_isos:
                total_abundance = sum(
                    get_natural_abundance(iso) or 0 for iso in natural_isos
                )
                if total_abundance > 0:
                    for iso_zaid in natural_isos:
                        abundance = get_natural_abundance(iso_zaid)
                        if abundance and abundance > 0:
                            mass_fractions[iso_zaid] = value * (
                                abundance / total_abundance
                            )
        else:
            mass_fractions[zaid] = value

    total_mass = sum(mass_fractions.values())
    if total_mass > 0:
        for zaid in mass_fractions:
            mass_fractions[zaid] /= total_mass

    atom_fractions = {}
    total_atoms = 0.0
    for zaid, mass_frac in mass_fractions.items():
        atomic_mass = get_atomic_mass(zaid)
        if atomic_mass is not None and atomic_mass > 0:
            atom_frac = mass_frac / atomic_mass
            atom_fractions[zaid] = atom_frac
            total_atoms += atom_frac

    if total_atoms > 0:
        for zaid in atom_fractions:
            atom_fractions[zaid] /= total_atoms

    return mass_fractions, atom_fractions


def interp_matrix(table_E, grid_E, extrapolate=True):
    """Sparse linear-interpolation matrix ``R`` mapping a coarse *table* grid
    onto a fine *grid*.

    ``R`` has shape ``(len(grid_E), len(table_E))`` and is the single object
    ``R`` cited in the paper. It is used both ways:

        forward:    values_grid = R @ values_table
        transpose:  dQ_dtable   = R.T @ dQ_grid

    so ``rebin_xs`` (forward interpolation of values) and the adjoint collapse
    of a fine-grid sensitivity back onto the table grid (``link3_collapse``) are
    provably consistent -- they are the same operator and its transpose.

    Args:
        table_E: 1-D array of table (coarse) grid energies. Must be strictly
            increasing.
        grid_E: 1-D array of fine grid energies to interpolate onto.
        extrapolate: If True, flat (clamped) extrapolation outside the table
            range -- points below ``table_E[0]`` map fully onto the first node
            and points above ``table_E[-1]`` onto the last, exactly matching
            ``np.interp`` with ``left=table[0]`` / ``right=table[-1]``. Under
            transpose this is what carries the flat-extrapolation end nodes
            (no ``inside``-mask drop). If False, zero fill outside the range.

    Returns:
        scipy.sparse.csr_matrix of shape ``(len(grid_E), len(table_E))``.
    """
    table_E = np.asarray(table_E, dtype=float)
    grid_E = np.asarray(grid_E, dtype=float)
    n_grid = grid_E.size
    n_table = table_E.size

    if n_table == 0:
        return csr_matrix((n_grid, 0))

    if n_table == 1:
        rows = np.arange(n_grid)
        cols = np.zeros(n_grid, dtype=int)
        if extrapolate:
            data = np.ones(n_grid)
        else:
            data = (grid_E == table_E[0]).astype(float)
        return csr_matrix((data, (rows, cols)), shape=(n_grid, 1))

    # interval p such that table_E[p] <= x < table_E[p+1] (clamped to a valid
    # interval so the end points and out-of-range points still index a segment)
    p = np.clip(np.searchsorted(table_E, grid_E, side="right") - 1, 0, n_table - 2)
    dE = table_E[p + 1] - table_E[p]
    t = (grid_E - table_E[p]) / dE  # fractional position within interval p
    w_lo = 1.0 - t
    w_hi = t

    below = grid_E < table_E[0]
    above = grid_E > table_E[-1]
    if extrapolate:
        # clamp fully onto the nearest end node (flat extrapolation)
        w_lo[below], w_hi[below] = 1.0, 0.0
        w_lo[above], w_hi[above] = 0.0, 1.0
    else:
        # zero fill outside the table range
        w_lo[below | above] = 0.0
        w_hi[below | above] = 0.0

    rows = np.concatenate([np.arange(n_grid), np.arange(n_grid)])
    cols = np.concatenate([p, p + 1])
    data = np.concatenate([w_lo, w_hi])
    return csr_matrix((data, (rows, cols)), shape=(n_grid, n_table))


def rebin_xs(xs_dict, ebins, extrapolate=False):
    """Rebin a cross section dictionary to a new energy grid via linear interpolation."""
    energies = np.array(sorted(xs_dict.keys()))
    cross_sections = np.array([xs_dict[e] for e in energies])

    # forward map: values_grid = R @ values_table (same R whose transpose the
    # sensitivity collapse uses, see interp_matrix / link3_collapse)
    R = interp_matrix(energies, np.asarray(ebins, dtype=float), extrapolate=extrapolate)
    interpolated_cross_sections = R @ cross_sections

    new_xs_dict = dict(zip(ebins, interpolated_cross_sections))

    return new_xs_dict


def get_composite_stopping(
    mass_fractions, data_dir=None, coefs_override=None, elem=None
):
    """Calculate composite stopping power via Bragg-Kleeman weighting.

    Args:
        mass_fractions: Dict with ZAIDs as keys and mass fractions as values
        data_dir: Optional data directory path

    Returns:
        Dict with energies as keys and composite stopping powers as values
    """
    atom_fractions = {}
    total_atoms = 0.0

    for zaid, mass_frac in mass_fractions.items():
        atomic_mass = get_atomic_mass(zaid)
        if atomic_mass is not None and atomic_mass > 0:
            atom_frac = mass_frac / atomic_mass
            atom_fractions[zaid] = atom_frac
            total_atoms += atom_frac

    if total_atoms > 0:
        for zaid in atom_fractions:
            atom_fractions[zaid] /= total_atoms

    stopping_data_dict = {}
    all_energies = set()

    for zaid, afrac in atom_fractions.items():
        if coefs_override is not None and zaid // 1000 == elem:
            stopping_data = get_stopping_power(zaid, data_dir, coefs_override)
        else:
            stopping_data = get_stopping_power(zaid, data_dir)
        if stopping_data is not None:
            stopping_data_dict[zaid] = (stopping_data, afrac)
            all_energies.update(stopping_data.keys())

    if not all_energies:
        return {}

    sorted_energies = sorted(all_energies)

    composite_stopping = {}

    for energy in sorted_energies:
        total_stopping = 0.0

        for zaid, (stopping_data, afrac) in stopping_data_dict.items():
            if energy in stopping_data:
                sp_value = stopping_data[energy]
            else:
                energies_list = sorted(stopping_data.keys())
                sp_values = [stopping_data[e] for e in energies_list]
                sp_value = np.interp(energy, energies_list, sp_values)

            total_stopping += sp_value * afrac

        composite_stopping[energy] = total_stopping

    return composite_stopping


def rebin_endf_spectrum(
    endf_spectrum: List[Tuple[float, float]], neutron_energy_bins: np.ndarray
) -> np.ndarray:
    """
    Rebin ENDF group integrals spectrum to neutron energy bins.

    Args:
        endf_spectrum: List of (energy [MeV], intensity [fraction]) tuples
        neutron_energy_bins: Energy bin edges [MeV]

    Returns:
        Spectrum values for each bin [len(neutron_energy_bins)-1], normalized
    """
    nng = len(neutron_energy_bins) - 1
    spectrum = np.zeros(nng)

    if not endf_spectrum:
        return spectrum

    endf_energies = np.array([e for e, _ in endf_spectrum])
    endf_intensities = np.array([i for _, i in endf_spectrum])

    total_intensity = np.sum(endf_intensities)
    if total_intensity > 0:
        endf_intensities = endf_intensities / total_intensity
    else:
        return spectrum

    interp_func = interp1d(
        endf_energies,
        endf_intensities,
        kind="linear",
        bounds_error=False,
        fill_value=0.0,
    )

    for n in range(nng):
        e_low = min(neutron_energy_bins[n], neutron_energy_bins[n + 1])
        e_high = max(neutron_energy_bins[n], neutron_energy_bins[n + 1])

        if e_low < 0 or e_high <= e_low:
            continue

        bin_center = (e_low + e_high) / 2.0
        bin_width = e_high - e_low

        intensity_at_center = float(interp_func(bin_center))
        spectrum[n] = intensity_at_center

    total = np.sum(spectrum)
    if total > 0:
        spectrum = spectrum / total

    return spectrum
