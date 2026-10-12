import logging
from dataclasses import dataclass, replace

import numpy as np

from .utils import interp_matrix

logger = logging.getLogger(__name__)


# ── Labeled sensitivity ──────────────────────────────────────────────────────
# A sensitivity vector carries its own energy grid so it can never be silently
# misaligned with the parameter vector (cross section σ / stopping ε) it later
# multiplies. Every downstream op checks the
# labels (grid_E, kind, wrt) instead of trusting that two bare arrays happen to
# share an index order.
class _Accumulable:
    """Grid-checked accumulation shared by the labeled sensitivity types.

    ``+`` sums the values of two objects that pass ``_check_compatible`` (same grid
    and labels); ``*`` scales the values by a plain number; ``sum([...])`` works
    because ``0 + s`` returns ``s``. Subclasses must be frozen dataclasses with a
    ``values`` field and must define ``_check_compatible``.
    """

    def _check_compatible(self, other):
        raise NotImplementedError

    def __add__(self, other):
        # Accumulation across lines/targets: only sums vectors on the same grid.
        self._check_compatible(other)
        return replace(self, values=self.values + other.values)

    def __radd__(self, other):
        # Support sum([...]) / `0 + s` so reductions can seed with a scalar zero.
        if other == 0:
            return self
        return self.__add__(other)

    def __mul__(self, scalar):
        # Scale by a plain number (afrac * intensity); grid and labels ride along.
        return replace(self, values=self.values * scalar)

    __rmul__ = __mul__


@dataclass(frozen=True)
class Sensitivity(_Accumulable):
    grid_E: np.ndarray  # energy nodes the values live on (the table grid)
    values: np.ndarray  # dQ/dparameter at each node
    kind: str = "absolute"  # "absolute" | "relative"
    wrt: str = "sigma"  # parameter differentiated against: "sigma" | "eps"

    _KINDS = ("absolute", "relative")
    _WRTS = ("sigma", "eps")

    def __post_init__(self):
        if self.kind not in self._KINDS:
            raise ValueError(f"kind must be one of {self._KINDS}, got {self.kind!r}")
        if self.wrt not in self._WRTS:
            raise ValueError(f"wrt must be one of {self._WRTS}, got {self.wrt!r}")
        if np.shape(self.grid_E) != np.shape(self.values):
            raise ValueError(
                f"grid_E {np.shape(self.grid_E)} and values "
                f"{np.shape(self.values)} must have the same shape"
            )

    def _check_compatible(self, other):
        if not isinstance(other, Sensitivity):
            raise TypeError(f"expected Sensitivity, got {type(other).__name__}")
        if self.kind != other.kind or self.wrt != other.wrt:
            raise ValueError(
                f"cannot combine sensitivities with different labels: "
                f"({self.kind}, {self.wrt}) vs ({other.kind}, {other.wrt})"
            )
        if not np.array_equal(self.grid_E, other.grid_E):
            raise ValueError("cannot combine sensitivities on different energy grids")

    def on_grid(self, grid_E):
        """Assert the values live on ``grid_E`` and return them. Call this at the
        exact point where the values meet a parameter vector built on grid_E, so
        the alignment is checked instead of assumed."""
        if not np.array_equal(self.grid_E, np.asarray(grid_E)):
            raise ValueError("sensitivity grid does not match the requested grid")
        return self.values


@dataclass(frozen=True)
class GroupSensitivity(_Accumulable):
    """Sensitivity collapsed onto a covariance group mesh.

    A group sensitivity is piecewise-constant over the groups defined by ``edges_E``,
    so unlike :class:`Sensitivity` (one value per energy node) it carries the N+1
    mesh edges alongside its N per-group values. Same grid-checked accumulation, so
    summing across beam lines/targets can never silently mix meshes.
    """

    edges_E: np.ndarray  # covariance group edges (MeV), length n_groups + 1
    values: np.ndarray  # dQ/dsigma summed within each group, length n_groups
    wrt: str = "sigma"

    def __post_init__(self):
        edges = np.asarray(self.edges_E)
        vals = np.asarray(self.values)
        if edges.ndim != 1 or vals.ndim != 1:
            raise ValueError("edges_E and values must be 1-D")
        if edges.shape[0] != vals.shape[0] + 1:
            raise ValueError(
                f"edges_E (len {edges.shape[0]}) must be one longer than values "
                f"(len {vals.shape[0]})"
            )

    def _check_compatible(self, other):
        if not isinstance(other, GroupSensitivity):
            raise TypeError(
                f"expected GroupSensitivity, got {type(other).__name__}"
            )
        if self.wrt != other.wrt:
            raise ValueError(
                f"cannot combine group sensitivities with different wrt: "
                f"{self.wrt!r} vs {other.wrt!r}"
            )
        if not np.array_equal(self.edges_E, other.edges_E):
            raise ValueError("cannot combine group sensitivities on different meshes")

    def on_mesh(self, edges_E):
        """Assert the values live on ``edges_E`` and return the per-group vector.
        Call this where the values meet a covariance matrix built on the same mesh,
        so the alignment is checked instead of assumed."""
        if not np.array_equal(self.edges_E, np.asarray(edges_E)):
            raise ValueError(
                "group sensitivity mesh does not match the requested mesh"
            )
        return self.values


# ── Primitives ──────────────────────────────────────────────────────────────
# The derivative is a quadrature rule: node weights w, a pointwise integrand
# Jacobian, and gathers R.T. Each piece is named so the paper equation and the
# code are visibly the same object.
#
#   node_weight  w                = grid["node_weight"]  (0.5*(w[s-1]+w[s]))
#   [w ⊙ (1e-24 ⊘ σ_p)]           = pointwise_jac_sigma  (Eq. 26)
#   [w ⊙ (−σ ⊘ ε_p²)]             = pointwise_jac_eps    (Eq. 38 analog)
#   R_table.T, R_cov.T            = gather(...)           (adjoint interp)
#
# so, e.g.,  S = R_cov.T @ R_table.T @ [w ⊙ (−σ ⊘ ε²)]  reads as three lines:
#     dQ = pointwise_jac_eps(grid)
#     d  = gather(grid, dQ, table="sp")      # R_table.T @ dQ
#     S  = gather_cov(d)                     # R_cov.T  @ d   (when defined)


# ∂Q/∂σ integrand on the computational grid: [w ⊙ (1e-24 ⊘ σ_p)].
def pointwise_jac_sigma(grid):
    w = grid["node_weight"]  # 0.5*(w[s-1]+w[s]) per node
    sp = grid["sp_edge"]
    out = np.zeros_like(w)
    np.divide(w * 1e-24, sp, out=out, where=sp > 1e-30)
    return out


# ∂Q/∂ε_composite integrand on the computational grid: [w ⊙ (−σ ⊘ ε_p²)].
# Same node weight w; cs_edge is already cm^2, so no 1e-24 here.
def pointwise_jac_eps(grid):
    w = grid["node_weight"]
    sp = grid["sp_edge"]
    cs = grid["cs_edge"]
    out = np.zeros_like(w)
    np.divide(-w * cs, sp * sp, out=out, where=sp > 1e-30)
    return out


# Gather a fine-grid vector back onto a coarser table grid: R.T, the adjoint of
# the interpolation matrix R that rebin_xs uses forward (table -> fine grid).
# R.T carries the flat-extrapolation end nodes automatically, so there is no
# inside-mask drop. Returns a labeled Sensitivity carrying the table grid, so the
# result can never be silently misaligned with the σ/ε vector on that grid.
def gather(grid, dQ_grid, table="cs"):
    ee = grid["ee_cs"] if table == "cs" else grid["ee_sp"]
    R = interp_matrix(ee, grid["e_grid"], extrapolate=True)  # table -> fine grid
    values = R.T @ dQ_grid  # fine grid -> table
    return Sensitivity(
        grid_E=np.asarray(ee),
        values=values,
        kind="absolute",
        wrt="sigma" if table == "cs" else "eps",
    )


# Favorite Eqs 68-72. E in MeV, c = array-like, c[0..4] = c1..c5 (raw tape2 units).
# Returns (len(E), 5) in tape2 stopping units, eV/(1e15 atoms/cm^2).
# Divide by 1e21 to get MeV cm^2 per c-unit (matches parser's dcx/1e15/1e6).
def deps_dc_electronic(E, c):
    E = np.asarray(E, dtype=float)
    c1, c2, c3, c4, c5 = c[:5]
    slow = c1 * (1e3 * E) ** c2
    arg = 1.0 + c4 / E + c5 * E
    shigh = (c3 / E) * np.log(arg)
    eps = slow * shigh / (slow + shigh)
    d = np.empty((E.size, 5))
    d[:, 0] = eps**2 / (slow * c1)  # Eq 68
    d[:, 1] = eps**2 / slow * np.log(1e3 * E)  # Eq 69
    d[:, 2] = eps**2 / (shigh * c3)  # Eq 70
    d[:, 3] = eps**2 / shigh**2 * (c3 / E**2) / arg  # Eq 71
    d[:, 4] = eps**2 / shigh**2 * c3 / arg  # Eq 72
    d[(E <= 0) | (E > 30.0)] = 0.0  # Eqs 73-76 branch: zero here
    return d


# 0/1 group membership gather onto a covariance mesh, with sigma folded in
# per node (ENDF LB=5 defines F relative to POINTWISE sigma, not a group mean).
# Returns a labeled GroupSensitivity carrying `edges_MeV`; its values are
# sum_{m in g} (dQ/dsigma_m) * sigma(E_m), i.e. Q-units per group.
def gather_group_sigma(grid, dQ_grid, edges_MeV):
    edges_MeV = np.asarray(edges_MeV, dtype=float)
    out = np.zeros(len(edges_MeV) - 1)
    E = grid["e_grid"]
    sig_b = grid["cs_edge"] / 1e-24  # cm^2 -> barns
    inside = (E >= edges_MeV[0]) & (E <= edges_MeV[-1])
    Em = E[inside]
    contrib = dQ_grid[inside] * sig_b[inside]
    p = np.clip(np.searchsorted(edges_MeV, Em, "right") - 1, 0, len(edges_MeV) - 2)
    np.add.at(out, p, contrib)  # whole node, no tent split
    return GroupSensitivity(edges_E=edges_MeV, values=out, wrt="sigma")
