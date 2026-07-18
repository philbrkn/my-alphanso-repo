def forward_rel_variance(numer_g, Q_total, C_rel):
    """numer_g: sum_{m in g} (dQ/dsigma_m)*sigma_m for one nuclide.
    Returns (var(Q)/Q^2, S_tilde)."""
    S = numer_g / Q_total
    return float(S @ C_rel @ S), S
