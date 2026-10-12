def forward_rel_variance(sens_g, Q_total, C_rel, edges_MeV):
    """sens_g: GroupSensitivity carrying sum_{m in g} (dQ/dsigma_m)*sigma_m for one
    nuclide, on the same covariance mesh as C_rel. `edges_MeV` are the mesh edges C
    was built on; on_mesh asserts sens_g and C share that mesh before the sandwich.
    Returns (var(Q)/Q^2, S_tilde)."""
    numer_g = sens_g.on_mesh(edges_MeV)
    S = numer_g / Q_total
    return float(S @ C_rel @ S), S
