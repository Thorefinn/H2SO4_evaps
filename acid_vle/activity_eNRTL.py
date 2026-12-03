import numpy as np
from activity_helper_functions import tau_ij, G_ij, ionic_strength, calculate_fused_salt_I0x

def calculate_activity_coefficients_eNRTL(
    n_array,
    T,
    species,
    types_list,
    charges_list,
    tau_params=None,
    alpha_params=None,
    symmetric_ion_ref=False,
):
    """
    Calculate short-range local-composition activity coefficients using the
    Electrolyte NRTL (eNRTL) model (Chen & Evans 1986; Song & Chen 2009; Que et al. 2011).

    Exact partial molar differentiation of G^{E,lc}/RT = sum_m n_m (N_m/S_m)
    + sum_c z_c n_c (N_c/S_c) + sum_a z_a n_a (N_a/S_a) multiplies ionic brackets
    by charge magnitude |z_i| (preserving Euler homogeneity and Gibbs-Duhem).

    If symmetric_ion_ref=True, subtracts the solvent-free fused-salt reference state
    (x_m -> 0 at fixed ion ratios) for ionic species.
    """
    N = len(species)
    molecule_idx = [i for i, t in enumerate(types_list) if t == 'm']
    cation_idx = [i for i, t in enumerate(types_list) if t == 'c']
    anion_idx = [i for i, t in enumerate(types_list) if t == 'a']

    n_arr = np.asarray(n_array, dtype=float)
    n_total = float(np.sum(n_arr))
    if n_total < 1e-50:
        return np.zeros(N)
    x = n_arr / n_total

    C = np.array([abs(charges_list[k]) if types_list[k] in ('c', 'a') else 1.0 for k in range(N)], dtype=float)
    Xraw = C * x
    Xsum = float(Xraw.sum())
    X = Xraw / (Xsum if Xsum > 0.0 else 1.0)

    if alpha_params is None:
        alpha_params = {}

    tau_mat = np.zeros((N, N), dtype=float)
    G = np.ones((N, N), dtype=float)

    for i in range(N):
        si = species[i]
        ti = types_list[i]
        for j in range(N):
            if i == j:
                continue
            sj = species[j]
            tj = types_list[j]
            default_alpha = 0.3 if (ti == 'm' and tj == 'm') else 0.2
            tau_val = tau_ij(tau_params, si, sj, T)
            alpha = alpha_params.get((si, sj), default_alpha)
            tau_mat[i, j] = tau_val
            G[i, j] = np.exp(-alpha * tau_val)

    ln_gamma_lc = np.zeros(N, dtype=float)

    mol_arr = np.array(molecule_idx, dtype=int)
    cat_arr = np.array(cation_idx, dtype=int)
    ani_arr = np.array(anion_idx, dtype=int)

    mask_c = np.ones(N, dtype=bool)
    mask_c[cat_arr] = False
    mask_a = np.ones(N, dtype=bool)
    mask_a[ani_arr] = False

    S_m_dict = {}
    ratio_m_dict = {}
    for m in molecule_idx:
        sm_val = float((X * G[:, m]).sum())
        nm_val = float((X * G[:, m] * tau_mat[:, m]).sum())
        S_m_dict[m] = sm_val
        ratio_m_dict[m] = nm_val / sm_val if sm_val > 0.0 else 0.0

    S_c_dict = {}
    ratio_c_dict = {}
    for c in cation_idx:
        sc_val = float((X[mask_c] * G[mask_c, c]).sum())
        nc_val = float((X[mask_c] * G[mask_c, c] * tau_mat[mask_c, c]).sum())
        S_c_dict[c] = sc_val
        ratio_c_dict[c] = nc_val / sc_val if sc_val > 0.0 else 0.0

    S_a_dict = {}
    ratio_a_dict = {}
    for a in anion_idx:
        sa_val = float((X[mask_a] * G[mask_a, a]).sum())
        na_val = float((X[mask_a] * G[mask_a, a] * tau_mat[mask_a, a]).sum())
        S_a_dict[a] = sa_val
        ratio_a_dict[a] = na_val / sa_val if sa_val > 0.0 else 0.0

    s_ion = float(sum(x[i] for i in cation_idx) + sum(x[i] for i in anion_idx))
    use_sym_ref = bool(symmetric_ion_ref and s_ion > 1e-25 and len(cation_idx) > 0 and len(anion_idx) > 0)
    if use_sym_ref:
        S_c0 = {c: float((X[ani_arr] * G[ani_arr, c]).sum()) for c in cation_idx}
        ratio_c0 = {
            c: (float((X[ani_arr] * G[ani_arr, c] * tau_mat[ani_arr, c]).sum()) / S_c0[c] if S_c0[c] > 0.0 else 0.0)
            for c in cation_idx
        }
        S_a0 = {a: float((X[cat_arr] * G[cat_arr, a]).sum()) for a in anion_idx}
        ratio_a0 = {
            a: (float((X[cat_arr] * G[cat_arr, a] * tau_mat[cat_arr, a]).sum()) / S_a0[a] if S_a0[a] > 0.0 else 0.0)
            for a in anion_idx
        }

    # 5. Molecules Loop
    for m in molecule_idx:
        term1 = ratio_m_dict[m]
        term2 = sum(
            (X[mp] * G[m, mp] / S_m_dict[mp]) * (tau_mat[m, mp] - ratio_m_dict[mp])
            for mp in molecule_idx if S_m_dict[mp] > 0.0
        )
        term3 = sum(
            (X[c] * G[m, c] / S_c_dict[c]) * (tau_mat[m, c] - ratio_c_dict[c])
            for c in cation_idx if S_c_dict[c] > 0.0
        )
        term4 = sum(
            (X[a] * G[m, a] / S_a_dict[a]) * (tau_mat[m, a] - ratio_a_dict[a])
            for a in anion_idx if S_a_dict[a] > 0.0
        )
        ln_gamma_lc[m] = term1 + term2 + term3 + term4

    # 6. Cations Loop (multiplied by zc for exact Gibbs-Duhem homogeneity)
    for c in cation_idx:
        zc = float(abs(charges_list[c]))
        term1 = sum(
            (X[m] * G[c, m] / S_m_dict[m]) * (tau_mat[c, m] - ratio_m_dict[m])
            for m in molecule_idx if S_m_dict[m] > 0.0
        )
        term2 = ratio_c_dict[c]
        term3 = sum(
            (X[a] * G[c, a] / S_a_dict[a]) * (tau_mat[c, a] - ratio_a_dict[a])
            for a in anion_idx if S_a_dict[a] > 0.0
        )
        if use_sym_ref:
            term2 -= ratio_c0[c]
            term3 -= sum(
                (X[a] * G[c, a] / S_a0[a]) * (tau_mat[c, a] - ratio_a0[a])
                for a in anion_idx if S_a0[a] > 0.0
            )
        ln_gamma_lc[c] = (term1 + term2 + term3) * zc if zc > 0.0 else 0.0

    # 7. Anions Loop (multiplied by za for exact Gibbs-Duhem homogeneity)
    for a in anion_idx:
        za = float(abs(charges_list[a]))
        term1 = sum(
            (X[m] * G[a, m] / S_m_dict[m]) * (tau_mat[a, m] - ratio_m_dict[m])
            for m in molecule_idx if S_m_dict[m] > 0.0
        )
        term2 = ratio_a_dict[a]
        term3 = sum(
            (X[c] * G[a, c] / S_c_dict[c]) * (tau_mat[a, c] - ratio_c_dict[c])
            for c in cation_idx if S_c_dict[c] > 0.0
        )
        if use_sym_ref:
            term2 -= ratio_a0[a]
            term3 -= sum(
                (X[c] * G[a, c] / S_c0[c]) * (tau_mat[a, c] - ratio_c0[c])
                for c in cation_idx if S_c0[c] > 0.0
            )
        ln_gamma_lc[a] = (term1 + term2 + term3) * za if za > 0.0 else 0.0

    return ln_gamma_lc