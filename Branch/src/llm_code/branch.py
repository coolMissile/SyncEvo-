# import numpy as np

# def select_variable(
#     num_vars, num_cons, num_edges,
#     coef_normalized, has_lb, has_ub,
#     sol_is_at_lb, sol_is_at_ub, sol_frac,
#     reduced_cost, age, sol_val,
#     inc_val, avg_inc_val, obj_cosine_similarity,
#     bias, is_tight, cons_age,
#     dualsol_val_normalized, edge_coef_normalized,
# ):
#     eps = 1e-8
#     variable_score = np.zeros(num_vars, dtype=np.float64)
#     if num_vars == 0:
#         return variable_score

#     frac_dist = sol_frac
#     frac_ranks = np.argsort(np.argsort(frac_dist)) + 1
#     frac_rank_norm = frac_ranks / (num_vars + eps)

#     rc_abs = np.abs(reduced_cost)
#     rc_ranks = np.argsort(np.argsort(-rc_abs)) + 1
#     rc_rank_norm = rc_ranks / (num_vars + eps)

#     harm_mean_rank = 2 / (1/(frac_rank_norm + eps) + 1/(rc_rank_norm + eps))
#     harm_mean_score = 1 - (harm_mean_rank - harm_mean_rank.min()) / (harm_mean_rank.ptp() + eps)

#     if num_cons > 0:
#         cons_weights = (
#             is_tight
#             * np.abs(dualsol_val_normalized)
#             * np.clip(obj_cosine_similarity, 0, 1)
#             * np.exp(-2 * cons_age)
#         )
#         cons_influence = cons_weights.sum() / (num_cons + eps)
#     else:
#         cons_influence = 0.5

#     avg_edge_coef = np.mean(np.abs(edge_coef_normalized)) if num_edges > 0 else 0.5
#     constraint_factor = np.exp(cons_influence * avg_edge_coef)

#     dist_lb = np.where(has_lb == 1, sol_val - 0, 1.0)
#     dist_ub = np.where(has_ub == 1, 1 - sol_val, 1.0)
#     dist_bound = np.minimum(dist_lb, dist_ub)
#     dist_bound_norm = np.clip(dist_bound, 0, 1)
#     sine_mod = 0.5 + 0.5 * np.sin(np.pi * dist_bound_norm)

#     age_penalty = 1 / (age + 0.05)
#     age_penalty = np.clip(age_penalty, 0, 10)
#     age_dist_factor = age_penalty * sine_mod

#     median_frac = np.median(sol_frac) if num_vars > 0 else 0.25
#     cluster_labels = (sol_frac >= median_frac).astype(int)

#     cluster_sizes = np.bincount(cluster_labels, minlength=2)
#     max_cs = np.max(cluster_sizes)
#     exp_sizes = np.exp(cluster_sizes - max_cs)
#     softmax_sizes = exp_sizes / (np.sum(exp_sizes) + eps)
#     diversity_factor = np.where(
#         cluster_labels == np.argmax(cluster_sizes),
#         1 - 0.3 * softmax_sizes[np.argmax(cluster_sizes)],
#         1 + 0.3 * softmax_sizes[1 - np.argmax(cluster_sizes)]
#     )
#     diversity_factor = np.clip(diversity_factor, 0.7, 1.3)

#     bound_locked = (sol_is_at_lb + sol_is_at_ub) > 0
#     bound_mask = np.where(bound_locked, 0.0, 1.0)

#     score = harm_mean_score * constraint_factor * age_dist_factor * diversity_factor * bound_mask

#     score = np.nan_to_num(score, nan=0.0, posinf=0.0, neginf=0.0)
#     score = np.maximum(score, 0.0)
#     max_score = np.max(score)
#     if max_score > 0:
#         score /= max_score

#     variable_score = score
#     return variable_score

import numpy as np

def select_variable(
    num_vars, num_cons, num_edges,
    coef_normalized, has_lb, has_ub,
    sol_is_at_lb, sol_is_at_ub, sol_frac,
    reduced_cost, age, sol_val,
    inc_val, avg_inc_val, obj_cosine_similarity,
    bias, is_tight, cons_age,
    dualsol_val_normalized, edge_coef_normalized
):
    eps = 1e-12
    variable_score = np.zeros(num_vars, dtype=np.float64)
    if num_vars == 0:
        return variable_score

    # 1. Compute dual perturbation sensitivity (DPS):
    edges_per_var = max(1, num_edges // num_vars)
    dps = np.zeros(num_vars, dtype=np.float64)

    dual_norm_abs = np.abs(dualsol_val_normalized)
    dual_norm_max = np.max(dual_norm_abs) if num_cons > 0 else 1.0
    dual_norm_abs = dual_norm_abs / max(dual_norm_max, eps)

    for v in range(num_vars):
        start = v * edges_per_var
        end = min(start + edges_per_var, num_edges)
        if start < end and num_cons > 0:
            cons_indices = np.floor(np.linspace(0, num_cons - 1, end - start)).astype(int)
            edge_vals = np.abs(edge_coef_normalized[start:end])
            dual_influence = np.sum(edge_vals * dual_norm_abs[cons_indices])
            bound_gap = np.minimum(sol_frac[v], 0.5 - sol_frac[v]) / 0.25
            dps[v] = dual_influence * bound_gap
        else:
            dps[v] = 0.0
            
    dps_max = np.max(dps)
    if dps_max > eps:
        dps /= dps_max
    else:
        dps.fill(0.0)

    # 2. Correlation clustering penalty:
    diversity_penalty = np.ones(num_vars)
    if num_cons > 0:
        for v in range(num_vars):
            start = v * edges_per_var
            end = min(start + edges_per_var, num_edges)
            if start < end:
                cons_indices = np.floor(np.linspace(0, num_cons - 1, end - start)).astype(int)
                val = obj_cosine_similarity[cons_indices]
                if val.size > 1:
                    corr_mean = np.mean(np.abs(val))
                    penalty = 1.0 / (1.0 + np.exp(12*(corr_mean - 0.7)))
                    diversity_penalty[v] = penalty
                else:
                    diversity_penalty[v] = 1.0
            else:
                diversity_penalty[v] = 1.0
    else:
        diversity_penalty.fill(1.0)

    # 3. Fractionality-tightness interaction score:
    tightness_per_var = np.zeros(num_vars)
    if num_cons > 0:
        for v in range(num_vars):
            start = v * edges_per_var
            end = min(start + edges_per_var, num_edges)
            if start < end:
                cons_indices = np.floor(np.linspace(0, num_cons - 1, end - start)).astype(int)
                tight_vals = is_tight[cons_indices]
                tightness_per_var[v] = np.mean(tight_vals) if tight_vals.size > 0 else 0.0
    else:
        tightness_per_var.fill(0.0)

    frac_middle = 1.0 - 4.0 * (sol_frac - 0.25)**2
    frac_middle = np.clip(frac_middle, 0.0, 1.0)
    frac_tight_interaction = frac_middle * tightness_per_var

    # 4. Fuse age and reduced_cost with harmonic mean
    rc_abs = np.abs(reduced_cost)
    rc_max = np.max(rc_abs)
    rc_norm = rc_abs / max(rc_max, eps)
    
    freshness = 1.0 - age
    freshness = np.clip(freshness, 0.0, 1.0)
    
    h_mean = 2.0 / (1.0/(rc_norm + eps) + 1.0/(freshness + eps))

    # 5. Combine all components multiplicatively and add small bias to avoid zeros
    combined_score = dps * diversity_penalty * frac_tight_interaction * h_mean
    combined_score += eps

    # 6. Penalize variables at bound with low fractionality harshly
    at_bound = (sol_is_at_lb + sol_is_at_ub) > 0
    low_frac = sol_frac < 0.01
    penalty_mask = at_bound & low_frac
    combined_score[penalty_mask] *= 0.05

    # 7. Zero out near-integer variables (fractionality < 0.001)
    combined_score = np.where(sol_frac > 0.001, combined_score, 0.0)

    # 8. Normalize final score to [0,1]
    max_score = np.max(combined_score)
    if max_score > eps:
        variable_score = combined_score / max_score
    else:
        variable_score.fill(0.0)

    return variable_score