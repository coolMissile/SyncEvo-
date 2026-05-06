# import numpy as np
# indset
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

# import numpy as np
# # supply based on hem
# def select_variable(
#     num_vars, num_cons, num_edges,
#     coef_normalized, has_lb, has_ub,
#     sol_is_at_lb, sol_is_at_ub, sol_frac,
#     reduced_cost, age, sol_val,
#     inc_val, avg_inc_val, obj_cosine_similarity,
#     bias, is_tight, cons_age,
#     dualsol_val_normalized, edge_coef_normalized
# ):
#     eps = 1e-12
#     variable_score = np.zeros(num_vars, dtype=np.float64)
#     if num_vars == 0:
#         return variable_score

#     # 1. Compute dual perturbation sensitivity (DPS):
#     edges_per_var = max(1, num_edges // num_vars)
#     dps = np.zeros(num_vars, dtype=np.float64)

#     dual_norm_abs = np.abs(dualsol_val_normalized)
#     dual_norm_max = np.max(dual_norm_abs) if num_cons > 0 else 1.0
#     dual_norm_abs = dual_norm_abs / max(dual_norm_max, eps)

#     for v in range(num_vars):
#         start = v * edges_per_var
#         end = min(start + edges_per_var, num_edges)
#         if start < end and num_cons > 0:
#             cons_indices = np.floor(np.linspace(0, num_cons - 1, end - start)).astype(int)
#             edge_vals = np.abs(edge_coef_normalized[start:end])
#             dual_influence = np.sum(edge_vals * dual_norm_abs[cons_indices])
#             bound_gap = np.minimum(sol_frac[v], 0.5 - sol_frac[v]) / 0.25
#             dps[v] = dual_influence * bound_gap
#         else:
#             dps[v] = 0.0
            
#     dps_max = np.max(dps)
#     if dps_max > eps:
#         dps /= dps_max
#     else:
#         dps.fill(0.0)

#     # 2. Correlation clustering penalty:
#     diversity_penalty = np.ones(num_vars)
#     if num_cons > 0:
#         for v in range(num_vars):
#             start = v * edges_per_var
#             end = min(start + edges_per_var, num_edges)
#             if start < end:
#                 cons_indices = np.floor(np.linspace(0, num_cons - 1, end - start)).astype(int)
#                 val = obj_cosine_similarity[cons_indices]
#                 if val.size > 1:
#                     corr_mean = np.mean(np.abs(val))
#                     penalty = 1.0 / (1.0 + np.exp(12*(corr_mean - 0.7)))
#                     diversity_penalty[v] = penalty
#                 else:
#                     diversity_penalty[v] = 1.0
#             else:
#                 diversity_penalty[v] = 1.0
#     else:
#         diversity_penalty.fill(1.0)

#     # 3. Fractionality-tightness interaction score:
#     tightness_per_var = np.zeros(num_vars)
#     if num_cons > 0:
#         for v in range(num_vars):
#             start = v * edges_per_var
#             end = min(start + edges_per_var, num_edges)
#             if start < end:
#                 cons_indices = np.floor(np.linspace(0, num_cons - 1, end - start)).astype(int)
#                 tight_vals = is_tight[cons_indices]
#                 tightness_per_var[v] = np.mean(tight_vals) if tight_vals.size > 0 else 0.0
#     else:
#         tightness_per_var.fill(0.0)

#     frac_middle = 1.0 - 4.0 * (sol_frac - 0.25)**2
#     frac_middle = np.clip(frac_middle, 0.0, 1.0)
#     frac_tight_interaction = frac_middle * tightness_per_var

#     # 4. Fuse age and reduced_cost with harmonic mean
#     rc_abs = np.abs(reduced_cost)
#     rc_max = np.max(rc_abs)
#     rc_norm = rc_abs / max(rc_max, eps)
    
#     freshness = 1.0 - age
#     freshness = np.clip(freshness, 0.0, 1.0)
    
#     h_mean = 2.0 / (1.0/(rc_norm + eps) + 1.0/(freshness + eps))

#     # 5. Combine all components multiplicatively and add small bias to avoid zeros
#     combined_score = dps * diversity_penalty * frac_tight_interaction * h_mean
#     combined_score += eps

#     # 6. Penalize variables at bound with low fractionality harshly
#     at_bound = (sol_is_at_lb + sol_is_at_ub) > 0
#     low_frac = sol_frac < 0.01
#     penalty_mask = at_bound & low_frac
#     combined_score[penalty_mask] *= 0.05

#     # 7. Zero out near-integer variables (fractionality < 0.001)
#     combined_score = np.where(sol_frac > 0.001, combined_score, 0.0)

#     # 8. Normalize final score to [0,1]
#     max_score = np.max(combined_score)
#     if max_score > eps:
#         variable_score = combined_score / max_score
#     else:
#         variable_score.fill(0.0)

#     return variable_score








import numpy as np
# supply based on cut(valid&test)
import numpy as np

# 第0次
# def select_variable(num_vars, num_cons, num_edges,
#                     coef_normalized, has_lb, has_ub,
#                     sol_is_at_lb, sol_is_at_ub,
#                     sol_frac, reduced_cost,
#                     age, sol_val,
#                     inc_val, avg_inc_val,
#                     obj_cosine_similarity, bias,
#                     is_tight, cons_age,
#                     dualsol_val_normalized,
#                     edge_coef_normalized):
    
#     rng = np.random.default_rng()
    
#     # Initialize adaptive weights and parameters
#     max_iter = 5  # iterations for stochastic refinement
    
#     # Initial weight guesses
#     w_frac = 1.1
#     w_redcost = 0.8
#     w_incdev = 0.7
#     w_constr = 1.3
#     w_age = 0.5
#     w_corr = 0.6
    
#     # Calculate static intermediate values for reuse
#     # Fractionality score: peak near 0.25 fractional value, zero beyond 0.5
#     frac_score = np.maximum(0, 4 * sol_frac * (0.5 - sol_frac))  # peak at 0.25
    
#     # Reduced cost score: exponential decay of absolute reduced cost
#     rc_abs = np.abs(reduced_cost)
#     redcost_score = np.exp(-rc_abs)
    
#     # Incumbent deviation score: penalizes deviations from incumbent and avg incumbent
#     inc_val_filled = np.nan_to_num(inc_val, nan=sol_val)
#     avg_inc_val_filled = np.nan_to_num(avg_inc_val, nan=sol_val)
#     dev_inc = np.abs(sol_val - inc_val_filled)
#     dev_avg_inc = np.abs(sol_val - avg_inc_val_filled)
#     incdev_score = 1 / (1 + 1.5 * dev_inc + dev_avg_inc)
    
#     # Constraint participation and impact
#     tightness = is_tight * (1 - cons_age)
#     obj_cos_sim_pos = np.clip(obj_cosine_similarity, 0, None)
#     dual_impact = np.abs(dualsol_val_normalized) * np.tanh(np.abs(bias))
#     cons_impact_raw = tightness * obj_cos_sim_pos * dual_impact
    
#     if cons_impact_raw.size > 0:
#         cons_impact_norm = cons_impact_raw / (cons_impact_raw.max() + 1e-9)
#     else:
#         cons_impact_norm = np.zeros(num_cons)
    
#     mean_edge_coef = np.mean(np.abs(edge_coef_normalized)) if edge_coef_normalized.size > 0 else 0.0
#     mean_cons_impact = cons_impact_norm.mean() if cons_impact_norm.size > 0 else 0.0
    
#     constr_score_arr = np.full(num_vars, mean_edge_coef * mean_cons_impact)
    
#     # Age penalty with slight adaptive tuning in iterations
#     age_penalty = 1 - 0.4 * age
    
#     # Bound penalty: downweight variables at bounds
#     at_bound = (sol_is_at_lb + sol_is_at_ub) > 0
#     bound_penalty = np.where(at_bound, 0.5, 1.0)
    
#     # Variable correlation penalty using normalized objective coefficients
#     if num_vars > 1:
#         coef_norm = (coef_normalized - coef_normalized.mean()) / (coef_normalized.std() + 1e-9)
#         corr_penalty = 1 - w_corr * np.abs(coef_norm)
#         corr_penalty = np.clip(corr_penalty, 0.5, 1.0)
#     else:
#         corr_penalty = np.ones(num_vars)
    
#     # Initialize score and best score arrays for refinement
#     best_score = np.full(num_vars, -np.inf)
#     best_variable_score = np.zeros(num_vars)
    
#     # Adaptive stochastic search
#     for i in range(max_iter):
#         # Perturb weights adaptively with iteration-dependent scale shrinking
#         scale = 0.15 / (i + 1)
#         w_frac_i = np.clip(w_frac + rng.normal(0, scale), 0.8, 1.5)
#         w_redcost_i = np.clip(w_redcost + rng.normal(0, scale), 0.5, 1.2)
#         w_incdev_i = np.clip(w_incdev + rng.normal(0, scale), 0.4, 1.0)
#         w_constr_i = np.clip(w_constr + rng.normal(0, scale), 1.0, 2.0)
#         w_age_i = np.clip(w_age + rng.normal(0, scale / 2), 0.3, 0.7)
#         w_corr_i = np.clip(w_corr + rng.normal(0, scale / 2), 0.4, 0.8)
        
#         # Age penalty adaptation (mildly adjusted each iteration)
#         age_penalty_i = 1 - (0.35 + 0.05 * rng.normal()) * age
#         age_penalty_i = np.clip(age_penalty_i, 0.5, 1.0)
        
#         # Random perturbation scaled by age: younger variables get more exploration
#         rand_perturb = rng.normal(loc=1.0, scale=0.07 / (i + 1), size=num_vars) * (1 + 0.7 * (1 - age))
#         rand_perturb = np.clip(rand_perturb, 0.85, 1.15)
        
#         # Compose candidate variable score
#         variable_score = (
#             w_frac_i * frac_score +
#             w_redcost_i * redcost_score +
#             w_incdev_i * incdev_score +
#             w_constr_i * constr_score_arr +
#             w_age_i * age_penalty_i
#         )
#         variable_score *= bound_penalty
        
#         # New correlation penalty decreases importance adaptively each iteration
#         variable_score *= 1 - (w_corr_i * 0.5) * np.abs(coef_norm)
#         variable_score = np.clip(variable_score, 0, None)
#         variable_score *= rand_perturb
        
#         # Keep best scores across iterations
#         improved = variable_score > best_score
#         best_score = np.where(improved, variable_score, best_score)
#         best_variable_score = np.where(improved, variable_score, best_variable_score)
    
#     return variable_score

# 第二次
import numpy as np

def select_variable(
    num_vars, num_cons, num_edges,
    coef_normalized,
    has_lb, has_ub,
    sol_is_at_lb, sol_is_at_ub,
    sol_frac,
    reduced_cost,
    age,
    sol_val,
    inc_val,
    avg_inc_val,
    obj_cosine_similarity,
    bias,
    is_tight,
    cons_age,
    dualsol_val_normalized,
    edge_coef_normalized
):
    # Avoid division by zero by clipping sol_frac within (1e-6, 0.5)
    frac_clipped = np.clip(sol_frac, 1e-6, 0.5)
    frac_norm = frac_clipped / 0.5  # normalized fractionality [~0,1]

    # Complement of normalized reduced cost: shift and scale reduced cost between 0 and 1
    rc_abs = np.abs(reduced_cost)
    rc_max = rc_abs.max() if rc_abs.max() > 0 else 1.0
    rc_norm = rc_abs / rc_max
    rc_comp = 1 - rc_norm  # favor small reduced cost

    # Harmonic mean of fractionality and complement reduced cost
    # hmean = 2 * (a*b)/(a+b), giving balanced score emphasizing both parts
    harmonic_frac_rc = 2 * (frac_norm * rc_comp) / (frac_norm + rc_comp + 1e-12)

    # Age modulation: sine wave scaled to [0,1], period = 1 (normalized age)
    # This promotes variables whose age is neither too low nor too high
    age_mod = np.sin(np.pi * age)**2  # sin^2 shape

    # Bound penalty: if variable solution at bound, apply penalty; otherwise 1
    bound_flags = sol_is_at_lb.astype(float) + sol_is_at_ub.astype(float)  # 0,1, or 2
    bound_penalty = np.ones(num_vars)
    bound_penalty[bound_flags == 1] = 0.6
    bound_penalty[bound_flags == 2] = 0.2

    # Compute constraint influence for each variable via edges:
    # Group edges per variable approx., then propagate influence weighted by:
    # abs edge coef * is_tight * exp(-2 * cons_age) * abs dualsol_val * max(0,obj_cosine_similarity)
    edges_per_var = max(num_edges // num_vars, 1)
    variable_cons_inf = np.zeros(num_vars)
    for v in range(num_vars):
        start_idx = v * edges_per_var
        end_idx = min(start_idx + edges_per_var, num_edges)
        if start_idx < end_idx:
            edges = edge_coef_normalized[start_idx:end_idx]
            
            cons_idx = np.arange(start_idx, end_idx) % num_cons
            tightness = is_tight[cons_idx]
            age_decay = np.exp(-2 * cons_age[cons_idx])
            dual_abs = np.abs(dualsol_val_normalized[cons_idx])
            cos_sim_pos = np.clip(obj_cosine_similarity[cons_idx], 0, None)
            
            # Compute constraint influence vector per edge
            cons_inf = np.abs(edges) * tightness * age_decay * dual_abs * cos_sim_pos
            
            # Aggregate influence as weighted average normalized by sum weights
            weight_sum = np.sum(np.abs(edges)) + 1e-12
            variable_cons_inf[v] = np.sum(cons_inf) / weight_sum
        else:
            variable_cons_inf[v] = 0.0

    # Normalize variable_cons_inf to [0,1]
    max_inf = variable_cons_inf.max() if variable_cons_inf.max() > 0 else 1.0
    variable_cons_inf /= max_inf

    # Objective coefficient alignment factor: exponential form centered at zero coef
    coef_align = np.exp(2 * np.abs(coef_normalized))

    # Composite score as product of components emphasizing complementary effects
    variable_score = harmonic_frac_rc * age_mod * bound_penalty * variable_cons_inf * coef_align

    # Normalize final scores to [0,1]
    vmin, vmax = variable_score.min(), variable_score.max()
    if vmax > vmin:
        variable_score = (variable_score - vmin) / (vmax - vmin)
    else:
        variable_score = np.zeros_like(variable_score)

    return variable_score








