import numpy as np

#第一次
# def cut_selection_ratio(
    
#     num_cuts,
#     obj_parallelism,
#     efficacy,
#     support,
#     integral_support,
#     normalized_violation,
#     mean_coeff_cut,
#     max_coeff_cut,
#     min_coeff_cut,
#     std_coeff_cut,
#     mean_coeff_obj,
#     max_coeff_obj,
#     min_coeff_obj,
#     std_coeff_obj
# ):
#     if num_cuts == 0:
#         return 0.5

#     def norm(arr):
#         arr_min, arr_max = arr.min(), arr.max()
#         return (arr - arr_min) / (arr_max - arr_min) if arr_max > arr_min else np.ones_like(arr)

#     norm_eff = norm(efficacy)
#     norm_nv = norm(normalized_violation)
#     norm_op = norm(obj_parallelism)
#     norm_sup = norm(support)
#     norm_is = norm(integral_support)

#     # Adjust coefficient std by relative coefficient ranges in cuts and objective
#     cut_range = max_coeff_cut - min_coeff_cut
#     cut_range[cut_range == 0] = 1e-6
#     obj_range = max_coeff_obj - min_coeff_obj
#     obj_range[obj_range == 0] = 1e-6

#     rel_std_cut = std_coeff_cut / cut_range
#     rel_std_obj = std_coeff_obj / obj_range

#     # Diversity is inverse proportional to difference in relative std deviations
#     diversity = 1 - np.abs(rel_std_cut - rel_std_obj)
#     diversity = np.clip(diversity, 0, 1)

#     # Weighted score emphasizing efficacy, violation, objective parallelism, and diversity
#     w_eff = 0.35
#     w_nv = 0.25
#     w_op = 0.2
#     w_sup = 0.1
#     w_is = 0.05
#     w_div = 0.05

#     score = (
#         w_eff * norm_eff +
#         w_nv * norm_nv +
#         w_op * norm_op +
#         w_sup * norm_sup +
#         w_is * norm_is +
#         w_div * diversity
#     )

#     mean_score = score.mean()
#     median_score = np.median(score)
#     diff = mean_score - median_score

#     # Sigmoid transformation on diff to smoothly map to [0.5,1]
#     sigmoid = 1 / (1 + np.exp(-10 * diff))

#     selection_ratio = 0.5 + 0.5 * sigmoid
#     selection_ratio = min(max(selection_ratio, 0.5), 1.0)

#     return selection_ratio

# 第二次
def cut_selection_ratio(
    num_cuts,
    obj_parallelism,
    efficacy,
    support,
    integral_support,
    normalized_violation,
    mean_coeff_cut,
    max_coeff_cut,
    min_coeff_cut,
    std_coeff_cut,
    mean_coeff_obj,
    max_coeff_obj,
    min_coeff_obj,
    std_coeff_obj
):
    if num_cuts == 0:
        return 0.5

    def percentile_ranks(arr):
        ranks = np.argsort(np.argsort(arr))
        return ranks / max(1, len(arr) - 1)

    # Compute percentile ranks for relevant metrics
    pr_eff = percentile_ranks(efficacy)
    pr_nv = percentile_ranks(normalized_violation)
    pr_isd = percentile_ranks(std_coeff_cut)  # diversity proxy by coefficient std rank
    pr_op = percentile_ranks(obj_parallelism)
    pr_sup = percentile_ranks(support)

    # Combine ranks with weights, giving more weight to violation and diversity
    weights = np.array([0.3, 0.3, 0.2, 0.1, 0.1])
    combined_score = (
        weights[0] * pr_eff +
        weights[1] * pr_nv +
        weights[2] * pr_isd +
        weights[3] * pr_op +
        weights[4] * pr_sup
    )

    avg_score = combined_score.mean()

    # Piecewise linear scaling for selection ratio base (maps avg_score [0..1] -> [0.5..1])
    if avg_score < 0.3:
        base_ratio = 0.5 + (avg_score / 0.3) * 0.3  # 0.5 to 0.8
    elif avg_score < 0.7:
        base_ratio = 0.8 + ((avg_score - 0.3) / 0.4) * 0.15  # 0.8 to 0.95
    else:
        base_ratio = 0.95 + ((avg_score - 0.7) / 0.3) * 0.05  # 0.95 to 1.0

    base_ratio = min(base_ratio, 1.0)

    # Apply polynomial penalty on large cut sets to reduce ratio gently beyond 5000 cuts
    penalty = 1.0
    if num_cuts > 5000:
        x = (num_cuts - 5000) / 5000  # normalized over [0..]
        penalty = max(0.5, 1 - 0.3 * x**1.5)  # down to 0.5 min penalty gradually

    selection_ratio = base_ratio * penalty

    # Clamp final selection ratio to [0.5, 1.0]
    selection_ratio = float(np.clip(selection_ratio, 0.5, 1.0))

    return selection_ratio


