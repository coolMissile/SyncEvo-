import numpy as np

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
) -> float:
    if num_cuts == 0:
        return 0.5

    def safe_norm(arr):
        rng = arr.max() - arr.min()
        return (arr - arr.min()) / rng if rng > 1e-12 else np.zeros_like(arr)

    # Normalize metrics
    norm_eff = safe_norm(efficacy) + 1e-12
    norm_vio = safe_norm(normalized_violation) + 1e-12
    norm_sup = safe_norm(support) + 1e-12
    norm_intsup = safe_norm(integral_support) + 1e-12
    norm_objpar = safe_norm(obj_parallelism) + 1e-12

    # Cut vs Obj coefficient magnitude similarity
    cut_feats = np.vstack([mean_coeff_cut, max_coeff_cut, min_coeff_cut, std_coeff_cut]).T
    obj_feats = np.vstack([mean_coeff_obj, max_coeff_obj, min_coeff_obj, std_coeff_obj]).T
    cut_norms = np.linalg.norm(cut_feats, axis=1) + 1e-12
    obj_norms = np.linalg.norm(obj_feats, axis=1) + 1e-12
    rel_coeff_quality = 1 - np.abs(cut_norms - obj_norms) / (cut_norms + obj_norms)
    norm_relcoeff = safe_norm(rel_coeff_quality) + 1e-12

    # Complexity penalty (dynamic with std dev mean)
    avg_std_coeff = np.mean(std_coeff_cut) + 1e-12
    complexity_penalty = 1 / (1 + 20 * avg_std_coeff)

    # Diversity metric: harmonic mean similarity inverse & average cosine similarity
    norm_cut_feats = cut_feats / (np.linalg.norm(cut_feats, axis=1, keepdims=True) + 1e-12)
    if num_cuts > 1:
        sim_mat = norm_cut_feats @ norm_cut_feats.T
        np.fill_diagonal(sim_mat, 0)
        triu_idx = np.triu_indices(num_cuts, k=1)
        sim_vals = sim_mat[triu_idx]
        sim_vals = np.clip(sim_vals, 1e-6, 1.0)
        diversity_harmonic = len(sim_vals) / np.sum(1.0 / sim_vals) if sim_vals.size > 0 else 0.0
        avg_sim = np.sum(sim_vals) / len(sim_vals) if sim_vals.size > 0 else 0.0
    else:
        diversity_harmonic = 0.0
        avg_sim = 0.0

    # Initialize adaptive weights (combining both algorithms' initial guesses)
    weights = np.array([0.335, 0.31, 0.135, 0.095, 0.125])  # eff, vio, sup, intsup, relcoeff
    momentum = np.zeros_like(weights)
    lr = 0.1
    beta = 0.7

    quality_feats = np.vstack([norm_eff, norm_vio, norm_sup, norm_intsup, norm_relcoeff]).T

    max_iter = 15
    for i in range(max_iter):
        scores = quality_feats @ weights

        # Trimmed mean to reduce outlier noise
        trim_lo = int(0.1 * num_cuts)
        trim_hi = num_cuts - trim_lo
        sorted_scores = np.sort(scores)
        trimmed_mean = (np.mean(sorted_scores[trim_lo:trim_hi]) if trim_hi > trim_lo else np.mean(sorted_scores))

        # Obj parallelism scaling favoring moderate parallelism
        objpar_median = np.median(obj_parallelism)
        scaled_objpar = 1 - 0.6 * safe_norm(np.array([objpar_median]))[0]

        # Entropy regularization on normalized score distribution
        p = (scores - scores.min()) + 1e-8
        p /= p.sum()
        entropy = -np.sum(p * np.log(p))
        entropy_norm = entropy / np.log(len(p))

        combined_score = (
            trimmed_mean * scaled_objpar * complexity_penalty
            - diversity_harmonic * 0.3
            - avg_sim * 0.25
            + 0.2 * entropy_norm
        )

        # Correlation-based gradient approximation for weight update
        corr = np.corrcoef(quality_feats.T, scores)[-1, :-1]
        corr = np.nan_to_num(corr)

        grad = corr - weights
        momentum = beta * momentum + (1 - beta) * grad

        # Stochastic perturbation (decaying magnitude)
        noise_scale = 0.025 * (1 - i / max_iter)
        momentum += np.random.normal(loc=0.0, scale=noise_scale, size=weights.shape)

        weights += lr * momentum
        weights = np.clip(weights, 0.05, 0.6)
        weights /= weights.sum()

        # Update complexity penalty adapting to score shifts
        complexity_penalty = 1 / (1 + 20 * avg_std_coeff * (1 + 0.1 * (trimmed_mean - 0.5)))

    # Sigmoid mapping to [0.5,1.0]
    L, k, x0 = 0.5, 14, 0.5
    sig_score = L + (1 - L) / (1 + np.exp(-k * (combined_score - x0)))

    selection_ratio = float(np.clip(sig_score, 0.5, 1.0))
    return selection_ratio