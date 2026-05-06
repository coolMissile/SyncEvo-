import random
import math

def myheurdiving_helper(mayrounddown, mayroundup, candsfrac, candsol,
                        nlocksdown, nlocksup, obj, objnorm,
                        pscostdown, pscostup, rootsolval,
                        nNonz, isBinary):

    EPS = 1e-14

    # Helper: compute deterministic base scores with lock and structural penalties,
    # objective effects, binary and near-integer bonuses
    def base_score(round_up):
        dist = 1.0 - candsfrac if round_up else candsfrac
        frac_center = 1.0 - abs(candsfrac - 0.5) * 2
        lr = 0.75 + 0.65 * frac_center
        power = 1.2 + 0.4 * frac_center

        psc_adj = (pscostup + EPS if round_up else pscostdown + EPS) * (dist ** power) * lr
        
        nlocks_dir = nlocksup if round_up else nlocksdown
        nlocks_opp = nlocksdown if round_up else nlocksup
        lock_pen = (1.0 + nlocks_dir ** 1.7) * (1.15 - dist) + 0.55 * nlocks_opp

        obj_sign = 1 if obj >= 0 else -1
        objnorm_safe = objnorm if objnorm > EPS else 1.0
        obj_delta = 0.0
        if abs(rootsolval) > EPS:
            obj_delta = (candsol - rootsolval) / objnorm_safe
        obj_effect = obj_sign * obj_delta * dist * 0.9 * (0.65 + 0.35 * frac_center)

        struct_exp = 1.10 + 0.3 * min(nNonz, 50) / 50
        struct_pen = (nNonz ** struct_exp) * 0.045

        binary_bonus = 0.0
        if isBinary:
            if candsfrac < 0.5:
                binary_bonus = 3.4 if not round_up else -1.8
            else:
                binary_bonus = 3.4 if round_up else -1.8

        nearint_bonus = max(0.0, 0.17 - dist) * 8.5

        return psc_adj - lock_pen + obj_effect + binary_bonus - struct_pen + nearint_bonus, dist, frac_center

    # Base deterministic scores
    score_down, dist_down, frac_center = base_score(False)
    score_up, dist_up, _ = base_score(True)

    # Adaptive noise magnitude scaled by fractional centrality and dynamic feedback (difference of base scores)
    base_diff = abs(score_up - score_down)
    noise_scale = 0.1 * frac_center * math.exp(-base_diff)
    noise_down = random.uniform(-noise_scale, noise_scale)
    noise_up = random.uniform(-noise_scale, noise_scale)

    # Add noise to encourage exploration escaping local minima
    score_down += noise_down
    score_up += noise_up

    # Feasibility filtered choice based on noisy scores but deterministic fallback if infeasible
    if mayrounddown and mayroundup:
        roundup = score_up > score_down or (abs(score_up - score_down) < 1e-15 and candsfrac >= 0.5)
    elif mayroundup:
        roundup = True
    elif mayrounddown:
        roundup = False
    else:
        # No feasible rounding direction (rare)
        roundup = True  # fallback

    # Final deterministically recomputed score for chosen direction (no noise)
    final_score = score_up if roundup else score_down

    # Safety final feasibility correction
    if roundup and not mayroundup:
        roundup = False
        final_score = score_down
    if (not roundup) and not mayrounddown:
        roundup = True
        final_score = score_up

    return score, roundup