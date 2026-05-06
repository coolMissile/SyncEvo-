

def myheurdiving_helper(mayrounddown, mayroundup, candsfrac, candsol, nlocksdown, nlocksup, obj, objnorm, pscostdown, pscostup, rootsolval, nNonz, isBinary):
    """

    SCIP Diving Heuristic Scoring Function.

    Args:

        mayrounddown (bool): Can the variable be rounded down?
        mayroundup (bool): Can the variable be rounded up?
        candsfrac (float): Fractional part of the candidate's LP solution.
        candsol (float): The LP solution value of the candidate.
        nlocksdown (int): Number of constraints locking the variable downwards.
        nlocksup (int): Number of constraints locking the variable upwards.
        obj (float): Objective coefficient of the variable.
        objnorm (float): Norm of the objective vector.
        pscostdown (float): Pseudocost for rounding down.
        pscostup (float): Pseudocost for rounding up.
        rootsolval (float): Solution value at the root node.
        nNonz (int): Number of non-zero entries in the column.
        isBinary (bool): Is the variable binary?

    Returns:

        tuple: (score, roundup)
            score (float): Higher score means more preferred for diving.
            roundup (bool/int): True/1 to round up, False/0 to round down.

    """
    EPS = 1e-9
    MIN_PSEUDO = 1e-3
    MAX_PSEUDO = 1e6

    # Normalized objective magnitude (minimization assumed)
    obj_norm = abs(obj) / (objnorm + EPS) if objnorm > 0 else 0.0

    # Total locks and conflict indicator
    total_locks = nlocksdown + nlocksup
    conflict = nlocksdown * nlocksup

    # Risk factor: penalize variables that are heavily constrained (nonzeros, locks)
    risk_factor = 1.0 / (1.0 + 0.2 * total_locks + 0.1 * nNonz + 0.05 * conflict)

    # Adaptive fractional exponent:
    # Increase exponent when fractional part is near 0.5 (ambiguous direction)
    frac_mid = abs(candsfrac - 0.5)
    mid_penalty = 2.0 * (1.0 - 2.0 * frac_mid)  # 2 at 0.5, 0 at 0/1
    base_exp = 1.5 + 0.5 * isBinary
    frac_exp = base_exp + (0.5 + 0.5 * isBinary) * max(0.0, mid_penalty)
    frac_exp = max(1.2, frac_exp)

    # Objective sign bonus: for minimization, rounding down helps if obj > 0, hurts if obj < 0
    obj_sign_down = 1.0 if obj > 0 else -1.0 if obj < 0 else 0.0
    obj_sign_up = -obj_sign_down  # opposite

    def compute_score(direction):
        if direction == 'down':
            if not mayrounddown:
                return -1e100
            locks_dir = nlocksdown
            locks_other = nlocksup
            pseudo_raw = pscostdown
            frac_factor = (1.0 - candsfrac) ** frac_exp
            root_diff = max(0.0, candsol - rootsolval)  # moving toward root if positive
            obj_sign = obj_sign_down
        else:
            if not mayroundup:
                return -1e100
            locks_dir = nlocksup
            locks_other = nlocksdown
            pseudo_raw = pscostup
            frac_factor = candsfrac ** frac_exp
            root_diff = max(0.0, rootsolval - candsol)
            obj_sign = obj_sign_up

        # Clamp pseudocost
        pseudo = max(MIN_PSEUDO, min(pseudo_raw, MAX_PSEUDO))

        # Pseudocost penalty: lower is better (less objective degradation)
        # Use inverse, but cap to avoid extreme values
        pseudo_factor = 1.0 / (1.0 + pseudo)

        # Lock factor: prefer fewer locks in the direction; also consider opposite locks
        opp_weight = 0.2 + 0.3 * (total_locks / (1.0 + total_locks))
        lock_factor = 1.0 / (1.0 + locks_dir + opp_weight * locks_other)

        # Objective improvement factor: give bonus when rounding aligns with objective sign
        obj_bonus = 1.0 + 0.15 * obj_sign * obj_norm
        obj_bonus = max(0.5, min(1.5, obj_bonus))

        # Root alignment factor: small deviation from root is safer (capped)
        root_factor = 1.0 + 0.1 * min(root_diff, 1.0)

        # Combine factors
        score = risk_factor * frac_factor * lock_factor * pseudo_factor * obj_bonus * root_factor
        return score

    score_down = compute_score('down')
    score_up = compute_score('up')

    if score_down >= score_up:
        return score_down, False
    else:
        return score_up, True

