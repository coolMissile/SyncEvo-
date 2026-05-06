import numpy as np
import time
from pyscipopt import Model
import traceback
import pytz
from datetime import datetime
import copy
import concurrent.futures
import pyscipopt as scip
from pyscipopt import SCIP_RESULT
import os
# from logger import logger
import copy
import torch
from pointer_net import PointerNetwork, CutsPercentPolicy
import types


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
# 第一次

import numpy as np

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

#     def percentile_ranks(arr):
#         ranks = np.argsort(np.argsort(arr))
#         return ranks / max(1, len(arr) - 1)

#     # Compute percentile ranks for relevant metrics
#     pr_eff = percentile_ranks(efficacy)
#     pr_nv = percentile_ranks(normalized_violation)
#     pr_isd = percentile_ranks(std_coeff_cut)  # diversity proxy by coefficient std rank
#     pr_op = percentile_ranks(obj_parallelism)
#     pr_sup = percentile_ranks(support)

#     # Combine ranks with weights, giving more weight to violation and diversity
#     weights = np.array([0.3, 0.3, 0.2, 0.1, 0.1])
#     combined_score = (
#         weights[0] * pr_eff +
#         weights[1] * pr_nv +
#         weights[2] * pr_isd +
#         weights[3] * pr_op +
#         weights[4] * pr_sup
#     )

#     avg_score = combined_score.mean()

#     # Piecewise linear scaling for selection ratio base (maps avg_score [0..1] -> [0.5..1])
#     if avg_score < 0.3:
#         base_ratio = 0.5 + (avg_score / 0.3) * 0.3  # 0.5 to 0.8
#     elif avg_score < 0.7:
#         base_ratio = 0.8 + ((avg_score - 0.3) / 0.4) * 0.15  # 0.8 to 0.95
#     else:
#         base_ratio = 0.95 + ((avg_score - 0.7) / 0.3) * 0.05  # 0.95 to 1.0

#     base_ratio = min(base_ratio, 1.0)

#     # Apply polynomial penalty on large cut sets to reduce ratio gently beyond 5000 cuts
#     penalty = 1.0
#     if num_cuts > 5000:
#         x = (num_cuts - 5000) / 5000  # normalized over [0..]
#         penalty = max(0.5, 1 - 0.3 * x**1.5)  # down to 0.5 min penalty gradually

#     selection_ratio = base_ratio * penalty

#     # Clamp final selection ratio to [0.5, 1.0]
#     selection_ratio = float(np.clip(selection_ratio, 0.5, 1.0))

#     return selection_ratio
#第二次

import numpy as np

# def cut_selection_ratio(num_cuts, obj_parallelism, efficacy, support, integral_support,
#                         normalized_violation, mean_coeff_cut, max_coeff_cut, min_coeff_cut,
#                         std_coeff_cut, mean_coeff_obj, max_coeff_obj, min_coeff_obj, std_coeff_obj):
    
#     # Normalize efficacy (0-1):
#     eff_min, eff_max = efficacy.min(), efficacy.max()
#     eff_norm = (efficacy - eff_min) / (eff_max - eff_min + 1e-9)
    
#     # Normalize violation (0-1):
#     vio_min, vio_max = normalized_violation.min(), normalized_violation.max()
#     vio_norm = (normalized_violation - vio_min) / (vio_max - vio_min + 1e-9)
    
#     # integral_support already between 0 and 1
    
#     # Compute a combined cut score emphasizing efficacy, violation, and integral_support (weights chosen heuristically)
#     cut_score = 0.5 * eff_norm + 0.3 * vio_norm + 0.2 * integral_support
    
#     # Sort scores descending
#     sorted_scores = np.sort(cut_score)[::-1]
    
#     # Take top 10% or at least 1 cut to get average top score
#     top_k = max(1, int(0.1 * num_cuts))
#     avg_top_score = np.mean(sorted_scores[:top_k])
    
#     # Calculate selection ratio:
#     # More cuts available → be more selective (decrease ratio),
#     # higher average top score → select more cuts,
#     # keep ratio between 1% and 100%
#     base_ratio = avg_top_score * 50  # scale base from (0 to 50)
#     ratio = base_ratio / (np.log1p(num_cuts))  # penalize by total cuts (log scale)
    
#     selection_ratio = float(np.clip(ratio, 0.01, 1.0))
    
#     return selection_ratio
#第三次


import numpy as np

# def cut_selection_ratio(num_cuts, obj_parallelism, efficacy, support, integral_support,
#                         normalized_violation, mean_coeff_cut, max_coeff_cut, min_coeff_cut,
#                         std_coeff_cut, mean_coeff_obj, max_coeff_obj, min_coeff_obj, std_coeff_obj):
    
#     # Normalize normalized_violation (0-1):
#     vio_min, vio_max = normalized_violation.min(), normalized_violation.max()
#     vio_norm = (normalized_violation - vio_min) / (vio_max - vio_min + 1e-9)
    
#     # Normalize efficacy (0-1):
#     eff_min, eff_max = efficacy.min(), efficacy.max()
#     eff_norm = (efficacy - eff_min) / (eff_max - eff_min + 1e-9)
    
#     # Normalize integral_support inversely (0-1), lower integral support preferred
#     int_sup_min, int_sup_max = integral_support.min(), integral_support.max()
#     int_sup_norm = 1 - (integral_support - int_sup_min) / (int_sup_max - int_sup_min + 1e-9)
    
#     # Combined cut score emphasizing violation (0.4), efficacy (0.4), and inverse integral support (0.2)
#     cut_score = 0.4 * vio_norm + 0.4 * eff_norm + 0.2 * int_sup_norm
    
#     # Sort scores descending
#     sorted_scores = np.sort(cut_score)[::-1]
    
#     # Take top 20% or at least 1 cut for median top score
#     top_k = max(1, int(0.20 * num_cuts))
#     median_top_score = np.median(sorted_scores[:top_k])
    
#     # Calculate selection ratio:
#     # Use log scale on num_cuts for gentler decrease as num_cuts grow
#     base_ratio = median_top_score * 30
#     penalty = np.log1p(num_cuts)  # log(1 + num_cuts)
    
#     ratio = base_ratio / penalty
    
#     selection_ratio = float(np.clip(ratio, 0.01, 1.0))
    
#     return selection_ratio

#第四次

import numpy as np

def cut_selection_ratio(num_cuts, obj_parallelism, efficacy, support, integral_support, normalized_violation,
                        mean_coeff_cut, max_coeff_cut, min_coeff_cut, std_coeff_cut,
                        mean_coeff_obj, max_coeff_obj, min_coeff_obj, std_coeff_obj):
    if num_cuts == 0:
        return 1.0

    def normalize(x):
        rng = x.max() - x.min()
        return (x - x.min()) / rng if rng > 0 else np.zeros_like(x)

    # Normalize main metrics
    viol_norm = normalize(normalized_violation)
    obj_par_norm = normalize(obj_parallelism)
    eff_norm = normalize(efficacy)
    int_sup_norm = normalize(integral_support)

    # Complexity metric: coefficient spread relative to obj coeff spread
    coeff_spread_cut = max_coeff_cut - min_coeff_cut
    coeff_spread_obj = max_coeff_obj - min_coeff_obj
    coeff_spread_rel = np.zeros_like(coeff_spread_cut)
    mask = coeff_spread_obj > 1e-12
    coeff_spread_rel[mask] = coeff_spread_cut[mask] / coeff_spread_obj[mask]
    coeff_spread_norm = normalize(coeff_spread_rel)

    # Diversity emphasis using inverse support
    div_norm = 1 - normalize(support)

    # Composite score with updated weights:
    # Violation and obj_parallelism strongest emphasis,
    # efficacy and integral support reduced,
    # coefficient complexity now with stronger penalty,
    # diversity maintains small weight
    score = (0.35 * viol_norm + 0.35 * obj_par_norm +
             0.10 * eff_norm + 0.05 * int_sup_norm +
             0.10 * div_norm + 0.05 * (1 - coeff_spread_norm))

    # Use median and variance to reduce skewness influence and control spread
    median_score = np.median(score)
    var_score = np.var(score)

    # Base ratio defined by proportion above median (should be ~0.5), adjusted by variance
    above_med = np.sum(score > median_score)
    base_ratio = above_med / num_cuts if num_cuts > 0 else 0.5

    # Modified nonlinear scaling: increase selection when variance is low (uniform promising cuts),
    # decreased selection ratio when variance is high (diverse qualities)
    var_scale = 1 - np.tanh(4 * var_score)

    if num_cuts < 30:
        ratio = 0.7 * base_ratio + 0.3 * var_scale
    elif num_cuts < 150:
        ratio = 0.4 + 0.4 * base_ratio * var_scale
    else:
        ratio = 0.2 + 0.3 * base_ratio * var_scale

    selection_ratio = float(np.clip(ratio, 0.01, 1.0))
    return selection_ratio

#第五次

CutFeatureNum = 12
AdvancedCutFeatureNum=13
model_base_path = {
    'indset': "../../model/indset",
    'facility':'../../model/facility',
    'setcover':'../../model/setcover',
    'supply': "../../model/supply",
}
test_model_file = {
    'indset': "itr_69.pkl",
    'facility': "itr_84.pkl",
    'setcover':'itr_96.pkl',
    'supply': "itr_45.pkl",
}
DATATYPE = 'supply'

import torch.multiprocessing as mp
import time


import traceback

def beijing_time():
            tz = pytz.timezone("Asia/Shanghai")
            return datetime.now(tz).strftime("%Y-%m-%d %H:%M:%S")


original_print = print

# 重写 print
def print(*args, **kwargs):
    timestamp = beijing_time()
    # 在原来的内容前加上时间戳
    original_print(f"[{timestamp}]", *args, **kwargs,flush=True)
def greedy_one(now_instance_data, eva, cutsel_percent_policy=None, policy=None):
    try:
        # 在子进程里创建模块
        new_code = eva
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            heuristic_module = types.ModuleType("heuristic_module")
            print("Executing code string")
            exec(new_code, heuristic_module.__dict__)
            print("Code string executed successfully")
            sys.modules[heuristic_module.__name__] = heuristic_module

        eva = heuristic_module  # 现在 eva 是在子进程内创建的

        # 初始化环境
        env = SCIPCutSelEnv(now_instance_data, 1, 1)
        env.reset()

        # 创建Agent
        cutsel_agent = HierarchyCutSelectAgent(env.m, eva, cutsel_percent_policy, policy)

        # 执行step并监控异常
        try:
            env_step_info = env.step(cutsel_agent)
        except Exception as e_step:
            print(f"[greedy_one_cut] Step failed: {e_step}")
            with open("../log/error.log", "a") as f:
                f.write(f"[{beijing_time()}] Step failed for {now_instance_data}: {e_step}\n")
                f.flush()
            return None

        print(f"message from greedy_one: {env_step_info}")
        with open("../log/greedy.log", "a") as f:
            f.write(f"[{beijing_time()}] QWQ.{env_step_info}\n")
            f.flush()

        state_action_dict = cutsel_agent.get_data()
        return [env_step_info, state_action_dict]

    except Exception as e_outer:
        # 捕获模块构建或初始化环境的异常
        print(f"[greedy_one] Outer error: {e_outer}")
        with open("../log/error.log", "a") as f:
            f.write(f"[{beijing_time()}] Outer error for {now_instance_data}: {e_outer}\n")
            f.flush()
        return None


def run_with_timeout(time_limit, func, *args, **kwargs):
          """Run function func within time_limit seconds, return None if timeout"""
          with concurrent.futures.ThreadPoolExecutor() as executor:
              future = executor.submit(func, *args, **kwargs)
              try:
                  # Wait for result, at most time_limit seconds
                  return future.result(timeout=time_limit)
              except concurrent.futures.TimeoutError:
                  # Timeout, return None
                  with open("../log/error.log", "a") as f:
                      f.write(f"[{beijing_time()}] Function {func.__name__} timed out after {time_limit} seconds.\n")
                      f.flush()
                  print(f"Function {func.__name__} timed out after {time_limit} seconds.")
                  return None

import warnings
import sys

def log_listener(queue, log_file):
    """主进程日志监听器，将队列中的消息写入文件"""
    with open(log_file, "a", encoding="utf-8") as f:
        while True:
            msg = queue.get()
            if msg == "STOP":   # 结束标志
                break
            f.write(msg + "\n")
            f.flush()
def worker_func_wrapper(queue, i, now_instance_data, eva, cutsel_percent_policy, policy):
    """独立进程执行任务的顶层函数（可被pickle）"""
    try:
        result = run_with_timeout(300, greedy_one, now_instance_data, eva, cutsel_percent_policy, policy)
        queue.put((i, result, now_instance_data))
    
    except Exception as e:
        print(f"[Worker {i}] Error: {e}")
        traceback.print_exc()
        with open("../log/error.log", "a") as f:
            f.write(f"[Worker {i}] Error: {e}\n")
            f.flush()
        queue.put((i, None, now_instance_data))


def advanced_cut_feature_generator(scip_cutsel_env, cuts):#遍历每个cut，计算系数、是否超出边界等等
    # add normalized violation feature
    def _get_cut_coeff_stats(cut): #返回系数，包括均值，最大值，最小值，标准差
        coeffs = cut.getVals()
        
        return np.mean(coeffs), np.max(coeffs), np.min(coeffs), np.std(coeffs)

    def _get_obj_coeff_stats(scip_cutsel_env):#计算系数
        vars = scip_cutsel_env.getVars()
        obj_coeffs = [var.getObj() for var in vars]
        
        return np.mean(obj_coeffs), np.max(obj_coeffs), np.min(obj_coeffs), np.std(obj_coeffs)

    def compute_normalized_violation_scores(cut): #计算是否超出左约束和右约束
        lhs = cut.getLhs()
        rhs = cut.getRhs()
        cons = cut.getConstant()
        coeffs = cut.getVals()
        cols = cut.getCols()
        col_solution_value = [col.getPrimsol() for col in cols]
        lp_cut_value = np.dot(coeffs, col_solution_value) + cons
        if lp_cut_value < lhs:
            violation = (lhs - lp_cut_value) / abs(lhs+1e-1+1e-2)
            # violation = (lhs - lp_cut_value)
        elif lp_cut_value > rhs:
            violation = (lp_cut_value - rhs) / abs(rhs+1e-1+1e-2)
            # violation = (lp_cut_value - rhs)
        else:
            violation = 0.

        violation = max(0, violation)
        return violation
    
    # cut feature constructor utils
    def _get_integral_support(cut, model): #计算非零整数变量占比
        nonz_coeff_cut = cut.getNNonz()
        # cols = cut.getCols()
        # cols_cur_lp = [col for col in cols if col.getLPPos() != -1]
        # nonz_coeff_integer = sum([1 for col in cols_cur_lp if col.isIntegral()])
        nonz_coeff_integer = model.getRowNumIntCols(cut)
        
        return float(nonz_coeff_integer / (nonz_coeff_cut + 1e-3))
    
    
    cut_features = np.zeros((len(cuts), AdvancedCutFeatureNum))
    mean_coeff_obj, max_coeff_obj, min_coeff_obj, std_coeff_obj = _get_obj_coeff_stats(scip_cutsel_env)
    for i, cut in enumerate(cuts):
        obj_parall = scip_cutsel_env.getRowObjParallelism(cut)
        eff = scip_cutsel_env.getCutEfficacy(cut)
        # directed_cut_off_distance = scip_cutsel_env.getCutLPSolCutoffDistance(cut, best_primal_sol)
        # nonz_coeff_cut = cut.getNLPNonz()
        nonz_coeff_cut = cut.getNNonz()
        num_vars = scip_cutsel_env.getNVars()
        support = float(nonz_coeff_cut / (num_vars + 1e-3))
        # st_int_support = time.time()
        integral_support = _get_integral_support(cut, scip_cutsel_env)
        # time test debug
        # st_nv_end_int_support = time.time()
        normalized_violation = compute_normalized_violation_scores(cut)
        # et_nv = time.time()
        
        mean_coeff_cut, max_coeff_cut, min_coeff_cut, std_coeff_cut = _get_cut_coeff_stats(cut) # 统计量包不包括0 系数呢？
        # et_cut_coeff = time.time()
        # mean_obj_coeff = time.time()
        # print(f"steps: {i}, time_int_support: {st_nv_end_int_support-st_int_support}")
        # print(f"steps: {i}, time_nv: {et_nv-st_nv_end_int_support}")
        # print(f"steps: {i}, time cut coeff: {et_cut_coeff - et_nv}")
        # print(f"steps: {i}, time obj coeff: {mean_obj_coeff - et_cut_coeff}")
        
        cut_feature = [
            obj_parall,
            eff,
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
        ]
        cut_features[i,:] = np.array(cut_feature)    
    return cut_features

def extract_cut_feature_arrays_1d(cut_features):
    """
    输入:
        cut_features: np.array of shape (cut_num, 13)
    输出:
        每个特征单独的一维 np.array，shape = (cut_num,)
    """
    cut_num = cut_features.shape[0]  # 计算 cut_num
    
    # 提取每个特征，shape = (cut_num,)
    obj_parall           = cut_features[:, 0]
    eff                  = cut_features[:, 1]
    support              = cut_features[:, 2]
    integral_support     = cut_features[:, 3]
    normalized_violation = cut_features[:, 4]
    mean_coeff_cut       = cut_features[:, 5]
    max_coeff_cut        = cut_features[:, 6]
    min_coeff_cut        = cut_features[:, 7]
    std_coeff_cut        = cut_features[:, 8]
    mean_coeff_obj       = cut_features[:, 9]
    max_coeff_obj        = cut_features[:, 10]
    min_coeff_obj        = cut_features[:, 11]
    std_coeff_obj        = cut_features[:, 12]
    
    return (cut_num, obj_parall, eff, support, integral_support, normalized_violation,
            mean_coeff_cut, max_coeff_cut, min_coeff_cut, std_coeff_cut,
            mean_coeff_obj, max_coeff_obj, min_coeff_obj, std_coeff_obj)


class CutSelectAgent(scip.scip.Cutsel):
    def __init__(
        self,
        scip_model,
        eva,
        cutsel_percent_policy = None,
        policy = None,
        select_num = 4,
    ):
        super().__init__()
        self.scip_model = scip_model
        self.eva = eva
        self.select_num = select_num
        self.data = {}
        # self.cuts_info ={}
        self.lp_info = {
            "lp_solution_value": [],
            "lp_solution_integer_var_value": []
        }
        self.decode_type = 'greedy'
        self.cutsel_percent_policy = cutsel_percent_policy
        self.policy = policy
        self.device = 'cuda:0'

    def get_data(self):
        return self.data

    def get_lp_info(self):
        return self.lp_info

    # def get_cuts_info(self):
    #     return self.cuts_info
        
    def free_problem(self):
        self.scip_model.freeProb()

class HierarchyCutSelectAgent(CutSelectAgent):
    def __init__(
        self,
        scip_model,
        eva,
        cutsel_percent_policy = None,
        policy = None,
        select_num = 4,
    ):
        CutSelectAgent.__init__(
            self,
            scip_model,
            eva,
            cutsel_percent_policy,
            policy
        )
        
    @staticmethod
    def beijing_time():
          tz = pytz.timezone("Asia/Shanghai")
          return datetime.now(tz).strftime("%Y-%m-%d %H:%M:%S")
    def cutselselect(self, cuts, forcedcuts, root, maxnselectedcuts):
        '''first method called in each iteration in the main solving loop. '''
        # this method needs to be implemented by the user
        print(f"forcedcuts length: {len(forcedcuts)}")
        print(f"len cuts: {len(cuts)}")
        num_cuts = len(cuts)
        # cur_lp_info = self._get_lp_info()
        # for k in cur_lp_info.keys():
        #     self.lp_info[k].append(cur_lp_info[k])
        if num_cuts <= 1:
            return {
                'cuts': cuts, # selected sorted cuts
                'nselectedcuts': 1, # num of selected cuts
                'result': SCIP_RESULT.SUCCESS
            }
        
        st_before_input = time.time()

        # compute states
        cuts_features = advanced_cut_feature_generator(self.scip_model, cuts)
        cut_num, obj_parall, eff, support, integral_support, normalized_violation, \
            mean_coeff_cut, max_coeff_cut, min_coeff_cut, std_coeff_cut, \
            mean_coeff_obj, max_coeff_obj, min_coeff_obj, std_coeff_obj = extract_cut_feature_arrays_1d(cuts_features)

        et_feature_extractor = time.time()
        # normalize states
        input_idxs = []
        self.select_num = int(len(cuts)*0.5)
        sel_cuts_num = min(int(self.select_num), int(maxnselectedcuts))
        sel_cuts_num = max(sel_cuts_num, 2)
        cut_radio = cut_selection_ratio(
                int(cut_num),
                obj_parall,
                eff,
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
                std_coeff_obj,
                )
        sel_cuts_percent = float(cut_radio)
        print("cut_radio from eva: ", cut_radio)
        if self.policy is not None:
            input_cuts = torch.from_numpy(cuts_features).to(self.device)
            input_cuts = input_cuts.reshape(input_cuts.shape[0], 1, input_cuts.shape[1])
            # with torch.no_grad():
            #     if self.decode_type == 'greedy':
            #         deterministic = True
            #     else:
            #         deterministic = False
            #     raw_sel_cuts_percent = self.cutsel_percent_policy.action(
            #         input_cuts.float(), deterministic=deterministic)
            # print("sel_cuts_percent: ", raw_sel_cuts_percent.item())
            # sel_cuts_percent = raw_sel_cuts_percent.item() * 0.5 + 0.5
            
            sel_cuts_num = min(int(num_cuts * sel_cuts_percent),
                            int(maxnselectedcuts))
            sel_cuts_num = max(sel_cuts_num, 2)
            print(f"使用 policy, sel_cuts_num: {sel_cuts_num}, before: {int(len(cuts)*0.5)}")
            with torch.no_grad():
                # (list of tensor, list of tensor)
                _, input_idxs = self.policy(
                    input_cuts.float(), sel_cuts_num, self.decode_type)
            idxes = [input.cpu().detach().item() for input in input_idxs]
            assert len(set(idxes)) == len(idxes)  # 保证选择的idxes 没有重复的！
        else:
            for i in range(sel_cuts_num):
                # print(f"[{self.beijing_time()}] steps: {i}")
                cut_score = self.eva.select_cut(
                    int(cut_num),
                    obj_parall,
                    eff,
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
                    std_coeff_obj,
                    input_idxs,
                    )
                # cut_score = np.array(cut_score)
                # # 第一次选择最大值索引
                # max_idx = int(np.argmax(cut_score)) 
                # if max_idx in input_idxs:
                #     print(f"[{self.beijing_time()}]Warning: cut index {max_idx} has already been selected!")
                #     # 排除已选索引再选
                #     masked_score = cut_score.copy()
                #     masked_score[input_idxs] = -np.inf
                #     max_idx = int(np.argmax(masked_score))
                #     print(f"[{self.beijing_time()}]Selecting next highest scoring cut index {max_idx} instead.")
                # else:
                #     print(f"[{self.beijing_time()}]Selecting cut index {max_idx} as it has the highest score.")
                # input_idxs.append(max_idx)
                # print(f"[{self.beijing_time()}] cut scores: {cut_score}")
                max_score = np.max(cut_score)
                max_indices = np.where(cut_score == max_score)[0]
                max_indices = [idx for idx in max_indices if idx not in input_idxs]
                if len(max_indices) == 0 :
                    # print(f"[{self.beijing_time()}] Warning: all highest scoring cuts have already been selected!")
                    # 如果所有最高分都已被选，可以选择次高分或返回-1
                    masked_score = cut_score.copy()
                    masked_score[input_idxs] = -np.inf
                    next_max_idx = int(np.argmax(masked_score))
                    # print(f"[{self.beijing_time()}] Selecting next highest scoring cut index {next_max_idx} instead.")
                    max_indices = next_max_idx
                # else:
                #     print(f"[{self.beijing_time()}] Selecting cut indices {max_indices} as they have the highest score.")

                input_idxs.extend(max_indices)
                if len(input_idxs) >= sel_cuts_num:
                    break


        print("实际选择的cut数量为:", len(input_idxs)," 计划选择的cut数量为:", sel_cuts_num)
        # idxes = input_idxs.copy()  # 或者 idxes = list(input_idxs)

        # assert len(set(idxes))==len(idxes) # 保证选择的idxes 没有重复的！
        all_idxes = list(range(num_cuts))
        not_sel_idxes = list(set(all_idxes).difference(idxes))
        sorted_cuts = [cuts[idx] for idx in idxes]
        not_sel_cuts = [cuts[n_idx] for n_idx in not_sel_idxes]
        sorted_cuts.extend(not_sel_cuts)
        # debug
        # sorted_cuts = cuts
        # 只log 第一次cut 处的state 和 action
        if not self.data:
            self.data = {
                "state": cuts_features,
                "action": idxes,
                "sel_cuts_num": sel_cuts_num,
            }

        return {
            'cuts': sorted_cuts, # selected sorted cuts
            'nselectedcuts': sel_cuts_num, # num of selected cuts
            'result': SCIP_RESULT.SUCCESS
        }

    def get_high_level_data(self):
        return self.high_level_data

class SCIPCutSelEnv():
    def __init__(
        self,
        instance_file_path,
        scip_seed,
        seed,
        scip_time_limit=180,
        single_instance_file=None,
    ):
        self.instance_file_path = instance_file_path
        self.single_instance_file = single_instance_file
        self.scip_seed = scip_seed
        self.seed = seed
        self.scip_time_limit = scip_time_limit
        self.init_scip_kwargs = {
            'max_rounds_root': 1,
            'presolving': True,
            'separating': True,
            'conflict': True,
            'heuristics': True
        }

        # self.reset()
        self.set_seed()

    def _set_scip_separator_params(self, max_rounds_root=-1, max_rounds=-1, max_cuts_root=10000, max_cuts=10000,
                                   frequency=10):#1 1 10000 1000 10
        """
        Function for setting the separator params in SCIP. It goes through all separators, enables them at all points
        in the solving process,
        Args:
            scip: The SCIP Model object
            max_rounds_root: The max number of separation rounds that can be performed at the root node
            max_rounds: The max number of separation rounds that can be performed at any non-root node
            max_cuts_root: The max number of cuts that can be added per round in the root node
            max_cuts: The max number of cuts that can be added per node at any non-root node
            frequency: The separators will be called each time the tree hits a new multiple of this depth
        Returns:
            The SCIP Model with all the appropriate parameters now set
        """

        assert type(max_cuts) == int and type(max_rounds) == int
        assert type(max_cuts_root) == int and type(max_rounds_root) == int

        model = self.m

        # First for the aggregation heuristic separator
        model.setParam('separating/aggregation/freq', frequency)
        model.setParam('separating/aggregation/maxrounds', max_rounds)#非根节点最大分离轮次：1
        model.setParam('separating/aggregation/maxroundsroot', max_rounds_root)#根节点最大分离轮次：1
        model.setParam('separating/aggregation/maxsepacuts', max_cuts)#：10
        model.setParam('separating/aggregation/maxsepacutsroot', max_cuts_root)#根节点最大添加切平面数量：10000

        # Now the Chvatal-Gomory w/ MIP separator
        # model.setParam('separating/cgmip/freq', frequency)
        # model.setParam('separating/cgmip/maxrounds', max_rounds)
        # model.setParam('separating/cgmip/maxroundsroot', max_rounds_root)
 
        # The clique separator
        model.setParam('separating/clique/freq', frequency)
        model.setParam('separating/clique/maxsepacuts', max_cuts)

        # The close-cuts separator
        model.setParam('separating/closecuts/freq', frequency)

        # The CMIR separator
        model.setParam('separating/cmir/freq', frequency)

        # The Convex Projection separator
        model.setParam('separating/convexproj/freq', frequency)
        model.setParam('separating/convexproj/maxdepth', -1)

        # The disjunctive cut separator
        model.setParam('separating/disjunctive/freq', frequency)
        model.setParam('separating/disjunctive/maxrounds', max_rounds)
        model.setParam('separating/disjunctive/maxroundsroot', max_rounds_root)
        model.setParam('separating/disjunctive/maxinvcuts', max_cuts)
        model.setParam('separating/disjunctive/maxinvcutsroot', max_cuts_root)
        model.setParam('separating/disjunctive/maxdepth', -1)

        # The separator for edge-concave function
        model.setParam('separating/eccuts/freq', frequency)
        model.setParam('separating/eccuts/maxrounds', max_rounds)
        model.setParam('separating/eccuts/maxroundsroot', max_rounds_root)
        model.setParam('separating/eccuts/maxsepacuts', max_cuts)
        model.setParam('separating/eccuts/maxsepacutsroot', max_cuts_root)
        model.setParam('separating/eccuts/maxdepth', -1)

        # The flow cover cut separator
        model.setParam('separating/flowcover/freq', frequency)

        # The gauge separator
        model.setParam('separating/gauge/freq', frequency)

        # Gomory MIR cuts
        model.setParam('separating/gomory/freq', frequency)
        model.setParam('separating/gomory/maxrounds', max_rounds)
        model.setParam('separating/gomory/maxroundsroot', max_rounds_root)
        model.setParam('separating/gomory/maxsepacuts', max_cuts)
        model.setParam('separating/gomory/maxsepacutsroot', max_cuts_root)

        # The implied bounds separator
        model.setParam('separating/impliedbounds/freq', frequency)

        # The integer objective value separator
        model.setParam('separating/intobj/freq', frequency)

        # The knapsack cover separator
        model.setParam('separating/knapsackcover/freq', frequency)

        # The multi-commodity-flow network cut separator
        model.setParam('separating/mcf/freq', frequency)
        model.setParam('separating/mcf/maxsepacuts', max_cuts)
        model.setParam('separating/mcf/maxsepacutsroot', max_cuts_root)

        # The odd cycle separator
        model.setParam('separating/oddcycle/freq', frequency)
        model.setParam('separating/oddcycle/maxrounds', max_rounds)
        model.setParam('separating/oddcycle/maxroundsroot', max_rounds_root)
        model.setParam('separating/oddcycle/maxsepacuts', max_cuts)
        model.setParam('separating/oddcycle/maxsepacutsroot', max_cuts_root)

        # The rapid learning separator
        model.setParam('separating/rapidlearning/freq', frequency)

        # The strong CG separator
        # model.setParam('separating/strongcg/freq', frequency)
        # model.setParam('separating/strongcg/maxrounds', max_rounds)
        # model.setParam('separating/strongcg/maxroundsroot', max_rounds_root)
        # model.setParam('separating/strongcg/maxsepacuts', max_cuts)
        # model.setParam('separating/strongcg/maxsepacutsroot', max_cuts_root)

        # The zero-half separator
        model.setParam('separating/zerohalf/freq', frequency)
        model.setParam('separating/zerohalf/maxcutcands',
                       max(max_cuts, max_cuts_root))
        model.setParam('separating/zerohalf/maxrounds', max_rounds)
        model.setParam('separating/zerohalf/maxroundsroot', max_rounds_root)
        model.setParam('separating/zerohalf/maxsepacuts', max_cuts)
        model.setParam('separating/zerohalf/maxsepacutsroot', max_cuts_root)

        # Now the general cut and round parameters
        model.setParam("separating/maxroundsroot", max_rounds_root)
        model.setParam("separating/maxstallroundsroot", max_rounds_root)
        model.setParam("separating/maxcutsroot", max_cuts_root)

        model.setParam("separating/maxrounds", max_rounds)
        model.setParam("separating/maxstallrounds", 1)
        model.setParam("separating/maxcuts", max_cuts)

    def _init_scip_params(self, init_scip_kwargs):#设置了割平面生成的一些参数
        seed = self.scip_seed % 2147483648  # SCIP seed range

        # set up randomization
        self.m.setBoolParam('randomization/permutevars', True)#变量随机排列
        self.m.setIntParam('randomization/permutationseed', seed)
        self.m.setIntParam('randomization/randomseedshift', seed)

        # separators
        #分离操作，对cut设置参数
        self._set_scip_separator_params(
            init_scip_kwargs['max_rounds_root'], 1, 1000, 1000, 10)#1

        # separation only at root node
        self.m.setIntParam('separating/maxrounds', 0)#设置非根节点禁止割平面
        self.m.setIntParam('presolving/maxrounds', 500)
        # no restart
        self.m.setIntParam('presolving/maxrestarts', 0)
        self.m.setIntParam('presolving/maxrounds', 500)
        
        # if asked, disable presolving
        if not init_scip_kwargs['presolving']:#Not
            self.m.setIntParam('presolving/maxrounds', 100)
            self.m.setIntParam('presolving/maxrestarts', 0)

        # if asked, disable separating (cuts)
        if not init_scip_kwargs['separating']:#Not
            self.m.setIntParam('separating/maxroundsroot', 0)

        # if asked, disable conflict analysis (more cuts)
        if not init_scip_kwargs['conflict']:#Not
            self.m.setBoolParam('conflict/enable', False)

        # if asked, disable primal heuristics
        if not init_scip_kwargs['heuristics']:#Not
            self.m.setHeuristics(scip.SCIP_PARAMSETTING.OFF)

    def set_seed(self, seed=None):
        if seed:
            self.seed = seed
            self.rng = np.random.RandomState(seed)
        else:
            self.rng = np.random.RandomState(self.seed)

    def reset(self,instance=None):
        # create scip model
        self.m = scip.Model()
        if self.single_instance_file == 'all':
            instance_file = self.rng.choice(self.instances)
        else:
            instance_file = self.instance_file_path
            if instance is not None:
                instance_file = instance # new
        # instance_file = 'instance_15.lp'
        print(f"instance_file: {instance_file}\n")
        self.m.setIntParam('display/verblevel',4)#不输出详细信息
        self.m.readProblem(instance_file)
        self.m.setRealParam('limits/time', self.scip_time_limit)
        self.m.setIntParam('timing/clocktype', 2)
        self._init_scip_params(self.init_scip_kwargs)#割平面参数设置

        return instance_file

    def step(self, CutSel):
        # include cutsel
        self.m.includeCutsel(
            cutsel=CutSel,
            name="RL trained cutsel",
            desc="",
            priority=666666
        )
        start =  time.time()
        # optimize the scip model
        self.m.optimize()
        end = time.time()
        print(f"message from step:solvingtime:{end-start}")
        # get statstics
        stats = {}
        stats['solving_time'] = self.m.getSolvingTime()
        stats['ntotal_nodes'] = self.m.getNTotalNodes()
        stats['primal_dual_gap'] = self.m.getGap()
        # stats['primaldualintegral'] = self.m.getPrimalDualIntegral()
        stats['primaldualintegral'] = 0
        stats['obj_val'] = self.m.getObjVal()
        # stats['primal_dual_integral'] = self.m.getPrimalDualInte()

        # free problem
        self.m.freeProb()
        # print(f"message from step:solvingtime:{stats['solving_time']}")
        return stats

    def set_random_seed(self, seed):
        self.rng = np.random.RandomState(seed)




class CutFunc():
      

      def __init__(self):
        self.set_time = 300
        self.eva_time = 20
        self.epsilon = 1e-3
        self.instance_data = []
        self.seed = 1
        self.scip_seed = 1
        self.use_policy = True
        self.data_type = DATATYPE
        pass

      def set_paras(self, *args, **kwargs):
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
              
      @staticmethod
      def beijing_time():
          tz = pytz.timezone("Asia/Shanghai")
          return datetime.now(tz).strftime("%Y-%m-%d %H:%M:%S")
      

    #   def greedy_one(self, now_instance_data, eva, proceess, cutsel_percent_policy=None):
    #       env = SCIPCutSelEnv(
    #           now_instance_data,
    #           self.scip_seed,
    #           self.seed,
    #       )
    #       env.reset()
    #       cutsel_agent = HierarchyCutSelectAgent(
    #           env.m,
    #           eva,
    #           cutsel_percent_policy
    #       )
    #       env_step_info = env.step(cutsel_agent)
    #       print(f"message from greedy_one:{env_step_info}")
    #       with open("../log/greedy.log", "a") as f:
    #             f.write(f"[{self.beijing_time()}] QWQ.{env_step_info}\n")
    #             f.flush()
    #       state_action_dict = cutsel_agent.get_data()
    #       return [env_step_info, state_action_dict]
    

      
      def run_with_timeout(self, time_limit, func, *args, **kwargs):
          """Run function func within time_limit seconds, return None if timeout"""
          with concurrent.futures.ThreadPoolExecutor() as executor:
              future = executor.submit(func, *args, **kwargs)
              try:
                  # Wait for result, at most time_limit seconds
                  return future.result(timeout=time_limit)
              except concurrent.futures.TimeoutError:
                  # Timeout, return None
                  with open("../log/error.log", "a") as f:
                      f.write(f"[{self.beijing_time()}] Function {func.__name__} timed out after {time_limit} seconds.\n")
                      f.flush()
                  print(f"Function {func.__name__} timed out after {time_limit} seconds.")
                  return None
      
      def run_instances_parallel(self, instance_file_list, eva, cutsel_percent_policy, policy,):
            mp.set_start_method('spawn', force=True)
            manager = mp.Manager()
            queue = mp.SimpleQueue()
            processes = []
            results = []
            sel_cuts_info = {'sel_cuts_num': [], 'cuts_total_num': []}
            f_name_list = []
            neg_solving_time = []
            neg_total_nodes = []
            primaldualintegral = []
            primal_dual_gap = []

            group_size = 5

            instance_groups = [instance_file_list[i:i + group_size] for i in range(0, len(instance_file_list), group_size)]
            for group_idx, instance_group in enumerate(instance_groups):
                print(f"Processing group {group_idx + 1}/{len(instance_groups)}")
                processes = []
                
                # 启动当前组的进程
                for i, now_instance_data in enumerate(instance_group):
                    global_idx = group_idx * group_size + i
                    p = mp.Process(
                        target=worker_func_wrapper,
                        args=(queue, global_idx, now_instance_data, eva, cutsel_percent_policy, policy, )
                    )
                    processes.append(p)
                    p.start()

                # 等待当前组的结果
                for _ in range(len(processes)):
                    i, result, f_name = queue.get()
                    if result is not None:
                        env_step_info, state_action_dict = result
                        neg_solving_time.append(env_step_info['solving_time'])
                        neg_total_nodes.append(env_step_info['ntotal_nodes'])
                        primaldualintegral.append(env_step_info['primaldualintegral'])
                        primal_dual_gap.append(env_step_info['primal_dual_gap'])
                        f_name_list.append(f_name)
                        if not state_action_dict:
                            sel_cuts_info['sel_cuts_num'].append(1)
                            sel_cuts_info['cuts_total_num'].append(1)
                        else:
                            sel_cuts_info['sel_cuts_num'].append(state_action_dict['sel_cuts_num'])
                            sel_cuts_info['cuts_total_num'].append(len(state_action_dict['state']))
                        results.append(env_step_info['solving_time'])
                    else:
                        results.append(1e9)

                # 等待当前组所有进程结束
                for p in processes:
                    p.join()
                    
                print(f"Group {group_idx + 1} completed")


            return results, sel_cuts_info, f_name_list

      def greedy(self, eva, proceess = False):
            ###############################################################################
            ### Use a greedy-like method, selecting the next point in each step via eva.select_next_node ###
            ### Run multiple instances, and return the average of the results from these instances ###
            ###############################################################################
            results = []
            instance_file_list = self.instance_data
            try:
                num = 0
                print(f"pid: {os.getpid()} debug log random seed {self.seed}")
                print(f"pid: {os.getpid()}, instance_files: {instance_file_list}")
                neg_solving_time = np.zeros((len(instance_file_list), 1))
                neg_total_nodes = np.zeros((len(instance_file_list), 1))
                primaldualintegral = np.zeros((len(instance_file_list), 1))
                primal_dual_gap = np.zeros((len(instance_file_list), 1))
                sel_cuts_info = {
                    'sel_cuts_num': [],
                    'cuts_total_num': []
                }
                f_name_list = []
                env_kwargs = {}
                cutsel_percent_policy = None
                if self.use_policy:
                    print('torch.cuda.is_available()',torch.cuda.is_available())
                    cutsel_percent_policy = CutsPercentPolicy(
                        embedding_dim=13,
                        hidden_dim=128,
                        n_process_block_iters=3,
                        tanh_exploration=5,
                        use_tanh=True,
                        use_cuda=torch.cuda.is_available()
                    )
                    state_dict = torch.load(os.path.join(model_base_path[self.data_type], test_model_file[self.data_type]),map_location='cuda:1')
                    cutsel_percent_policy.load_state_dict(
                        state_dict['cutsel_percent_net'])
                    cutsel_percent_policy = cutsel_percent_policy.cuda()
                    cutsel_percent_policy.eval()
                    print('已加载模型用于cut选择比例决策')

                    policy = PointerNetwork(
                        embedding_dim=13,
                        hidden_dim=128,
                        n_glimpses=1,
                        tanh_exploration=5,
                        use_tanh=True,
                        beam_size=1,
                        use_cuda=torch.cuda.is_available()
                    )
                    policy.load_state_dict(state_dict['pointer_net'])
                    policy = policy.cuda()
                    policy.eval()
                    print('已加载模型用于cut选择哪些切平面')
            
                else:
                    cutsel_percent_policy = None
                    policy = None
                process = False
                mean_std = None

                results, sel_cuts_info, f_name_list = self.run_instances_parallel(
                    instance_file_list, eva, cutsel_percent_policy, policy,
                )

                # for i, now_instance_data in enumerate(instance_file_list):
                #     env_kwargs['single_instance_file'] = now_instance_data
                #     print("Running instance:", now_instance_data)
                #     num += 1
                #     print("QWQ!", num)
                #     with open("../log/greedy.log", "a") as f:
                #         f.write(f"[{self.beijing_time()}] QWQ.{num}\n")
                #         f.flush()
                #     result = self.run_with_timeout(400, self.greedy_one, now_instance_data, eva, proceess, cutsel_percent_policy)
                #     if result is not None:
                #         [env_step_info, state_action_dict] = result
                #         neg_solving_time[i,:] = env_step_info['solving_time']
                #         neg_total_nodes[i,:] = env_step_info['ntotal_nodes']
                #         primaldualintegral[i,:] = env_step_info['primaldualintegral']
                #         primal_dual_gap[i,:] = env_step_info['primal_dual_gap']
                #         f_name_list.append(now_instance_data)
                #         if not state_action_dict:
                #             sel_cuts_info['sel_cuts_num'].append(1)
                #             sel_cuts_info['cuts_total_num'].append(1)
                #         else:
                #             sel_cuts_info['sel_cuts_num'].append(state_action_dict['sel_cuts_num'])
                #             sel_cuts_info['cuts_total_num'].append(len(state_action_dict['state']))
                #             results.append(env_step_info['solving_time'])
                #     else:
                #         results.append(1e9)
                #     print("!!!!!!!!!!!QAQ!", num, env_step_info)
                #     print("current results:", results)
                #     print("QAQ!")
                    

                   
                
                # Generate self.pop_size offspring individuals. Results are stored in the 'results' list, each element being a (p, off) tuple, where 'p' is the parent and 'off' is the generated offspring.
                #results = Parallel(n_jobs=self.n_p,timeout=self.set_time+30)(delayed(self.greedy_one)(now_instance_data, eva) for now_instance_data in self.instance_data)
            except Exception as e:
                with open("../log/error.log", "a") as f:
                    f.write(f"[{self.beijing_time()}] Parallel MILP Error: {e}\n")
                    f.flush()
                print(f"Parallel MILP Error: {e}")
                traceback.print_exc()
                results = [1e9]
            with open("../log/greedy.log", "a") as f:
                    f.write(f"[{self.beijing_time()}] QWQ.平均值{sum(results) / len(results)}\n")
                    f.flush()
            return sum(results) / len(results)