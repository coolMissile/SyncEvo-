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
import copy
import torch
import sys
import os
sys.path.append(os.path.dirname(__file__))  # 添加当前脚本所在目录
# from pointer_net import PointerNetwork, CutsPercentPolicy
import types
import utilities
# from CUTFunc import HierarchyCutSelectAgent


CutFeatureNum = 12
AdvancedCutFeatureNum=13
model_base_path = {
    'indset': "../../model/indset",
    'facility':'../../model/facility',
    'setcover':'../../model/setcover',
    'supply': "../../model/supply",
    'ca':'../../model/ca'
}
test_model_file = {
    'indset': "itr_69.pkl",
    'facility': "itr_84.pkl",
    'setcover':'itr_96.pkl',
    'supply': "itr_45.pkl",
    'ca':"itr_96.pkl"
}
DATATYPE = 'supply'
REWARDTYPE = 'solving_time'

import torch.multiprocessing as mp
import time

def beijing_time():
    tz = pytz.timezone("Asia/Shanghai")
    return datetime.now(tz).strftime("%Y-%m-%d %H:%M:%S")

# 保存原来的 print 函数
original_print = print

diving_root = '/root/cxy/LLM4AD-main/example/methods/reevo/diving.py'

# 重写 print
def print(*args, **kwargs):
    timestamp = beijing_time()
    # 在原来的内容前加上时间戳
    original_print(f"[{timestamp}]", *args, **kwargs,flush=True)
import traceback

import numpy as np

import numpy as np

# def select_variable(
#     num_vars, num_cons, num_edges,
#     coef_normalized,
#     has_lb,
#     has_ub,
#     sol_is_at_lb,
#     sol_is_at_ub,
#     sol_frac,
#     reduced_cost,
#     age,
#     sol_val,
#     inc_val,
#     avg_inc_val,
#     obj_cosine_similarity,
#     bias,
#     is_tight,
#     cons_age,
#     dualsol_val_normalized,
#     edge_coef_normalized
# ):
#     eps = 1e-12

#     def safe_min_max_norm(x):
#         xmin, xmax = np.min(x), np.max(x)
#         if xmax - xmin > eps:
#             return (x - xmin) / (xmax - xmin)
#         else:
#             return np.zeros_like(x)

#     # Initialization of variable scores
#     variable_score = np.zeros(num_vars, dtype=np.float64)

#     # Parameters for iterative improvements
#     max_iters = 5
#     base_search_intensity = 3
#     improvement_threshold = 1e-3

#     # Precompute fractionalities proximity to midpoint 0.5
#     frac_midpoint = 0.5
#     frac_dist = np.abs(sol_frac - frac_midpoint)
#     frac_proximity = np.exp(-30 * frac_dist**2)  # sharper gaussian around 0.5

#     # Normalize absolute reduced costs
#     rc_abs = np.abs(reduced_cost)
#     rc_norm = safe_min_max_norm(rc_abs)

#     # Bound proximity normalized: combine LB and UB distances
#     dist_lb = np.where(has_lb == 1, sol_val - 0.0, 1.0)
#     dist_ub = np.where(has_ub == 1, 1.0 - sol_val, 1.0)
#     bound_dist = np.minimum(dist_lb, dist_ub)
#     bound_dist = np.clip(bound_dist, 0.0, 1.0)
#     bound_dist_norm = safe_min_max_norm(bound_dist)

#     # Initial randomized constructive weighting factors
#     rng = np.random.default_rng()
    
#     # Local search helper: consider neighbors by small perturbation in weights
#     def local_search(scores, iter_limit):
#         curr_scores = scores.copy()
#         best_score = curr_scores.max()
#         best_var = curr_scores.argmax()
#         search_intensity = base_search_intensity
#         iter_count = 0
#         no_improve_iters = 0

#         while iter_count < iter_limit:
#             # Randomly perturb the weights for combining features
#             w_frac = np.clip(0.5 + 0.3 * rng.normal(), 0.1, 0.9)
#             w_rc = 1.0 - w_frac

#             candidate_scores = w_frac * frac_proximity + w_rc * rc_norm * bound_dist_norm

#             # Penalty for variables at bounds (avoid pure bound vars)
#             at_bound = (sol_is_at_lb.astype(bool) | sol_is_at_ub.astype(bool))
#             penalty = 1.0 - at_bound.astype(float) * 0.9
#             candidate_scores *= penalty

#             # Normalize candidate scores
#             candidate_scores_n = safe_min_max_norm(candidate_scores)

#             # Improvement check
#             max_candidate = candidate_scores_n.max()
#             if max_candidate > best_score + improvement_threshold:
#                 best_score = max_candidate
#                 best_var = candidate_scores_n.argmax()
#                 curr_scores = candidate_scores_n
#                 no_improve_iters = 0
#                 # Dynamically reduce search intensity -> focusing
#                 search_intensity = max(1, search_intensity - 1)
#             else:
#                 no_improve_iters += 1
#                 # If no improvement, increase exploration
#                 if no_improve_iters >= 2:
#                     search_intensity = min(10, search_intensity + 1)
#                     no_improve_iters = 0

#             iter_count += 1

#         return curr_scores

#     # Constructive phase: initial scores
#     w_frac_init = rng.uniform(0.4, 0.6)
#     w_rc_init = 1.0 - w_frac_init
#     initial_scores = w_frac_init * frac_proximity + w_rc_init * rc_norm * bound_dist_norm

#     # Bound penalty to exclude variables stuck at bounds
#     bound_penalty_init = 1.0 - ((sol_is_at_lb.astype(bool) | sol_is_at_ub.astype(bool)).astype(float) * 0.9)
#     initial_scores *= bound_penalty_init

#     initial_scores_n = safe_min_max_norm(initial_scores)

#     # Improvement phase: local search heuristic
#     variable_score = local_search(initial_scores_n, max_iters)

#     return variable_score


def extract_branching_feature_arrays_1d(variable_features, constraint_features, edge_features):
    """
    输入:
        variable_features: dict with 'values' of shape (num_vars, 19)
        constraint_features: dict with 'values' of shape (num_cons, 5) 
        edge_features: dict with 'values' of shape (num_edges, 1)
    输出:
        每个特征单独的一维 np.array，形状为 (num_vars,) 或 (num_cons,) 或 (num_edges,)
    """
    num_vars = variable_features['values'].shape[0]
    num_cons = constraint_features['values'].shape[0]
    num_edges = edge_features['values'].shape[0]
    
    # 提取变量特征 (19个)
    var_type_0 = variable_features['values'][:, 0]
    var_type_1 = variable_features['values'][:, 1]
    var_type_2 = variable_features['values'][:, 2]
    var_type_3 = variable_features['values'][:, 3]
    coef_normalized = variable_features['values'][:, 4]
    has_lb = variable_features['values'][:, 5]
    has_ub = variable_features['values'][:, 6]
    sol_is_at_lb = variable_features['values'][:, 7]
    sol_is_at_ub = variable_features['values'][:, 8]
    sol_frac = variable_features['values'][:, 9]
    basis_status_0 = variable_features['values'][:, 10]
    basis_status_1 = variable_features['values'][:, 11]
    basis_status_2 = variable_features['values'][:, 12]
    basis_status_3 = variable_features['values'][:, 13]
    reduced_cost = variable_features['values'][:, 14]
    age = variable_features['values'][:, 15]
    sol_val = variable_features['values'][:, 16]
    inc_val = variable_features['values'][:, 17]
    avg_inc_val = variable_features['values'][:, 18]
    
    # 提取约束特征 (5个)
    obj_cosine_similarity = constraint_features['values'][:, 0]
    bias = constraint_features['values'][:, 1]
    is_tight = constraint_features['values'][:, 2]
    cons_age = constraint_features['values'][:, 3]
    dualsol_val_normalized = constraint_features['values'][:, 4]
    
    # 提取边特征 (1个)
    edge_coef_normalized = edge_features['values'].flatten()
    
    return (num_vars, num_cons, num_edges,
            var_type_0, var_type_1, var_type_2, var_type_3,
            coef_normalized, has_lb, has_ub, sol_is_at_lb, sol_is_at_ub, sol_frac,
            basis_status_0, basis_status_1, basis_status_2, basis_status_3,
            reduced_cost, age, sol_val, inc_val, avg_inc_val,
            obj_cosine_similarity, bias, is_tight, cons_age, dualsol_val_normalized,
            edge_coef_normalized)

def greedy_one(now_instance_data, code_cut, code_branch, cutsel_percent_policy=None, policy=None,greedy = False):
    try:
        # 在子进程里创建模块
        if not greedy:
            # print("heuristic_module_cut", code_cut)
            # print("heuristic_module_branch", code_branch)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                heuristic_module_cut = types.ModuleType("heuristic_module_cut")
                print("Executing code string")
                exec(code_cut, heuristic_module_cut.__dict__)
                print("Code string executed successfully")
                sys.modules[heuristic_module_cut.__name__] = heuristic_module_cut

                heuristic_module_branch = types.ModuleType("heuristic_module_branch")
                exec(code_branch, heuristic_module_branch.__dict__)
                sys.modules[heuristic_module_branch.__name__] = heuristic_module_branch
                print("Code string executed successfully")
            eva_cut = heuristic_module_cut  # 现在 eva 是在子进程内创建的
            eva_branch = heuristic_module_branch  # 现在 eva 是在子进程内创建的
        else:
            eva_cut = None
            eva_branch = None

        # 初始化环境
        env = SCIPCutSelEnv(now_instance_data, 1, 1)
        env.reset()

        # 创建Agent
        # cutsel_agent = HierarchyCutSelectAgent(env.m, eva_cut, cutsel_percent_policy, policy)
        cutsel_agent = None
        with open(diving_root, 'w') as f:
            f.write(code_cut)
            f.flush()
        branch_agent = PolicyBranching(
              env.m,
              eva_branch,
          )
        # 执行step并监控异常
        try:
            env_step_info = env.step(branch_agent,cutsel_agent)
        except Exception as e_step:
            print(f"[greedy_one] Step failed: {e_step}")
            with open("/root/Code/Finetune_tongbu/log/error.log", "a") as f:
                f.write(f"[{beijing_time()}] Step failed for {now_instance_data}: {e_step}\n")
                f.flush()
            return None

        print(f"message from greedy_one: {env_step_info}")
        with open("/root/Code/Finetune_tongbu/log/greedy.log", "a") as f:
            f.write(f"[{beijing_time()}] QWQ.{env_step_info}\n")
            f.flush()

        # state_action_dict = cutsel_agent.get_data()
        state_action_dict = None
        return [env_step_info, state_action_dict]

    except Exception as e_outer:
        # 捕获模块构建或初始化环境的异常
        print(f"[greedy_one] Outer error: {e_outer}")
        with open("/root/Code/Finetune_tongbu/log/error.log", "a") as f:
            f.write(f"[{beijing_time()}] Outer error for {now_instance_data}: {e_outer}\n")
            f.flush()
        return None

# def greedy_one(now_instance_data, eva, proceess, env,cutsel_percent_policy=None):
          
#         new_code = eva
#         with warnings.catch_warnings():
#             warnings.simplefilter("ignore")
#             heuristic_module = types.ModuleType("heuristic_module")
#             print("Executing code string:,591")
#             exec(new_code, heuristic_module.__dict__)
#             print("Code string executed successfully!,593")
#             sys.modules[heuristic_module.__name__] = heuristic_module

#         eva = heuristic_module  # 现在 eva 是在子进程内创建的
#         env = SCIPCutSelEnv(now_instance_data, 1, 1)
#         env.reset()

#         cutsel_agent = HierarchyCutSelectAgent(env.m, eva, cutsel_percent_policy)
#         env_step_info = env.step(cutsel_agent)
#         print(f"message from greedy_one:{env_step_info}")
#         with open("/root/Code/Finetune_tongbu/log/greedy.log", "a") as f:
#             f.write(f"[{beijing_time()}] QWQ.{env_step_info}\n")
#             f.flush()
#         state_action_dict = cutsel_agent.get_data()
#         return [env_step_info, state_action_dict]
def run_with_timeout(time_limit, func, *args, **kwargs):
          """Run function func within time_limit seconds, return None if timeout"""
          with concurrent.futures.ThreadPoolExecutor() as executor:
              future = executor.submit(func, *args, **kwargs)
              try:
                  # Wait for result, at most time_limit seconds
                  return future.result(timeout=time_limit)
              except concurrent.futures.TimeoutError:
                  # Timeout, return None
                  with open("/root/Code/Finetune_tongbu/log/error.log", "a") as f:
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
def worker_func_wrapper(queue, i, now_instance_data, code_cut, code_branch,  cutsel_percent_policy, policy,process):
    """独立进程执行任务的顶层函数（可被pickle）"""
    try:
       
        result = run_with_timeout(500, greedy_one, now_instance_data, code_cut, code_branch, cutsel_percent_policy, policy,process)
        queue.put((i, result, now_instance_data))

    except Exception as e:
        print(f"[Worker {i}] Error: {e}")
        traceback.print_exc()
        with open("/root/Code/Finetune_tongbu/log/error.log", "a") as f:
            f.write(f"[Worker {i}] Error: {e}\n")
            f.flush()
        queue.put((i, None, now_instance_data))



class SCIPCutSelEnv():
    def __init__(
        self,
        instance_file_path,
        scip_seed,
        seed,
        scip_time_limit=300,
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
        # self._set_scip_separator_params(
        #     init_scip_kwargs['max_rounds_root'], 1, 10000, 1000, 10)#1

        # # separation only at root node
        # self.m.setIntParam('separating/maxrounds', 0)#设置非根节点禁止割平面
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

    def step(self, Brancher, CutSel=None):
        # include cutsel
        # if CutSel is not None:
        #     self.m.includeCutsel(
        #         cutsel=CutSel,
        #         name="RL trained cutsel",
        #         desc="",
        #         priority=666666
        #     )
        if Brancher is not None:
            self.m.includeBranchrule(
                branchrule=Brancher,
                name="gcnn",
                desc=f"Custom PySCIPOpt branching policy.",
                priority=666666, maxdepth=0, maxbounddist=1)
            
        self.m.setHeuristics(scip.SCIP_PARAMSETTING.OFF)
        # model.setSeparating(pyscipopt.SCIP_PARAMSETTING.OFF)

        # # 只开启diving相关启发式
        # self._open_diving(model)

        # 启用我们的自定义 heuristic
        # 这会触发 SCIP 加载 Python 环境，并调用 func_helper.py
        self.reevo_dir = os.path.dirname(diving_root)
        os.chdir(self.reevo_dir)
        
        # 确保 reevo 目录在 sys.path 中
        if self.reevo_dir not in sys.path:
            sys.path.insert(0, self.reevo_dir)
        self.m.includeHeurMydiving()
        self.m.setParam(f'heuristics/myheurdiving/freq', 1)
        self.m.setParam(f'heuristics/myheurdiving/freqofs', 0)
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
        stats['primaldualintegral'] = self.m.getPrimalDualIntegral()
        # stats['primaldualintegral'] = 0
        stats['obj_val'] = self.m.getObjVal()
        # stats['primal_dual_integral'] = self.m.getPrimalDualInte()

        # free problem
        self.m.freeProb()
        # print(f"message from step:solvingtime:{stats['solving_time']}")
        return stats

    def set_random_seed(self, seed):
        self.rng = np.random.RandomState(seed)


class PolicyBranching(scip.Branchrule):

    def __init__(self, model, eva ):
        self.eva = eva
        self.model = model
        self.first_branch = False
        self.sample_counter = 0

    def branchinit(self):
        self.khalil_root_buffer = {}

    def branchexeclp(self, allowaddcons):
        if self.first_branch is False:
            print(f"第{self.sample_counter}调用branch")
            self.sample_counter += 1
            # self.first_branch = True
            constraint_features, edge_features, variable_features = utilities.extract_state(self.model)
            num_vars, num_cons, num_edges, var_type_0, var_type_1, var_type_2, var_type_3, \
            coef_normalized, has_lb, has_ub, sol_is_at_lb, sol_is_at_ub, sol_frac, \
            basis_status_0, basis_status_1, basis_status_2, basis_status_3, \
            reduced_cost, age, sol_val, inc_val, avg_inc_val, \
            obj_cosine_similarity, bias, is_tight, cons_age, dualsol_val_normalized, \
            edge_coef_normalized = extract_branching_feature_arrays_1d(variable_features, constraint_features, edge_features)
            if self.eva is not None:
                var_scores = self.eva.select_variable(
                    int(num_vars), int(num_cons), int(num_edges),
                    # var_type_0, var_type_1, var_type_2, var_type_3,
                    coef_normalized, has_lb, has_ub, sol_is_at_lb, sol_is_at_ub, sol_frac,
                    # basis_status_0, basis_status_1, basis_status_2, basis_status_3,
                    reduced_cost, age, sol_val, inc_val, avg_inc_val,
                    obj_cosine_similarity, bias, is_tight, cons_age, dualsol_val_normalized,
                    edge_coef_normalized,
                )
            else:
                var_scores = select_variable(
                    int(num_vars), int(num_cons), int(num_edges),
                    # var_type_0, var_type_1, var_type_2, var_type_3,
                    coef_normalized, has_lb, has_ub, sol_is_at_lb, sol_is_at_ub, sol_frac,
                    # basis_status_0, basis_status_1, basis_status_2, basis_status_3,
                    reduced_cost, age, sol_val, inc_val, avg_inc_val,
                    obj_cosine_similarity, bias, is_tight, cons_age, dualsol_val_normalized,
                    edge_coef_normalized,
                )
            candidate_vars, *_ = self.model.getPseudoBranchCands()
            candidate_mask = [var.getCol().getLPPos()
                                for var in candidate_vars]
            candidate_scores = var_scores[candidate_mask]
            best_var = candidate_vars[candidate_scores.argmax()]
            self.model.branchVar(best_var)
            result = scip.SCIP_RESULT.BRANCHED
            print(f"选择了第{candidate_scores.argmax()}/{len(candidate_vars)}个变量进行branching")
        else:
            result = self.model.executeBranchRule(
                'pscost', allowaddcons)


        return {"result": result}

class BranchFunc():
      

      def __init__(self):
        self.set_time = 300
        self.eva_time = 20
        self.epsilon = 1e-3
        self.instance_data = []
        self.seed = 1
        self.scip_seed = 1
        self.use_policy = False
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
      

      def greedy_one(self, now_instance_data, eva, proceess, cutsel_percent_policy=None):
          env = SCIPCutSelEnv(
              now_instance_data,
              self.scip_seed,
              self.seed,
          )
          env.reset()
          branch_agent = PolicyBranching(
              env.m,
              eva,
          )
          cutsel_agent = None
          env_step_info = env.step(branch_agent, cutsel_agent)
          print(f"message from greedy_one:{env_step_info}")
          with open("/root/Code/Finetune_tongbu/log/greedy.log", "a") as f:
                f.write(f"[{self.beijing_time()}] QWQ.{env_step_info}\n")
                f.flush()
          state_action_dict = None
          return [env_step_info, state_action_dict]
    

      
      def run_with_timeout(self, time_limit, func, *args, **kwargs):
          """Run function func within time_limit seconds, return None if timeout"""
          with concurrent.futures.ThreadPoolExecutor() as executor:
              future = executor.submit(func, *args, **kwargs)
              try:
                  # Wait for result, at most time_limit seconds
                  return future.result(timeout=time_limit)
              except concurrent.futures.TimeoutError:
                  # Timeout, return None
                  with open("/root/Code/Finetune_tongbu/log/error.log", "a") as f:
                      f.write(f"[{self.beijing_time()}] Function {func.__name__} timed out after {time_limit} seconds.\n")
                      f.flush()
                  print(f"Function {func.__name__} timed out after {time_limit} seconds.")
                  return None

      def run_instances_parallel(self, instance_file_list, code_cut, code_branch, cutsel_percent_policy, policy,process):
            mp.set_start_method('spawn', force=True)
            manager = mp.Manager()
            queue = mp.SimpleQueue()
            
            results = []
            sel_cuts_info = {'sel_cuts_num': [], 'cuts_total_num': []}
            f_name_list = []
            neg_solving_time = []
            neg_total_nodes = []
            primaldualintegral = []
            primal_dual_gap = []
            obj_val = []

            # 按10个一组分组
            group_size = 20
            instance_groups = [instance_file_list[i:i + group_size] for i in range(0, len(instance_file_list), group_size)]
            
            for group_idx, instance_group in enumerate(instance_groups):
                print(f"Processing group {group_idx + 1}/{len(instance_groups)}")
                processes = []
                
                # 启动当前组的进程
                for i, now_instance_data in enumerate(instance_group):
                    global_idx = group_idx * group_size + i
                    p = mp.Process(
                        target=worker_func_wrapper,
                        args=(queue, global_idx, now_instance_data, code_cut, code_branch, cutsel_percent_policy, policy, process)
                    )
                    processes.append(p)
                    p.start()
                group_timeout = 550
                group_start_time = time.time()
                collected_results = 0
                total_processes = len(processes)
                # 等待当前组的结果
                for _ in range(len(processes)):
                    i, result, f_name = queue.get()
                    if result is not None:
                        env_step_info, state_action_dict = result
                        neg_solving_time.append(env_step_info['solving_time'])
                        neg_total_nodes.append(env_step_info['ntotal_nodes'])
                        primaldualintegral.append(env_step_info['primaldualintegral'])
                        primal_dual_gap.append(env_step_info['primal_dual_gap'])
                        obj_val.append(env_step_info['obj_val'])
                        f_name_list.append(f_name)
                        results.append(env_step_info[REWARDTYPE])
                    else:
                        results.append(1e9)

                # 等待当前组所有进程结束
                for p in processes:
                    p.join()
                    
                print(f"Group {group_idx + 1} completed")

            return results, sel_cuts_info, f_name_list

      def greedy(self, code_cut, code_branch, process = False):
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
                if self.use_policy:
                    print('torch.cuda.is_available()',torch.cuda.is_available())
                    print('当前设备:', torch.cuda.current_device())
                    print('设备总数:', torch.cuda.device_count())
                    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
                    print('将使用设备:', device)
                    cutsel_percent_policy = CutsPercentPolicy(
                        embedding_dim=13,
                        hidden_dim=128,
                        n_process_block_iters=3,
                        tanh_exploration=5,
                        use_tanh=True,
                        use_cuda=torch.cuda.is_available()
                    )
                    state_dict = torch.load(os.path.join(model_base_path[self.data_type], test_model_file[self.data_type]),map_location=device)
                    cutsel_percent_policy.load_state_dict(
                        state_dict['cutsel_percent_net'])
                    cutsel_percent_policy = cutsel_percent_policy.to(device)
                    cutsel_percent_policy.eval()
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
                    policy = policy.to(device)
                    policy.eval()
                else:
                    cutsel_percent_policy = None
                    policy = None

                env = SCIPCutSelEnv(
                    instance_file_list,
                    1,
                    1,
                )
                results, sel_cuts_info, f_name_list = self.run_instances_parallel(
                    instance_file_list, code_cut, code_branch, cutsel_percent_policy, policy,process
                )

                # for i, now_instance_data in enumerate(instance_file_list):
                #     env_kwargs['single_instance_file'] = now_instance_data
                #     print("Running instance:", now_instance_data)
                #     num += 1
                #     print("QWQ!", num)
                #     with open("/root/Code/Finetune_tongbu/log/greedy.log", "a") as f:
                #         f.write(f"[{self.beijing_time()}] QWQ.{num}\n")
                #         f.flush()
                #     result = self.run_with_timeout(100, self.greedy_one, now_instance_data, eva, proceess, cutsel_percent_policy)
                #     if result is not None:
                #         [env_step_info, state_action_dict] = result
                #         neg_solving_time[i,:] = env_step_info['solving_time']
                #         neg_total_nodes[i,:] = env_step_info['ntotal_nodes']
                #         primaldualintegral[i,:] = env_step_info['primaldualintegral']
                #         primal_dual_gap[i,:] = env_step_info['primal_dual_gap']
                #         results.append(env_step_info['solving_time'])
                #     else:
                #         results.append(1e9)
                #     print("!!!!!!!!!!!QAQ!", num, env_step_info)
                #     print("current results:", results)
                #     print("QAQ!")
                    

                   
                
                # Generate self.pop_size offspring individuals. Results are stored in the 'results' list, each element being a (p, off) tuple, where 'p' is the parent and 'off' is the generated offspring.
                #results = Parallel(n_jobs=self.n_p,timeout=self.set_time+30)(delayed(self.greedy_one)(now_instance_data, eva) for now_instance_data in self.instance_data)
            except Exception as e:
                with open("/root/Code/Finetune_tongbu/log/error.log", "a") as f:
                    f.write(f"[{self.beijing_time()}] Parallel MILP Error: {e}\n")
                    f.flush()
                print(f"Parallel MILP Error: {e}")
                traceback.print_exc()
                results = [1e9]
            with open("/root/Code/Finetune_tongbu/log/greedy.log", "a") as f:
                    f.write(f"[{self.beijing_time()}] QWQ.平均值{sum(results) / len(results)}\n")
                    f.flush()
            return sum(results) / len(results)