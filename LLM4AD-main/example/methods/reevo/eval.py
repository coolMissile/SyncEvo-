from __future__ import annotations

import os
import json  # <--- 新增导入
import numpy as np
import time
import re
import sys
from typing import Any, Dict
from pyscipopt import Model
import pyscipopt
from datetime import datetime, timezone
from multiprocessing import Pool  # <--- 新增导入


# 获取当前文件所在的目录: /root/cxy/LLM4AD-main/example/methods/reevo
current_dir = os.path.dirname(os.path.abspath(__file__))

# 向上回溯三级到达项目根目录: /root/cxy/LLM4AD-main
# example -> methods -> reevo (当前) -> .. (methods) -> .. (example) -> .. (root)
project_root = os.path.abspath(os.path.join(current_dir, '../../../'))

# 将项目根目录加入系统路径
if project_root not in sys.path:
    sys.path.insert(0, project_root)
    
from llm4ad.base import Evaluation
from llm4ad.task.optimization.milp.template import template_program, task_description
from llm4ad.task.optimization.milp.get_instance import load_milp_instances 

# python /root/cxy/LLM4AD-main/example/methods/reevo/eval.py
PROCESS_LIMIT = 15  # 并行评估时的最大进程数，根据实际资源调整

class MILPEvaluation(Evaluation):
    """
    Final Evaluator for MILP using PySCIPOpt with embedded Python heuristic.
    Used for evaluating the best generated code on all instances.
    """

    def __init__(self,
                 instance_dir='/root/SCIP_TEST/orign_instances/ca',
                 diving_py_path='/root/cxy/LLM4AD-main/example/methods/reevo/diving.py',
                 scip_time_limit=60,
                 log_base_dir='logs/final_eval',
                 problem_name='unknown',
                 diving_mode=True,
                 separating_mode=True,
                 heuristic_mode=True,
                   
                 **kwargs):
        
        super().__init__(
            template_program=template_program,
            task_description=task_description,
            use_numba_accelerate=False, 
            timeout_seconds=None 
        )
        
        self.instance_dir = instance_dir
        self.diving_py_path = diving_py_path
        self.scip_time_limit = scip_time_limit
        self.problem_name = problem_name 
        self.diving_mode = diving_mode
        self.separating_mode = separating_mode
        self.heuristic_mode = heuristic_mode
        
        
         # 设置日志目录
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        
        # <--- 修改此处：在目录名中加入 problem_name
        self.log_dir = os.path.join(project_root, log_base_dir, f"{problem_name}_run_{timestamp}")
        
        print("="*50)
        print(self.log_dir)
        print("="*50)

        if not os.path.exists(self.log_dir):
            os.makedirs(self.log_dir, exist_ok=True)
            print(f"Final evaluation logs will be saved to: {self.log_dir}")
        
        # 加载 ALL 实例
        self._instances = load_milp_instances(instance_dir)[:30]
        print(f"Loaded {len(self._instances)} instances for final evaluation.")
        
        # 获取 reevo 目录
        self.reevo_dir = os.path.dirname(diving_py_path)


    def _open_diving(self, model: Model):
        diving_heuristics_names = [
            'actconsdiving',      # Active Constraint Diving
            'coefdiving',         # Coefficient Diving
            'completesol',        # Complete Partial Solution (有时归类为 diving-like)
            'conflictdiving',     # Conflict Analysis Diving
            'distributiondiving', # Distribution Based Diving
            'farkasdiving',       # Farkas Proof Diving
            'fracdiving',         # Fractional Diving (最常用之一)
            'guideddiving',       # Guided Diving
            'intdiving',          # Integer Diving
            'linesearchdiving',   # Line Search Diving
            'objpscostdiving',    # Objective Pseudo-Cost Diving
            'pscostdiving',       # Pseudo-Cost Diving
            'rootsoldiving',      # Root Solution Diving
            'rounding'           # Rounding (基础 diving 启发式)
            # Variable Type Diving,      # Zero Objective Diving
            ]
        diving_heuristics_param = {}
        for heur in diving_heuristics_names:
            try:
                param_name_freq = f"heuristics/{heur}/freq"
                param_name_freqofs = f"heuristics/{heur}/freqofs"
                freq = model.getParam(param_name_freq)
                freqofs = model.getParam(param_name_freqofs)
                # m.getParam(param_name_freqofs)  # 启用，每 10 个节点尝试一次

                diving_heuristics_param[heur] = {"freq":model.getParam(param_name_freq),
                "freqofs":model.getParam(param_name_freqofs)}
                # print(f"diving heuristic: {heur}，freq:{freq},freqofs:{freqofs}")
            except:
                print(f"Warning: Could not get freq for {heur} (maybe not available)")
        model.setHeuristics(pyscipopt.SCIP_PARAMSETTING.OFF)
        for heur in diving_heuristics_names:
            try:
                param_name_freq = f"heuristics/{heur}/freq"
                param_name_freqofs = f"heuristics/{heur}/freqofs"
                heur_dict = diving_heuristics_param[heur]
                freq = heur_dict["freq"]
                freqofs = heur_dict["freqofs"]
                model.setIntParam(param_name_freq,int(1))
                model.setIntParam(param_name_freqofs,int(freqofs))  # 启用，每 10 个节点尝试一次
                # print(f"Enabled diving heuristic: {heur}")
            except:
                print(f"Warning: Could not set freq for {heur} (maybe not available)")
    def evaluate_program(self, program_str: str, callable_func: callable) -> Any | None:
        if program_str:
            with open(self.diving_py_path, 'w') as f:
                f.write(program_str)
            print(f"Updated {self.diving_py_path} with provided code.")
            
        return self.evaluate()

    def evaluate(self) -> float:
        """
        评估 ReEvo 生成的 Heuristic
        返回: Average Score (Negative Time)
        副作用: 保存详细结果到 reevo_results.json
        """
        times = []
        results_dict = {} # 用于存储详细结果
        failed_instances = []
        
        original_cwd = os.getcwd()
        original_sys_path = sys.path.copy()
        
        try:
            os.chdir(self.reevo_dir)
            if self.reevo_dir not in sys.path:
                sys.path.insert(0, self.reevo_dir)

            print(f"Starting ReEvo Heuristic evaluation on {len(self._instances)} instances...")

            for idx, instance_info in enumerate(self._instances):
                file_path = instance_info['file_path'] if isinstance(instance_info, dict) else instance_info
                
                if not os.path.exists(file_path):
                    continue

                instance_name = os.path.basename(file_path)
                
                # 生成日志路径
                safe_name = re.sub(r'[^\w\-]', '_', instance_name)
                log_filename = f"{safe_name}.log"
                log_path = os.path.join(self.log_dir, log_filename)

                try:
                    model = Model()
                    model.setLogfile(log_path)
                    model.hideOutput()
                    model.readProblem(file_path)
                    
                    model.setParam('limits/time', self.scip_time_limit)
                    
                    # 关闭其他启发式和分离器
                    model.setHeuristics(pyscipopt.SCIP_PARAMSETTING.OFF)
                    model.setSeparating(pyscipopt.SCIP_PARAMSETTING.OFF)
                    
                    # 启用自定义 heuristic
                    try:
                        model.includeHeurMydiving()
                    except AttributeError:
                        pass 

                    model.setParam(f'heuristics/myheurdiving/freq', 1)
                    model.setParam(f'heuristics/myheurdiving/freqofs', 0)
                    
                    model.optimize()
                    
                    solving_time = model.getSolvingTime()
                    status = model.getStatus()
                    
                    # 【修改点】收集详细统计信息
                    stats = {
                        'instance': instance_name,
                        'solving_time': solving_time,
                        'ntotal_nodes': model.getNTotalNodes(),
                        'primal_dual_gap': model.getGap(),
                        'status': status
                    }
                    results_dict[instance_name] = stats
                    
                    print(f"[ReEvo {idx+1}/{len(self._instances)}] {instance_name}: Time={solving_time:.4f}s, Nodes={stats['ntotal_nodes']}, Status={status}")
                    
                    times.append(solving_time)
                    
                    del model

                except Exception as e:
                    print(f"ERROR on {instance_name}: {e}")
                    failed_instances.append(instance_name)
                    times.append(self.scip_time_limit * 2)
                    results_dict[instance_name] = {'error': str(e)}
                    
        finally:
            os.chdir(original_cwd)
            sys.path[:] = original_sys_path

        # 计算平均分
        avg_time = np.mean(times) if times else 0
        final_score = -avg_time
        
        # 【修改点】保存结果到 JSON 文件
        result_file_path = os.path.join(self.log_dir, 'reevo_results.json')
        summary = {
            'average_solving_time': avg_time,
            'final_score': final_score,
            'total_instances': len(self._instances),
            'failed_count': len(failed_instances),
            'details': results_dict
        }
        
        with open(result_file_path, 'w') as f:
            json.dump(summary, f, indent=4)
            
        print("-" * 30)
        print(f"ReEvo Evaluation Finished.")
        print(f"Average Solving Time: {avg_time:.4f}s")
        print(f"Final Score: {final_score}")
        print(f"Results saved to: {result_file_path}")
        print("-" * 30)
        
        return final_score
    def evaluate_default(self) -> Dict:
        """
        评估 SCIP 默认配置
        返回: 详细结果字典
        副作用: 保存详细结果到 default_results.json
        """
        results_dict = {}
        times = []
        failed_instances = []
        
        original_cwd = os.getcwd()
        original_sys_path = sys.path.copy()
        
        try:
            os.chdir(self.reevo_dir)
            if self.reevo_dir not in sys.path:
                sys.path.insert(0, self.reevo_dir)

            print(f"Starting DEFAULT SCIP evaluation on {len(self._instances)} instances...")

            for idx, instance_info in enumerate(self._instances):
                file_path = instance_info['file_path'] if isinstance(instance_info, dict) else instance_info
                
                if not os.path.exists(file_path):
                    continue

                instance_name = os.path.basename(file_path)
                
                try:
                    model = Model()
                    # 默认评估也可以记录日志，方便对比
                    safe_name = re.sub(r'[^\w\-]', '_', instance_name)
                    log_filename = f"default_{safe_name}.log"
                    log_path = os.path.join(self.log_dir, log_filename)
                    model.setLogfile(log_path)
                    
                    model.hideOutput()
                    model.readProblem(file_path)
                    
                    model.setParam('limits/time', self.scip_time_limit)
                       
                    model.optimize()                   
                
                    
                    solving_time = model.getSolvingTime()
                    status = model.getStatus()
                    
                    stats = {
                        'instance': instance_name,
                        'solving_time': solving_time,
                        'ntotal_nodes': model.getNTotalNodes(),
                        'primal_dual_gap': model.getGap(),
                        'status': status
                    }
                    results_dict[instance_name] = stats
                    
                    times.append(solving_time)
                    print(f"[Default {idx+1}/{len(self._instances)}] {instance_name}: Time={solving_time:.4f}s, Nodes={stats['ntotal_nodes']}, Status={status}")
                    
                    del model

                except Exception as e:
                    print(f"ERROR on {instance_name}: {e}")
                    failed_instances.append(instance_name)
                    times.append(self.scip_time_limit * 2)
                    results_dict[instance_name] = {'error': str(e)}
                    
        finally:
            os.chdir(original_cwd)
            sys.path[:] = original_sys_path

        avg_time = np.mean(times) if times else 0
        
        # 【修改点】保存结果到 JSON 文件
        result_file_path = os.path.join(self.log_dir, 'default_results.json')
        summary = {
            'average_solving_time': avg_time,
            'total_instances': len(self._instances),
            'failed_count': len(failed_instances),
            'details': results_dict
        }
        
        with open(result_file_path, 'w') as f:
            json.dump(summary, f, indent=4)
            
        print("-" * 30)
        print(f"Default SCIP Evaluation Finished.")
        print(f"Average Solving Time: {avg_time:.4f}s")
        print(f"Results saved to: {result_file_path}")
        print("-" * 30)
        
        return summary
    
    def _solve_single_reevo(self, instance_info: dict | str) -> Dict:
        """
        单个实例的 ReEvo 求解逻辑，用于多进程调用。
        注意：在 fork 模式下，子进程继承父进程的 env，因此可以访问 self.scip_time_limit 等。
        """
        file_path = instance_info['file_path'] if isinstance(instance_info, dict) else instance_info
        instance_name = os.path.basename(file_path)

        if not os.path.exists(file_path):
            return {'instance': instance_name, 'error': 'File not found'}

        try:
            model = Model()
            model.hideOutput()
            model.readProblem(file_path)
            model.setLogfile(os.path.join(self.log_dir,f"Re_{instance_name}.log")) 
        
            model.setParam('limits/time', self.scip_time_limit)
            
            # 只开diving
            if self.diving_mode:
                self._open_diving(model)
            # 关所有启发式
            if self.heuristic_mode:
                model.setHeuristics(pyscipopt.SCIP_PARAMSETTING.OFF)
            # 关所有隔平面
            if self.separating_mode:
                model.setSeparating(pyscipopt.SCIP_PARAMSETTING.OFF)

            try:
                model.includeHeurMydiving_ca_gemini()
                model.includeHeurMydiving_ca_qwen()
                model.includeHeurMydiving_ca_deepseek()

                model.includeHeurMydiving_facility_gemini()
                model.includeHeurMydiving_facility_qwen()
                model.includeHeurMydiving_facility_deepseek()

                '''
                ca_qwen / ca_deepseek / ca_gemini
                facility_qwen / facility_deepseek / facility_gemini

                '''                                 
            except AttributeError:
                pass 

            # heur_name = f"{self.problem_name}_{self.LLMs}"
            # model.setParam(f'heuristics/{heur_name}/freq', 1)
            # model.setParam(f'heuristics/{heur_name}/freqofs', 0)

            model.setParam(f'heuristics/{self.problem_name}_deepseek/freq', 1)
            model.setParam(f'heuristics/{self.problem_name}_deepseek/freqofs', 0)

            model.setParam(f'heuristics/{self.problem_name}_qwen/freq', 1)
            model.setParam(f'heuristics/{self.problem_name}_qwen/freqofs', 0)

            model.setParam(f'heuristics/{self.problem_name}_gemini/freq', 1)
            model.setParam(f'heuristics/{self.problem_name}_gemini/freqofs', 0)
            
            model.optimize()
            
            solving_time = model.getSolvingTime()
            status = model.getStatus()
            
            del model
            
            return {
                'instance': instance_name,
                'solving_time': solving_time,
                'ntotal_nodes': model.getNTotalNodes() if 'model' in locals() else 0, # 防止 del 后访问错误，实际应在 del 前获取
                'primal_dual_gap': model.getGap() if 'model' in locals() else 0,
                'status': status,
                'error': None
            }

        except Exception as e:
            return {
                'instance': instance_name,
                'solving_time': self.scip_time_limit * 2,
                'ntotal_nodes': 0,
                'primal_dual_gap': 0,
                'status': 'ERROR',
                'error': str(e)
            }

    def _solve_single_default(self, instance_info: dict | str) -> Dict:
        """
        单个实例的 Default 求解逻辑，用于多进程调用。
        """
        file_path = instance_info['file_path'] if isinstance(instance_info, dict) else instance_info
        instance_name = os.path.basename(file_path)

        if not os.path.exists(file_path):
            return {'instance': instance_name, 'error': 'File not found'}

        try:
            model = Model()
            model.hideOutput()
            model.readProblem(file_path)
            model.setLogfile(os.path.join(self.log_dir,f"Default_{instance_name}.log")) 
             
            # 只开diving
            if self.diving_mode:
                self._open_diving(model)

            self._open_diving(model)
            model.setParam('limits/time', self.scip_time_limit)
               
            model.optimize()                   
        
            solving_time = model.getSolvingTime()
            status = model.getStatus()
            
            del model
            
            return {
                'instance': instance_name,
                'solving_time': solving_time,
                'ntotal_nodes': model.getNTotalNodes() if 'model' in locals() else 0,
                'primal_dual_gap': model.getGap() if 'model' in locals() else 0,
                'status': status,
                'error': None
            }

        except Exception as e:
            return {
                'instance': instance_name,
                'solving_time': self.scip_time_limit * 2,
                'ntotal_nodes': 0,
                'primal_dual_gap': 0,
                'status': 'ERROR',
                'error': str(e)
            }

    def evaluate_parallel(self) -> float:
        """
        并行评估 ReEvo Heuristic
        """
        results_dict = {}
        times = []
        failed_instances = []
        
        original_cwd = os.getcwd()
        original_sys_path = sys.path.copy()
        
        try:
            os.chdir(self.reevo_dir)
            if self.reevo_dir not in sys.path:
                sys.path.insert(0, self.reevo_dir)

            print(f"Starting ReEvo Heuristic PARALLEL evaluation on {len(self._instances)} instances...")

            # 限制最大并行进程数，避免资源耗尽
            num_processes = min(len(self._instances), PROCESS_LIMIT)
            
            with Pool(processes=num_processes) as pool:
                # map 保证结果顺序与输入顺序一致
                results_list = pool.map(self._solve_single_reevo, self._instances)

            for res in results_list:
                instance_name = res['instance']
                if res.get('error'):
                    print(f"ERROR on {instance_name}: {res['error']}")
                    failed_instances.append(instance_name)
                    times.append(self.scip_time_limit * 2)
                    results_dict[instance_name] = {'error': res['error']}
                else:
                    solving_time = res['solving_time']
                    stats = {
                        'instance': instance_name,
                        'solving_time': solving_time,
                        'ntotal_nodes': res['ntotal_nodes'],
                        'primal_dual_gap': res['primal_dual_gap'],
                        'status': res['status']
                    }
                    results_dict[instance_name] = stats
                    times.append(solving_time)
                    # 并行模式下打印可能会乱序，但通常可接受
                    print(f"[ReEvo Par] {instance_name}: Time={solving_time:.4f}s, Status={stats['status']}")

        finally:
            os.chdir(original_cwd)
            sys.path[:] = original_sys_path

        avg_time = np.mean(times) if times else 0
        final_score = -avg_time
        
        result_file_path = os.path.join(self.log_dir, 'reevo_results_parallel.json')
        summary = {
            'configuration': {
                'diving_mode': self.diving_mode,
                'separating_mode': self.separating_mode,
                'heuristic_mode': self.heuristic_mode,
                'problem_name': self.problem_name
            },
            'average_solving_time': avg_time,
            'final_score': final_score,
            'total_instances': len(self._instances),
            'failed_count': len(failed_instances),
            'details': results_dict
        }
        
        with open(result_file_path, 'w') as f:
            json.dump(summary, f, indent=4)
            
        print("-" * 30)
        print(f"ReEvo Parallel Evaluation Finished.")
        print(f"Average Solving Time: {avg_time:.4f}s")
        print(f"Final Score: {final_score}")
        print(f"Results saved to: {result_file_path}")
        print("-" * 30)
        
        return final_score

    def evaluate_default_parallel(self) -> Dict:
        """
        并行评估 SCIP Default
        """
        results_dict = {}
        times = []
        failed_instances = []
        
        original_cwd = os.getcwd()
        original_sys_path = sys.path.copy()
        
        try:
            os.chdir(self.reevo_dir)
            if self.reevo_dir not in sys.path:
                sys.path.insert(0, self.reevo_dir)

            print(f"Starting DEFAULT SCIP PARALLEL evaluation on {len(self._instances)} instances...")

            num_processes = min(len(self._instances), 15)
            
            with Pool(processes=num_processes) as pool:
                results_list = pool.map(self._solve_single_default, self._instances)

            for res in results_list:
                instance_name = res['instance']
                if res.get('error'):
                    print(f"ERROR on {instance_name}: {res['error']}")
                    failed_instances.append(instance_name)
                    times.append(self.scip_time_limit * 2)
                    results_dict[instance_name] = {'error': res['error']}
                else:
                    solving_time = res['solving_time']
                    stats = {
                        'instance': instance_name,
                        'solving_time': solving_time,
                        'ntotal_nodes': res['ntotal_nodes'],
                        'primal_dual_gap': res['primal_dual_gap'],
                        'status': res['status']
                    }
                    results_dict[instance_name] = stats
                    times.append(solving_time)
                    print(f"[Default Par] {instance_name}: Time={solving_time:.4f}s, Status={stats['status']}")

        finally:
            os.chdir(original_cwd)
            sys.path[:] = original_sys_path

        avg_time = np.mean(times) if times else 0
        
        result_file_path = os.path.join(self.log_dir, 'default_results_parallel.json')
        summary = {
            'configuration': {
                'diving_mode': self.diving_mode,
                'problem_name': self.problem_name
            },
            'average_solving_time': avg_time,
            'total_instances': len(self._instances),
            'failed_count': len(failed_instances),
            'details': results_dict
        }
        
        with open(result_file_path, 'w') as f:
            json.dump(summary, f, indent=4)
            
        print("-" * 30)
        print(f"Default SCIP Parallel Evaluation Finished.")
        print(f"Average Solving Time: {avg_time:.4f}s")
        print(f"Results saved to: {result_file_path}")
        print("-" * 30)
        
        return summary

if __name__ == '__main__':
    # problem_list = ['indset','facility'] # 'ca',
    problem_list = ['ca']

    # 只开diving相关启发式
    diving_mode=False
    # 关闭所有隔平面
    separating_mode=False
    # 关闭所有启发式
    heuristic_mode=True

    for problem in problem_list:
        evaluator = MILPEvaluation(
            instance_dir=f'/root/SCIP_TEST/orign_instances/{problem}',
            diving_py_path='/root/cxy/LLM4AD-main/example/methods/reevo/diving.py',
            scip_time_limit=300,
            problem_name=problem,
            diving_mode=diving_mode,
            separating_mode=separating_mode,
            heuristic_mode=heuristic_mode,
           
        )
        
        
        # 1. 评估 ReEvo Heuristic
        reevo_score = evaluator.evaluate_parallel()
        
        # 2. 评估 Default SCIP
        # default_summary = evaluator.evaluate_default_parallel()
        
        print("\n=== Final Comparison ===")
        print(f"Problem[{problem}] ReEvo Avg Time : {-reevo_score:.4f}s")
        # print(f"Problem[{problem}] Default Avg Time: {default_summary['average_solving_time']:.4f}s")
    
