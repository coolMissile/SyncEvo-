import sys
import os

# 获取当前文件所在的目录: /root/cxy/LLM4AD-main/example/methods/reevo
current_dir = os.path.dirname(os.path.abspath(__file__))

# 向上回溯三级到达项目根目录: /root/cxy/LLM4AD-main
# example -> methods -> reevo (当前) -> .. (methods) -> .. (example) -> .. (root)
project_root = os.path.abspath(os.path.join(current_dir, '../../../'))

# 将项目根目录加入系统路径
if project_root not in sys.path:
    sys.path.insert(0, project_root)
    
# 更新task和method的导入路径
from llm4ad.task.optimization.milp import MILPEvaluation
from llm4ad.tools.llm.llm_api_https import HttpsApi
from llm4ad.method.reevo import ReEvo
from llm4ad.tools.profiler import ProfilerBase

if __name__ == '__main__':

    problem = 'facility'  # 选择问题实例目录

    llm = HttpsApi(host='api.zhizengzeng.com',  # your host endpoint, e.g., 'api.openai.com', 'api.deepseek.com'
                   key='sk-zk25aedc78a7301db757272abfb46328e8e6778ecd35fd61',  # your key, e.g., 'sk-abcdefghijklmn'
                   model='DeepSeek-V4-Flash',  # qwen-turbo, DeepSeek-V4-Flash, gemini-2.5-flash-lite, gpt-4o-mini
                   timeout=120)

    task = MILPEvaluation(instance_dir=f'/root/SCIP_TEST/orign_instances/{problem}',
        diving_py_path='/root/cxy/LLM4AD-main/example/methods/reevo/diving/diving.py',
        scip_time_limit=300,
        timeout_seconds=300)

    method = ReEvo(
        llm=llm,
        profiler=ProfilerBase(log_dir='logs/reevo', log_style='simple'),
        evaluation=task,
        max_sample_nums=100,
        pop_size=5,
        num_samplers=1,
        num_evaluators=1,
        multi_thread_or_process_eval='process'  # <--- 关键：使用进程隔离，避免 GIL 和 cwd 冲突
    )

    method.run()

'''
cd /root/cxy/LLM4AD-main

加入diving代码所在路径
export PYTHONPATH="/root/cxy/LLM4AD-main/example/methods/reevo/diving/diving.py:$PYTHONPATH"
export PATH="/root/cxy/source_re3/scipoptsuite-8.0.3_v1/build/bin:$PATH"
 
cd /root/cxy/LLM4AD-main
python example/methods/reevo/run_reevo_milp.py
测之前检查一下在哪一个diving文件下实现的myheurdiving_helper函数, 确保diving_py_path指向正确的文件

python example/methods/reevo/diving/run_reevo_milp.py


后台运行
tmux new -s reevo_ca
python your_script.py
重新连接
tmux attach -t reevo_ca

tmux kill-session -t reevo_ca
'''