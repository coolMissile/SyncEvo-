import ast
import textwrap

def add_timeout_to_code(code_string, timeout_param_name="timeout"):
    """
    为 select_neighborhood 函数添加超时功能，不使用 signal 模块
    这个版本更加健壮，能够处理各种代码结构
    """
    code_string = textwrap.dedent(code_string).strip()
    try:
        # 解析代码
        tree = ast.parse(code_string)
    except SyntaxError as e:
        print(f"代码解析错误: {e}")
        return code_string

    class TimeoutTransformer(ast.NodeTransformer):
        def __init__(self):
            self.deadline_var = "_deadline"
            self.time_imported = False
            
        def visit_FunctionDef(self, node):
            if node.name == "select_neighborhood" or node.name == "select_cut":
                # 1. 添加 timeout 参数（如果还没有）
                has_timeout = any(arg.arg == timeout_param_name for arg in node.args.args)
                if not has_timeout:
                    timeout_arg = ast.arg(arg=timeout_param_name, annotation=None)
                    node.args.args.append(timeout_arg)
                
                # 2. 在函数开头添加超时检查逻辑
                timeout_check_code = f"""
import time as _time
if {timeout_param_name} is not None:
    {self.deadline_var} = _time.time() + {timeout_param_name}
else:
    {self.deadline_var} = None

def _check_timeout():
    if {self.deadline_var} is not None and _time.time() > {self.deadline_var}:
        return True
    return False
"""
                timeout_tree = ast.parse(textwrap.dedent(timeout_check_code))
                
                # 将超时检查代码插入到函数开头
                node.body = timeout_tree.body + node.body
                
                # 3. 修改函数体，在循环前插入超时检查
                self.modify_function_body(node.body[3:])  # 跳过前面插入的代码
                
            return node
        
        def modify_function_body(self, body_nodes):
            """递归修改函数体，在循环前插入超时检查"""
            for node in body_nodes:
                # 处理 for 循环
                if isinstance(node, ast.For):
                    self.add_timeout_check_to_loop(node)
                # 处理 while 循环
                elif isinstance(node, ast.While):
                    self.add_timeout_check_to_loop(node)
                # 递归处理复合语句
                elif hasattr(node, 'body') and isinstance(node.body, list):
                    self.modify_function_body(node.body)
                if hasattr(node, 'orelse') and isinstance(node.orelse, list):
                    self.modify_function_body(node.orelse)
        
        def add_timeout_check_to_loop(self, loop_node):
            """在循环体开头插入超时检查"""
            check_node = self.create_timeout_check_node()
            loop_node.body.insert(0, check_node)
            
            # 递归处理循环体内的其他节点
            self.modify_function_body(loop_node.body[1:])
        
        def create_timeout_check_node(self):
            """创建超时检查的 AST 节点"""
            return ast.If(
                test=ast.Call(
                    func=ast.Name(id='_check_timeout', ctx=ast.Load()),
                    args=[],
                    keywords=[]
                ),
                body=[ast.Return(value=ast.Constant(value=None))],
                orelse=[]
            )

    try:
        transformer = TimeoutTransformer()
        modified_tree = transformer.visit(tree)
        ast.fix_missing_locations(modified_tree)
        
        # 生成修改后的代码
        new_code = ast.unparse(modified_tree)
        return new_code
        
    except Exception as e:
        print(f"代码转换错误: {e}")
        return code_string
