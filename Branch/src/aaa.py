import csv
import os

def compare_csv_files_line_by_line(file_path_a, file_path_b):
    """
    逐行对比两个CSV文件
    """
    with open(file_path_a, 'r', encoding='utf-8') as f_a, \
         open(file_path_b, 'r', encoding='utf-8') as f_b:
        
        reader_a = csv.reader(f_a)
        reader_b = csv.reader(f_b)
        
        line_num = 0
        differences = []
        
        while True:
            try:
                line_a = next(reader_a)
                line_b = next(reader_b)
                line_num += 1
                
                if line_a != line_b:
                    differences.append({
                        'file_a': file_path_a,
                        'file_b': file_path_b,
                        'line_number': line_num,
                        'content_a': str(line_a),
                        'content_b': str(line_b),
                        'difference_type': '内容不同'
                    })
                    
            except StopIteration:
                # 检查是否一个文件比另一个长
                try:
                    next(reader_a)
                    differences.append({
                        'file_a': file_path_a,
                        'file_b': file_path_b,
                        'line_number': line_num + 1,
                        'content_a': '有额外内容',
                        'content_b': '无内容',
                        'difference_type': '文件长度不同（A比B长）'
                    })
                except StopIteration:
                    pass
                    
                try:
                    next(reader_b)
                    differences.append({
                        'file_a': file_path_a,
                        'file_b': file_path_b,
                        'line_number': line_num + 1,
                        'content_a': '无内容',
                        'content_b': '有额外内容',
                        'difference_type': '文件长度不同（B比A长）'
                    })
                except StopIteration:
                    break
                
                break
                
        return differences

def compare_folders_detailed(folder_a, folder_b):
    """
    详细对比两个文件夹中的CSV文件
    """
    csv_files_a = [f for f in os.listdir(folder_a) if f.endswith('.csv')]
    csv_files_b = [f for f in os.listdir(folder_b) if f.endswith('.csv')]
    
    common_files = set(csv_files_a) & set(csv_files_b)
    
    results = {}
    all_differences = []  # 存储所有差异
    
    for file_name in common_files:
        file_path_a = os.path.join(folder_a, file_name)
        file_path_b = os.path.join(folder_b, file_name)
        
        differences = compare_csv_files_line_by_line(file_path_a, file_path_b)
        
        if not differences:
            results[file_name] = "完全一致"
        else:
            results[file_name] = {
                'status': '不一致',
                'differences_count': len(differences),
                'differences': differences
            }
            # 将所有差异添加到总列表中
            all_differences.extend(differences)
    
    return results, all_differences

def write_differences_to_csv(differences, output_file='dif.csv'):
    """
    将差异写入CSV文件
    """
    if not differences:
        print("没有发现差异，不创建差异文件")
        return
    
    with open(output_file, 'w', newline='', encoding='utf-8') as f:
        fieldnames = ['file_name', 'line_number', 'difference_type', 'content_a', 'content_b']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        
        writer.writeheader()
        
        for diff in differences:
            # 从完整路径中提取文件名
            file_name = os.path.basename(diff['file_a'])
            writer.writerow({
                'file_name': file_name,
                'line_number': diff['line_number'],
                'difference_type': diff['difference_type'],
                'content_a': diff['content_a'],
                'content_b': diff['content_b']
            })
    
    print(f"所有差异已写入到 {output_file}")

# 文件夹路径
folder_a = r'C:\Users\HIT\Desktop\Code\LNS\src\aaaaa'
folder_b = r'C:\Users\HIT\Desktop\Code\LNS\src\bbbbb'

# 对比文件夹并获取结果
results, all_differences = compare_folders_detailed(folder_a, folder_b)

# 打印摘要结果
print("对比结果摘要:")
for file_name, result in results.items():
    if result == "完全一致":
        print(f"✓ {file_name}: 一致")
    else:
        print(f"✗ {file_name}: 不一致，有{result['differences_count']}处差异")

# 将所有差异写入CSV文件
write_differences_to_csv(all_differences)

# 可选：如果你想查看前几个差异的详细信息
print("\n前几个差异的详细信息:")
for i, diff in enumerate(all_differences[:5]):  # 只显示前5个差异
    file_name = os.path.basename(diff['file_a'])
    print(f"{i+1}. 文件: {file_name}, 行号: {diff['line_number']}")
    print(f"   类型: {diff['difference_type']}")
    print(f"   文件A内容: {diff['content_a']}")
    print(f"   文件B内容: {diff['content_b']}")
    print()

import re
import glob
import os

def analyze_lp_constraints(lp_file_path):
    """
    分析.lp文件中的约束条件
    """
    results = {
        'file_name': os.path.basename(lp_file_path),
        'constraints_with_le_zero': [],      # 变量<=0的约束
        'constraints_with_lt': [],           # 有<的约束
        'constraints_with_le': [],           # 有<=的约束
        'constraints_with_eq': [],           # 有=的约束
        'constraints_with_minus': [],        # 有减号的约束
        'total_constraints': 0,
        'constraint_types': {'>=': 0, '<=': 0, '=': 0, '<': 0}
    }
    
    try:
        with open(lp_file_path, 'r', encoding='utf-8') as f:
            content = f.read()
            
            # 使用正则表达式匹配约束行
            # 匹配模式: 约束名: 表达式 比较运算符 右边值
            constraint_pattern = r'^\s*([^:]+):\s*(.+?)\s*(>=|<=|=|<|>)\s*([-\d.]+)'
            
            for line in content.split('\n'):
                line = line.strip()
                if not line or line.startswith('\\') or line.startswith('Minimize') or line.startswith('Maximize') or line.startswith('Subject To'):
                    continue
                    
                match = re.match(constraint_pattern, line)
                if match:
                    results['total_constraints'] += 1
                    constraint_name, expression, operator, rhs = match.groups()
                    
                    # 记录约束类型
                    if operator in results['constraint_types']:
                        results['constraint_types'][operator] += 1
                    
                    # 检查1: 是否有变量<=0
                    if operator == '<=' and float(rhs) == 0:
                        # 检查表达式是否只包含一个变量
                        if re.match(r'^[a-zA-Z_]\w*$', expression.strip()):
                            results['constraints_with_le_zero'].append(line)
                    
                    # 检查2: 约束运算符类型
                    if operator == '<':
                        results['constraints_with_lt'].append(line)
                    elif operator == '<=':
                        results['constraints_with_le'].append(line)
                    elif operator == '=':
                        results['constraints_with_eq'].append(line)
                    
                    # 检查3: 约束中是否有减号
                    if '-' in expression and not expression.startswith('-'):
                        # 排除开头的负号（系数为负）
                        results['constraints_with_minus'].append(line)
                        
    except Exception as e:
        print(f"读取文件 {lp_file_path} 时出错: {e}")
    
    return results

def analyze_multiple_lp_files(folder_path, pattern='*.lp'):
    """
    分析多个.lp文件
    """
    lp_files = glob.glob(os.path.join(folder_path, pattern))
    all_results = []
    
    for lp_file in lp_files:
        print(f"分析文件: {lp_file}")
        results = analyze_lp_constraints(lp_file)
        all_results.append(results)
    
    return all_results

def print_summary(results):
    """
    打印分析结果摘要
    """
    print("\n" + "="*80)
    print("LP文件约束分析结果摘要")
    print("="*80)
    
    for result in results:
        print(f"\n文件: {result['file_name']}")
        print(f"总约束数: {result['total_constraints']}")
        print(f"约束类型分布: {result['constraint_types']}")
        
        if result['constraints_with_le_zero']:
            print(f"  ✓ 找到 {len(result['constraints_with_le_zero'])} 个变量<=0的约束:")
            for constr in result['constraints_with_le_zero'][:3]:  # 只显示前3个
                print(f"    - {constr}")
            if len(result['constraints_with_le_zero']) > 3:
                print(f"    - ... 还有 {len(result['constraints_with_le_zero']) - 3} 个")
        
        if result['constraints_with_lt']:
            print(f"  ✓ 找到 {len(result['constraints_with_lt'])} 个包含<的约束:")
            for constr in result['constraints_with_lt'][:3]:
                print(f"    - {constr}")
        
        if result['constraints_with_le']:
            print(f"  ✓ 找到 {len(result['constraints_with_le'])} 个包含<=的约束:")
            for constr in result['constraints_with_le'][:3]:
                print(f"    - {constr}")
        
        if result['constraints_with_eq']:
            print(f"  ✓ 找到 {len(result['constraints_with_eq'])} 个包含=的约束:")
            for constr in result['constraints_with_eq'][:3]:
                print(f"    - {constr}")
        
        if result['constraints_with_minus']:
            print(f"  ✓ 找到 {len(result['constraints_with_minus'])} 个包含减号的约束:")
            for constr in result['constraints_with_minus'][:3]:
                print(f"    - {constr}")

def save_detailed_report(results, output_file='lp_analysis_report.txt'):
    """
    保存详细分析报告到文件
    """
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("LP文件约束详细分析报告\n")
        f.write("="*60 + "\n\n")
        
        for result in results:
            f.write(f"文件: {result['file_name']}\n")
            f.write(f"总约束数: {result['total_constraints']}\n")
            f.write(f"约束类型分布: {result['constraint_types']}\n\n")
            
            if result['constraints_with_le_zero']:
                f.write("变量<=0的约束:\n")
                for constr in result['constraints_with_le_zero']:
                    f.write(f"  {constr}\n")
                f.write("\n")
            
            if result['constraints_with_lt']:
                f.write("包含<的约束:\n")
                for constr in result['constraints_with_lt']:
                    f.write(f"  {constr}\n")
                f.write("\n")
            
            if result['constraints_with_le']:
                f.write("包含<=的约束:\n")
                for constr in result['constraints_with_le']:
                    f.write(f"  {constr}\n")
                f.write("\n")
            
            if result['constraints_with_eq']:
                f.write("包含=的约束:\n")
                for constr in result['constraints_with_eq']:
                    f.write(f"  {constr}\n")
                f.write("\n")
            
            if result['constraints_with_minus']:
                f.write("包含减号的约束:\n")
                for constr in result['constraints_with_minus']:
                    f.write(f"  {constr}\n")
                f.write("\n")
            
            f.write("-"*60 + "\n\n")
    
    print(f"详细报告已保存到: {output_file}")

# 使用示例
    # 设置你的.lp文件所在文件夹路径
lp_folder = r'C:\Users\HIT\Desktop\Code\SC_easy_instance\SC_easy_instance\新建文件夹'  # 修改为你的实际路径

# 分析所有.lp文件
analysis_results = analyze_multiple_lp_files(lp_folder)

# 打印摘要
print_summary(analysis_results)

# 保存详细报告
save_detailed_report(analysis_results)

# 统计总体情况
total_le_zero = sum(len(r['constraints_with_le_zero']) for r in analysis_results)
total_lt = sum(len(r['constraints_with_lt']) for r in analysis_results)
total_le = sum(len(r['constraints_with_le']) for r in analysis_results)
total_eq = sum(len(r['constraints_with_eq']) for r in analysis_results)
total_minus = sum(len(r['constraints_with_minus']) for r in analysis_results)

print(f"\n总体统计:")
print(f"变量<=0的约束总数: {total_le_zero}")
print(f"包含<的约束总数: {total_lt}")
print(f"包含<=的约束总数: {total_le}")
print(f"包含=的约束总数: {total_eq}")
print(f"包含减号的约束总数: {total_minus}")