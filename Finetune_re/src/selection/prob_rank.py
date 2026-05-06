import random
# def parent_selection(pop,m):
#     ranks = [i for i in range(len(pop))]
#     probs = [1 / (rank + 1 + len(pop)) for rank in ranks]
#     parents = random.choices(pop, weights=probs, k=m)
#     return parents

import random

def parent_selection(pop, m):
    """
    无放回的父代选择：不允许选择同一个体多次
    
    Args:
        pop: 种群列表，已按适应度排序（最好->最差）
        m: 要选择的父代数量
        
    Returns:
        选中的m个不同父代个体列表
    """
    if m > len(pop):
        raise ValueError(f"无法选择 {m} 个不重复的父代（种群只有 {len(pop)} 个个体）")
    
    # 计算排名和选择概率
    ranks = [i for i in range(len(pop))]
    probs = [1 / (rank + 1 + len(pop)) for rank in ranks]
    
    # 归一化概率（确保总和为1）
    total = sum(probs)
    normalized_probs = [p / total for p in probs]
    
    # 基于权重选择索引（无放回）
    selected_indices = random.choices(range(len(pop)), 
                                      weights=normalized_probs, 
                                      k=m)
    
    # 转换为集合去重，如果重复则重新选择
    selected_indices = list(set(selected_indices))
    
    # 如果去重后数量不足，补充选择
    while len(selected_indices) < m:
        remaining_indices = [i for i in range(len(pop)) if i not in selected_indices]
        remaining_probs = [normalized_probs[i] for i in remaining_indices]
        
        # 重新归一化剩余的概率
        remaining_total = sum(remaining_probs)
        if remaining_total > 0:
            renormalized = [p/remaining_total for p in remaining_probs]
            additional = random.choices(remaining_indices, weights=renormalized, k=1)[0]
            selected_indices.append(additional)
        else:
            # 如果所有概率都为0，随机选择
            additional = random.choice(remaining_indices)
            selected_indices.append(additional)
    
    # 获取对应的个体
    parents = [pop[i] for i in selected_indices]
    return parents