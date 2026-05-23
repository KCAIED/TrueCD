import numpy as np
import pandas as pd
from collections import deque
import torch
import torch.nn.functional as F
from torch.autograd import Variable

# 按字段划分训练集、测试集
def split_train_test(df, group_col, test_size=0.2, random_state=42):
    # 获取所有唯一的分组值
    groups = df[group_col].unique()
    
    train_dfs = []
    test_dfs = []
    
    for group in groups:
        # 获取当前分组的数据
        group_df = df[df[group_col] == group]
        
        # 计算测试集大小
        n_test = max(1, int(len(group_df) * test_size))  # 确保每个分组至少有1条测试数据
        
        # 随机打乱并划分
        shuffled = group_df.sample(frac=1, random_state=42)
        test = shuffled.iloc[:n_test]
        train = shuffled.iloc[n_test:]
        
        train_dfs.append(train)
        test_dfs.append(test)
    
    # 合并所有分组的训练集和测试集
    train_df = pd.concat(train_dfs)
    test_df = pd.concat(test_dfs)
    
    return train_df, test_df


# Calculate accuracy of prediction result and its corresponding label
# output: tensor, labels: tensor
def accuracy(pred_answers, real_answers):
    X = torch.zeros(real_answers.shape, device=real_answers.device)
    X[pred_answers>0.5] = 1.0
    acc = torch.where(X == real_answers, 
                      torch.ones_like(X, device=X.device), 
                      torch.zeros_like(X, device=X.device)).float()
    acc = torch.mean(acc, dim=0)

    return acc


# 拓扑数据导出
def topological_sort(edge_index, num_nodes):
    """
    返回拓扑排序的节点顺序以及每个节点的前驱列表。
    
    参数:
        edge_index: PyG 格式的边索引，形状 [2, num_edges]
        num_nodes: 节点数量
    
    返回:
        topo_order: 拓扑排序后的节点索引列表，形状 [num_nodes]
        predecessors: 列表的列表，predecessors[i] 表示节点 i 的所有前驱节点索引
    """

    # 构建邻接表（出边）和入度
    out_edges = [[] for _ in range(num_nodes)]
    in_degree = [0] * num_nodes
    for i in range(edge_index.size(1)):
        u = edge_index[0, i].item()
        v = edge_index[1, i].item()
        out_edges[u].append(v)
        in_degree[v] += 1

    # 拓扑排序 (Kahn算法)
    q = deque([i for i in range(num_nodes) if in_degree[i] == 0])
    topo_order = []
    while q:
        u = q.popleft()
        topo_order.append(u)
        for v in out_edges[u]:
            in_degree[v] -= 1
            if in_degree[v] == 0:
                q.append(v)

    # 检查是否有环
    if len(topo_order) != num_nodes:
        raise ValueError("Graph contains cycles, not a DAG.")
    
    # 构建每个节点的前驱列表（通过反向边）
    predecessors = [[] for _ in range(num_nodes)]
    for i in range(edge_index.size(1)):
        u = edge_index[0, i].item()
        v = edge_index[1, i].item()
        predecessors[v].append(u)   # u 是 v 的前驱

    return topo_order, predecessors


def flip_edges(edge_type, flip_probs):
    prob = flip_probs.clone()
    # 将非 0/1 边的翻转概率置为 0，确保它们不会被翻转
    prob[(edge_type != 0) & (edge_type != 1)] = 0.0
    
    flip_mask = torch.bernoulli(prob).bool()
    new_edge_type = edge_type.clone()
    new_edge_type[flip_mask] = 1 - new_edge_type[flip_mask]

    return new_edge_type.long()


def drop_edges(edge_index, edge_type, drop_probs):
    keep_probs = 1 - drop_probs
    keep_mask = torch.bernoulli(keep_probs).bool()
    keep_mask[edge_type==2] = True
    new_edge_index = edge_index[:, keep_mask]
    new_edge_type = edge_type[keep_mask]

    return new_edge_index, new_edge_type


def compute_error_and_prob(hs_mas, Q, edge_index, interaction_index, interaction_type):
    """
    Args:
        hs_mas: [student_num, concept_num]
        Q: [question_num, concept_num]
        edge_index: [2, relation_num]
        interaction_index: [2, num_edges]
        interaction_type: [num_edges]

    Returns:
        error: [student_num, concept_num]
        prob: shape [num_edges]
    """

    student_num, concept_num = hs_mas.shape
    question_num = Q.shape[0]
    device = hs_mas.device

    # ---------- 1. calculate error ----------
    error = torch.zeros(student_num, concept_num, dtype=hs_mas.dtype, device=device)
    pre = edge_index[0]
    suc = edge_index[1]

    for i in range(edge_index.shape[1]):
        p = pre[i].item()
        s = suc[i].item()
        diff = torch.clamp(hs_mas[:, s] - hs_mas[:, p], min=0)
        error[:, s] += diff

    # ---------- 2. calculate prob ----------
    concept_per_q = Q.sum(dim=1, keepdim=True).float()          # [question_num, 1]
    concept_per_q = torch.where(concept_per_q == 0,
                                torch.tensor(1.0, device=device),
                                concept_per_q)
    W = Q.float() / concept_per_q                               # [question_num, concept_num]

    agg_error = torch.mm(error, W.t())                          # [student_num, question_num]
    agg_error = torch.clamp(agg_error, max=1.0)

    num_edges = interaction_type.size(0)
    prob = torch.zeros(num_edges, dtype=hs_mas.dtype, device=device)

    mask = (interaction_type == 0) | (interaction_type == 1)
    if mask.any():
        student_idx = interaction_index[0, mask]                # 原始学生索引
        question_idx = interaction_index[1, mask] - student_num # 减去偏移得到习题ID
        assert (question_idx >= 0).all() and (question_idx < question_num).all()
        prob[mask] = agg_error[student_idx, question_idx]

    return prob