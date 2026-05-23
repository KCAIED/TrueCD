import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import math
from collections import deque
from torch_geometric.nn import GCNConv, SAGEConv, GATConv, LGConv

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


class PosLinear(nn.Linear):
    """
    权重保持为正的全连接层
    """
    def forward(self, input):
        weight = 2 * F.relu(1 * torch.neg(self.weight)) + self.weight
        return F.linear(input, weight, self.bias)


class DAGGRU(nn.Module):

    def __init__(self, input_dim, hidden_dim):

        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        self.W_r = nn.Linear(input_dim, hidden_dim, bias=False)
        self.U_r = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.b_r = nn.Parameter(torch.zeros(hidden_dim))

        self.W_z = nn.Linear(input_dim, hidden_dim, bias=False)
        self.U_z = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.b_z = nn.Parameter(torch.zeros(hidden_dim))

        self.W_e = nn.Linear(input_dim, hidden_dim, bias=False)
        self.U_e = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.b_e = nn.Parameter(torch.zeros(hidden_dim))

    def forward(self, x, predecessors, topo_order):

        num_nodes = x.size(0)
        device = x.device

        # initialize
        emb = torch.zeros(num_nodes, self.hidden_dim, device=device)

        # topo_order
        for node in topo_order:
            pred_list = predecessors[node]

            if len(pred_list) == 0:
                m = torch.zeros(self.hidden_dim, device=device)
            else:
                pred_embs = emb[pred_list]
                m, _ = pred_embs.max(dim=0)

            v = x[node]  # [input_dim]
            r = torch.sigmoid(self.W_r(v) + self.U_r(m) + self.b_r)
            z = torch.sigmoid(self.W_z(v) + self.U_z(m) + self.b_z)
            e_tilde = torch.tanh(self.W_e(v) + self.U_e(r * m) + self.b_e)
            e = (1 - z) * m + z * e_tilde

            emb[node] = e

        return emb


class GNNEncoder(nn.Module):
    def __init__(self, in_dim, out_dim, layers=3, gnn_type="GAT"):
        """
        Args:
            in_dim: 输入特征维度
            out_dim: 输出特征维度
            layers: GNN 层数
            gnn_type: GNN 类型
        """
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.num_layers = layers
        self.gnn_type = gnn_type

        self.convs = nn.ModuleList()
        self.transform = nn.ModuleList()
        for i in range(self.num_layers):
            input_dim = self.in_dim if i == 0 else self.out_dim
            if self.gnn_type == "GCN":
                self.convs.append(GCNConv(input_dim, self.out_dim))               
            elif self.gnn_type == "GAT":
                self.convs.append(GATConv(input_dim, self.out_dim, heads=1, concat=True))
            elif self.gnn_type == "SAGE":
                self.convs.append(SAGEConv(input_dim, self.out_dim))
            elif self.gnn_type == "LightGCN":
                self.convs.append(LGConv())
            else:
                raise ValueError(f"Unsupported gnn_type: {self.gnn_type}")
            
            self.transform.append(nn.Linear(self.out_dim, input_dim, bias=False))
            self.transform.append(nn.Linear(self.out_dim, input_dim, bias=False))

    def forward(self, X, edge_index, edge_type):
        """
        Args:
            X: 节点特征
            edge_index: 边索引
            edge_type: 边类型 (仅 RGCN 需要)
        """
        # print(torch.bincount(edge_type))
        # print("edge_type min:", edge_type.min().item(), "max:", edge_type.max().item())
        # print("num_relations:", self.num_relations)
        Y = X.clone() 
        h = X
        for i, conv in enumerate(self.convs):
            edge_index_false = edge_index[:, edge_type != 1]
            edge_index_true = edge_index[:, edge_type != 0]
            h_false = conv(h, edge_index_false)
            h_true = conv(h, edge_index_true)
            h = self.transform[2*i](h_false) + self.transform[2*i+1](h_true)

            Y = Y + h
            if i < self.num_layers - 1:
                h = F.relu(h)
        
        return Y / (self.num_layers + 1)