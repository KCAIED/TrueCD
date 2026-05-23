import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import LGConv, SAGEConv, GATConv, RGCNConv
from layers import PosLinear, DAGGRU, GNNEncoder, topological_sort


class RCD(nn.Module):

    def __init__(self, student_num, Q, edge_index, hidden_dim, 
                 base='ncd', layers=3, gnn_type='GAT', bias=True, has_cuda=False, device='cpu'):
        super(RCD, self).__init__()
        self.student_num = student_num
        self.question_num = Q.shape[0]
        self.concept_num = Q.shape[1]
        self.relation_num = edge_index.shape[1]

        self.hidden_dim = hidden_dim
        self.bias = bias 
        self.has_cuda = has_cuda
        self.device = device
        self.base = base

        self.register_buffer("Q", Q)
        self.register_buffer("edge_index", edge_index)

        self.student = nn.Embedding(self.student_num, self.hidden_dim)
        self.question = nn.Embedding(self.question_num, self.hidden_dim)
        self.concept = nn.Embedding(self.concept_num, self.hidden_dim)
        
        self.topo = DAGGRU(self.hidden_dim, self.hidden_dim)
        self.interaction = GNNEncoder(self.hidden_dim, self.hidden_dim, layers, gnn_type)


        # self.decoder = nn.ModuleList()
        if self.base == "irt":
            self.diff = nn.Linear(self.hidden_dim, self.hidden_dim, bias=self.bias)
            self.disc = nn.Linear(self.hidden_dim, 1, bias=self.bias)
        elif self.base == "ncd":
            self.mas = nn.Linear(self.hidden_dim, self.concept_num, bias=self.bias)
            self.diff = nn.Linear(self.hidden_dim, self.concept_num, bias=self.bias)
            self.disc = nn.Linear(self.hidden_dim, 1, bias=self.bias)
            self.decoder = nn.Sequential(
                PosLinear(self.concept_num, 128, bias=self.bias),
                nn.Sigmoid(),
                nn.Dropout(p=0.5),
                PosLinear(128, 64, bias=self.bias),
                nn.Sigmoid(),
                nn.Dropout(p=0.5),
                PosLinear(64, 1, bias=self.bias),
                nn.Sigmoid()
            )
        elif self.base == "mf":
            self.mas = nn.Linear(self.hidden_dim, self.concept_num, bias=self.bias)
            self.decoder = nn.Sequential(
                PosLinear(self.concept_num, 128, bias=self.bias),
                nn.Sigmoid(),
                nn.Dropout(p=0.5),
                PosLinear(128, 64, bias=self.bias),
                nn.Sigmoid(),
                nn.Dropout(p=0.5),
                PosLinear(64, 1, bias=self.bias),
                nn.Sigmoid()
            )
        elif self.base == "kscd":
            self.sc = nn.Linear(self.hidden_dim*2, 1, bias=self.bias)
            self.ec = nn.Linear(self.hidden_dim*2, 1, bias=self.bias)
            self.se = nn.Linear(self.concept_num, self.concept_num, bias=self.bias)

        elif self.base == "kancd":
            self.sc = nn.Linear(self.hidden_dim, 1, bias=self.bias)
            self.ec = nn.Linear(self.hidden_dim, 1, bias=self.bias)
            self.disc = nn.Linear(self.hidden_dim, 1, bias=self.bias)
            self.decoder = nn.Sequential(
                PosLinear(self.concept_num, 128, bias=self.bias),
                nn.Sigmoid(),
                nn.Dropout(p=0.5),
                PosLinear(128, 64, bias=self.bias),
                nn.Sigmoid(),
                nn.Dropout(p=0.5),
                PosLinear(64, 1, bias=self.bias),
                nn.Sigmoid()
            )
        
        self.guess = nn.Linear(self.hidden_dim, 1, bias=self.bias)
        self.slip = nn.Linear(self.hidden_dim, 1, bias=self.bias)
        
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

        for name, param in self.named_parameters():
            if 'weight' in name:
                if len(param.shape) < 2:
                    nn.init.xavier_normal_(param.unsqueeze(0))
                else:
                    nn.init.xavier_normal_(param)


    def forward(self, students, questions, interaction_index, interaction_type, topo_order, predecessors):
        r"""
        Parameters:
            students: student index matrix
            questions: question index matrix
        Shape:
            students: [batch_size]
            questions: [batch_size]
            pred_res: [batch_size]
            pred_state: [batch_size, concept_num]
            pred_hidden: [batch_size, hidden_dim]
        """
        batch_size = questions.shape[0]

        hs, he, hc = self.student.weight, self.question.weight, self.concept.weight    # [num, hidden_dim]

        hc = self.topo(hc, predecessors, topo_order)    # [concept_num, hidden_dim]
        h = torch.cat([hs, he, hc], dim=0)
        h = self.interaction(h, interaction_index, interaction_type) 
        
        split = [self.student_num, self.question_num, self.concept_num]
        hs, he, hc = torch.split(h, split, dim=0)

        if self.base == "irt":
            theta = hs[students]
            alpha = self.diff(he[questions])
            beta = self.disc(he[questions])
            pred_res = (alpha * theta).sum(dim=1, keepdim=False) + beta[:,0]
            pred_res = self.sigmoid(pred_res)
            # print(pred_res.shape)
            hs_mas = None
            hs_mas_all = None

        elif self.base == "ncd":
            hs_mas_all = self.sigmoid(self.mas(hs))  
            hs_mas = self.sigmoid(self.mas(hs[students]))                  # [batch_size, concept_num]
            h_diff = self.sigmoid(self.diff(he[questions]))    # [batch_size, concept_num]
            h_disc = self.sigmoid(self.disc(he[questions]))    # [batch_size, 1]
            h_disc = h_disc.repeat(1, self.concept_num)    # [batch_size, concept_num]
            x = self.Q[questions] * (hs_mas - h_diff) * h_disc * 10
            x = self.decoder(x)
            pred_res = x[:,0]
        
        elif self.base == "mf":
            hs_mas_all = self.sigmoid(self.mas(hs))
            hs_mas = self.sigmoid(self.mas(hs[students]))                  # [batch_size, concept_num]
            x = self.Q[questions] * hs_mas
            x = self.decoder(x)
            pred_res = x[:,0]

        elif self.base == "kscd":
            # test_s = hs[:, None, :].expand(-1, self.concept_num, -1)
            # test_c = hc[None, :, :].expand(batch_size, -1, -1)
            # print(test_s.shape)
            # print(test_c.shape)

            hs_mas_all = torch.cat([hs[:, None, :].expand(-1, self.concept_num, -1), 
                                    hc[None, :, :].expand(self.student_num, -1, -1)], dim=2)
            hs_mas_all = self.sc(hs_mas_all)[:,:,0]    # [batch_size, concept_num]

            hs_mas = torch.cat([hs[students][:, None, :].expand(-1, self.concept_num, -1), 
                                hc[None, :, :].expand(batch_size, -1, -1)], dim=2)
            hs_mas = self.sc(hs_mas)[:,:,0]    # [batch_size, concept_num]

            he_mas = torch.cat([he[questions][:, None, :].expand(-1, self.concept_num, -1), 
                                hc[None, :, :].expand(batch_size, -1, -1)], dim=2)
            he_mas = self.ec(he_mas)[:,:,0]    # [batch_size, concept_num]

            temp_Q = self.Q[questions]

            x = self.se(hs_mas-he_mas) * temp_Q
            pred_res = self.sigmoid(torch.sum(x, dim=1) / torch.sum(temp_Q, dim=1))

        elif self.base == "kancd":
            h_disc = self.sigmoid(self.disc(he[questions]))    # [batch_size, 1]
            h_disc = h_disc.repeat(1, self.concept_num)    # [batch_size, concept_num]

            hs_extra = hs[students][:, None, :].expand(-1, self.concept_num, -1)
            he_extra = he[questions][:, None, :].expand(-1, self.concept_num, -1)
            hc_extra = hc[None, :, :].expand(batch_size, -1, -1)

            hs_all_extra = hs[:, None, :].expand(-1, self.concept_num, -1)
            hc_all_extra = hc[None, :, :].expand(self.student_num, -1, -1)
            hs_mas_all = self.sigmoid(self.sc(hs_all_extra*hc_all_extra))[:,:,0]    

            hs_mas = self.sigmoid(self.sc(hs_extra*hc_extra))[:,:,0]    # [batch_size, concept_num]
            h_diff = self.sigmoid(self.ec(he_extra*hc_extra))[:,:,0]    # [batch_size, concept_num]
            x = self.Q[questions] * (hs_mas - h_diff) * h_disc * 10
            x = self.decoder(x)
            pred_res = x[:,0]

        g = self.sigmoid(self.guess(he[questions]))[:,0]
        s = self.sigmoid(self.slip(he[questions]))[:,0]
        pred_res = g * (1.0 - pred_res) + (1.0 - s) * pred_res

        return pred_res, hs, hs_mas, hs_mas_all, g, s
    

