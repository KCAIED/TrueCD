import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from utils import accuracy

def ContrastiveLoss(state_0, state_1, t):
    r"""
    Parameters:
        state_0: knowledge state (true)
        state_1: knowledge state (false)
    Shape:
        state: [student_num, hidden_dim]
    Return:
        loss: ContrastiveLoss
    """
    
    batch_size = state_0.shape[0]
    state_0_norm = F.normalize(state_0, dim=1)
    state_1_norm = F.normalize(state_1, dim=1)

    similarity_matrix = torch.matmul(state_0_norm, state_1_norm.T)
    similarity_matrix = similarity_matrix / t

    # labels = torch.arange(batch_size).to(state_0.device)
    # loss = F.cross_entropy(similarity_matrix, labels)
    loss = -torch.log(torch.exp(torch.diag(similarity_matrix))).mean()

    return loss


def doa_eval(y_true, y_pred):
    doa = []
    doa_support = 0
    z_support = 0
    for knowledge_label, knowledge_pred in zip(y_true, y_pred):
        _doa = 0
        _z = 0
        for label, pred in zip(knowledge_label, knowledge_pred):
            if sum(label) == len(label) or sum(label) == 0:
                continue
            pos_idx = []
            neg_idx = []
            for i, _label in enumerate(label): # 找出所有(1, 0) pair
                if _label == 1:
                    pos_idx.append(i)
                else:
                    neg_idx.append(i)
            pos_pred = pred[pos_idx]
            neg_pred = pred[neg_idx]
            invalid = 0
            for _pos_pred in pos_pred:
                _doa += len(neg_pred[neg_pred < _pos_pred])
                invalid += len(neg_pred[neg_pred == _pos_pred])
            _z += (len(pos_pred) * len(neg_pred)) - invalid
        if _z > 0:
            doa.append(_doa / _z)
            z_support += _z # 有效pair个数
            doa_support += 1 # 有效doa
    return float(np.mean(doa))

def doa_report(stu_id, exer_id, label, user_emb, Q_mat):
    knowledges = []
    knowledge_item = []
    knowledge_user = []
    knowledge_truth = []
    knowledge_theta = []
    for s, (user, item, score) in enumerate(zip(stu_id, exer_id, label)):
        theta = user_emb[s].numpy()
        knowledge = Q_mat[item].numpy()
        if isinstance(theta, list) or isinstance(theta, np.ndarray):
            for i, (theta_i, knowledge_i) in enumerate(zip(theta, knowledge)):
                if knowledge_i == 1: 
                    knowledges.append(i) # 知识点ID
                    knowledge_item.append(item) # Item ID
                    knowledge_user.append(user) # User ID
                    knowledge_truth.append(score) # score
                    knowledge_theta.append(theta_i) # matser
        else:  # pragma: no cover
            for i, knowledge_i in enumerate(knowledge):
                if knowledge_i == 1:
                    knowledges.append(i)
                    knowledge_item.append(item)
                    knowledge_user.append(user)
                    knowledge_truth.append(score)
                    knowledge_theta.append(theta)

    knowledge_df = pd.DataFrame({
        "knowledge": knowledges,
        "user_id": knowledge_user,
        "item_id": knowledge_item,
        "score": knowledge_truth,
        "theta": knowledge_theta
    })
    knowledge_ground_truth = []
    knowledge_prediction = []
    for _, group_df in knowledge_df.groupby("knowledge"):
        _knowledge_ground_truth = []
        _knowledge_prediction = []
        for _, item_group_df in group_df.groupby("item_id"):
            _knowledge_ground_truth.append(item_group_df["score"].values)
            _knowledge_prediction.append(item_group_df["theta"].values)
        knowledge_ground_truth.append(_knowledge_ground_truth)
        knowledge_prediction.append(_knowledge_prediction)

    return doa_eval(knowledge_ground_truth, knowledge_prediction)

# Calculate RMSE/AUC/ACC
class CDLoss(nn.Module):

    def __init__(self):
        super(CDLoss, self).__init__()

    def forward(self, pred_answers, real_answers):
        r"""
        Parameters:
            pred_answers: the correct probability of questions answered at the next timestamp
            real_answers: the real results(0 or 1) of questions answered at the next timestamp
        Shape:
            pred_answers: [batch_size]
            real_answers: [batch_size]
        Return:
        """

        # calculate auc and accuracy metrics
        try:
            y_true = real_answers.cpu().detach().numpy()
            y_pred = pred_answers.cpu().detach().numpy()
            auc = roc_auc_score(y_true, y_pred)  # may raise ValueError
            
            acc = accuracy(pred_answers, real_answers)
            acc = float(acc.cpu().detach().numpy())

            rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
        
        except ValueError as e:
            auc, acc, rmse = -1, -1, -1
        
        loss_func = nn.BCELoss()
        loss = loss_func(pred_answers, real_answers)
        
        return loss, auc, acc, rmse


# Calculate RMSE/AUC/ACC
class RCDLoss(nn.Module):

    def __init__(self, Q, edge_index, concept_num, k1=0.0, k2=0.0, t=0.5, doa=True, device="cpu"):
        super(RCDLoss, self).__init__()
        self.Q = Q.to(device)
        self.edge_index = edge_index.to(device)
        self.concept_num = concept_num
        self.k1 = k1
        self.k2 = k2
        self.t = t
        self.doa = doa

    def forward(self, student_ids, question_ids, pred_answers, real_answers, state, state_mask, state_flip, mastery):
        r"""
        Parameters:
            pred_answers: the correct probability of questions answered at the next timestamp
            real_answers: the real results(0 or 1) of questions answered at the next timestamp
            state: student knowledge state
        Shape:
            pred_answers: [batch_size]
            real_answers: [batch_size]
            state: [student_num, hidden_dim]
            mastery: [student_num, concept_num]
            questions: [batch_size]
        Return:
        """
        batch_size = real_answers.shape[0]
        student_num = state.shape[0]

        # calculate auc and accuracy metrics
        try:
            y_true = real_answers.cpu().detach().numpy()
            y_pred = pred_answers.cpu().detach().numpy()
            auc = roc_auc_score(y_true, y_pred)  # may raise ValueError
            
            acc = accuracy(pred_answers, real_answers)
            acc = float(acc.cpu().detach().numpy())

            rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
            if self.doa:
                doa = doa_report(student_ids.cpu().detach(), question_ids.cpu().detach(), 
                                 real_answers.cpu().detach(), mastery.cpu().detach(), self.Q.cpu().detach())
            else:
                doa = 0.0

        except ValueError as e:
            auc, acc, rmse, doa = -1, -1, -1, -1
        
        loss_func = nn.BCELoss()
        main_loss = loss_func(pred_answers, real_answers)

        # 知识点之间的有向关系
        if mastery != None:
            pre_head, pre_tail = mastery[:,self.edge_index[0]], mastery[:,self.edge_index[1]]
            pre_loss = pre_tail - pre_head  # [student_num, relation_num]
            relation_loss = torch.mean(torch.relu(pre_loss))
        else:
            relation_loss = 0.0

        cl_loss = ContrastiveLoss(state, state_mask, self.t) + ContrastiveLoss(state, state_flip, self.t)
        # cl_loss = ContrastiveLoss(state, state_flip, self.t)

        # loss = main_loss + self.k1 * cl_loss + self.k2 * relation_loss
        loss = main_loss + (self.k1 * cl_loss + self.k2 * relation_loss) * student_num / batch_size

        return main_loss, loss, auc, acc, rmse, doa, relation_loss