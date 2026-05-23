import argparse
import datetime
import gc
import os
import pickle
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from torch.autograd import Variable
from torch.optim import lr_scheduler

from metrics import RCDLoss
from models import RCD
from process import my_load_dataset
from utils import topological_sort, flip_edges, drop_edges, compute_error_and_prob

torch.cuda.empty_cache()
# 根据实时GPU情况自行调整
torch.autograd.set_detect_anomaly(True)


def main(args):
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.cuda:
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    # Save model and meta-data. Always saves in a new sub-folder.
    log = None
    save_dir = args.save_dir
    if args.save_dir:
        exp_counter = 0
        now = datetime.datetime.now()
        timestamp = now.strftime('%Y-%m-%d %H-%M-%S')
        model_file_name = args.model
        save_dir = '{}/exp{}/'.format(args.save_dir, model_file_name + timestamp)
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        meta_file = os.path.join(save_dir, 'metadata.pkl')
        model_file = os.path.join(save_dir, model_file_name + '.pt')
        optimizer_file = os.path.join(save_dir, model_file_name + '-Optimizer.pt')
        log_file = os.path.join(save_dir, 'log.txt')
        log = open(log_file, 'w')
        pickle.dump({'args': args}, open(meta_file, "wb"))
    else:
        print("WARNING: No save_dir provided!" + "Testing (within this script) will throw an error.")

    # load dataset
    _, _, student_num, question_num, concept_num, \
        train_loader, test_loader, \
            Q, edge_index, interaction_index, interaction_type,\
                 _, _ = my_load_dataset(args.data_dir, args.batch_size,train_ratio=args.train_ratio,
                                        shuffle=args.shuffle)
    args.student_num = student_num
    args.question_num = question_num
    args.concept_num = concept_num
    topo_order, predecessors = topological_sort(edge_index, args.concept_num)

    if args.student_num <= 2000:
        args.t = 0.5
    else:
        args.t = 3.0

    device = args.device
    # build models
    model = RCD(student_num, Q, edge_index, args.hidden_dim, base=args.base, layers=args.layers, gnn_type=args.gnn_type, 
                bias=args.bias, device=device)
    model.to(device)
    doa = False if args.base=="irt" else True
    cd_loss = RCDLoss(Q, edge_index, concept_num, k1=args.k1, k2=args.k2, t=args.t, doa=doa, device=device)

    # build optimizer
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    record_time = datetime.datetime.now().strftime('%Y-%m-%d %H-%M-%S')
    f = open("result/%s-%s-%.3f-%.3f-%.2f-%.2f-%d-%s.txt" % (args.data_dir, args.base, args.k1, args.k2, 
                                                          args.p1, args.p2, args.layers, record_time), "w")


    def train(epoch, best_test_auc, f, interaction_index, interaction_type, 
          topo_order, predecessors, p1, p2, student_mas, Q, edge_index):
        
        t = time.time()
        loss_train = []
        relation_loss_train = []
        auc_train = []
        acc_train = []
        rmse_train = []
        doa_train = []
        model.train()

        # 翻转处理
        interaction_num = interaction_type.shape[0]
        drop_probs = torch.ones((interaction_num)) * p1
        drop_interaction_index, drop_interaction_type = drop_edges(interaction_index, interaction_type, drop_probs)
        drop_interaction_index = drop_interaction_index.to(device)
        drop_interaction_type = drop_interaction_type.to(device)

        flip_probs = compute_error_and_prob(student_mas, Q, edge_index, interaction_index, interaction_type)
        flip_interaction_type = flip_edges(interaction_type, flip_probs * p2).to(device)
        # flip_interaction_type = flip_edges(interaction_type, drop_probs).to(device)

        for batch_idx, (students, questions, answers) in enumerate(train_loader):
            
            time_start = time.time()
            
            if args.cuda:
                students = students.to(device)
                questions = questions.to(device)
                answers = answers.to(device)
                interaction_index = interaction_index.to(device)
                interaction_type = interaction_type.to(device)

            pred_res, hs, hs_mas, _, _, _ = model(students, questions, 
                                            interaction_index, interaction_type, topo_order, predecessors)
            _, hs_drop, _, _, _, _, = model(students, questions, 
                                    drop_interaction_index, drop_interaction_type, topo_order, predecessors)
            _, hs_flip, _, _, _, _ = model(students, questions, 
                                    interaction_index, flip_interaction_type, topo_order, predecessors)
            
            main_loss, loss, auc, acc, rmse, doa, relation_loss = cd_loss(students, questions, pred_res, answers, hs, hs_drop, hs_flip, hs_mas)
            

            if auc != -1 and acc != -1 and rmse != -1:
                auc_train.append(auc)
                acc_train.append(acc)
                rmse_train.append(rmse)
                doa_train.append(doa)

            print('batch idx: ', batch_idx, 'loss: ', loss.item(),
                'auc: ', auc, 'acc: ', acc, 'rmse: ', rmse, 'doa: ', doa, end='\n')
            loss_train.append(float(loss.cpu().detach().numpy()))
            relation_loss_train.append(float(relation_loss.cpu().detach().numpy()))
            
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            del main_loss
            del loss
            # print('cost time: ', str(time.time() - time_start))


        loss_test = []
        relation_loss_test = []
        auc_test = []
        acc_test = []
        rmse_test = []
        doa_test = []

        model.eval()
        with torch.no_grad():
            for batch_idx, (students, questions, answers) in enumerate(test_loader):
                
                if args.cuda:
                    students = students.to(device)
                    questions = questions.to(device)
                    answers = answers.to(device)
                    interaction_index = interaction_index.to(device)
                    interaction_type = interaction_type.to(device)
                
                pred_res, hs, hs_mas, hs_mas_all, _, _ = model(students, questions, 
                                                        interaction_index, interaction_type, topo_order, predecessors)
            
                main_loss, loss, auc, acc, rmse, doa, relation_loss = cd_loss(students, questions, pred_res, answers, hs, hs, hs, hs_mas)
                
                loss = float(loss.cpu().detach().numpy())
                if auc != -1 and acc != -1 and rmse != -1:
                    auc_test.append(auc)
                    acc_test.append(acc)
                    rmse_test.append(rmse)
                    doa_test.append(doa)

                loss_test.append(loss)
                relation_loss_test.append(float(relation_loss.cpu().detach().numpy()))
                del main_loss
                del loss


        print('Epoch: {:04d}'.format(epoch),
            'loss_train: {:.10f}'.format(np.mean(loss_train)),
            'relation_loss_train: {:.10f}'.format(np.mean(relation_loss_train)),
            'auc_train: {:.10f}'.format(np.mean(auc_train)),
            'acc_train: {:.10f}'.format(np.mean(acc_train)),
            'rmse_train: {:.10f} '.format(np.mean(rmse_train)),
            'doa_train: {:.10f} '.format(np.mean(doa_train)),
            'loss_test: {:.10f}'.format(np.mean(loss_test)),
            'relation_loss_test: {:.10f}'.format(np.mean(relation_loss_test)),
            'auc_test: {:.10f}'.format(np.mean(auc_test)),
            'acc_test: {:.10f}'.format(np.mean(acc_test)),
            'rmse_test: {:.10f} '.format(np.mean(rmse_test)),
            'doa_test: {:.10f} '.format(np.mean(doa_test)),
            'time: {:.4f}s'.format(time.time() - t))
        
        if args.save_dir and np.mean(auc_test) >= best_test_auc:
            print('Best model so far, saving...')
            torch.save(model.state_dict(), model_file)
            torch.save(optimizer.state_dict(), optimizer_file)

            f.write('Epoch: {:04d} '.format(epoch) +
                'loss_train: {:.10f}**'.format(np.mean(loss_train)) +
                'relation_loss_train: {:.10f}'.format(np.mean(relation_loss_train)) +
                'auc_train: {:.10f}**'.format(np.mean(auc_train)) +
                'acc_train: {:.10f}**'.format(np.mean(acc_train)) +
                'rmse_train: {:.10f}**'.format(np.mean(rmse_train)) +
                'doa_train: {:.10f}**'.format(np.mean(doa_train)) +
                'loss_test: {:.10f}**'.format(np.mean(loss_test)) +
                'relation_loss_test: {:.10f}'.format(np.mean(relation_loss_test)) +
                'auc_test: {:.10f}**'.format(np.mean(auc_test)) +
                'acc_test: {:.10f}**'.format(np.mean(acc_test)) +
                'rmse_test: {:.10f}**'.format(np.mean(rmse_test)) +
                'doa_test: {:.10f}**'.format(np.mean(doa_test)) +
                'time: {:.4f}s'.format(time.time() - t) + '\n')

                #
                #print(model.graph)
                # model.graph.cuda()
            log.flush()
        res = np.mean(auc_test)
        del loss_train
        del auc_train
        del acc_train
        del rmse_train
        del loss_test
        del auc_test
        del acc_test
        del rmse_test
        gc.collect()
        if args.cuda:
            torch.cuda.empty_cache()
        return res, hs_mas_all


    # Train model
    if args.test is False:
    
        print('start training!')
        # 初始化一个学生状态
        student_mastery = torch.ones((student_num, concept_num)) * 0.5
        
        t_total = time.time()
        best_test_auc = -np.inf
        best_epoch = 0
        for epoch in range(args.epochs):
            val_auc, hs_mas_all = train(epoch, best_test_auc, f, interaction_index, interaction_type, 
                                        topo_order, predecessors, args.p1, args.p2, student_mastery, Q, edge_index)
            student_mastery = hs_mas_all.detach().clone().cpu()
            if val_auc > best_test_auc:
                best_test_auc = val_auc
                best_epoch = epoch
        print("Optimization Finished!")
        print("Best Epoch: {:04d}".format(best_epoch))
        if args.save_dir:
            print("Best Epoch: {:04d}".format(best_epoch), file=log)
            log.flush()

    f.close()
    # 此脚本为节约空间，全部完毕后直接删除
    # clear_folder(args.save_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-cuda', action='store_false', default=False, help='Disables CUDA training.')
    parser.add_argument('--seed', type=int, default=42, help='Random seed.')
    parser.add_argument('--device', type=str, default='cuda:5', help='GPU')
    parser.add_argument('--data-dir', type=str, default='ASSIST0910', help='Data dir for loading input data.')

    parser.add_argument('--save-dir', type=str, default='logs',
                        help='Where to save the trained model, leave empty to not save anything.')
    parser.add_argument('--load-dir', type=str, default='',
                        help='Where to load the trained model if finetunning. ' + 'Leave empty to train from scratch')

    parser.add_argument('--model', type=str, default='RCD', help='Model type to use.')
    parser.add_argument('--hidden_dim', type=int, default=64, help='Dimension of hidden knowledge states.')
    parser.add_argument('--bias', type=bool, default=True, help='Whether to add bias for neural network layers.')
    parser.add_argument('--layers', type=int, default=3, help='Dimension of hidden knowledge states.')
    parser.add_argument('--gnn_type', type=str, default='GCN', help='GNN type.')
    parser.add_argument('--base', type=str, default='ncd', help='GNN type.')
    parser.add_argument('--k1', type=float, default=0.01, help='The weight of extra_loss.')
    parser.add_argument('--k2', type=float, default=0.01, help='The weight of extra_loss.')
    parser.add_argument('--t', type=float, default=0.5, help='cl_loss.')
    parser.add_argument('--p1', type=float, default=0.15, help='Prob of mask')
    parser.add_argument('--p2', type=float, default=0.5, help='Prob flip')

    parser.add_argument('--epochs', type=int, default=30, help='Number of epochs to train.')
    parser.add_argument('--batch-size', type=int, default=2048, help='Number of samples per batch.')
    parser.add_argument('--train-ratio', type=float, default=0.8, help='The ratio of training samples in a dataset.')
    parser.add_argument('--shuffle', type=bool, default=True, help='Whether to shuffle the dataset or not.')
    parser.add_argument('--lr', type=float, default=0.001, help='Initial learning rate.')
    parser.add_argument('--lr-decay', type=int, default=200, help='After how epochs to decay LR by a factor of gamma.')
    parser.add_argument('--gamma', type=float, default=0.5, help='LR decay factor.')
    parser.add_argument('--test', type=bool, default=False, help='Whether to test for existed model.')
    parser.add_argument('--test-model-dir', type=str, default='logs/expRCD', help='Existed model file dir.')


    args = parser.parse_known_args()[0]    #  这里与放在py文件中不同
    args.cuda = not args.no_cuda and torch.cuda.is_available()

    main(args)