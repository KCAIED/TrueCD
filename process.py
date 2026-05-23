import os
import numpy as np
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader
from utils import split_train_test


class CDDataset(Dataset):
    def __init__(self, students, questions, answers):
        super(CDDataset, self).__init__()
        self.students = students          
        self.questions = questions                    
        self.answers = answers             

    def __getitem__(self, index):
        return self.students[index], self.questions[index], self.answers[index]

    def __len__(self):
        return len(self.answers)



def pad_collate(batch):
    (students, questions, answers) = zip(*batch)

    students = torch.LongTensor(students)
    questions = torch.LongTensor(questions)
    answers = torch.FloatTensor(answers)

    return students, questions, answers



def my_load_dataset(file_path, batch_size, train_ratio=0.8, shuffle=True, random_seed=42):
    r"""
    Parameters:
        file_path: input file path of knowledge tracing data
        data_file_path: input file path of exercise data
        batch_size: the size of a student batch
        shuffle: whether to shuffle the dataset or not
    Return:
        student_num: the number of all students
        question_num: the number of all questions
        concept_num: the number of all concepts
        train_data_loader: data loader of the training dataset
        test_data_loader: data loader of the test dataset
    """
    file_path = "data/" + file_path
    dataset_path = os.path.join(file_path, "data.csv")
    df = pd.read_csv(dataset_path)
    Q_path = os.path.join(file_path, "Q.npy")
    Q = np.load(Q_path)
    graph_path = os.path.join(file_path, "edge_index.npy")
    edge_index = np.load(graph_path)

    """排除掉不足5次练习的学生"""
    records_per_student = df['student_id'].value_counts()
    valid_categories = records_per_student[records_per_student >= 5].index
    df = df[df['student_id'].isin(valid_categories)]

    
    interaction_num = int(df.shape[0])
    student_num = df['student_id'].max() + 1
    question_num = df['question_id'].max() + 1
    concept_num = Q.shape[1]
    assert question_num == Q.shape[0]

    graph = set()
    for question_id in range(0, Q.shape[0]):
        for concept_id in range(0, Q.shape[1]):
            if Q[question_id, concept_id] == 1:
                graph.add((question_id + student_num, concept_id + student_num + question_num, 2))
                

    # 按学生进行拆分
    train_df, test_df = split_train_test(df, "student_id", test_size=1-train_ratio, random_state=random_seed)

    student_all = [0] * student_num
    student_true = [0] * student_num
    question_all = [0] * question_num
    question_true = [0] * question_num

    train_student_list = []
    train_question_list = []
    train_answer_list = []
    test_student_list = []
    test_question_list = []
    test_answer_list = []

    for index, row in train_df.iterrows():
        student_id = row["student_id"]
        question_id = row["question_id"]
        score = row["score"]
        
        train_student_list.append(student_id)
        train_question_list.append(question_id)
        train_answer_list.append(score)

        student_all[int(student_id)] += 1.0
        question_all[int(question_id)] += 1.0

        if score <= 0.0:
            graph.add((student_id, question_id + student_num, 0))
        elif score >= 1.0:
            student_true[int(student_id)] += 1.0
            question_true[int(question_id)] += 1.0
            graph.add((student_id, question_id + student_num, 1))

    for index, row in test_df.iterrows():
        student_id = row["student_id"]
        question_id = row["question_id"]
        score = row["score"]

        student_all[int(student_id)] += 1.0
        question_all[int(question_id)] += 1.0

        if score >= 1.0:
            student_true[int(student_id)] += 1.0
            question_true[int(question_id)] += 1.0
        
        test_student_list.append(student_id)
        test_question_list.append(question_id)
        test_answer_list.append(score)

    print('interaction_num: ', interaction_num)
    print('student num: ', student_num)
    print('question_num: ', question_num)
    print('concept_num: ', concept_num)


    train_dataset = CDDataset(train_student_list, train_question_list, train_answer_list)
    test_dataset = CDDataset(test_student_list, test_question_list, test_answer_list)
    train_size = len(train_dataset)
    test_size = len(test_dataset)
    # 按每个学生内部进行划分
    print('train_size: ', train_size, 'test_size: ', test_size)


    Q = torch.from_numpy(Q)
    edge_index = torch.from_numpy(edge_index)
    
    print("pre_relation_num", edge_index.shape[1])
    
    train_data_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=pad_collate)
    test_data_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=pad_collate)

    graph = list(graph)
    head = [r[0] for r in graph]
    tail = [r[1] for r in graph]
    interaction_index = [head,tail]
    interaction_type = [r[2] for r in graph]
    interaction_index = torch.tensor(interaction_index)
    interaction_type = torch.tensor(interaction_type)

    # 统计一下正确率
    student_all = np.array(student_all)
    student_true = np.array(student_true)
    question_all = np.array(question_all)
    question_true = np.array(question_true)
    student_count = student_true / student_all
    question_count = question_true / question_all

    return train_df, test_df, int(student_num), int(question_num), int(concept_num),\
        train_data_loader, test_data_loader, Q, \
            edge_index.long(), interaction_index.long(), interaction_type.long(),\
                student_count, question_count
