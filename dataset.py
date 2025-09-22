import torch
from pathlib import Path
from torch.utils.data import DataLoader
import time
import numpy as np
import pickle


class Dataset:
    def __init__(self, src_file_path, trg_file_path, max_len, n_views, num_nodes):
        self.src_file_path = src_file_path
        self.trg_file_path = trg_file_path
        self.max_len = max_len
        self.num_nodes = num_nodes
        # 与生成的噪声轨迹条数相同
        self.n_views = n_views
        self.src_data, self.src_data_len = self.read_file(src_file_path)
        self.trg_data, self.trg_data_len = self.read_file(trg_file_path)

    def read_file(self, filepath):
        start_time = time.time()
        print("Reading file: {}".format(filepath))
        data_list = []
        data_len = []
        with open(filepath, 'rb') as bf:
            trips = pickle.load(bf)
        multi_views = []
        multi_views_len = []
        for idx in range(len(trips)):
            traj = trips[idx]
            # 如果到达了20次
            if idx%self.n_views == 0:
                # 如果不为空，防止idx为0就执行
                if multi_views != []:
                    # delete the identity map
                    # src与trg的第一条轨迹是相同的所以需要删一条，相当于19条一批次
                    multi_views = multi_views[1:]
                    multi_views_len = multi_views_len[1:]
                    data_list.append(multi_views)
                    data_len.append(multi_views_len)
                multi_views = []
                multi_views_len = []
            # 截断
            if len(traj) > self.max_len:
                traj = traj[:self.max_len]
                traj_len = self.max_len
            # padding
            else:
                traj_len = len(traj)
                traj = traj + [self.num_nodes]*(self.max_len-traj_len)
            # 添加到multi_views，预计共20条
            multi_views.append(traj)
            multi_views_len.append(traj_len)
        print("Reading cost: {:.4f}".format(time.time()-start_time))
        # data_list 是一个 n*19的列表，data_list[i]中有19个列表
        return data_list, data_len

    def __len__(self):
        return len(self.src_data)

    def __getitem__(self, i):
        # randomly choose a view of trg_data
        # src_data[i]中有19个列表,随机返回一个列表
        j = np.random.randint(len(self.src_data[i]))

        return torch.tensor([self.src_data[i][j]] + [self.trg_data[i][j]], dtype=torch.long), \
               torch.tensor([self.src_data_len[i][j]] + [self.trg_data_len[i][j]], dtype=torch.long)


def get_dataloader(dataset_dir, max_len, batch_size, num_nodes, n_views=20, shuffle=True, num_workers=1):
    train_src_path = Path(dataset_dir) / "train_matching_src.pkl"
    train_trg_path = Path(dataset_dir) / "train_matching_trg.pkl"
    #train_src_path = Path(dataset_dir) / "val.src"
    #train_trg_path = Path(dataset_dir) / "val.trg"
    # val_src_path = Path(dataset_dir) / "val.src"
    # val_trg_path = Path(dataset_dir) / "val.trg"

    train_dataset = Dataset(train_src_path, train_trg_path, max_len, n_views, num_nodes)
    # val_dataset = Dataset(val_src_path, val_trg_path, max_len, n_views)
    # import pdb; pdb.set_trace()
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)
    # val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)

    return train_dataloader

