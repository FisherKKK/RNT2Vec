import numpy as np
import torch
import yaml
import dataset
import pickle
from models import RNT2Vec

if __name__ == '__main__':
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    data_dir = "{}/{}".format(config['data_dir'], config['dataset'])
    print("data_dir: {}".format(data_dir))
    with open('{}/dicts.pkl'.format(data_dir), 'rb') as f:
        num_nodes = len(pickle.load(f)['edge2idx'])
    print("num_nodes: {}".format(num_nodes))
    max_len = config['max_len']
    batch_size = config['batch_size']
    edge_index_file = "{}/{}".format(data_dir, 'line_graph_edge_idx.npy')
    edge_index = torch.tensor(np.load(edge_index_file)).cuda()
    train_dataloader = dataset.get_dataloader(data_dir, max_len, batch_size, num_nodes)
    print("loading train dataloader finished")
    rnt2vec = RNT2Vec(num_nodes, edge_index, train_dataloader)
    rnt2vec.train()