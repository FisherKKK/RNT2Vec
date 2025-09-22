import time
import os
import logging
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from utils import accuracy, save_checkpoint
from torch_geometric.nn import GATConv
from tensorboardX import SummaryWriter
from tqdm import tqdm
import yaml
from datetime import datetime


class PositionalEncoding(nn.Module):
    def __init__(self, dim, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer("pe", pe)

    def forward(self, x):
        x = x + self.pe[: x.size(0), :]
        return self.dropout(x)


class TransformerModel(nn.Module):
    def __init__(self, input_size, num_heads, hidden_size, num_layers, dropout=0.3):
        super(TransformerModel, self).__init__()
        self.pos_encoder = PositionalEncoding(input_size, dropout)
        encoder_layers = nn.TransformerEncoderLayer(
            input_size, num_heads, hidden_size, dropout
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers)

    def forward(self, src, src_mask, src_key_padding_mask):
        src = self.pos_encoder(src)
        output = self.transformer_encoder(src, src_mask, src_key_padding_mask)
        return output


class GraphEncoder(nn.Module):
    def __init__(self, input_size, output_size, encoder_layer, num_layers, activation):
        super(GraphEncoder, self).__init__()

        self.num_layers = num_layers
        self.activation = activation
        # [embedding_size] => [hidden_size]
        self.layers = [encoder_layer(input_size, output_size)]
        for _ in range(1, num_layers):
            # [hidden_size] => [hidden_size]
            self.layers.append(encoder_layer(output_size, output_size))
        self.layers = nn.ModuleList(self.layers)

    def forward(self, x, edge_index):
        for i in range(self.num_layers):
            x = self.activation(self.layers[i](x, edge_index))
        return x


class RNT2VecModel(nn.Module):
    def __init__(
        self,
        vocab_size,
        embed_size,
        hidden_size,
        edge_index,
        graph_encoder,
        seq_encoder,
    ):
        super(RNT2VecModel, self).__init__()

        self.vocab_size = vocab_size
        self.edge_index = edge_index
        # 初始化节点的embedding
        self.node_embedding = nn.Embedding(vocab_size, embed_size)
        self.padding = torch.zeros(1, hidden_size, requires_grad=False).cuda()
        self.graph_encoder = graph_encoder
        self.seq_encoder = seq_encoder

    def encode_graph(self, drop_rate=0.0):
        # (vocab_size, embed_size)
        node_emb = self.node_embedding.weight
        # 随机丢弃图中的一部分边，以防止过拟合
        # 返回的是(edge_index, edge_attr),这里只需要edge_index
        node_enc = self.graph_encoder(node_emb, self.edge_index)
        return node_enc

    def encode_sequence(self, sequences):
        node_enc = self.encode_graph()
        lookup_table = torch.cat([node_enc, self.padding], 0)
        batch_size, max_seq_len = sequences.size()
        # need be tensor
        src_key_padding_mask = sequences == self.vocab_size
        pool_mask = (1 - src_key_padding_mask.int()).transpose(0, 1).unsqueeze(-1)

        # 只选择输入序列中的节点对应的特征 例如 (nodes, embed_size) =>(seq_len, embed_size)
        seq_emb = (
            torch.index_select(lookup_table, 0, sequences.view(-1))
            .view(batch_size, max_seq_len, -1)
            .transpose(0, 1)
        )
        seq_enc = self.seq_encoder(seq_emb, None, src_key_padding_mask)
        seq_pooled = (seq_enc * pool_mask).sum(0) / pool_mask.sum(0)
        return seq_pooled

    def forward(self, sequences):
        trj_rep = self.encode_sequence(sequences)
        return trj_rep


class RNT2Vec(object):
    def __init__(self, num_nodes, edge_index, train_dataloader):
        super().__init__()
        with open("config.yaml", "r") as f:
            config = yaml.safe_load(f)
        self.embed_size = config["embed_size"]
        self.hidden_size = config["hidden_size"]
        self.drop_rate = config["drop_rate"]
        self.learning_rate = float(config["learning_rate"])
        self.weight_decay = float(config["weight_decay"])
        self.log_dir = config["log_dir"]
        self.batch_size = config["batch_size"]
        self.epochs = config["epochs"]
        self.log_every_n_steps = config["log_every_n_steps"]
        self.train_dataloader = train_dataloader
        self.temperature = config["temperature"]
        self.city = config["dataset"]

        activation = nn.ReLU()
        graph_encoder = GraphEncoder(
            self.embed_size, self.hidden_size, GATConv, 2, activation
        )
        seq_encoder = TransformerModel(
            self.hidden_size, 4, self.hidden_size, 2, self.drop_rate
        )

        self.model = RNT2VecModel(
            num_nodes,
            self.embed_size,
            self.hidden_size,
            edge_index,
            graph_encoder,
            seq_encoder,
        ).cuda()
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), self.learning_rate, weight_decay=self.weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=len(self.train_dataloader), eta_min=0, last_epoch=-1
        )
        current_date = datetime.now().strftime("%Y_%m_%d_%H")
        self.log_dir = "{}/{}/{}".format(self.log_dir, self.city, current_date)
        print("log directory: ", self.log_dir)
        self.writer = SummaryWriter(logdir=self.log_dir)

        logging.basicConfig(
            filename=os.path.join(
                self.log_dir,
                "training_hiddensize_{}_batchsize_{}_nlayers_{}.log".format(
                    self.hidden_size, self.batch_size, 2
                ),
            ),
            level=logging.DEBUG,
        )
        self.criterion = torch.nn.CrossEntropyLoss().cuda()

    def info_nce_loss(self, features, batch_size):
        # (2*batch_size,): (0,0,1,1,2,2,...)
        labels = torch.cat([torch.tensor([i] * 2) for i in range(batch_size)], dim=0)
        """
        (2*batch_size,): (0,0,1,1,2,2,...)
        # 广播后矩阵相等为1.0,不等为0.0
        [1., 1., 0., 0.]
        [1., 1., 0., 0.]
        [0., 0., 1., 1.]
        [0., 0., 1., 1.]
        """
        labels = (labels.unsqueeze(0) == labels.unsqueeze(1)).float()
        labels = labels.cuda()
        # features: batch_size * 2, hidden_size
        # 每一行除以范数
        features = F.normalize(features, dim=1)

        similarity_matrix = torch.matmul(features, features.T)
        # assert similarity_matrix.shape == (
        #     self.args.n_views * self.args.batch_size, self.args.n_views * self.args.batch_size)
        # assert similarity_matrix.shape == labels.shape

        # discard the main diagonal from both: labels and similarities matrix
        mask = torch.eye(labels.shape[0], dtype=torch.bool).cuda()
        """'
        利用该掩码，从labels数组和similarity_matrix数组中去除主对角线，并调整它们的形状
        这是因为主对角线上的元素表示相同样本之间的相似度，没有意义
        去掉了主对角线上的元素
        [1., 0., 0.]
        [1., 0., 0.]
        [0., 0., 1.]
        [0., 0., 1.]
        """
        labels = labels[~mask].view(labels.shape[0], -1)
        # 同labels
        similarity_matrix = similarity_matrix[~mask].view(
            similarity_matrix.shape[0], -1
        )
        # assert similarity_matrix.shape == labels.shape

        # select and combine multiple positives
        positives = similarity_matrix[labels.bool()].view(labels.shape[0], -1)

        # select only the negatives the negatives
        negatives = similarity_matrix[~labels.bool()].view(
            similarity_matrix.shape[0], -1
        )

        logits = torch.cat([positives, negatives], dim=1)
        labels = torch.zeros(logits.shape[0], dtype=torch.long).cuda()

        logits = logits / self.temperature
        return logits, labels

    def train(self):
        n_iter = 0
        logging.info(f"Start RNT2Vec training for {self.epochs} epochs.")
        logging.info(f"Training with gpu: {torch.cuda.current_device()}.")

        for epoch_counter in range(self.epochs):
            self.model.train()
            for batch in tqdm(self.train_dataloader):
                # trajs: batch_size, 2, seq_len; trajs_len: batch_size, 2
                trajs, _ = [b.cuda() for b in batch]
                batch_size = trajs.shape[0]
                # trajs: batch_size * 2, seq_len; trajs_len: batch_size * 2
                trajs = trajs.view(-1, trajs.shape[-1])

                features = self.model(trajs)
                logits, labels = self.info_nce_loss(features, batch_size)
                loss = self.criterion(logits, labels)

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                if n_iter % self.log_every_n_steps == 0:
                    top1, top5 = accuracy(logits, labels, topk=(1, 5))
                    self.writer.add_scalar("loss", loss, global_step=n_iter)
                    self.writer.add_scalar("acc/top1", top1[0], global_step=n_iter)
                    self.writer.add_scalar("acc/top5", top5[0], global_step=n_iter)
                    self.writer.add_scalar(
                        "learning_rate", self.scheduler.get_lr()[0], global_step=n_iter
                    )

                n_iter += 1

            # warmup for the first 10 epochs
            if epoch_counter >= 10:
                self.scheduler.step()
            logging.debug(
                f"Epoch: {epoch_counter}\tLoss: {loss}\tTop1 accuracy: {top1[0]}"
            )

            # save model checkpoints
            checkpoint_name = "checkpoint_{:04d}_hiddensize_{}_batchsize_{}_nlayers_{}.pth.tar".format(
                epoch_counter, self.hidden_size, self.batch_size, 2
            )
            save_checkpoint(
                {
                    "epoch": epoch_counter,
                    "state_dict": self.model.state_dict(),
                    "optimizer": self.optimizer.state_dict(),
                },
                is_best=False,
                filename=os.path.join(self.log_dir, checkpoint_name),
            )
            logging.info(
                f"Model checkpoint and metadata has been saved at {self.log_dir}."
            )

        logging.info("Training has finished.")
