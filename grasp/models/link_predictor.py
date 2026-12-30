import torch
import torch.nn as nn
import torch.nn.functional as F


class LinkPredictor(nn.Module):


    def __init__(self, args):
        super().__init__()
        hidden2_dim = args.hidden_dim[1]
        hidden3_dim = args.hidden_dim[2]
        output_dim = args.output_dim

        self.tf_linear1 = nn.Linear(hidden2_dim, hidden3_dim)
        self.target_linear1 = nn.Linear(hidden2_dim, hidden3_dim)
        self.tf_linear2 = nn.Linear(hidden3_dim, output_dim)
        self.target_linear2 = nn.Linear(hidden3_dim, output_dim)

        self.edge_mlp = nn.Sequential(
            nn.Linear(4 * output_dim, output_dim),
            nn.LeakyReLU(),
            nn.Dropout(p=0.01),
            nn.Linear(output_dim, 1),
        )

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.tf_linear1.weight, gain=1.414)
        nn.init.xavier_uniform_(self.target_linear1.weight, gain=1.414)
        nn.init.xavier_uniform_(self.tf_linear2.weight, gain=1.414)
        nn.init.xavier_uniform_(self.target_linear2.weight, gain=1.414)
        for module in self.edge_mlp:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, gain=1.414)
                nn.init.zeros_(module.bias)

    def forward(self, node_embeddings, pairs):
        tf_embeddings, target_embeddings = self.project(node_embeddings)
        pair_tf = tf_embeddings[pairs[:, 0]]
        pair_target = target_embeddings[pairs[:, 1]]
        return self.decode(pair_tf, pair_target)

    def project(self, node_embeddings):
        tf_embeddings = self.tf_linear1(node_embeddings)
        tf_embeddings = F.leaky_relu(tf_embeddings)
        tf_embeddings = F.dropout(tf_embeddings, p=0.01, training=self.training)
        tf_embeddings = self.tf_linear2(tf_embeddings)
        tf_embeddings = F.leaky_relu(tf_embeddings)

        target_embeddings = self.target_linear1(node_embeddings)
        target_embeddings = F.leaky_relu(target_embeddings)
        target_embeddings = F.dropout(target_embeddings, p=0.01, training=self.training)
        target_embeddings = self.target_linear2(target_embeddings)
        target_embeddings = F.leaky_relu(target_embeddings)

        return tf_embeddings, target_embeddings

    def decode(self, tf_embeddings, target_embeddings):
        edge_features = torch.cat(
            [
                tf_embeddings,
                target_embeddings,
                torch.mul(tf_embeddings, target_embeddings),
                torch.abs(tf_embeddings - target_embeddings),
            ],
            dim=1,
        )
        return self.edge_mlp(edge_features)
