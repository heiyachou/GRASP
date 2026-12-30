import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder(nn.Module):


    def __init__(self, args):
        super().__init__()
        self.num_head1 = args.num_head[0]
        self.num_head2 = args.num_head[1]
        self.alpha = args.alpha

        input_dim = args.input_dim
        hidden1_dim = args.hidden_dim[0]
        hidden2_dim = args.hidden_dim[1]

        conv2_input_dim = self.num_head1 * hidden1_dim

        self.conv1 = nn.ModuleList([
            AttentionLayer(input_dim, hidden1_dim, self.alpha)
            for _ in range(self.num_head1)
        ])
        self.conv2 = nn.ModuleList([
            AttentionLayer(conv2_input_dim, hidden2_dim, self.alpha)
            for _ in range(self.num_head2)
        ])

    def forward(self, features, adjacency):
        x = torch.cat([att(features, adjacency) for att in self.conv1], dim=1)
        x = F.elu(x)

        x = torch.mean(torch.stack([att(x, adjacency) for att in self.conv2]), dim=0)
        return x


class AttentionLayer(nn.Module):


    def __init__(self, input_dim, output_dim, alpha=0.2):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.alpha = alpha

        self.weight = nn.Parameter(torch.FloatTensor(input_dim, output_dim))
        self.a = nn.Parameter(torch.FloatTensor(2 * output_dim, 1))

        self.bias = nn.Parameter(torch.zeros(output_dim))

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight, gain=1.414)
        nn.init.xavier_uniform_(self.a, gain=1.414)
        nn.init.zeros_(self.bias)

    def _attention_scores(self, x):
        left = torch.matmul(x, self.a[:self.output_dim, :])
        right = torch.matmul(x, self.a[self.output_dim:, :])
        return F.leaky_relu(left + right.T, negative_slope=self.alpha)

    def forward(self, features, adjacency):
        h = torch.matmul(features, self.weight)
        scores = self._attention_scores(h)

        dense_adj = adjacency.to_dense() if adjacency.is_sparse else adjacency
        zero_vec = -9e15 * torch.ones_like(scores)
        attention = torch.where(dense_adj > 0, scores, zero_vec)
        attention = F.softmax(attention, dim=1)
        attention = F.dropout(attention, training=self.training)

        out = torch.matmul(attention, h)
        out = F.leaky_relu(out, negative_slope=self.alpha)
        out = F.normalize(out, p=2, dim=1)

        return out + self.bias
