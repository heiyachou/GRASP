import torch
import torch.nn as nn


class TeacherHypergraphView(nn.Module):


    def __init__(self, args):
        super().__init__()
        self.hyper_num = args.hyper_num
        self.hyper_layers = args.hyper_layers
        self.hyper_weight = nn.Parameter(torch.empty(args.hidden_dim[1], args.hyper_num))
        self.hyper_mappers = nn.ModuleList(
            [nn.Linear(args.hyper_num, args.hyper_num) for _ in range(self.hyper_layers)]
        )
        self.activation = nn.LeakyReLU(negative_slope=args.alpha)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.hyper_weight)
        for mapper in self.hyper_mappers:
            nn.init.xavier_uniform_(mapper.weight)
            nn.init.zeros_(mapper.bias)

    def forward(self, teacher_embeddings):


        incidence = teacher_embeddings @ self.hyper_weight
        hyperedge_embeddings = incidence.T @ teacher_embeddings

        for mapper in self.hyper_mappers:
            mapped = mapper(hyperedge_embeddings.T).T
            hyperedge_embeddings = self.activation(mapped) + hyperedge_embeddings

        hypergraph_embeddings = self.activation(incidence @ hyperedge_embeddings)
        return hypergraph_embeddings, incidence
