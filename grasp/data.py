import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


class Data:


    def __init__(self, args):
        self.args = args
        self.device = torch.device(args.device)

        self.features = None
        self.train_pairs = None
        self.train_labels = None
        self.val_pairs = None
        self.val_labels = None
        self.test_pairs = None
        self.test_labels = None
        self.adj = None
        self.aug_adj = None
        self.neighbor_mask = None
        self.num_genes = None
        self.input_dim = None

    def load(self):


        self._check_required_files()

        expression = pd.read_csv(self.args.exp_file, index_col=0)
        features = self._normalize_expression(expression.values).astype(np.float32)
        self.features = torch.from_numpy(features).to(self.device)
        self.num_genes, self.input_dim = self.features.shape

        train = pd.read_csv(self.args.train_file, index_col=0).values
        val = pd.read_csv(self.args.val_file, index_col=0).values
        test = None
        if getattr(self.args, "evaluation_mode", "legacy_test") != "val_only":
            test = pd.read_csv(self.args.test_file, index_col=0).values

        self.train_pairs, self.train_labels = self._split_pairs_and_labels(train, train=True)
        self.val_pairs, self.val_labels = self._split_pairs_and_labels(val, train=False)
        if test is not None:
            self.test_pairs, self.test_labels = self._split_pairs_and_labels(test, train=False)

        adj_sp, neighbor_sp = self._build_adjacency(train, features)
        self.adj = self._to_sparse_tensor(adj_sp).to(self.device).coalesce()
        self.aug_adj = self._drop_edges(self.adj, self.args.edge_remove_pe)
        self.neighbor_mask = self._to_neighbor_mask(neighbor_sp).to(self.device)

        return self

    def refresh_augmented_adjacency(self):


        self.aug_adj = self._drop_edges(self.adj, self.args.edge_remove_pe)
        return self.aug_adj

    def train_loader(self):


        dataset = TensorDataset(self.train_pairs, self.train_labels)
        return DataLoader(dataset, batch_size=self.args.batch_size, shuffle=True)

    def val_data(self):


        return self.val_pairs, self.val_labels

    def test_data(self):


        if self.test_pairs is None or self.test_labels is None:
            raise RuntimeError("test data was not loaded for validation-only evaluation")
        return self.test_pairs, self.test_labels

    def _check_required_files(self):
        required = [
            self.args.exp_file,
            self.args.train_file,
            self.args.val_file,
        ]
        if getattr(self.args, "evaluation_mode", "legacy_test") != "val_only":
            required.append(self.args.test_file)
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            joined = "\n".join(missing)
            raise FileNotFoundError(
                "Required data files are missing. Run Train_Test_Split.py first if split files do not exist:\n"
                + joined
            )

    @staticmethod
    def _normalize_expression(values):
        scaler = StandardScaler()
        return scaler.fit_transform(values.T).T

    def _split_pairs_and_labels(self, data, train):
        pairs = torch.from_numpy(data[:, :2].astype(np.int64)).to(self.device)
        labels = data[:, -1].astype(np.float32)

        if train:
            label_tensor = torch.from_numpy(labels).view(-1, 1).to(self.device)
        else:
            label_tensor = torch.from_numpy(labels).to(self.device)

        return pairs, label_tensor

    def _build_adjacency(self, train_data, features):
        adj = sp.dok_matrix((self.num_genes, self.num_genes), dtype=np.float32)
        neighbor = sp.dok_matrix((self.num_genes, self.num_genes), dtype=np.float32)
        positive_edges = []

        for tf, target, label in train_data:
            if label != 1:
                continue
            tf = int(tf)
            target = int(target)
            positive_edges.append((tf, target))
            neighbor[tf, target] = 1.0
            neighbor[target, tf] = 1.0

        evidence = self._edge_evidence(positive_edges, features)
        for tf, target in positive_edges:
            value = evidence[(tf, target)]
            adj[tf, target] = value
            adj[target, tf] = value

        if self.args.loop:
            adj = adj + sp.identity(self.num_genes, dtype=np.float32)

        return adj.tocoo(), neighbor.tocoo()

    def _edge_evidence(self, positive_edges, features):
        if not positive_edges:
            return {edge: 1.0 for edge in positive_edges}

        scores = []
        for tf, target in positive_edges:
            corr = np.corrcoef(features[tf], features[target])[0, 1]
            if not np.isfinite(corr):
                corr = 0.0
            scores.append(abs(float(corr)))

        ranks = pd.Series(scores, dtype=np.float32).rank(method="average", pct=True).to_numpy()
        ranks = np.clip(ranks.astype(np.float32), 1e-6, 1.0)
        return {
            edge: float(score)
            for edge, score in zip(positive_edges, ranks)
        }

    @staticmethod
    def _to_sparse_tensor(adj):
        adj = adj.tocoo()
        indices = np.vstack((adj.row, adj.col)).astype(np.int64)
        values = adj.data.astype(np.float32)
        return torch.sparse_coo_tensor(
            torch.from_numpy(indices),
            torch.from_numpy(values),
            torch.Size(adj.shape),
        )

    def _to_neighbor_mask(self, neighbor):
        mask = np.zeros((self.num_genes, self.num_genes), dtype=bool)
        neighbor = neighbor.tocoo()
        mask[neighbor.row, neighbor.col] = True
        np.fill_diagonal(mask, True)
        return torch.from_numpy(mask)

    def _drop_edges(self, adj, remove_prob):
        adj = adj.coalesce()
        indices = adj.indices()
        values = adj.values()

        evidence = values.clamp(min=0.0, max=1.0)
        gamma = self.args.bioaug_gamma
        drop_prob = remove_prob * torch.pow(1.0 - evidence, gamma)
        keep_mask = torch.rand(indices.size(1), device=indices.device) >= drop_prob
        if not torch.any(keep_mask):
            keep_mask[torch.randint(indices.size(1), (1,), device=indices.device)] = True

        return torch.sparse_coo_tensor(
            indices[:, keep_mask],
            values[keep_mask],
            adj.size(),
            device=adj.device,
        ).coalesce()
