"""Train LSNSCDA with fresh, fold-local features and fixed-duration evaluation."""
import argparse
from pathlib import Path
import sys

import numpy as np
from scipy import sparse
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
import torch
from torch.nn import functional as F
from torch_geometric.data import Batch, Data

from folds import DATA, N_DRUG, N_CIRC, interaction_matrix, read_fold, read_benchmark

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "code"))
from GNN_models import MultiGCN
from utils import get_syn_sim, smile_to_graph


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--k_fold", type=int, default=10)
    parser.add_argument("--epoch", type=int, default=5000)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--threshold", type=float, default=0.35)
    parser.add_argument("--knn_nums", type=int, default=10)
    parser.add_argument("--output_size", type=int, default=256)
    parser.add_argument("--min_value_po", type=int, default=136)
    parser.add_argument("--min_value_po2", type=int, default=106)
    parser.add_argument("--min_value_ne", type=int, default=10)
    parser.add_argument("--min_value_ne2", type=int, default=10)
    parser.add_argument("--nega_threshold", type=int, default=2)
    parser.add_argument("--split-dir", type=Path, required=True,
                        help="Directory of externally supplied positive split JSON files")
    args = parser.parse_args(argv)
    if args.epoch < 1 or args.k_fold < 1 or args.nega_threshold < 1:
        parser.error("Require epoch >= 1, k_fold >= 1 and nega_threshold >= 1")
    if not 0 <= args.threshold <= 1 or not 1 <= args.knn_nums < min(N_DRUG, N_CIRC):
        parser.error("Invalid classification threshold or neighborhood size")
    return args


def drug_batch():
    smiles = np.load(DATA / "drug_smile.npy", allow_pickle=False)
    if len(smiles) != N_DRUG:
        raise ValueError("Expected one SMILES string per drug")
    graphs = []
    for value in smiles:
        _, features, bonds = smile_to_graph(str(value))
        edges = torch.tensor(bonds, dtype=torch.long).reshape(-1, 2).t().contiguous()
        graphs.append(Data(x=torch.as_tensor(np.asarray(features), dtype=torch.float32),
                           edge_index=edges))
    return Batch.from_data_list(graphs)


def fold_features(train, raw_drug, raw_circ):
    # Do not overwrite the source similarities or use sampled negatives as interactions.
    matrix = interaction_matrix(train)
    drug, circ = raw_drug.copy(), raw_circ.copy()
    np.fill_diagonal(drug, 0)
    np.fill_diagonal(circ, 0)
    drug, circ = get_syn_sim(matrix, drug, circ, 1)
    features = np.block([[matrix, drug], [matrix.T, circ]])
    return F.normalize(torch.tensor(features, dtype=torch.float32), p=1), drug, circ


def build_edges(train, drug, circ, k):
    def nearest(sim, offset):
        scores = sim.copy()
        np.fill_diagonal(scores, -np.inf)
        neighbors = np.argsort(-scores, axis=1)[:, :k]
        nodes = np.repeat(np.arange(len(sim)), k)
        return np.column_stack((nodes, neighbors.ravel())) + offset

    positive = train[train[:, 2] == 1, :2]
    links = np.vstack((nearest(drug, 0), nearest(circ, N_DRUG), positive))
    edges = np.unique(np.vstack((links, links[:, ::-1])), axis=0)
    return torch.as_tensor(edges.T.copy(), dtype=torch.long)


def local_hops(features, edges, epsilon=0.02, limit=199):
    """Find the first depth within epsilon of the random-walk limit for each node."""
    n = len(features)
    src, dst = edges.numpy()
    adj = sparse.csr_matrix((np.ones(len(src)), (src, dst)), shape=(n, n))
    adj = adj + sparse.eye(n)
    degree = np.asarray(adj.sum(axis=1)).ravel()
    walk = (sparse.diags(1 / degree) @ adj).astype(np.float32)
    x = features.numpy()
    target = (degree / degree.sum()) @ x
    hops = np.full(n, limit, dtype=np.int64)
    for depth in range(limit):
        reached = np.linalg.norm(x - target, axis=1) < epsilon
        hops[(hops == limit) & reached] = depth
        if (hops < limit).all():
            break
        x = walk @ x
    return torch.from_numpy(hops)


def scores(y, probability, threshold):
    pred = (probability >= threshold).astype(int)
    tn, fp, _, _ = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "auc": roc_auc_score(y, probability),
        "aupr": average_precision_score(y, probability),
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "specificity": tn / (tn + fp),
        "f1": f1_score(y, pred, zero_division=0),
    }


def format_metrics(metrics):
    return " ".join(f"{key}={value:.6f}" for key, value in metrics.items())


def run_fold(args, fold, train, test, benchmark, drugs):
    torch.manual_seed(args.seed + fold)
    features, drug_sim, circ_sim = fold_features(train, *benchmark[2:])
    edges = build_edges(train, drug_sim, circ_sim, args.knn_nums)
    hop = local_hops(features, edges)
    model = MultiGCN(N_DRUG + N_CIRC, args.output_size, int(hop.max())).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    graph = dict(x1=features.to(args.device), edges=edges.to(args.device),
                 hop=hop.to(args.device), drugdata=drugs, return_all=False)
    train_edges = torch.as_tensor(train[:, :2].T, device=args.device)
    test_edges = torch.as_tensor(test[:, :2].T, device=args.device)
    target = torch.as_tensor(train[:, 2], dtype=torch.float32, device=args.device)
    for epoch in range(1, args.epoch + 1):
        model.train()
        optimizer.zero_grad()
        output, _ = model(edges2=train_edges, **graph)
        loss = F.binary_cross_entropy(output, target)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            output, _ = model(edges2=test_edges, **graph)
            probability = output.cpu().numpy()
        metrics = scores(test[:, 2], probability, args.threshold)
        print(f"fold={fold} epoch={epoch} loss={loss.item():.6f} {format_metrics(metrics)}",
              flush=True)


def main():
    args = parse_args()
    benchmark = read_benchmark()
    drugs = drug_batch().to(args.device)
    for fold in range(args.k_fold):
        np.random.seed(args.seed + fold)
        train, test = read_fold(args, fold, benchmark)
        run_fold(args, fold, train, test, benchmark, drugs)


if __name__ == "__main__":
    main()
