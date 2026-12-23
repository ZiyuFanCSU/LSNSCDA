"""Regression tests for fold isolation, propagation depth and evaluation."""
import unittest

import numpy as np
import torch
from torch import nn

from folds import N_DRUG, interaction_matrix, read_benchmark
from train import MultiGCN, fold_features, scores


class AddOne(nn.Module):
    def forward(self, x, edges):
        return x + 1


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.benchmark = read_benchmark()
        positive, unknown = cls.benchmark[:2]
        cls.train = np.array([[*positive[0], 1], [*unknown[0], 0], [*positive[1], 1]])

    def test_only_positive_training_pairs_enter_gip(self):
        matrix = interaction_matrix(self.train)
        self.assertEqual(matrix.sum(), 2)
        for d, c, label in self.train:
            self.assertEqual(matrix[d, c - N_DRUG], label)

    def test_fold_order_and_negatives_do_not_change_features(self):
        raw = self.benchmark[2:]
        train = self.train
        first = fold_features(train, *raw)
        fold_features(train[2:], *raw)
        again = fold_features(train[train[:, 2] == 1], *raw)
        for a, b in zip(first, again):
            np.testing.assert_array_equal(a, b)

    def test_sequential_and_zero_hops(self):
        model = MultiGCN(489, 8, 2, dropout=0)
        model.layer_stack = nn.ModuleList([AddOne(), AddOne()])
        values = torch.ones(3, 1)
        edges = torch.empty((2, 0), dtype=torch.long)
        selected = model.propagate(values, edges, torch.tensor([0, 1, 2]))
        self.assertEqual(selected.flatten().tolist(), [1, 2, 3])

    def test_threshold_does_not_change_ranking_metrics(self):
        labels = np.array([0, 0, 1, 1])
        prob = np.array([0.2, 0.4, 0.3, 0.9])
        a = scores(labels, prob, 0.25)
        b = scores(labels, prob, 0.5)
        self.assertEqual(a["auc"], 0.75)
        self.assertEqual(a["auc"], b["auc"])
        self.assertEqual(a["aupr"], b["aupr"])
        self.assertNotEqual(a["recall"], b["recall"])


if __name__ == "__main__":
    unittest.main()
