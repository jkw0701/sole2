import pytest
import torch
from sklearn.metrics import roc_auc_score

from sole2.labels import LabelModel, auroc


def test_size_matches_the_paper():
    assert sum(p.numel() for p in LabelModel().parameters()) == pytest.approx(29_000, rel=0.02)


def test_auroc_matches_scikit_learn_including_ties():
    torch.manual_seed(0)
    score = (torch.randn(5000) * 4).round()
    positive = torch.rand(5000) < torch.sigmoid(score)
    assert auroc(score, positive) == pytest.approx(roc_auc_score(positive, score), abs=1e-9)
