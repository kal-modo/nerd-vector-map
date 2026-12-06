"""Tests for Module 6: Evaluation."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.evaluate import cluster_purity_vs_tags, knn_tag_agreement

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"


def test_metrics_unit():
    emb = np.eye(4, dtype=np.float32)
    tags = [{"a", "b"}, {"a", "b"}, {"c"}, {"c"}]
    assert 0.0 <= knn_tag_agreement(emb, tags, k=1, sample_n=4) <= 1.0
    cids = np.array([0, 0, 1, 1])
    assert cluster_purity_vs_tags(cids, tags) == 1.0


@pytest.mark.skipif(
    not (PROCESSED_DIR / "eval_results.csv").exists(),
    reason="eval_results.csv not generated yet",
)
def test_eval_results_csv():
    df = pd.read_csv(PROCESSED_DIR / "eval_results.csv")
    assert len(df) >= 4
    assert {"variant", "tag_agreement@10", "heldout_tag@10", "relation_recall@50", "silhouette_orig"} <= set(df.columns)
