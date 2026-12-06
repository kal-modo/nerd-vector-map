"""Tests for Module F evaluation metrics (random baseline, held-out tags, silhouette, cross-creator)."""

import numpy as np
import pandas as pd

from src.evaluate import (
    compute_cross_creator_fraction,
    compute_heldout_tag_agreement,
    compute_original_silhouette,
    compute_random_baseline,
)


def test_heldout_and_random_baseline():
    df = pd.DataFrame(
        {
            "id": [f"anime:al{i}" for i in range(6)],
            "tags": [[{"name": f"t{j}", "weight": 80} for j in range(4)] for _ in range(6)],
            "relations": [[] for _ in range(6)],
            "votecount": [100, 90, 80, 70, 60, 50],
            "studios": [["A"], ["A"], ["B"], ["B"], ["C"], ["C"]],
        }
    )
    emb = np.eye(6, dtype=np.float32)
    tag_sets = [{f"t{j}" for j in range(4)} for _ in range(6)]

    held = compute_heldout_tag_agreement(emb, tag_sets, k=2)
    assert 0.0 <= held <= 1.0

    rand = compute_random_baseline(df, tag_sets, k=2, rel_k=2)
    assert "tag_agreement@10" in rand
    assert "relation_recall@50" in rand

    cc = compute_cross_creator_fraction(df, emb, top_n=4, k=2)
    assert cc is not None and 0.0 <= cc <= 1.0

    sil = compute_original_silhouette(emb, np.array([0, 0, 0, 1, 1, 1]))
    assert -1.0 <= sil <= 1.0
