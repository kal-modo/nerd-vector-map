# Evaluation Results (anime)

- Items evaluated: 15,000
- Metrics: `tag_agreement@10` (mean Jaccard over k=10 cosine neighbors), `heldout_tag@10` (30% held-out tags), `relation_recall@50` (sequels/adaptations in top-50), `silhouette_orig` (cosine silhouette in original embedding space), `cross_creator@10` (fraction of top-10 neighbors from a different creator for top-20 popular titles).

| variant | tag_agreement@10 | heldout_tag@10 | relation_recall@50 | silhouette_orig | cross_creator@10 |
| --- | --- | --- | --- | --- | --- |
| random_baseline | 0.051622046037361084 | 0.051622046037361084 | 0.0035499372604800255 | 0.0 | N/A |
| text_only | 0.2074 | 0.0647 | 0.7438 | -0.0138 | 0.55 |
| tag_only | 0.4098 | 0.1188 | 0.4396 | 0.1792 | 0.65 |
| text+tag | 0.3756 | 0.1088 | 0.6958 | 0.0958 | 0.525 |
