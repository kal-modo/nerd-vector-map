# Evaluation Results (vn)

- Items evaluated: 15,000
- Metrics: `tag_agreement@10` (mean Jaccard over k=10 cosine neighbors), `heldout_tag@10` (30% held-out tags), `relation_recall@50` (sequels/adaptations in top-50), `silhouette_orig` (cosine silhouette in original embedding space), `cross_creator@10` (fraction of top-10 neighbors from a different creator for top-20 popular titles).

| variant | tag_agreement@10 | heldout_tag@10 | relation_recall@50 | silhouette_orig | cross_creator@10 |
| --- | --- | --- | --- | --- | --- |
| random_baseline | 0.05166134480678849 | 0.05166134480678849 | 0.0025727069351230425 | 0.0 | N/A |
| text_only | 0.1054 | 0.0304 | 0.5319 | -0.0414 | 0.74 |
| tag_only | 0.2235 | 0.0623 | 0.3891 | -0.0328 | 0.875 |
| text+tag+taste | 0.1815 | 0.0515 | 0.6155 | 0.0592 | 0.705 |
