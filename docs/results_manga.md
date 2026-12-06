# Evaluation Results (manga)

- Items evaluated: 15,000
- Metrics: `tag_agreement@10` (mean Jaccard over k=10 cosine neighbors), `heldout_tag@10` (30% held-out tags), `relation_recall@50` (sequels/adaptations in top-50), `silhouette_orig` (cosine silhouette in original embedding space), `cross_creator@10` (fraction of top-10 neighbors from a different creator for top-20 popular titles).

| variant | tag_agreement@10 | heldout_tag@10 | relation_recall@50 | silhouette_orig | cross_creator@10 |
| --- | --- | --- | --- | --- | --- |
| random_baseline | 0.07387443704045088 | 0.07387443704045088 | 0.0027182773502989785 | 0.0 | N/A |
| text_only | 0.2109 | 0.0722 | 0.7036 | -0.0199 | 0.705 |
| tag_only | 0.4444 | 0.1404 | 0.3441 | 0.1215 | 0.915 |
| text+tag | 0.4035 | 0.1269 | 0.6625 | 0.074 | 0.785 |
