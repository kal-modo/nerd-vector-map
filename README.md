# Otaku Atlas — Anime, Manga & Visual Novel Embedding Atlas

An interactive 2D semantic map of **15,000 anime**, **15,000 manga**, and **15,000 visual novels**, built from text descriptions, community tags, and (for VNs) user rating patterns.

> ![Otaku Atlas Screenshot Placeholder](docs/screenshot_placeholder.png)

## Pipeline

```
AniList GraphQL (Anime, Manga) / VNDB Dumps (VN)
   └─▶ Clean & Normalize (shared Parquet contract)
         └─▶ Text Embeddings (all-MiniLM-L6-v2, no creator names)
         └─▶ Tag SVD Embeddings (+ Taste SVD for VN)
               └─▶ UMAP (2D layout + 10D clustering) & HDBSCAN + TF-IDF Labels
                     └─▶ Evaluation (held-out tags, relation recall, silhouette, cross-creator)
                           └─▶ Web Export (deck.gl OrthographicView + lazy per-tab loading)
```

## Quickstart

```bash
# Run full pipeline for a medium (anime, manga, or vn)
make all MEDIUM=anime
make all MEDIUM=manga
make all MEDIUM=vn

# Serve the interactive web app
make serve
# Open http://localhost:8000
```

## Evaluation Metrics

- **`tag_agreement@10`**: Mean Jaccard similarity of tags between each item and its `k=10` nearest cosine neighbors in the embedding space.
- **`heldout_tag@10`**: Mean Jaccard similarity on a random 30% held-out subset of tags (avoids circularity for tag-based vectors).
- **`relation_recall@50`**: Fraction of related titles (sequels, prequels, adaptations, sources) found in the top `k=50` cosine neighbors.
- **`silhouette_orig`**: Cosine silhouette score of HDBSCAN clusters computed in the **original** high-dimensional embedding space (excluding noise `-1`).
- **`cross_creator@10`**: For the top 20 most popular titles, fraction of top-10 neighbors made by a **different** studio, author, or developer.

### Anime Results (15,000 items)

| variant | tag_agreement@10 | heldout_tag@10 | relation_recall@50 | silhouette_orig | cross_creator@10 |
| --- | --- | --- | --- | --- | --- |
| random_baseline | 0.0516 | 0.0516 | 0.0036 | 0.0000 | N/A |
| text_only | 0.2074 | 0.0647 | 0.7438 | -0.0138 | 0.550 |
| tag_only | 0.4098 | 0.1188 | 0.4396 | 0.1792 | 0.650 |
| text+tag | 0.3756 | 0.1088 | 0.6958 | 0.0958 | 0.525 |

### Manga Results (15,000 items)

| variant | tag_agreement@10 | heldout_tag@10 | relation_recall@50 | silhouette_orig | cross_creator@10 |
| --- | --- | --- | --- | --- | --- |
| random_baseline | 0.0739 | 0.0739 | 0.0027 | 0.0000 | N/A |
| text_only | 0.2109 | 0.0722 | 0.7036 | -0.0199 | 0.705 |
| tag_only | 0.4444 | 0.1404 | 0.3441 | 0.1215 | 0.915 |
| text+tag | 0.4035 | 0.1269 | 0.6625 | 0.0740 | 0.785 |

### Visual Novels Results (15,000 items)

| variant | tag_agreement@10 | heldout_tag@10 | relation_recall@50 | silhouette_orig | cross_creator@10 |
| --- | --- | --- | --- | --- | --- |
| random_baseline | 0.0517 | 0.0517 | 0.0026 | 0.0000 | N/A |
| text_only | 0.1054 | 0.0304 | 0.5319 | -0.0414 | 0.740 |
| tag_only | 0.2235 | 0.0623 | 0.3891 | -0.0328 | 0.875 |
| text+tag+taste | 0.1815 | 0.0515 | 0.6155 | 0.0592 | 0.705 |

## Limitations

- **UMAP distances are only locally meaningful**: Global distances and cluster positions in 2D UMAP do not preserve true high-dimensional distances; nearest-neighbor lookups are computed in the original embedding space.
- **Popularity bias**: Datasets are capped at the top 15,000 titles by popularity/votecount, and popular titles have denser tag/description coverage.
- **English/Japanese bias**: Text embeddings (`all-MiniLM-L6-v2`) primarily reflect English synopses and romanized/English titles.

## Data Attribution

- **Anime & Manga**: Metadata sourced via the [AniList GraphQL API](https://anilist.co/) in accordance with AniList's API terms (rate-limited, cached locally, cover images hotlinked rather than redistributed).
- **Visual Novels**: Metadata sourced from [VNDB](https://vndb.org/) database dumps under the [ODbL](https://opendatacommons.org/licenses/odbl/) license.
