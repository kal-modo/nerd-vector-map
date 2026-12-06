# VN Vector Map

An interactive 2D WebGL embedding atlas of **15,000 visual novels** from [VNDB](https://vndb.org/). Search any title, explore semantic & taste clusters, and inspect nearest neighbors computed in the **original 512-D blended space**.

**Why:** Visual novel discovery is fragmented across thousands of untranslated, niche, and multi-genre titles. This project maps the medium into a single navigable atlas combining plot descriptions, community tags, and user voting patterns.

> **[Live Demo](#)** · **[Screenshot](web/)** *(run `make serve` to preview locally at `http://localhost:8000`)*

## Pipeline Architecture

```
VNDB Dumps (d14) ─▶ [1. ingest] ─▶ data/raw/*.parquet
                                        │
                                        ▼
                                  [2. clean] ─▶ data/interim/vns.parquet (15k VNs)
                                        │
                    ┌───────────────────┴───────────────────┐
                    ▼                                       ▼
             [3. embed_text]                        [4. embed_tag_taste]
        (all-MiniLM-L6-v2, 384d)               (Tag SVD 64d + Taste SVD 64d)
                    └───────────────────┬───────────────────┘
                                        ▼
                            embeddings_blended.npy (512d)
                                        │
                    ┌───────────────────┼───────────────────┐
                    ▼                   ▼                   ▼
           [5. reduce_cluster]    [6. evaluate]      [7. export_web]
          (2D/10D UMAP + HDBSCAN) (metrics & NB)   (web/data/*.json, 3.62 MB gz)
                                                            │
                                                            ▼
                                                      [8. Frontend]
                                                  (deck.gl WebGL atlas)
```

## Evaluation

We compare single-modality spaces, a `text+tag` ablation, and the full `text+tag+taste` blend against a random baseline.

- **Same-Dev@10 (non-circular)**: Fraction of top-10 cosine neighbors sharing at least one developer (developers are *never* included in any embedding).
- **Tag Jaccard@10**: Mean Jaccard similarity of top tags between a VN and its 10 nearest neighbors. *(Note: circular for `tag` and `blend` since tags are part of their inputs; `text` and `taste` are unbiased.)*
- **Rel Recall@50**: Fraction of sequel/fandisc/prequel relations appearing in the top-50 neighbors. *(Note: `text` includes the VN title, which gives sequels partial lexical overlap.)*
- **Taste coverage**: `9,062 / 15,000` VNs (`60.4%`) have `>= 20` user votes and receive non-zero taste vectors; the remaining `39.6%` fall back to `text+tag`.

| Space | Same-Dev@10 (Non-Circular) | Tag Jaccard@10 | Rel Recall@50 |
| :--- | :---: | :---: | :---: |
| `random` baseline | 0.0018 | 0.0532 | — |
| `taste` (64d SVD) | 0.0518 | 0.0829 | 0.3244 |
| `text` (384d MiniLM) | 0.0689 | 0.1051 | 0.7507 |
| `tag` (64d SVD) | 0.0770 | 0.2234* | 0.5221 |
| `text+tag` (ablation) | 0.1066 | — | — |
| `blend` (`text+tag+taste`) | **0.1175** | 0.1811* | **0.7968** |

*\*Circular: `tag` and `blend` encode tags directly.*

### 2D UMAP Tradeoff
- `n_neighbors=25, min_dist=0.10` improves cluster separation (`silhouette = 0.3533`, `purity = 0.8638`) over `n_neighbors=15, min_dist=0.05` (`0.2977`, `0.8495`), at a small cost to local neighborhood preservation (`trustworthiness = 0.8869` vs `0.8900`).
- *Note: Silhouette and purity are measured on the same UMAP space HDBSCAN clustered, which inflates absolute values.*

### Example Nearest Neighbors (512-D Blended Space)
- **Steins;Gate** *(Nitroplus)* → *STEINS;GATE 0* (MAGES.), *STEINS;GATE: Linear Bounded Phenogram* (Nitroplus), *Anomie* (Cascade of Leaves), *Root Double* (Regista), *CHAOS;CHILD* (MAGES.)
- **CLANNAD** *(Key)* → *永遠の終わりに* (Tama Soft), *Kanon* (Key), *Lost Between the Lines* (5次元), *AIR* (Key), *ミナミからの手紙* (#define)
- **The House in Fata Morgana** *(NOVECT)* → *A Requiem for Innocence* (NOVECT), *Reincarnation* (NOVECT), *The Sekimeiya: Spun Glass* (Trinitite Team), *Misericorde: Volume One* (XEECEE)

## Usage

Run individual modules via `Makefile`:

```bash
make ingest
make clean
make embed-text
make embed-tag-taste
make reduce-cluster
make evaluate
make export-web
make serve   # serves web/ at http://localhost:8000
make test    # runs pytest across tests/
```

## Content Safety & Licensing

- **Explicit content**: 18+ / adult-tagged VNs are hidden by default behind a UI toggle, and explicit cover images are blurred using VNDB's `image_sexual` and `image_violence` ratings.
- **VNDB Attribution**: Data is sourced from [VNDB](https://vndb.org/d14) official database dumps under the **Open Database License (ODbL)**. Cover images are hotlinked directly from VNDB's image host (`t.vndb.org`) rather than redistributed.

## Limitations

- **UMAP distances are only locally meaningful**: Global distances and relative cluster positions in 2D should not be over-interpreted. Nearest-neighbor lines in the UI are computed in the **original 512-D blended space**, not 2D.
- **Popularity & language bias**: Filtering to the top 15,000 VNs by votecount favors Japanese (`10,919`) and English (`3,312`) releases with active VNDB readership.
