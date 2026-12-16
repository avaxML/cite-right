---
type: advanced-guide
title: Embedding Retrieval
description: How to enable semantic candidate expansion in Cite-Right using sentence-transformers, and how it interacts with index-first retrieval and Smith-Waterman localization.
tags: [embeddings, semantic-retrieval, sentence-transformers, embedder, candidate-selection, retrieval-support, smith-waterman, citation-config]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-16T03:18:30.098Z
sources:
  - id: openwiki-source-05ccef8d4cf1698187f20464
    resource: repo://pyproject.toml
  - id: openwiki-source-0d7249770abeac51acffd6d9
    resource: repo://src/cite_right/__init__.py
  - id: openwiki-source-9420301e9a6eeb80c89f2f99
    resource: repo://src/cite_right/citations.py
  - id: openwiki-source-376cf838d701ccf9f40efc03
    resource: repo://src/cite_right/core/citation_config.py
  - id: openwiki-source-b3431af41a97a9253d6038b0
    resource: repo://src/cite_right/core/prepared_corpus.py
  - id: openwiki-source-32f69dac67cf7ab0d63041c2
    resource: repo://src/cite_right/core/results.py
  - id: openwiki-source-5efe25e83718d5c05dbced26
    resource: repo://src/cite_right/core/span_support.py
  - id: openwiki-source-323579fe89d07517b6f31615
    resource: repo://src/cite_right/models/base.py
  - id: openwiki-source-81b6e35be1922824d5712143
    resource: repo://src/cite_right/models/embedding_index.py
  - id: openwiki-source-b90e114ae4f90cba0402e394
    resource: repo://src/cite_right/models/sbert_embedder.py
generated: { by: "openwiki/0.9.0", at: "2026-12-16T03:18:30.098Z" }
---

# Embedding Retrieval

By default, Cite-Right uses an inverted index (rare-token intersect) to pick source windows for alignment, then runs Smith-Waterman to localize the exact citation. When source passages are heavily paraphrased or use vocabulary that does not match the answer, the index alone can miss the right window. Embedding retrieval adds a semantic-recall channel on top of the lexical index so those windows are not silently dropped.

## How It Fits The Pipeline

Candidate selection still starts from the index. With an embedder set, `_add_embedding_candidates` then queries an `EmbeddingIndex` of every source passage and may add non-index windows to the candidate set before Smith-Waterman runs. Smith-Waterman still localizes `char_start` / `char_end`. Embeddings change recall, not the contract that every `Citation` has a precise source span. One exception at 0.5.0: when term-alias retrieval is active, lexical seeds come from `_add_lexical_candidates` instead of the inverted index; the embedding expansion still runs after those seeds.

```mermaid
sequenceDiagram
    participant Answer as Answer span
    participant Idx as Inverted index / Rust corpus
    participant Sel as _select_candidates
    participant Emb as _add_embedding_candidates
    participant SW as Smith-Waterman
    participant Res as SpanCitations

    Answer->>Idx: rare-token intersect
    Idx-->>Sel: index seeds
    Sel->>Emb: lexical seeds
    Emb-->>SW: merged candidates
    SW-->>Res: Citation + retrieval_support
```

This shows the default index-first path. The term-alias variant swaps the `Idx` leg for lexical seeds, but the embedding expansion and Smith-Waterman legs are unchanged.

`retrieval_support` is a separate channel. A passage that the index or embedder selected but Smith-Waterman could not localize is emitted as `RetrievalSupport`, not as a `Citation`, and it never flips `status`. A span with no localized evidence is `"unsupported"` even when the embedder is confident.

On a `"supported"` span, secondary citations that fail the [span support checks](../concepts/how-it-works.md#step-7-ranking-contradiction-check-and-status) move to `retrieval_support`. Each demoted entry keeps its matched passage and weighted citation score. Demoted entries share the `max_retrieval_support` limit with other retrieval entries. An entry already present for the same candidate passage takes precedence.

## Installation And First Run

Embedding retrieval is an optional extra on top of the default install.

```bash
pip install "cite-right[embeddings]==0.5.0"
```

Then point `align_citations` at an embedder.

```python
from cite_right import SentenceTransformerEmbedder, align_citations

embedder = SentenceTransformerEmbedder("all-MiniLM-L6-v2")
results = align_citations(answer, sources, embedder=embedder)
```

The first call encodes every source passage and the answer spans. `PreparedCitationCorpus.from_sources(..., embedder=embedder)` returns a corpus with `embedding_index` already populated, so the same embedder can be reused across many answers without re-encoding the source side. The answer side is lazy: `EmbeddingCache.get_vector` encodes all answer spans in one batch on first use, then reuses the cached vectors for the rest of the run.

## SentenceTransformerEmbedder

`SentenceTransformerEmbedder(model_name)` is a thin wrapper over the `sentence-transformers` library. It exposes the single `encode(texts) -> list[list[float]]` method that the `Embedder` protocol expects, plus an in-process LRU cache keyed on `(text, model_name)` so repeated queries for the same passage do not re-encode.

```python
from cite_right import SentenceTransformerEmbedder

# Fast, good default for English
embedder = SentenceTransformerEmbedder("all-MiniLM-L6-v2")
```

`all-MiniLM-L6-v2` (384 dimensions) is the documented default. Larger models like `all-mpnet-base-v2` (768 dimensions) trade speed for nuance. Model load is one-time per process; allocate the embedder at startup and reuse it.

## Custom Embedders

Anything that implements `Embedder.encode(texts) -> list[list[float]]` plugs in. The protocol is runtime-checkable, so a duck-typed class works.

```python
from typing import Sequence

from cite_right.models.base import Embedder


class HashEmbedder:
    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        return [[hash(t) % 997] for t in texts]
```

Custom embedders are useful for tests (deterministic vectors), for vendor APIs, or for domain-tuned models.

## Reading Retrieval Support

High similarity alone is not a citation. A passage that survived candidate selection but did not localize is exposed on `SpanCitations.retrieval_support`.

```python
for result in results:
    for support in result.retrieval_support:
        print(support.source_id, support.embedding_score, support.lexical_score)
        print(support.passage_text)
```

A selected candidate that produces no citation can contribute to `retrieval_support` when it has a positive lexical score or an embedding score at or above `min_embedding_similarity`. Embedding-only extras carry `lexical_score == 0.0`. Lexical seeds carry the IDF overlap.

With `report_possible_source=True`, a qualifying partial or unsupported span can also report the top retrieval passage in `possible_source`. This uses the cosine similarity already computed for candidate retrieval. See [Status diagnostics](../configuration/citation-config.md#status-diagnostics) for score and shared-token requirements.

## Configuration

Several `CitationConfig` and `CitationWeights` fields shape the embedder path.

- `min_embedding_similarity` (default `0.3`) is the cosine-similarity threshold for embedding-only `retrieval_support` entries. Anything below it is dropped.
- `max_candidates_embedding` (default `200`) caps the number of extra windows `_add_embedding_candidates` can add.
- `max_candidates_total` (default `400`) caps the merged candidate set after lexical seeds and embedding extras are combined.
- `weights.embedding` (default `0.5`) and `weights.lexical` (default `0.5`) are added into the final citation score, not the candidate-selection step. The page-level pipeline at `../concepts/how-it-works.md` covers that score.
- `CitationConfig.permissive()` lowers `min_embedding_similarity` to `0.25` for paraphrase-heavy content.
- `max_retrieval_support` (default `3`) caps `SpanCitations.retrieval_support` after ranking by weighted score. Setting it to `0` or less suppresses the channel entirely.

The removed `allow_embedding_only` and `supported_embedding_similarity` options are rejected at construction; the error points callers at `SpanCitations.retrieval_support` for semantic retrieval signals.

```python
from cite_right import CitationConfig, SentenceTransformerEmbedder, align_citations
from cite_right.core.citation_config import CitationWeights

embedder = SentenceTransformerEmbedder("all-MiniLM-L6-v2")
config = CitationConfig(
    max_candidates_lexical=200,
    max_candidates_embedding=100,
    max_candidates_total=250,
    min_embedding_similarity=0.4,
    weights=CitationWeights(lexical=0.3, embedding=0.7),
)
results = align_citations(answer, sources, embedder=embedder, config=config)
```

`CitationConfig.fast()` reduces `max_candidates_embedding` to `50` and pairs it with a small `max_candidates_total` for latency-bound workloads.

## How Candidates Are Combined

`select_candidates` merges three sources in order: inverted-index seeds (or `rust_corpus.query_index` on the default Rust path), lexical prefilter, and the embedding top-k. The first two feed each other because lexical scores are filled only for the index seeds; embedding-only extras keep `lexical_score == 0.0`. Ranking uses `max(embedding_score, lexical_score)`, so a strong embedder hit on a non-seed window can still make the cut.

Once the merged set is in hand, every selected window still goes through Smith-Waterman. A weak Smith-Waterman pass on an embedding-only window can still produce a `Citation` if the same passage also has enough content-word overlap with the answer (the sequential-coverage rule, not paraphrase-only), and otherwise degrades into `retrieval_support` with the embedding score attached.

Two related invariants keep the embedding channel from short-circuiting the span contract. First, an embedding-only window with `lexical_score == 0.0` needs `embed_score >= min_embedding_similarity` to appear in `retrieval_support` at all; below the threshold it is dropped silently. Second, `weights.embedding` multiplies `max(0.0, embed_score)` in the final weighted score rather than adding the raw cosine, so a negative embedding score never subtracts from alignment and coverage terms.

## Rust Prepare With An Embedder

Rust prepare still runs with an embedder when `SimpleTokenizer` and `SimpleSegmenter` are in use. The embedding index is built on those prepared candidates. The 0.3.x skip of Rust prepare on the embedder path is gone. A custom tokenizer or segmenter takes the Python fallback path, and the embedding index is then built on the Python candidates instead. The public API is unchanged: `align_citations(answer, sources, embedder=...)` and `PreparedCitationCorpus.from_sources(..., embedder=...)`.

If `_from_sources_rust` raises, `from_sources` logs the error to stderr and falls back to the Python prepare path, building the embedding index on the Python candidates. The failure is therefore visible in logs but does not abort the call.

## When Embedding Retrieval Helps

- Paraphrased claims where the answer shares meaning with the source but little vocabulary, so the index returns nothing and the span is otherwise `"unsupported"`.
- Domains with stable synonyms (revenue / earnings / sales) where the source uses one term and the answer uses another.
- Long source corpora where recall on the first-pass index drops citations a human reader would expect.

Note that on the 50-case pack with no embedder, 0.4.0 p50 wall time is about 12.4ms versus about 175.8ms in 0.3.1. Embedder encoding is extra cost on top of the no-embedder numbers. Initialize the embedder once per process and pass the same instance into `align_citations` for repeated queries; `PreparedCitationCorpus` will keep the encoded source index for the lifetime of the corpus object.

The focused tests for this channel live in `tests/test_citations_embedding_only_edge_cases.py` (embedding-only retrieval support and its non-upgrade of status), `tests/test_citations_retrieval_support.py` (lexical-only retrieval support and the strict all-tokens guard), `tests/test_rust_prepare_with_embeddings.py` (Rust prepare with a dummy embedder, custom-tokenizer fallback), and `tests/test_citation_support.py` (demoted secondary citations joining `retrieval_support` on a supported span).

## When It Is Not Worth It

- Near-verbatim content where index-first already finds the right window.
- Very short passages or single sentences: there is too little context for a stable embedding.
- High-throughput workloads where the embedder is the dominant cost and the index alone is good enough; consider `CitationConfig.fast()` to cap the candidate pool instead.

For background on the index-first default, see [Rust Acceleration](./rust-acceleration.md) and [How It Works](../concepts/how-it-works.md). For tuning knobs, see [Citation Config](../configuration/citation-config.md). For install combinations, see [Installation](../getting-started/installation.md).
