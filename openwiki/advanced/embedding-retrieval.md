---
type: advanced-guide
title: Embedding Retrieval
description: How to enable semantic candidate expansion in Cite-Right using sentence-transformers, and how it interacts with index-first retrieval and Smith-Waterman localization.
tags: [embeddings, semantic-retrieval, sentence-transformers, embedder, candidate-selection, retrieval-support, possible-source, smith-waterman, citation-config]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-12T00:56:58.843Z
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
  - id: openwiki-source-550db9930b2cb7cc86a30bd9
    resource: repo://src/cite_right/text/content_coverage.py
generated: { by: "openwiki/0.9.0", at: "2026-12-12T00:56:58.843Z" }
---

# Embedding Retrieval

By default, Cite-Right uses an inverted index (rare-token intersect) to pick source windows for alignment, then runs Smith-Waterman to localize the exact citation. When source passages are heavily paraphrased or use vocabulary that does not match the answer, the index alone can miss the right window. Embedding retrieval adds a semantic-recall channel on top of the lexical index so those windows are not silently dropped.

## A Small Run

```python
from cite_right import CitationConfig, SentenceTransformerEmbedder, SourceDocument, align_citations

answer = "The firm posted robust earnings."
sources = [
    SourceDocument(id="noise", text="Weather report: storms are likely this weekend."),
    SourceDocument(id="finance", text="The company reported strong profits."),
]

embedder = SentenceTransformerEmbedder("all-MiniLM-L6-v2")
results = align_citations(answer, sources, embedder=embedder)

for result in results:
    print(result.status)
    for citation in result.citations:
        print(citation.source_id, citation.evidence)
    for support in result.retrieval_support:
        print(support.source_id, support.embedding_score, support.lexical_score)
        print(support.passage_text)
```

If the finance passage never localizes, you still see it under `retrieval_support` with its scores attached, and the span stays `"unsupported"` rather than becoming a citation on similarity alone.

## How It Fits The Pipeline

Candidate selection still starts from the index. With an embedder set, `_add_embedding_candidates` then queries an `EmbeddingIndex` of every source passage and may add non-index windows to the candidate set before Smith-Waterman runs. Smith-Waterman still localizes `char_start` / `char_end`. Embeddings change recall, not the contract that every `Citation` has a precise source span.

```mermaid
sequenceDiagram
    participant Span as Answer span
    participant Cache as EmbeddingCache
    participant Selector as _select_candidates
    participant Index as Rust corpus or inverted index
    participant EmbedIndex as EmbeddingIndex
    participant SW as Smith-Waterman
    participant Result as SpanCitations

    Span->>Cache: encode answer span text
    Cache-->>Selector: query vector for span
    alt Rust corpus path
        Selector->>Index: query_index with answer tokens
        Index-->>Selector: index seeds
        opt Index returns no seeds
            Selector->>Selector: lexical prefilter fallback
        end
    else Standalone inverted index
        Selector->>Index: query with answer tokens
        Index-->>Selector: index seeds
    else Lexical path
        Selector->>Selector: top lexical scores
    end
    Selector->>EmbedIndex: top_k query vector
    EmbedIndex-->>Selector: embedding extras with cosine scores
    Selector->>SW: aligned selected windows
    SW-->>Result: Citation or RetrievalSupport
```

Index-first selection merges lexical seeds with optional embedding extras, then Smith-Waterman localizes every selected window.

`retrieval_support` is a separate channel. A passage that the index or embedder selected but Smith-Waterman could not localize is emitted as `RetrievalSupport`, not as a `Citation`, and it never flips `status`. A span with no localized evidence is `"unsupported"` even when the embedder is confident.

There is a second way into `retrieval_support`. On a `"supported"` span, secondary citations that fail the span support checks (answer coverage or contradiction) are demoted out of `citations` and appended to `retrieval_support` with their matched passage and weighted citation score. Demoted entries share the `max_retrieval_support` limit with other retrieval entries, and an entry already present for the same candidate passage takes precedence over a newly demoted one.

## Installation And First Run

Embedding retrieval is an optional extra on top of the default install.

```bash
pip install "cite-right[embeddings]==0.5.0"
```

Then point `align_citations` at an embedder, as in the small run above. Source passages are encoded once when the corpus is prepared; answer spans are encoded once per `align` call through an `EmbeddingCache`. `PreparedCitationCorpus.from_sources(..., embedder=embedder)` returns a corpus with `embedding_index` already populated, so the same embedder and corpus can be reused across many answers without re-encoding the source side.

## SentenceTransformerEmbedder

`SentenceTransformerEmbedder(model_name)` is a thin wrapper over the `sentence-transformers` library. It exposes the single `encode(texts) -> list[list[float]]` method that the `Embedder` protocol expects, plus an in-process LRU cache keyed on `(text, model_name)` (capped at 10,000 entries) so repeated queries for the same passage do not re-encode.

```python
from cite_right import SentenceTransformerEmbedder

# Fast, good default for English
embedder = SentenceTransformerEmbedder("all-MiniLM-L6-v2")
```

`all-MiniLM-L6-v2` is the default model when you pass no name. Larger models like `all-mpnet-base-v2` trade speed for nuance. Model load is one-time per process; allocate the embedder at startup and reuse it.

## Custom Embedders

Anything that implements `Embedder.encode(texts) -> list[list[float]]` plugs in. The protocol is runtime-checkable, so a duck-typed class works.

```python
from collections.abc import Sequence

from cite_right.models.base import Embedder


class HashEmbedder:
    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        return [[hash(t) % 997] for t in texts]
```

Custom embedders are useful for tests (deterministic vectors), for vendor APIs, or for domain-tuned models.

## Reading Retrieval Support

High similarity alone is not a citation. A passage that survived candidate selection but did not localize is exposed on `SpanCitations.retrieval_support` as a `RetrievalSupport` with `retrieval_score`, `source_id`, passage offsets and text, and the `embedding_score` / `lexical_score` pair that selected it.

```python
for result in results:
    for support in result.retrieval_support:
        print(support.source_id, support.retrieval_score)
        print(support.embedding_score, support.lexical_score)
        print(support.passage_text)
```

A selected candidate that produced no citation contributes to `retrieval_support` only when it has a positive lexical score or an embedding score at or above `min_embedding_similarity`. Embedding-only extras carry `lexical_score == 0.0`; lexical seeds carry the IDF overlap. This split lets you see at a glance which channel found the passage. Entries are ranked by `retrieval_score` and capped by `max_retrieval_support` (default `3`; `0` returns none).

With `report_possible_source=True`, a partial or unsupported span can additionally report `possible_source`: the top-ranked retrieval candidate, when it clears stricter hint gates. The hint is skipped for short or boilerplate spans (three tokens or fewer, heading/metadata/overview forms), requires at least two distinct shared non-function word tokens, and requires the lexical score to meet `min_answer_coverage` or the embedding score to meet `min_embedding_similarity`. Its `score` is the larger of the two. The hint does not establish support, and it is computed independently of the `max_retrieval_support` cap, so it can appear even when `retrieval_support` is empty.

## Configuration

Several `CitationConfig` and `CitationWeights` fields shape the embedder path.

- `min_embedding_similarity` (default `0.3`) is the cosine-similarity threshold for embedding-only `retrieval_support` entries. Anything below it is dropped.
- `max_candidates_embedding` (default `200`) caps the number of extra windows `_add_embedding_candidates` can add.
- `max_candidates_total` (default `400`) caps the merged candidate set after lexical seeds and embedding extras are combined, when positive.
- `max_retrieval_support` (default `3`) caps the `retrieval_support` list described above, including demoted secondaries.
- `weights.embedding` (default `0.5`) and `weights.lexical` (default `0.5`) are added into the final citation score, not the candidate-selection step. The embedding contribution is clamped at zero, so a negative cosine never subtracts from the score. The page-level pipeline at `../concepts/how-it-works.md` covers that score.
- `CitationConfig.permissive()` lowers `min_embedding_similarity` to `0.25` for paraphrase-heavy content.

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

There is no embedding-only citation mode. The removed options `allow_embedding_only` and `supported_embedding_similarity` raise on construction; inspect `SpanCitations.retrieval_support` for semantic retrieval signals instead.

## How Candidates Are Combined

`_select_candidates` seeds the merged set from exactly one lexical branch, then always attempts the embedding extras:

- Term-alias retrieval, when alias scores are supplied, takes the top lexical candidates directly.
- On the Rust path, `rust_corpus.query_index` returns the index seeds; if it returns nothing, selection falls back to the lexical prefilter.
- With a standalone inverted index, its `query` returns the seeds, again with a lexical fallback when empty.
- Otherwise, selection is the lexical prefilter alone.

On the Rust path, lexical scores are filled only for the index seeds, so embedding-only extras keep `lexical_score == 0.0` and still respect `min_embedding_similarity` when they later become retrieval support. An extra that was already a seed keeps its lexical score and gains its embedding score. Ranking uses `max(embedding_score, lexical_score)` with source order as the tie-break, so a strong embedder hit on a non-seed window can still make the cut. Setting `max_candidates_embedding` to `0`, or passing no embedder, skips the embedding branch entirely; a zero-norm query vector likewise yields no extras.

Once the merged set is in hand, every selected window still goes through Smith-Waterman. A window becomes a `Citation` when the alignment is admissible: sequential Smith-Waterman answer coverage meets `min_answer_coverage`, **or** content-word coverage over the same passage meets it (with at least some content overlap), so reordered paraphrases that share content words are not dropped just for word order. A window that fails admission degrades into `retrieval_support` with its embedding and lexical scores attached, provided it passes the retrieval-support filter above.

## Rust Prepare With An Embedder

Rust prepare still runs with an embedder when `use_rust` is on, the Rust extension is available, and `SimpleTokenizer` and `SimpleSegmenter` are in use. The embedding index is then built on those prepared candidates. A custom tokenizer or segmenter, a missing Rust extension, or a failed Rust prepare takes the Python fallback path, and the embedding index is built on the Python candidates instead. The public API is unchanged: `align_citations(answer, sources, embedder=...)` and `PreparedCitationCorpus.from_sources(..., embedder=...)`.

## When Embedding Retrieval Helps

- Paraphrased claims where the answer shares meaning with the source but little vocabulary, so the index returns nothing and the span is otherwise `"unsupported"`.
- Domains with stable synonyms (revenue / earnings / sales) where the source uses one term and the answer uses another.
- Long source corpora where recall on the first-pass index drops citations a human reader would expect.

Note that on the 50-case pack with no embedder, 0.4.0 p50 wall time is about 12.4ms versus about 175.8ms in 0.3.1. Embedder encoding is extra cost on top of the no-embedder numbers. Initialize the embedder once per process and pass the same instance into `align_citations` for repeated queries; `PreparedCitationCorpus` will keep the encoded source index for the lifetime of the corpus object.

## When It Is Not Worth It

- Near-verbatim content where index-first already finds the right window.
- Very short passages or single sentences: there is too little context for a stable embedding.
- High-throughput workloads where the embedder is the dominant cost and the index alone is good enough; consider `CitationConfig.fast()` to cap the candidate pool instead.

For background on the index-first default, see [Rust Acceleration](./rust-acceleration.md) and [How It Works](../concepts/how-it-works.md). For tuning knobs, see [Citation Config](../configuration/citation-config.md). For install combinations, see [Installation](../getting-started/installation.md).
