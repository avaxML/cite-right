---
type: advanced-guide
title: Performance Tuning
description: How Cite-Right's index-first pipeline scales, which configuration levers actually move steady-state latency, and how to reuse PreparedCitationCorpus for high-volume workloads.
tags: [performance, index-first, candidate-selection, citation-config, prepared-corpus, rust, threading, memory, smith-waterman]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-12T00:56:58.843Z
sources:
  - id: openwiki-source-ca6cb4b1a14fd7969dfae3ec
    resource: repo://CHANGELOG.md
  - id: openwiki-source-91f3630f8a21f16b6af8a13e
    resource: repo://rust_core/src/inverted_index.rs
  - id: openwiki-source-5e3251d7fd54ced7f7fb97fd
    resource: repo://rust_core/src/lib.rs
  - id: openwiki-source-8c2260658c1a4514202dea35
    resource: repo://rust_core/src/smith_waterman.rs
  - id: openwiki-source-9420301e9a6eeb80c89f2f99
    resource: repo://src/cite_right/citations.py
  - id: openwiki-source-565dc547e636f5aa89fb94bd
    resource: repo://src/cite_right/core/aligner_py.py
  - id: openwiki-source-edff227b75f84c03f46d0ad0
    resource: repo://src/cite_right/core/aligner_rust.py
  - id: openwiki-source-376cf838d701ccf9f40efc03
    resource: repo://src/cite_right/core/citation_config.py
  - id: openwiki-source-b3431af41a97a9253d6038b0
    resource: repo://src/cite_right/core/prepared_corpus.py
  - id: openwiki-source-81b6e35be1922824d5712143
    resource: repo://src/cite_right/models/embedding_index.py
  - id: openwiki-source-ccf29287cebbf95d80aebc2f
    resource: repo://src/cite_right/text/tokenizer.py
  - id: openwiki-source-5ddf2e3b4fca9c3c6270fdcf
    resource: repo://tests/test_rust_prepare_with_embeddings.py
generated: { by: "openwiki/0.9.0", at: "2026-12-12T00:56:58.843Z" }
---

# Performance Tuning

Cite-Right's pipeline is index-first: candidate selection chooses which source windows are worth aligning, then Smith-Waterman localizes the citation on those hits (plus any optional embedding extras and a possible structured-field retry). That choice is the single biggest reason `align_citations` got faster in 0.4.0 than in 0.3.x. This page covers the cost model, the configuration levers that actually move steady-state latency, the reuse patterns that matter for high-volume workloads, and how to read the per-call metrics the library can emit.

Two different switches control the two Rust accelerations, and confusing them is the most common tuning mistake:

- `use_rust` on `PreparedCitationCorpus.from_sources` (default `True`) controls **prepare and candidate selection**: tokenization, passage windows, IDF, and the inverted index.
- `backend` on `align_citations` / `corpus.align` (default `"auto"`) controls **only the Smith-Waterman aligner**. It does not turn the inverted index on or off.

## The Cost Model

A citation run has four measurable stages. Knowing which one dominates in your workload is the first step to tuning it.

Tokenization is linear in text length. The default `SimpleTokenizer` makes a single pass over the input, applying Unicode NFKC normalization and case-folding (plus punctuation mapping and, by default, number/percent/currency normalization). Span iteration and per-token normalization are `functools.lru_cache`d (maxsize 10,000), so re-tokenizing identical text is cheap after first sight. A 10,000-word document is roughly 10× the tokenization cost of a 1,000-word document, but the absolute time is small compared to the rest of the pipeline. Tokenizing also mutates the tokenizer's vocabulary (`_vocab` / `_next_id`) — see [Threading And Multiprocessing](#threading-and-multiprocessing) before sharing one tokenizer or corpus across threads.

Passage windowing is linear in document length and window configuration. Segments slide by `window_stride_sentences` over windows of `window_size_sentences` segments, so the candidate count is roughly `segments / stride`. Each window becomes one candidate in the inverted index, so stride directly controls how many postings the index holds. Smaller strides mean more windows; larger strides mean fewer. Default is one-sentence windows with stride one. Windowing is a prepare-time cost: with a reused `PreparedCitationCorpus` it is paid once, not per answer.

Candidate selection is index-first, and it has three feeds that merge into one per-span candidate set:

1. **Inverted index (primary).** When the corpus was prepared in Rust, per-span selection queries the Rust-side inverted index (`rust_corpus.query_index`) with the answer tokens. The index sorts query tokens by rarity (ascending posting count), seeds candidates from the rarest token, and intersects with the second-rarest when that intersection is not tiny (it accepts intersections of at least 3 candidates, or any intersection when there are exactly 2 query tokens); otherwise it keeps the rarest-token set and union-expands with a few more rare tokens. The result is capped at `max_candidates_lexical` (default 200).
2. **Lexical prefilter (fallback).** If the index returns nothing — or there is no Rust index at all — selection falls back to an IDF-weighted lexical prefilter over candidate token sets, still capped at `max_candidates_lexical`. On the pure-Python prepare path this is not a shortcut: `_lexical_prefilter` scans **every** candidate for every span, so per-span selection cost is O(total candidates) even though Smith-Waterman still only runs on the capped survivors. Term-alias retrieval (`CitationConfig.term_aliases`) also goes through lexical scores rather than the index.
3. **Embedding extras (optional).** When an embedder is set, `_add_embedding_candidates` adds the top-k nearest passage vectors, capped by `max_candidates_embedding` (default 200). These merge with the lexical/index seeds and the merged set is ranked by `max(embedding_score, lexical_score)` and truncated to `max_candidates_total` (default 400).

Smith-Waterman alignment is quadratic in the length of the two token sequences being aligned, and it still localizes the citation. The number of Smith-Waterman runs per answer span tracks the selected candidate count from the previous step, not the total window count. That is the property that makes index-first faster than the older "align every span against every window" approach. One exception adds runs back: candidates whose source looks like structured field lines (for example `field: value` text) and that miss on the first pass get a second Smith-Waterman pass with `gap_score=0` so reordered fields can still cite. Those retries are counted in `num_alignments` (see [What The Per-Call Metrics Tell You](#what-the-per-call-metrics-tell-you)).

On the 50-case pack with no embedder, 0.4.0 p50 wall time is about 12.4ms versus about 175.8ms in 0.3.1, roughly 14×. Sentence-per-passage (spp) is 81.3% versus 83.4%. RAGTruth test quality on 2,675 answers matched 0.3.1. Rust prepare still runs when an embedder is set. Embedder encoding is extra cost on top of the no-embedder numbers above.

```mermaid
sequenceDiagram
    participant A as Answer span
    participant I as Rust inverted index<br/>(rust_corpus)
    participant L as Lexical prefilter<br/>(fallback)
    participant E as Embedding index<br/>(optional extras)
    participant SW as Smith-Waterman<br/>(selected candidates)
    participant R as Structured-field retry<br/>(gap_score=0, misses only)
    participant C as Citation / retrieval_support

    A->>I: rare-token intersect query
    I-->>A: index seeds (cap max_candidates_lexical)
    alt index empty or no Rust index
        A->>L: IDF overlap scan
        L-->>A: lexical seeds (same cap)
    end
    A->>E: top-k cosine lookup
    E-->>A: embedding extras (cap max_candidates_embedding)
    A->>SW: merged, ranked by max(embed, lexical),<br/>capped to max_candidates_total
    SW-->>R: first-pass misses on structured sources
    R-->>C: retried alignments
    SW-->>C: Citation + retrieval_support
```

## Configuration Levers

Every cost knob in the pipeline lives on `CitationConfig` (`src/cite_right/core/citation_config.py`). The defaults are tuned for balanced recall and quality; if your workload is throughput-bound or quality-bound, these are the levers to reach for first.

### Cap The Candidate Pool

The three `max_candidates_*` fields bound how many windows reach Smith-Waterman, per answer span. Lower caps mean fewer alignments, faster spans, and a higher chance of dropping a real match that the index found.

```python
from cite_right import CitationConfig, align_citations

config = CitationConfig(
    max_candidates_lexical=100,   # default 200
    max_candidates_embedding=50,  # default 200 (when using an embedder)
    max_candidates_total=150,     # default 400
)
results = align_citations(answer, sources, config=config)
```

`max_candidates_lexical` caps each lexical feed on its own: the inverted-index seeds when the index answers, or the lexical-prefilter ranking when it does not (including the term-alias path). `max_candidates_embedding` caps the top-k size requested from the embedding index; note the embedding lookup itself still scores against every passage vector — the cap limits how many results are *added*, not the lookup cost (see [When To Reach For Embeddings](#when-to-reach-for-embeddings)). `max_candidates_total` caps the merged set after both feeds are combined; survivors are ranked by `max(embedding_score, lexical_score)` before Smith-Waterman runs.

Zero (or negative) values disable a feed rather than meaning "zero candidates": `max_candidates_lexical <= 0` skips index/lexical seeding, `max_candidates_embedding <= 0` skips embedding extras, and `max_candidates_total <= 0` removes the merged cap entirely — every seed and extra then reaches Smith-Waterman. Use that only deliberately, for example when you have proven the seed counts are already small.

### Tune Window Size And Stride

Each window is a candidate in the inverted index, so windowing trades index size and Smith-Waterman sequence length against recall of cross-sentence matches.

```python
config = CitationConfig(
    window_size_sentences=2,   # default 1
    window_stride_sentences=2, # default 1
)
```

Stride equal to window size makes windows non-overlapping: the fewest candidates, and a sentence can only be cited as part of its own window. Stride less than window size makes windows overlap; the same sentence appears in several candidates, recall of matches that span sentence boundaries is higher, but the index is larger and Smith-Waterman runs more often. Larger windows also mean longer candidate token sequences, and Smith-Waterman cost grows quadratically with that length — so "bigger window" is not free even when the candidate count stays flat.

Rule of thumb: non-overlapping windows (`stride == size`) for throughput; overlapping windows (`stride < size`) when you cannot afford to miss a cross-sentence match; smaller windows when the index is huge but answers cite single sentences.

### The `fast` Preset

For workloads where latency dominates, `CitationConfig.fast()` bundles the cap reductions in one call.

```python
config = CitationConfig.fast()
```

`fast()` sets `top_k=1`, `max_candidates_lexical=50`, `max_candidates_embedding=50`, `max_candidates_total=100`, `max_citations_per_source=1`, and `max_retrieval_support=1`. Window sizes and alignment scoring stay at the defaults. The result is fewer alignments per span and a single best citation. The throughput-oriented `fast` preset is not a recall preset; do not use it for fact-checking or paraphrase-heavy work.

For the full preset comparison, see [Configuration Presets](../configuration/presets.md). For every field on `CitationConfig` and `CitationWeights`, see [Citation Config](../configuration/citation-config.md).

## Reuse The Prepared Corpus

The single largest latency win on workloads that run the same sources against many answers is `PreparedCitationCorpus`. The first call runs prepare once; every subsequent call reuses the passage windows, IDF weights, and optional embedding index — and, on the Rust path, the Rust-side inverted index and candidate tokens.

```python
from cite_right import CitationConfig, PreparedCitationCorpus, SourceDocument

sources = [
    SourceDocument(
        id="annual_report",
        text="Acme Corporation reported revenue of 5.2 billion dollars in 2024, representing a 12% increase over the previous year.",
    )
]

# First call: runs prepare (tokenize, window, IDF, index, optional embeddings).
corpus = PreparedCitationCorpus.from_sources(
    sources, config=CitationConfig(top_k=3)
)

# Subsequent calls: reuses the prepared state. No re-tokenization, no re-indexing.
for answer in workload:
    results = corpus.align(answer)
```

Which prepare path runs is decided in `PreparedCitationCorpus.from_sources`:

- **Rust path** when `use_rust` is true (the default), the `cite_right._core` extension is importable, and the tokenizer is a `SimpleTokenizer` with a `SimpleSegmenter` source segmenter. Tokenization, passages, candidates, IDF, and the inverted index are built in Rust and stay in Rust memory (`corpus.rust_corpus`); the Python-side `Candidate` objects are lightweight shells whose `token_ids`/`token_spans` are empty lists, fetched from Rust on demand for the selected candidates. The Python-side `inverted_index` field is `None` on this path too — the index lives inside `rust_corpus`.
- **Python fallback** when `use_rust=False`, the extension is missing, or a custom tokenizer/segmenter is supplied — and also if the Rust prepare call raises, in which case the failure is printed to stderr and prepare retries in Python. The Python path builds full `Candidate` token data for every window and leaves `inverted_index` as `None`, so per-span selection uses the lexical-prefilter scan described above instead of an index query.

With an embedder set, Rust prepare still runs (when the gate above passes) and the embedding index is built on the prepared candidates in both paths; the 0.3.x skip of Rust prepare on the embedder path is gone. `corpus.embedding_build_time_ms` records how long that one-time source encoding took for this corpus.

`corpus.align(answer, on_metrics=collect)` reports per-call metrics through the optional `on_metrics` callback. Note the accounting difference from `align_citations`: called directly on a corpus, `embedding_time_ms` covers only answer-span encoding during that call — the one-time build cost stays in `corpus.embedding_build_time_ms`. The `align_citations` wrapper builds a throwaway corpus per call, so it folds `corpus.embedding_build_time_ms` into the reported `embedding_time_ms` and includes prepare time in `total_time_ms`.

```python
metrics_log = []

def collect(metrics):
    metrics_log.append(metrics)

for answer in workload:
    results = corpus.align(answer, on_metrics=collect)

print(metrics_log[-1])
# AlignmentMetrics(total_time_ms=..., num_answer_spans=..., num_candidates=..., num_alignments=..., embedding_time_ms=..., alignment_time_ms=...)
```

`AlignmentMetrics` is defined in `src/cite_right/core/prepared_corpus.py` with fields `total_time_ms`, `num_answer_spans`, `num_candidates`, `num_alignments`, `embedding_time_ms`, and `alignment_time_ms`. Their exact semantics — especially `num_candidates` — are spelled out under [What The Per-Call Metrics Tell You](#what-the-per-call-metrics-tell-you).

## Pick The Backend

`align_citations` and `corpus.align` take a `backend` argument with three values: `"auto"` (default), `"python"`, and `"rust"`. The backend selects the Smith-Waterman aligner only. `"auto"` tries the Rust aligner and falls back to pure Python if the extension is unavailable. `"python"` forces `SmithWatermanAligner`. `"rust"` forces `RustSmithWatermanAligner`, which raises `RuntimeError` if the extension (or the detailed-alignment entry points it needs) is missing — check for `RuntimeError`, not `ImportError`, around forced-Rust calls.

```python
from cite_right import align_citations

# Default: Rust aligner if available, else Python.
results = align_citations(answer, sources, backend="auto")

# Force pure-Python alignment (for debugging, or backend parity checks).
results = align_citations(answer, sources, backend="python")

# Require the Rust aligner (raises RuntimeError if the extension is missing).
results = align_citations(answer, sources, backend="rust")
```

Because `backend` does not control prepare or selection, `backend="python"` on a Rust-prepared corpus still queries the Rust inverted index for candidates (`rust_corpus.query_index`) whenever term aliases are not in use; only the alignment/citation-building step switches to Python. To force the full Python pipeline — Python prepare, lexical-prefilter selection, Python alignment — you need both switches: `PreparedCitationCorpus.from_sources(..., use_rust=False)` (or a custom tokenizer/segmenter) **and** `backend="python"` on `align`. The Rust extension must match Python outputs; the parity tests fail otherwise. For details on what the extension does, see [Rust Acceleration](./rust-acceleration.md).

## Threading And Multiprocessing

The Rust alignment entry points release the Python GIL (`py.detach` in `rust_core/src/lib.rs`) around the Smith-Waterman work, and batch alignment fans out over candidates with rayon (`par_iter` in `rust_core/src/smith_waterman.rs` and in `PreparedCorpus.build_citations`). A single Rust-backed `align` call can therefore use multiple cores across its candidate batch, and concurrent Rust-backed calls can overlap their native sections. The pure-Python `SmithWatermanAligner.align_batch` is a plain sequential loop and is GIL-bound; Python threads overlap I/O and embedder encoding but do not parallelize that alignment.

That does **not** make one shared `PreparedCitationCorpus` safe to call from many threads at once. `corpus.align` tokenizes answer spans with the corpus's tokenizer, and `SimpleTokenizer.tokenize` mutates shared vocabulary state (`_vocab`, `_next_id`) when it sees new tokens. Two threads racing on the same new word can assign it inconsistent token IDs. Answer embedder thread-safety is likewise the embedder's own contract. Safe patterns:

- **Threads + `align_citations`:** each call builds its own corpus and tokenizer, so threads do not share mutable state (assuming your embedder instance is thread-safe). You lose prepare reuse, which is the point of the corpus API — use this only when prepare is cheap relative to alignment.
- **Threads + shared corpus:** only with your own lock around `corpus.align`, or after pre-warming the tokenizer vocabulary with the answer workload's tokens and confirming your embedder is thread-safe. A lock forfeits the GIL-release benefit for the Python-side sections but keeps Rust batch sections parallelizable across calls only if calls can still overlap — with a lock, they cannot. Prefer separate corpora per thread or processes instead.
- **Processes:** separate interpreters sidestep all shared-state issues. Build one corpus per worker (e.g. in a `Pool` initializer) and reuse it for many answers inside that worker; pickling a corpus into every task instead re-pays prepare per task.

```python
from concurrent.futures import ThreadPoolExecutor
from cite_right import align_citations

# Each call builds its own corpus/tokenizer: no shared mutable state.
with ThreadPoolExecutor(max_workers=8) as pool:
    results = list(pool.map(lambda a: align_citations(a, sources), answer_workload))
```

```python
from multiprocessing import Pool
from cite_right import PreparedCitationCorpus

_worker_corpus = None

def _init_worker(sources):
    global _worker_corpus
    _worker_corpus = PreparedCitationCorpus.from_sources(sources)

def _align_one(answer):
    return _worker_corpus.align(answer)

with Pool(processes=8, initializer=_init_worker, initargs=(sources,)) as pool:
    results = pool.map(_align_one, answer_workload)
```

Each worker process runs prepare once in the initializer and then reuses its corpus. Passing a fresh `PreparedCitationCorpus` with every task (or calling `align_citations` per task) re-runs prepare per task.

## Memory

Where the prepare state lives depends on the path, and that decides most of the memory profile:

- **Rust prepare:** candidate tokens, token spans, and the inverted index stay in Rust memory inside `rust_corpus`; the Python `Candidate` list carries only passage geometry (source, char offsets) with empty token lists, plus a Python `dict` copy of the IDF weights and the Rust tokenizer's vocabulary copied into the Python tokenizer. Per-answer fetches pull token IDs/spans for selected candidates only.
- **Python prepare:** every candidate stores `token_ids`, `token_spans`, and a `token_set` frozenset in Python objects — the heaviest option per window, but the only one available with custom tokenizers/segmenters.
- **Embedding index (either path):** a float32 vector matrix plus precomputed norms, sized candidates × dimension. This is often the largest single allocation on embedder workloads.
- **Per-alignment:** Smith-Waterman allocates score/direction matrices of size (answer tokens + 1) × (candidate tokens + 1) per candidate; the match-blocks variant keeps additional per-cell arrays. Index-first selection caps how many of those matrices a call ever builds, and the caps above are the lever when alignment memory spikes.

For very long corpora, pre-chunk documents into `SourceChunk` objects with bounded character length so that each `PreparedCitationCorpus` carries only a slice of the source side.

```python
from cite_right import SourceChunk

chunks = [
    SourceChunk(
        source_id="annual_report",
        source_index=0,
        text=block,
        doc_char_start=start,
        doc_char_end=start + len(block),
        document_text=full_text,
    )
    for block, start in blocks_with_offsets
]
```

`SourceChunk` rebases offsets onto `document_text` so that `source.full_text[citation.char_start:citation.char_end] == citation.evidence` still holds for citations inside the chunk. The tokenization and indexing pass runs only over `text`, not the full document. For pre-chunking patterns and the rebasing contract, see [How It Works](../concepts/how-it-works.md).

For memory measurement, `tracemalloc` reports Python heap usage only; Rust-side allocations (candidate tokens, index postings, alignment matrices in native code) need system-level tools (for example `/usr/bin/time -v`, `ps`, or a Rust-aware profiler). The [Rust Acceleration](./rust-acceleration.md) page covers when each side matters.

## What The Per-Call Metrics Tell You

Both entry points accept `on_metrics=callback`, which is invoked once per `align` call with an `AlignmentMetrics`. The fields are diagnostic, not contractual:

- `total_time_ms` is wall time for the call. Via `corpus.align` it covers answer segmentation, selection, and alignment for that call (not prepare). Via `align_citations` it additionally covers the per-call prepare of a throwaway corpus, so it is the honest end-to-end number for that API.
- `num_answer_spans` is how many spans the answer produced. If this is much higher than the sentence count, the segmenter is splitting aggressively.
- `num_candidates` is the **total number of prepared passage windows in the corpus** (`len(corpus.candidates)`) — the size of the pool selection chooses from, on every call. It is *not* the per-span selected count; look at the caps and `num_alignments` for that.
- `num_alignments` is the number of Smith-Waterman runs the call actually performed, summed over spans. Per span this is normally the selected-candidate count (the Rust corpus builder reports its own count and the other paths count `len(selected)`), plus one extra run per structured-field retry. So `num_alignments` can exceed `num_answer_spans × max_candidates_total` when structured sources retry often, and a value near `num_answer_spans × max_candidates_total` means the caps — not the index — are the binding constraint.
- `alignment_time_ms` starts *after* candidate selection for each span and covers alignment plus citation building (including retries), excluding embedding encoding. Selection time (index query or lexical scan) shows up only inside `total_time_ms`.
- `embedding_time_ms` is answer-span encoding time during the call. Through `align_citations` only, it also includes the one-time source-side `corpus.embedding_build_time_ms`, because that wrapper prepares a fresh corpus per call. Through `corpus.align` on a reused corpus it excludes build time entirely.

When `num_alignments` is large and `total_time_ms` is dominated by `alignment_time_ms`, too many candidates are reaching Smith-Waterman; lower `max_candidates_lexical` or `max_candidates_total`. When `total_time_ms` far exceeds `alignment_time_ms + embedding_time_ms` on the Python prepare path, suspect the O(candidates) lexical-prefilter scan per span — that is the no-index fallback cost, and the fix is the Rust prepare path (default tokenizers) or a smaller corpus. When `total_time_ms` is dominated by `embedding_time_ms`, the embedder is the bottleneck; consider a smaller model, a coarser `min_embedding_similarity`, or a smaller `max_candidates_embedding` (remembering the lookup still scores all passages).

## Profile A Single Call

For a quick breakdown of one call, time the call yourself and print the corpus-side metrics.

```python
import time
from cite_right import CitationConfig, PreparedCitationCorpus, SourceDocument

sources = [SourceDocument(id=str(i), text=...) for i in range(num_sources)]
corpus = PreparedCitationCorpus.from_sources(sources, config=CitationConfig(top_k=3))

metrics_log = []
def collect(m):
    metrics_log.append(m)

start = time.perf_counter()
results = corpus.align(answer, on_metrics=collect)
elapsed_ms = (time.perf_counter() - start) * 1000

last = metrics_log[-1]
print(f"wall: {elapsed_ms:.2f} ms")
print(f"alignment_time: {last.alignment_time_ms:.2f} ms")
print(f"embedding_time: {last.embedding_time_ms:.2f} ms")
print(f"spans: {last.num_answer_spans} corpus_windows: {last.num_candidates} alignments: {last.num_alignments}")
print(f"corpus.embedding_build_time_ms: {corpus.embedding_build_time_ms:.2f} ms (one-time at prepare)")
```

The gap between `wall` and `alignment_time + embedding_time` is selection, segmentation, and citation post-processing for that call. On a reused corpus, prepare cost is visible only in `corpus.embedding_build_time_ms` (embeddings) — time `from_sources` separately if you need the tokenize/window/index split.

## When To Reach For Embeddings

An embedder is not a default-on performance lever. At prepare time the embedder encodes every source passage once (`EmbeddingIndex.build`); per answer, spans are encoded lazily in one batch on first use (`EmbeddingCache` encodes all spans of the call together), and each span then runs a top-k cosine lookup. That lookup is brute force: `EmbeddingIndex.top_k` computes dot products against the full vector matrix (candidates × dimension) and fully sorts all scores with `np.lexsort` before taking the top-k. Steady-state embedder cost therefore scales with corpus size per span, and `max_candidates_embedding` does not reduce it — the cap only limits how many of the results join the candidate set.

For most no-paraphrase workloads the inverted index alone finds the right window, and the embedder only adds encoding plus full-corpus similarity scoring without changing the answer. Enable an embedder when the lexical index returns nothing on spans that a human reader would expect to be cited, when the domain has stable synonyms, or when the corpus is long enough that first-pass recall drops. Disable it when the content is near-verbatim, when sources are short single sentences, or when the embedder is the dominant per-answer cost and the index alone is good enough. For the full set of trade-offs, see [Embedding Retrieval](./embedding-retrieval.md).

## Background Reading

- [How It Works](../concepts/how-it-works.md) — the index-first pipeline end to end.
- [Rust Acceleration](./rust-acceleration.md) — what the `cite_right._core` extension does and when the Python fallback path is used.
- [Embedding Retrieval](./embedding-retrieval.md) — when to add semantic recall on top of the lexical index.
- [Citation Config](../configuration/citation-config.md) — every field on `CitationConfig` and `CitationWeights`.
- [Configuration Presets](../configuration/presets.md) — the `balanced`, `strict`, `permissive`, and `fast` preset trade-offs.
