---
type: concept
title: Citation Alignment
description: Inputs, outputs, and offset conventions for align_citations — SourceDocument and SourceChunk inputs, SpanCitations results, and the half-open char_start/char_end contract.
tags: [citation-alignment, align-citations, source-document, source-chunk, span-citations, citation, char-offsets, status, retrieval-support]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-12T00:56:58.843Z
sources:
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
  - id: openwiki-source-6bdbae01887b73d94b8375db
    resource: repo://src/cite_right/integrations.py
generated: { by: "openwiki/0.9.0", at: "2026-12-12T00:56:58.843Z" }
---

# Citation Alignment

Citation alignment is the operation that takes a generated answer and a set of source documents, and returns character-accurate citations showing where each span of the answer is grounded. This page covers the public I/O contract: what you hand to `align_citations`, what comes back, and how to interpret the offsets.

For the end-to-end pipeline (index-first retrieval, Smith-Waterman localization, contradiction checks, embedder path) see [How It Works](how-it-works.md). For the precise attribution view with non-contiguous evidence, see [Multi-Span Evidence](../advanced/multi-span-evidence.md).

## Quick Example

```python
from cite_right import SourceDocument, align_citations

answer = "The company reported record revenue in Q4."
sources = [
    SourceDocument(
        id="earnings_call",
        text="During the earnings call, the CEO announced that the company reported record revenue in Q4 of 2024.",
    )
]

results = align_citations(answer, sources)
for result in results:
    print(result.answer_span.text, result.status)
    for citation in result.citations:
        print(citation.evidence, citation.char_start, citation.char_end)
```

The entry point is `align_citations` in `src/cite_right/citations.py`. It returns a list of `SpanCitations`, one per answer segment, with localized citations and a per-span status.

## Input Types

The `sources` argument accepts three forms, reflecting different retrieval patterns: plain `str`, `SourceDocument`, or `SourceChunk`. Mixing them in one call is fine; each is normalized into the same internal candidate list.

### SourceDocument

`SourceDocument(id, text, metadata=...)` is a full document. Use it when your retrieval system returns whole documents and you want Cite-Right to handle passage creation internally.

```python
from cite_right import SourceDocument

doc = SourceDocument(
    id="annual_report_2024",
    text="The full text of the annual report...",
    metadata={"year": 2024, "type": "financial"},
)
```

The `id` becomes the `source_id` on every `Citation` and `RetrievalSupport` that resolves to that document.

### SourceChunk

`SourceChunk(source_id, text, doc_char_start, doc_char_end, ...)` is a pre-chunked excerpt. Use it when you have already chunked your documents and you want citation offsets to point at positions in the original full document, not the chunk itself.

```python
from cite_right import SourceChunk

chunk = SourceChunk(
    source_id="annual_report_2024",
    text="This is a specific passage from the document.",
    doc_char_start=1500,
    doc_char_end=1548,
)
```

`doc_char_start` and `doc_char_end` are absolute offsets into the parent document (half-open, like every other offset in the system). Internally, alignment runs against the chunk text and the chunk's `doc_char_start` is added to the resulting offsets (offset rebasing), so that `source.text[citation.char_start:citation.char_end] == citation.evidence` still holds with offsets absolute in the parent document. The rebasing only needs the chunk range — you do not have to pass the full document text. If you do pass `document_text`, `SourceChunk` validates at construction time that the range is a valid non-negative slice and that `document_text[doc_char_start:doc_char_end] == text`.

An optional `source_index` on a `SourceChunk` overrides the chunk's position in the `sources` list; otherwise its list position is used as the `source_index` on citations derived from it.

### Plain Strings

A bare `str` is treated as a full document whose `source_id` is its decimal position in the list (`"0"`, `"1"`, ...) and whose `source_index` is that same position. Use plain strings for ad hoc tests and quick experiments. Real pipelines should pass named `SourceDocument` or `SourceChunk` objects so citations carry stable `source_id` values.

## Output Structure

`align_citations` returns `list[SpanCitations]`, one entry per answer segment. The structure is defined in `src/cite_right/core/results.py`.

### SpanCitations

By default a `SpanCitations` has four fields.

`answer_span` is the `AnswerSpan` this set of citations belongs to. It carries the segment text plus `char_start` / `char_end` in the full answer string, and a `kind` of `"sentence"`, `"clause"`, or `"paragraph"`.

`citations` is a list of `Citation` objects, ranked best first. Empty when no citation met the minimum thresholds. Each `Citation` is exact and localized: a `source_id`, a half-open `char_start` / `char_end` into the source, and an `evidence` string that slices cleanly from the source.

`retrieval_support` is a list of `RetrievalSupport` objects. It can include passages retrieved without an admitted citation and secondary passages demoted for failing the support checks on a `supported` span (see below).

`status` is one of `"supported"`, `"partial"`, or `"unsupported"`. It comes from the best exact `Citation`, never from embedding similarity. A high embedding score that never localizes is a `RetrievalSupport`, not a `Citation`, and it does not flip the status. The model validator on `SpanCitations` enforces that `"unsupported"` requires an empty `citations` list, and that `"supported"` or `"partial"` requires at least one.

Three optional diagnostic fields sit alongside the four core fields. Set `CitationConfig(report_possible_source=True)` (default `False`; see [Citation Config](../configuration/citation-config.md)) to populate them; when diagnostics are off they are `None` and are omitted from serialization:

- `status_reason` — one of `"supported"`, `"below_coverage"`, `"contradiction"`, or `"no_candidate"`, mapping to the three statuses (`"below_coverage"` and `"contradiction"` both yield `"partial"`; `"no_candidate"` yields `"unsupported"`).
- `contradiction_checks` — the names of every contradiction check that fired against the best citation's passage, or an empty list when none fired.
- `possible_source` — a `PossibleSourceMatch` hint (source ID, source index, half-open passage offsets, retrieval score) [^1] for a non-`supported` span when a qualifying top-ranked passage exists. A related passage can be the likely source of a claim it does not establish; the hint does not establish support.

[^1]: `possible_source` is only computed for non-`supported` spans and only when the top-ranked selected passage passes the content-anchor and retrieval-threshold checks in `span_support.py`; otherwise it stays `None`.

### Status Rules

`"supported"` means the top-ranked citation meets `supported_answer_coverage` (default 0.6) and no contradiction check fired. With `term_aliases` enabled, its `content_coverage` must also equal `1.0`.

`"partial"` means a citation exists and fails one or more of the support checks (coverage below threshold, a fired contradiction check, or incomplete content coverage under `term_aliases`). The literal is `"partial"`, never `"partially_supported"`. Contradiction (negation, number mismatch, leftover n-gram slot, entity swap) downgrades to `"partial"`, not `"unsupported"`, because the evidence exists — it just conflicts with the claim.

`"unsupported"` means no citation survived filtering. The span may be hallucinated, or it may be content from outside the provided sources. `"unsupported"` is "no localized citation survived," not a high-precision hallucination label.

When the top citation classifies as `"supported"`, secondary citations are re-checked individually: any that fail the support checks are demoted out of `citations` into `retrieval_support` rather than kept as exact citations.

### Citation

Each `Citation` carries the matched text and where it came from.

```python
for result in results:
    for citation in result.citations:
        print(citation.source_id, citation.evidence)
        print(citation.char_start, citation.char_end)
        print(citation.score, citation.components)
```

`source_id` is the document identifier. `source_index` is the source's position in the input list (or a `SourceChunk`'s explicit `source_index` override). `char_start` and `char_end` are the half-open offsets of the legacy contiguous evidence view in the source. `evidence` is the text sliced by that range. `score` is a weighted sum over the alignment components (`normalized_alignment`, `answer_coverage`, `evidence_coverage`, `lexical_score`, `embedding_score`, weighted by `CitationWeights`). `components` carries the raw breakdown — including `content_coverage`, the fraction of the answer's content tokens matched in the full candidate passage (stopwords excluded; alias-remapped when `term_aliases` is configured) — alongside `answer_coverage`, the fraction matched by the localized alignment itself.

When `CitationConfig(multi_span_evidence=True)`, `evidence_spans` carries the precise non-contiguous regions and `exact_evidence` joins them with `" ... "`. The legacy `char_start` / `char_end` / `evidence` stay a contiguous enclosing span in that mode. See [Multi-Span Evidence](../advanced/multi-span-evidence.md).

## Character Offset Convention

All character offsets in Cite-Right are Python half-open intervals: `char_start` is inclusive, `char_end` is exclusive, and `text[char_start:char_end]` is the slice the offset pair refers to. This holds for `AnswerSpan`, `Citation`, and `EvidenceSpan`.

The rule that ties inputs and outputs together is the evidence equality invariant: after chunk rebasing, `source.text[citation.char_start:citation.char_end] == citation.evidence`. This is what makes the offsets safe to feed directly to a Python slicer, a highlighter, or an offset map in your UI. The same applies to `EvidenceSpan` in multi-span mode.

`SourceChunk` keeps the same rule. Internally, alignment runs against the chunk text; the chunk's `doc_char_start` is added to the resulting offsets before they are exposed on the `Citation`, so the public offsets are absolute in the parent document. When `document_text` was supplied on the chunk, evidence is re-sliced from that full text; otherwise it is recovered from the chunk-local text by subtracting the chunk's base offset.

## What Status Comes From

The [status rules](#status-rules) use coverage from the best exact citation (the top-ranked, primary citation). Contradiction checks inspect that citation's full candidate passage, not just the localized evidence slice.

Status is driven by the best exact `Citation`'s `answer_coverage` (plus `content_coverage` when `term_aliases` is enabled) and the contradiction check, not by embedding similarity. Embedding similarity, lexical overlap, and the inverted index select candidate passages; they are not what flips a span to `"supported"`. A passage that scores well on embedding but never localizes into a `Citation` lands in `retrieval_support` and does not change the status.

## How Candidates Get Chosen

`align_citations` does not run Smith-Waterman over every passage window. On the default / Rust path, prepare builds an inverted index over source windows inside the Rust prepared corpus (`rust_corpus`), and `_select_candidates` seeds candidates from a conjunctive (intersection) index query against that corpus. Smith-Waterman still localizes the citation; the index only chooses which windows to localize on. `PreparedCitationCorpus.from_sources` never populates the legacy `inverted_index` field — it stays `None` on every path, with the index living in `rust_corpus` on the Rust path. If the optional Rust extension is missing, prepare fails, or you supply a custom tokenizer or segmenter, `rust_corpus` is `None` and `_select_candidates` falls back to lexical selection (it also falls back to lexical candidates when an index query seeds nothing).

When an embedder is provided, `_add_embedding_candidates` can add non-index windows to the candidate set. Those extras still need Smith-Waterman to produce a `Citation`. Rust prepare still runs in that case — the embedding index is built on the prepared candidates. The full pipeline is in [How It Works](how-it-works.md). The embedder-specific behavior is in [Embedding Retrieval](../advanced/embedding-retrieval.md).

## When Citations Stay Exact

Two paraphrasing paths let spans that would otherwise overflag to `"unsupported"` still emit a `Citation`.

Content-word overlap on the candidate passage can emit a citation when sequential Smith-Waterman coverage is low. Grounded how-to and news paraphrases that share content words in different order are not dropped just because the alignment score is low.

Structured field:value sources (Data2txt hours, amenities, and similar) get a second Smith-Waterman pass per matching candidate with `gap_score=0`. Faithful rewrites of known fields can land on `"supported"` or `"partial"`. Invented fields stay `"unsupported"`.

Both paths still require an exact, localized evidence slice. They do not produce embedding-only citations.

## Backend, Tokenizer, and Segmenter

`align_citations` exposes the same backend, tokenizer, and segmenter knobs as the underlying pipeline. Defaults are Rust when available (`backend="auto"`), `SimpleTokenizer`, and `SimpleAnswerSegmenter` / `SimpleSegmenter`.

```python
results = align_citations(
    answer,
    sources,
    backend="auto",            # "auto" | "python" | "rust"
    tokenizer=HuggingFaceTokenizer.from_pretrained("bert-base-uncased"),
    answer_segmenter=SpacyAnswerSegmenter(split_clauses=True),
    source_segmenter=SpacySegmenter(),
    embedder=SentenceTransformerEmbedder("all-MiniLM-L6-v2"),
)
```

A custom tokenizer or segmenter takes the Python prepare path: `from_sources` leaves `rust_corpus=None` (and `inverted_index=None`, as on every path), so candidate selection falls back to the lexical prefilter. Smith-Waterman still runs on whatever the fallback picks.

## Custom Sources

If you have a non-standard retrieval layer, you can build `SourceDocument` and `SourceChunk` directly from your own data. For common frameworks, `src/cite_right/integrations.py` provides adapters — `from_dicts` for plain dictionaries, `from_langchain_documents` / `from_langchain_chunks`, and `from_llamaindex_nodes` / `from_llamaindex_chunks` — that convert external documents, chunks, and nodes into `SourceDocument` / `SourceChunk` objects, carrying over IDs, metadata, and (for chunk adapters) start/end offsets. The offsets you pass to `SourceChunk.doc_char_start` / `doc_char_end` are the contract that lets citation offsets rebase onto your full document. See [Custom Sources](../integrations/custom-sources.md).
